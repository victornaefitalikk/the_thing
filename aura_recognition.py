"""Conservative multi-frame aura recognition using local Wiki references.

The recognizer is intentionally experimental. Collection/In-game reference art
is not identical to every animated reveal frame, so it combines color and ORB
similarity with cutscene star geometry and temporal agreement. It returns no
match when evidence is weak rather than guessing.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np


def _center_crops(frame: np.ndarray) -> list[np.ndarray]:
    height, width = frame.shape[:2]
    crops = []
    for fraction in (0.72, 0.56, 0.42):
        crop_w = max(1, int(width * fraction))
        crop_h = max(1, int(height * fraction))
        left = (width - crop_w) // 2
        top = (height - crop_h) // 2
        crops.append(frame[top:top + crop_h, left:left + crop_w])
    return crops


def _hsv_histogram(image: np.ndarray) -> np.ndarray | None:
    if image is None or image.size == 0:
        return None
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    saturation = hsv[:, :, 1]
    mask = cv2.inRange(saturation, 28, 255)
    if cv2.countNonZero(mask) < 32:
        mask = None
    hist = cv2.calcHist([hsv], [0, 1], mask, [24, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
    return hist


def _hist_similarity(first: np.ndarray | None, second: np.ndarray | None) -> float:
    if first is None or second is None:
        return 0.0
    correlation = float(
        cv2.compareHist(first, second, cv2.HISTCMP_CORREL)
    )
    return float(np.clip((correlation + 1.0) / 2.0, 0.0, 1.0))


def _orb_descriptors(image: np.ndarray):
    if image is None or image.size == 0:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    orb = cv2.ORB_create(nfeatures=650, scaleFactor=1.2, nlevels=8)
    _keypoints, descriptors = orb.detectAndCompute(gray, None)
    return descriptors


def _orb_similarity(
    first: np.ndarray | None,
    second: np.ndarray | None,
    matcher,
) -> float:
    if first is None or second is None or len(first) < 2 or len(second) < 2:
        return 0.0
    try:
        pairs = matcher.knnMatch(first, second, k=2)
    except cv2.error:
        return 0.0
    good = [
        left for pair in pairs if len(pair) == 2
        for left, right in [pair]
        if left.distance < 0.76 * right.distance
    ]
    return float(min(1.0, len(good) / 22.0))


def _radial_star_points(contour: np.ndarray, center: tuple[float, float]) -> int | None:
    """Estimate the number of radial tips in a segmented silhouette."""
    points = contour.reshape(-1, 2).astype(np.float32)
    dx = points[:, 0] - center[0]
    dy = points[:, 1] - center[1]
    angles = (np.arctan2(dy, dx) + math.pi) / (2.0 * math.pi)
    radii = np.sqrt(dx * dx + dy * dy)

    bins = 180
    profile = np.zeros(bins, dtype=np.float32)
    indices = np.clip((angles * bins).astype(int), 0, bins - 1)
    for index, radius in zip(indices, radii):
        profile[index] = max(profile[index], float(radius))

    if np.max(profile) <= 0:
        return None

    # Fill tiny angular gaps before smoothing the radial outline.
    for index in range(bins):
        if profile[index] == 0:
            neighbors = [
                profile[(index + offset) % bins]
                for offset in (-2, -1, 1, 2)
                if profile[(index + offset) % bins] > 0
            ]
            if neighbors:
                profile[index] = max(neighbors) * 0.92

    smooth = sum(
        np.roll(profile, offset) for offset in (-2, -1, 0, 1, 2)
    ) / 5.0
    baseline = float(np.median(smooth))
    peak_floor = float(np.max(smooth)) * 0.56
    candidates = [
        index for index in range(bins)
        if smooth[index] >= smooth[(index - 1) % bins]
        and smooth[index] > smooth[(index + 1) % bins]
        and smooth[index] >= max(peak_floor, baseline * 1.22)
    ]

    candidates.sort(key=lambda index: smooth[index], reverse=True)
    kept = []
    min_separation = 9
    for candidate in candidates:
        if all(
            min(
                (candidate - existing) % bins,
                (existing - candidate) % bins,
            ) >= min_separation
            for existing in kept
        ):
            kept.append(candidate)

    count = len(kept)
    return count if 4 <= count <= 12 else None


def _detect_star_geometry(frame: np.ndarray) -> tuple[int | None, float | None]:
    """Find a centered, star-like silhouette in an RGB reveal frame.

    The detector checks bright, saturated, and dark silhouettes separately.
    It deliberately returns a shape estimate rather than an aura identity.
    """
    if (
        not isinstance(frame, np.ndarray)
        or frame.size == 0
        or frame.ndim != 3
        or frame.shape[2] < 3
    ):
        return None, None

    height, width = frame.shape[:2]
    x0, x1 = int(width * 0.16), int(width * 0.84)
    y0, y1 = int(height * 0.10), int(height * 0.90)
    roi = frame[y0:y1, x0:x1]
    if roi.size == 0:
        return None, None

    hsv = cv2.cvtColor(roi[:, :, :3], cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(roi[:, :, :3], cv2.COLOR_RGB2GRAY)
    masks = [
        cv2.inRange(
            hsv, np.array([0, 0, 178]), np.array([179, 255, 255])
        ),
        cv2.inRange(
            hsv, np.array([0, 48, 90]), np.array([179, 255, 255])
        ),
        cv2.inRange(gray, 0, 58),
    ]

    kernel = np.ones((3, 3), np.uint8)
    roi_area = float(roi.shape[0] * roi.shape[1])
    roi_center = (roi.shape[1] / 2.0, roi.shape[0] / 2.0)
    candidates = []

    for mask_index, raw_mask in enumerate(masks):
        mask = cv2.morphologyEx(
            raw_mask, cv2.MORPH_CLOSE, kernel, iterations=1
        )
        contours, _hierarchy = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < roi_area * 0.00055 or area > roi_area * 0.20:
                continue

            moments = cv2.moments(contour)
            if moments["m00"] <= 0:
                continue
            cx = moments["m10"] / moments["m00"]
            cy = moments["m01"] / moments["m00"]
            distance = math.hypot(
                (cx - roi_center[0]) / roi.shape[1],
                (cy - roi_center[1]) / roi.shape[0],
            )
            if distance > 0.24:
                continue

            perimeter = cv2.arcLength(contour, True)
            if perimeter <= 0:
                continue
            approximation = cv2.approxPolyDP(
                contour, max(1.0, perimeter * 0.018), True
            )
            vertices = len(approximation)
            if vertices < 7 or vertices > 36:
                continue

            hull = cv2.convexHull(contour)
            hull_area = float(cv2.contourArea(hull))
            if hull_area <= 0:
                continue
            solidity = area / hull_area
            if solidity > 0.985:
                continue

            point_count = _radial_star_points(contour, (cx, cy))
            if point_count is None:
                point_count = round(vertices / 2)
            if point_count < 4 or point_count > 12:
                continue

            center_score = max(0.0, 1.0 - distance / 0.24)
            concavity_score = max(
                0.0, min(1.0, (0.985 - solidity) / 0.42)
            )
            size_score = min(1.0, area / (roi_area * 0.035))
            vertex_score = (
                1.0 if vertices in (8, 10, 12, 16, 20, 24) else 0.68
            )
            score = (
                0.42 * center_score
                + 0.27 * concavity_score
                + 0.19 * size_score
                + 0.12 * vertex_score
            )

            # Measure hue inside this contour only, not from unrelated particles.
            contour_mask = np.zeros(roi.shape[:2], dtype=np.uint8)
            cv2.drawContours(contour_mask, [contour], -1, 255, thickness=-1)
            saturated = cv2.inRange(
                hsv, np.array([0, 35, 60]), np.array([179, 255, 255])
            )
            selected = cv2.bitwise_and(contour_mask, saturated)
            hues = hsv[:, :, 0][selected > 0]
            hue = float(np.median(hues)) if hues.size else None

            candidates.append((score, int(point_count), hue))

    if not candidates:
        return None, None

    candidates.sort(key=lambda item: item[0], reverse=True)
    _score, points, hue = candidates[0]
    return points, hue


def detect_rare_roll(frames: list[np.ndarray]) -> dict | None:
    """Detect a repeated reveal-star silhouette without naming the aura."""
    valid_frames = [
        frame for frame in frames
        if isinstance(frame, np.ndarray) and frame.size
    ]
    if len(valid_frames) < 3:
        return None

    observations = []
    for frame in valid_frames:
        points, hue = _detect_star_geometry(frame)
        if points is not None and 4 <= points <= 12:
            observations.append({"points": points, "hue": hue})

    if len(observations) < 2:
        return None

    # The animated silhouette can rotate or glow between samples. Its
    # contour approximation may fluctuate by one point even for the same star,
    # so group neighboring estimates instead of requiring an exact count.
    counts = {
        point_count: sum(
            1 for item in observations
            if abs(item["points"] - point_count) <= 1
        )
        for point_count in range(4, 13)
    }
    winning_points = max(counts, key=counts.get)
    winning_observations = [
        item for item in observations
        if abs(item["points"] - winning_points) <= 1
    ]
    votes = len(winning_observations)

    # A reveal star may only be visible for a small part of the full capture.
    minimum_votes = max(
        2, int(math.ceil(min(len(valid_frames), 10) * 0.20))
    )
    stability = votes / len(observations)
    if votes < minimum_votes or stability < 0.55:
        return None

    winning_points = int(round(float(np.median([
        item["points"] for item in winning_observations
    ]))))
    hues = [
        item["hue"] for item in winning_observations
        if item["hue"] is not None
    ]
    median_hue = None
    if hues:
        angles = np.asarray(hues, dtype=np.float32) * (2.0 * math.pi / 180.0)
        sin_mean = float(np.mean(np.sin(angles)))
        cos_mean = float(np.mean(np.cos(angles)))
        median_hue = float(
            (math.atan2(sin_mean, cos_mean) % (2.0 * math.pi))
            * (180.0 / (2.0 * math.pi))
        )

    return {
        "detected": True,
        "star_points": int(winning_points),
        "votes": int(votes),
        "positive_frames": len(observations),
        "samples": len(valid_frames),
        "stability": float(stability),
        "hue": median_hue,
        "kind": "generic_rare_reveal",
    }


def _background_signature(frame: np.ndarray) -> tuple[float, float]:
    """Return mean edge brightness and saturation as reveal context."""
    height, width = frame.shape[:2]
    band_x = max(1, int(width * 0.08))
    band_y = max(1, int(height * 0.08))
    edge_pixels = np.concatenate(
        (
            frame[:band_y, :, :].reshape(-1, 3),
            frame[-band_y:, :, :].reshape(-1, 3),
            frame[:, :band_x, :].reshape(-1, 3),
            frame[:, -band_x:, :].reshape(-1, 3),
        ),
        axis=0,
    )
    hsv = cv2.cvtColor(edge_pixels.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV)
    return (
        float(np.mean(hsv[:, :, 2])),
        float(np.mean(hsv[:, :, 1])),
    )


def _recognize_cutscene_metadata(frames: list[np.ndarray], entries: list[dict]) -> dict | None:
    """Rank cutscene candidates using the star geometry/color metadata.

    This metadata contains no source pixels, so it can only produce a candidate,
    never a confirmed aura identity. Black stars and RGB-changing stars need
    dedicated temporal/color references and are intentionally not guessed here.
    """
    usable = []
    for entry in entries:
        star = entry.get("star") or {}
        hue = star.get("hue_hsv")
        color_profile = str(entry.get("color_profile") or "").casefold()
        # The black-star cutscenes have no reliable bright-star hue, and
        # Chromatic deliberately changes hue. Do not force either into a
        # static-hue identity match.
        if (
            entry.get("status") != "star_candidate_found"
            or hue is None
            or "black" in color_profile
            or color_profile == "rgb"
        ):
            continue
        try:
            usable.append({
                "name": entry.get("aura") or "Unknown",
                "rarity": (entry.get("rarity") or {}).get("denominator"),
                "points": star.get("points_estimate"),
                "hue": float(hue),
                "color_profile": entry.get("color_profile"),
            })
        except (TypeError, ValueError):
            continue

    if not usable:
        return None

    observations = []
    for frame in frames:
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            continue
        points, hue = _detect_star_geometry(frame)
        if hue is None:
            continue
        scored = []
        for candidate in usable:
            delta = abs(float(hue) - candidate["hue"])
            delta = min(delta, 180.0 - delta)
            hue_score = max(0.0, 1.0 - delta / 45.0)
            point_score = (
                1.0 if points == candidate["points"] else 0.0
            ) if points is not None and candidate["points"] is not None else 0.5
            # Hue is the stronger signal; point estimates in the dataset are
            # approximate and therefore deliberately receive little weight.
            score = 0.88 * hue_score + 0.12 * point_score
            scored.append((score, candidate))
        scored.sort(key=lambda item: item[0], reverse=True)
        if scored:
            observations.append(scored)

    if len(observations) < 4:
        return None

    votes: dict[str, int] = {}
    winning_scores: dict[str, list[float]] = {}
    margins: dict[str, list[float]] = {}
    metadata_by_name = {item["name"]: item for item in usable}
    for ranked in observations:
        score, candidate = ranked[0]
        name = candidate["name"]
        votes[name] = votes.get(name, 0) + 1
        winning_scores.setdefault(name, []).append(score)
        margins.setdefault(name, []).append(
            score - (ranked[1][0] if len(ranked) > 1 else 0.0)
        )

    ranked_names = sorted(
        votes,
        key=lambda name: (
            votes[name] / len(observations),
            float(np.mean(winning_scores[name])),
        ),
        reverse=True,
    )
    if not ranked_names:
        return None

    name = ranked_names[0]
    stability = votes[name] / len(observations)
    mean_score = float(np.mean(winning_scores[name]))
    margin = float(np.mean(margins[name]))
    if votes[name] < 3 or stability < 0.50 or mean_score < 0.62:
        return None

    candidate = metadata_by_name[name]
    return {
        "name": name,
        "tier": "EXALTED",
        "confidence": 0.70 * mean_score + 0.30 * stability,
        "visual_score": mean_score,
        "stability": stability,
        "margin": margin,
        "rarity": candidate.get("rarity"),
        "votes": votes[name],
        "samples": len(observations),
        "star_points": candidate.get("points"),
        "recognition_basis": "cutscene_metadata",
    }


class AuraReferenceLibrary:
    def __init__(self, library_dir: str | Path):
        self.library_dir = Path(library_dir)
        self.catalog_path = self.library_dir / "catalog.json"
        self.cutscene_path = self.library_dir / "stars" / "exalted_star_data.json"
        self.cutscene_entries: list[dict] = []
        self.auras: list[dict] = []
        self.reference_count = 0
        self.error: str | None = None
        self._orb = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self._load()

    @property
    def ready(self) -> bool:
        return bool((self.auras and self.reference_count) or self.cutscene_entries)

    def _load(self) -> None:
        if self.cutscene_path.exists():
            try:
                payload = json.loads(self.cutscene_path.read_text(encoding="utf-8"))
                self.cutscene_entries = [
                    item for item in payload.get("entries", [])
                    if isinstance(item, dict)
                ]
            except (OSError, json.JSONDecodeError, TypeError):
                self.cutscene_entries = []

        if not self.catalog_path.exists():
            self.error = (
                "Cutscene metadata loaded; exact image references are not synced"
                if self.cutscene_entries else "Aura library not synced"
            )
            return
        try:
            catalog = json.loads(self.catalog_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            self.error = f"Could not read aura catalog: {exc}"
            return

        name_metadata = {}
        names_items = []
        names_path = self.library_dir / "aura_names.json"
        if names_path.exists():
            try:
                names_payload = json.loads(names_path.read_text(encoding="utf-8"))
                names_items = [
                    item for item in names_payload.get("auras", [])
                    if isinstance(item, dict) and item.get("name")
                ]
                for item in names_items:
                    keys = [item.get("name"), item.get("slug")]
                    keys.extend(item.get("aliases", []))
                    for key in keys:
                        if isinstance(key, str) and key.strip():
                            name_metadata[key.strip().casefold()] = item
            except (OSError, json.JSONDecodeError, TypeError):
                names_items = []

        catalog_entries = list(catalog.get("auras", []))
        existing_names = {
            str(item.get("name") or item.get("slug", "")).casefold()
            for item in catalog_entries
        }
        for item in names_items:
            custom_name = str(item.get("name", "")).strip()
            if custom_name and custom_name.casefold() not in existing_names:
                custom_slug = item.get("slug") or custom_name.lower().replace(" ", "-")
                catalog_entries.append({
                    "name": custom_name,
                    "slug": custom_slug,
                    "tier": item.get("tier"),
                    "images": [],
                })
                existing_names.add(custom_name.casefold())

        for entry in catalog_entries:
            aura_name = entry.get("name") or entry.get("slug", "Unknown")
            metadata = (
                name_metadata.get(str(aura_name).casefold())
                or name_metadata.get(str(entry.get("slug", "")).casefold())
                or {}
            )
            references = []
            image_entries = list(entry.get("images", []))
            for relative in metadata.get("reference_images", []):
                if isinstance(relative, str) and relative.strip():
                    image_entries.append({
                        "file": relative,
                        "kind": "custom aura reference",
                    })
            for image_entry in image_entries:
                relative = image_entry.get("file")
                if not relative:
                    continue
                image_path = (self.library_dir / relative).resolve()
                try:
                    image_path.relative_to(self.library_dir.resolve())
                except ValueError:
                    continue
                image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if image is None:
                    continue

                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                scale = min(1.0, 420.0 / max(image.shape[:2]))
                if scale < 1.0:
                    image = cv2.resize(
                        image,
                        (max(1, round(image.shape[1] * scale)),
                         max(1, round(image.shape[0] * scale))),
                        interpolation=cv2.INTER_AREA,
                    )

                hist = _hsv_histogram(image)
                descriptors = _orb_descriptors(image)
                reference_star_points = image_entry.get("star_points")
                if not isinstance(reference_star_points, int):
                    reference_star_points, _detected_hue = _detect_star_geometry(image)
                reference_star_hue = image_entry.get("star_hue")
                if reference_star_hue is None:
                    _ignored_points, reference_star_hue = _detect_star_geometry(image)
                background_luma, background_saturation = _background_signature(image)
                hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
                saturated_hues = hsv[:, :, 0][hsv[:, :, 1] > 55]
                dominant_hue = (
                    float(np.median(saturated_hues))
                    if saturated_hues.size else None
                )
                references.append({
                    "kind": image_entry.get("kind", "unknown"),
                    "hist": hist,
                    "descriptors": descriptors,
                    "star_points": reference_star_points,
                    "star_hue": reference_star_hue,
                    "background_luma": background_luma,
                    "background_saturation": background_saturation,
                    "dominant_hue": dominant_hue,
                    "source_page": image_entry.get("source_page"),
                    "image_url": image_entry.get("image_url"),
                })

            if references:
                self.auras.append({
                    "name": metadata.get("name") or aura_name,
                    "slug": entry.get("slug", ""),
                    "tier": metadata.get("tier") or entry.get("tier"),
                    "rarity": metadata.get("rarity"),
                    "references": references,
                })
                self.reference_count += len(references)

        if not self.ready:
            self.error = "Aura catalog has no readable reference images"

    def _frame_signature(self, frame: np.ndarray) -> dict:
        crops = _center_crops(frame)
        crop_features = []
        for crop in crops:
            crop_features.append({
                "hist": _hsv_histogram(crop),
                "descriptors": _orb_descriptors(crop),
            })
        star_points, star_hue = _detect_star_geometry(frame)
        background_luma, background_saturation = _background_signature(frame)
        return {
            "crops": crop_features,
            "star_points": star_points,
            "star_hue": star_hue,
            "background_luma": background_luma,
            "background_saturation": background_saturation,
        }

    def _coarse_reference_score(self, signature: dict, reference: dict) -> float:
        color_score = max(
            _hist_similarity(crop["hist"], reference["hist"])
            for crop in signature["crops"]
        )

        luma_delta = abs(
            signature["background_luma"] - reference["background_luma"]
        ) / 255.0
        saturation_delta = abs(
            signature["background_saturation"]
            - reference["background_saturation"]
        ) / 255.0
        background_score = max(
            0.0, 1.0 - (0.7 * luma_delta + 0.3 * saturation_delta)
        )

        star_hue_score = 0.5
        if (
            signature["star_hue"] is not None
            and reference["dominant_hue"] is not None
        ):
            hue_delta = abs(
                signature["star_hue"] - reference["dominant_hue"]
            )
            hue_delta = min(hue_delta, 180.0 - hue_delta)
            star_hue_score = max(0.0, 1.0 - hue_delta / 90.0)

        return (
            0.66 * color_score
            + 0.26 * background_score
            + 0.08 * star_hue_score
        )

    def _score_reference(self, signature: dict, reference: dict) -> float:
        coarse_score = self._coarse_reference_score(signature, reference)
        orb_score = _orb_similarity(
            signature["crops"][1]["descriptors"],
            reference["descriptors"],
            self._orb,
        )

        # Compare star silhouettes only when the reference actually contains
        # a recognizable star. Collection art without a star stays neutral.
        star_score = 0.5
        observed_points = signature["star_points"]
        reference_points = reference["star_points"]
        if observed_points is not None and reference_points is not None:
            star_score = 1.0 if observed_points == reference_points else 0.0

        reference_kind = str(reference.get("kind", "")).lower()
        if "star crop" in reference_kind:
            return (
                0.48 * coarse_score
                + 0.22 * orb_score
                + 0.30 * star_score
            )
        if "star full context" in reference_kind:
            return (
                0.60 * coarse_score
                + 0.22 * orb_score
                + 0.18 * star_score
            )
        return (
            0.70 * coarse_score
            + 0.22 * orb_score
            + 0.08 * star_score
        )

    def _score_aura(self, signature: dict, aura: dict) -> float:
        visual_score = max(
            self._score_reference(signature, reference)
            for reference in aura["references"]
        )

        # The per-image star comparison above is supporting evidence only.
        # Do not assume all auras in a rarity tier share an identical cutscene.
        return float(np.clip(visual_score, 0.0, 1.0))

    def recognize(self, frames: list[np.ndarray]) -> dict | None:
        if len(frames) < 4:
            return None
        image_result = self._recognize_image_references(frames)
        if image_result is not None:
            return image_result
        return _recognize_cutscene_metadata(frames, self.cutscene_entries)

    def _recognize_image_references(self, frames: list[np.ndarray]) -> dict | None:
        if not (self.auras and self.reference_count) or len(frames) < 4:
            return None

        signatures = [
            self._frame_signature(frame)
            for frame in frames
            if frame is not None and frame.size
        ]
        if len(signatures) < 4:
            return None

        per_frame: list[dict] = []
        candidate_limit = 18

        for signature in signatures:
            coarse_rank = []
            for index, aura in enumerate(self.auras):
                coarse_score = max(
                    self._coarse_reference_score(signature, reference)
                    for reference in aura["references"]
                )
                coarse_rank.append((coarse_score, index))

            # ORB feature matching is more expensive. Run it only on the most
            # promising color/background candidates for each captured frame.
            coarse_rank.sort(reverse=True)
            scored = []
            for _coarse_score, index in coarse_rank[:candidate_limit]:
                aura = self.auras[index]
                score = self._score_aura(signature, aura)
                scored.append((score, index))

            scored.sort(reverse=True)
            if not scored:
                continue
            best_score, best_index = scored[0]
            next_score = scored[1][0] if len(scored) > 1 else 0.0
            per_frame.append({
                "winner": best_index,
                "score": best_score,
                "margin": best_score - next_score,
                "star_points": signature["star_points"],
                "star_hue": signature["star_hue"],
                "background_luma": signature["background_luma"],
                "background_saturation": signature["background_saturation"],
            })

        if len(per_frame) < 4:
            return None

        votes: dict[int, int] = {}
        scores: dict[int, list[float]] = {}
        for result in per_frame:
            winner = result["winner"]
            votes[winner] = votes.get(winner, 0) + 1
            scores.setdefault(winner, []).append(result["score"])

        ranked = sorted(
            votes,
            key=lambda index: (
                votes[index] / len(per_frame),
                float(np.mean(scores[index])),
            ),
            reverse=True,
        )
        if not ranked:
            return None

        best_index = ranked[0]
        second_votes = votes[ranked[1]] if len(ranked) > 1 else 0
        stability = votes[best_index] / len(per_frame)
        mean_score = float(np.mean(scores[best_index]))
        best_margin = float(np.mean([
            result["margin"]
            for result in per_frame
            if result["winner"] == best_index
        ]))
        confidence = 0.70 * mean_score + 0.30 * stability

        # These are conservative starting thresholds, not calibrated
        # probabilities. Real reveal screenshots are still needed to tune them.
        if (
            votes[best_index] < 3
            or stability < 0.55
            or mean_score < 0.38
            or (len(ranked) > 1 and votes[best_index] <= second_votes)
            or best_margin < 0.025
        ):
            return None

        winning_frames = [
            result for result in per_frame
            if result["winner"] == best_index
        ]
        star_votes = [
            result["star_points"] for result in winning_frames
            if result["star_points"] is not None
        ]
        star_points = None
        if star_votes:
            star_points = max(set(star_votes), key=star_votes.count)

        aura = self.auras[best_index]
        return {
            "name": aura["name"],
            "tier": aura.get("tier"),
            "recognition_basis": "image_references",
            "confidence": confidence,
            "visual_score": mean_score,
            "stability": stability,
            "margin": best_margin,
            "rarity": aura.get("rarity"),
            "votes": votes[best_index],
            "samples": len(per_frame),
            "star_points": star_points,
            "background_luma": float(np.mean([
                item["background_luma"] for item in winning_frames
            ])),
        }
