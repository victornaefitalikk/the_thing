"""Full-frame cutscene reference matching, separate from Jane's star detector.

The matcher uses ORB feature correspondences and spatial HSV histograms. It does
not search for, segment, or require a star/heart/glyph shape. Only images tagged
as "cutscene full-frame context" in the local aura catalog are considered.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


REFERENCE_KIND = "cutscene full-frame context"
# All references are still checked; fewer representative query frames
# reduce repeated ORB/homography work without reintroducing a shortlist.
MAX_QUERY_FRAMES = 8
MIN_SCORE = 0.60
MIN_INLIERS = 9
MIN_INLIER_RATIO = 0.30
MIN_MARGIN = 0.06


class CutsceneReferenceDetector:
    """Match a captured reveal sequence against local full-frame references."""

    def __init__(self, library_dir: str | Path):
        self.library_dir = Path(library_dir)
        self.catalog_path = self.library_dir / "catalog.json"
        self.references: list[dict] = []
        self.error: str | None = None
        self._orb = cv2.ORB_create(
            nfeatures=700,
            scaleFactor=1.2,
            nlevels=8,
            edgeThreshold=17,
            patchSize=31,
            fastThreshold=14,
        )
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self._load_references()

    @property
    def ready(self) -> bool:
        return bool(self.references)

    def _prepare_image(self, image: np.ndarray, *, source_is_rgb: bool) -> dict | None:
        if (
            not isinstance(image, np.ndarray)
            or image.size == 0
            or image.ndim != 3
            or image.shape[2] < 3
        ):
            return None

        image = image[:, :, :3]
        if source_is_rgb:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        height, width = image.shape[:2]
        if width < 48 or height < 48:
            return None

        # Ignore the outer HUD border while retaining the distinctive scene.
        margin_x = max(1, int(round(width * 0.07)))
        margin_y = max(1, int(round(height * 0.07)))
        cropped = image[margin_y:height - margin_y, margin_x:width - margin_x]
        if cropped.size == 0:
            return None

        crop_h, crop_w = cropped.shape[:2]
        scale = min(600.0 / max(crop_w, crop_h), 1.0)
        if scale < 1.0:
            cropped = cv2.resize(
                cropped,
                (max(1, int(round(crop_w * scale))), max(1, int(round(crop_h * scale)))),
                interpolation=cv2.INTER_AREA,
            )

        gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = self._orb.detectAndCompute(gray, None)
        hsv = cv2.cvtColor(cropped, cv2.COLOR_BGR2HSV)
        histograms = []
        hsv_h, hsv_w = hsv.shape[:2]
        for row in range(2):
            for col in range(2):
                y0 = row * hsv_h // 2
                y1 = (row + 1) * hsv_h // 2
                x0 = col * hsv_w // 2
                x1 = (col + 1) * hsv_w // 2
                tile = hsv[y0:y1, x0:x1]
                hist = cv2.calcHist(
                    [tile], [0, 1], None, [16, 8], [0, 180, 0, 256]
                )
                cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
                histograms.append(hist)

        return {
            "keypoints": keypoints,
            "descriptors": descriptors,
            "histograms": histograms,
        }

    @staticmethod
    def _histogram_similarity(first: list[np.ndarray], second: list[np.ndarray]) -> float:
        if len(first) != len(second) or not first:
            return 0.0
        scores = []
        for first_hist, second_hist in zip(first, second):
            correlation = float(
                cv2.compareHist(first_hist, second_hist, cv2.HISTCMP_CORREL)
            )
            if not np.isfinite(correlation):
                correlation = -1.0
            scores.append(float(np.clip((correlation + 1.0) / 2.0, 0.0, 1.0)))
        return float(np.mean(scores))

    def _load_references(self) -> None:
        if not self.catalog_path.is_file():
            self.error = "Aura catalog not found"
            return
        try:
            catalog = json.loads(self.catalog_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            self.error = f"Could not read aura catalog: {error}"
            return

        for aura in catalog.get("auras", []):
            if not isinstance(aura, dict):
                continue
            name = str(aura.get("name") or aura.get("slug") or "").strip()
            if not name:
                continue
            for image_entry in aura.get("images", []):
                if not isinstance(image_entry, dict):
                    continue
                if str(image_entry.get("kind") or "").casefold() != REFERENCE_KIND:
                    continue
                relative = image_entry.get("file")
                if not isinstance(relative, str) or not relative.strip():
                    continue
                image_path = (self.library_dir / relative).resolve()
                try:
                    image_path.relative_to(self.library_dir.resolve())
                except ValueError:
                    continue
                image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if image is None or image.size == 0:
                    continue
                prepared = self._prepare_image(image, source_is_rgb=False)
                if prepared is None or prepared["descriptors"] is None:
                    continue
                self.references.append({
                    "name": name,
                    "tier": aura.get("tier"),
                    "file": relative,
                    **prepared,
                })

        if not self.references:
            self.error = "Catalog contains no readable full-frame cutscene references"

    def _compare(self, query: dict, reference: dict, histogram_score: float) -> dict:
        query_descriptors = query.get("descriptors")
        reference_descriptors = reference.get("descriptors")
        if query_descriptors is None or reference_descriptors is None:
            return {"score": 0.0, "good_matches": 0, "inliers": 0, "inlier_ratio": 0.0}

        try:
            pairs = self._matcher.knnMatch(query_descriptors, reference_descriptors, k=2)
        except cv2.error:
            return {"score": 0.0, "good_matches": 0, "inliers": 0, "inlier_ratio": 0.0}

        good = [
            first for pair in pairs if len(pair) >= 2
            for first, second in [pair[:2]]
            if first.distance < 0.76 * second.distance
        ]
        if len(good) < 8:
            return {
                "score": 0.0,
                "good_matches": len(good),
                "inliers": 0,
                "inlier_ratio": 0.0,
            }

        query_points = np.float32([
            query["keypoints"][item.queryIdx].pt for item in good
        ]).reshape(-1, 1, 2)
        reference_points = np.float32([
            reference["keypoints"][item.trainIdx].pt for item in good
        ]).reshape(-1, 1, 2)
        try:
            _homography, mask = cv2.findHomography(
                query_points, reference_points, cv2.RANSAC, 4.5
            )
        except cv2.error:
            mask = None
        inliers = int(mask.sum()) if mask is not None else 0
        inlier_ratio = inliers / max(1, len(good))

        score = (
            0.54 * min(inliers / 24.0, 1.0)
            + 0.20 * inlier_ratio
            + 0.16 * min(len(good) / 36.0, 1.0)
            + 0.10 * histogram_score
        )
        if inliers < 7:
            score = min(score, 0.44)
        return {
            "score": float(np.clip(score, 0.0, 1.0)),
            "good_matches": len(good),
            "inliers": inliers,
            "inlier_ratio": float(inlier_ratio),
        }

    def detect(self, frames: list[np.ndarray]) -> dict:
        """Return a confirmed match or diagnostics; never calls star detection."""
        if not self.ready:
            return {
                "detected": False,
                "reason": self.error or "No references loaded",
                "top_matches": [],
            }

        valid_frames = [
            frame for frame in frames
            if isinstance(frame, np.ndarray) and frame.size
        ] if isinstance(frames, (list, tuple)) else []
        if not valid_frames:
            return {
                "detected": False,
                "reason": "No valid reveal frames supplied",
                "top_matches": [],
            }

        if len(valid_frames) > MAX_QUERY_FRAMES:
            indexes = np.linspace(0, len(valid_frames) - 1, MAX_QUERY_FRAMES)
            selected = [
                (int(round(index)), valid_frames[int(round(index))])
                for index in indexes
            ]
        else:
            selected = list(enumerate(valid_frames))

        best_by_aura: dict[str, dict] = {}
        frame_votes: dict[str, int] = {}
        frame_score_totals: dict[str, float] = {
            str(reference["name"]): 0.0 for reference in self.references
        }
        aura_names = list(frame_score_totals)
        references_checked = 0
        processed_frames = 0

        for frame_index, frame in selected:
            query = self._prepare_image(frame, source_is_rgb=True)
            if query is None or query["descriptors"] is None:
                continue

            processed_frames += 1
            frame_best_by_aura: dict[str, dict] = {}
            ranked_by_color = []
            for reference_index, reference in enumerate(self.references):
                hist_score = self._histogram_similarity(
                    query["histograms"], reference["histograms"]
                )
                ranked_by_color.append((hist_score, reference_index))
            ranked_by_color.sort(reverse=True)
            # Histogram similarity is an ordering hint only. Every reference
            # still receives ORB verification, so a different palette cannot
            # hide a real full-frame reference.
            references_checked += len(ranked_by_color)

            for hist_score, reference_index in ranked_by_color:
                reference = self.references[reference_index]
                metrics = self._compare(query, reference, hist_score)
                if metrics["score"] <= 0.0:
                    continue
                candidate = {
                    "name": reference["name"],
                    "tier": reference.get("tier"),
                    "file": reference["file"],
                    "frame_index": frame_index,
                    "histogram_score": hist_score,
                    **metrics,
                }
                previous = frame_best_by_aura.get(reference["name"])
                if previous is None or candidate["score"] > previous["score"]:
                    frame_best_by_aura[reference["name"]] = candidate

            # One vote per aura per frame, even when the catalog contains
            # several references for the same aura.
            for name in aura_names:
                candidate = frame_best_by_aura.get(name)
                if candidate is None:
                    continue
                frame_score_totals[name] += float(candidate["score"])
                if (
                    candidate["score"] >= MIN_SCORE
                    and candidate["inliers"] >= MIN_INLIERS
                    and candidate["inlier_ratio"] >= MIN_INLIER_RATIO
                ):
                    frame_votes[name] = frame_votes.get(name, 0) + 1
                previous = best_by_aura.get(name)
                if previous is None or candidate["score"] > previous["score"]:
                    best_by_aura[name] = candidate

        if processed_frames < 1 or not best_by_aura:
            return {
                "detected": False,
                "reason": "No stable ORB feature correspondences in the reveal frames",
                "top_matches": [],
                "references_loaded": len(self.references),
                "references_checked": references_checked,
                "processed_frames": processed_frames,
            }

        sequence_scores = {
            name: frame_score_totals[name] / processed_frames
            for name in aura_names
        }
        ranked_names = sorted(
            best_by_aura,
            key=lambda name: (
                sequence_scores.get(name, 0.0),
                frame_votes.get(name, 0),
                best_by_aura[name]["score"],
            ),
            reverse=True,
        )
        best_name = ranked_names[0]
        best = best_by_aura[best_name]
        second_score = (
            sequence_scores.get(ranked_names[1], 0.0)
            if len(ranked_names) > 1 else 0.0
        )
        sequence_score = float(sequence_scores.get(best_name, 0.0))
        margin = float(sequence_score - second_score)
        votes = frame_votes.get(best_name, 0)
        samples = processed_frames
        required_votes = max(3, int(np.ceil(samples * 0.50)))
        stability = votes / max(1, samples)

        rejection_reasons = []
        if best["score"] < MIN_SCORE:
            rejection_reasons.append("best-frame score was below threshold")
        if best["inliers"] < MIN_INLIERS:
            rejection_reasons.append("best-frame inlier count was below threshold")
        if best["inlier_ratio"] < MIN_INLIER_RATIO:
            rejection_reasons.append("best-frame inlier ratio was below threshold")
        if sequence_score < 0.42:
            rejection_reasons.append("sequence-wide score was below 42%")
        if votes < required_votes:
            rejection_reasons.append(
                f"candidate matched {votes}/{samples} frames (need {required_votes})"
            )
        if margin < MIN_MARGIN:
            rejection_reasons.append(
                f"sequence lead was {margin:.1%} (need {MIN_MARGIN:.0%})"
            )
        confirmed = not rejection_reasons

        reason = (
            "Full-frame reference matched across multiple reveal frames"
            if confirmed else "; ".join(rejection_reasons)
        )
        top_matches = [
            {
                "name": name,
                "score": round(float(sequence_scores.get(name, 0.0)), 4),
                "peak_score": round(float(best_by_aura[name]["score"]), 4),
                "votes": int(frame_votes.get(name, 0)),
                "file": best_by_aura[name]["file"],
            }
            for name in ranked_names[:5]
        ]
        return {
            "detected": bool(confirmed),
            "reason": reason,
            "name": best["name"] if confirmed else None,
            "tier": best.get("tier") if confirmed else None,
            "rarity": None,
            "recognition_basis": "cutscene_full_frame_orb" if confirmed else None,
            "confidence": sequence_score,
            "visual_score": sequence_score,
            "peak_score": float(best["score"]),
            "stability": stability,
            "margin": margin,
            "votes": votes,
            "required_votes": required_votes,
            "samples": samples,
            "good_matches": int(best["good_matches"]),
            "inliers": int(best["inliers"]),
            "inlier_ratio": float(best["inlier_ratio"]),
            "matched_frame_index": int(best["frame_index"]),
            "reference_file": best["file"],
            "top_matches": top_matches,
            "references_loaded": len(self.references),
            "references_checked": references_checked,
            "processed_frames": processed_frames,
        }


@lru_cache(maxsize=1)
def get_cutscene_reference_detector(library_dir: str | Path) -> CutsceneReferenceDetector:
    """Load reference descriptors once per Jane process."""
    return CutsceneReferenceDetector(library_dir)
