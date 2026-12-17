"""Detect a reveal transition after the Roll UI disappears."""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np


def detect_reveal_transition(reference_gray, current_gray) -> dict:
    """Compare normal-UI and current frames using whole-screen, HUD and center changes."""
    empty = {
        "detected": False,
        "changed_ratio": 0.0,
        "hud_changed_ratio": 0.0,
        "center_changed_ratio": 0.0,
        "mean_difference": 0.0,
    }
    if (
        reference_gray is None
        or current_gray is None
        or not hasattr(reference_gray, "size")
        or not hasattr(current_gray, "size")
        or reference_gray.size == 0
        or current_gray.size == 0
    ):
        return empty

    reference = np.asarray(reference_gray)
    current = np.asarray(current_gray)
    if reference.ndim == 3:
        reference = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    if current.ndim == 3:
        current = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)

    target_size = (320, 180)
    reference = cv2.resize(reference, target_size, interpolation=cv2.INTER_AREA)
    current = cv2.resize(current, target_size, interpolation=cv2.INTER_AREA)
    reference = cv2.GaussianBlur(reference, (5, 5), 0)
    current = cv2.GaussianBlur(current, (5, 5), 0)

    difference = cv2.absdiff(reference, current)
    changed = difference >= 18
    changed_ratio = float(np.mean(changed))
    mean_difference = float(np.mean(difference))

    height, width = changed.shape
    top = round(height * 0.20)
    bottom = round(height * 0.80)
    left = round(width * 0.18)
    right = round(width * 0.82)

    hud_mask = np.zeros((height, width), dtype=bool)
    hud_mask[:top, :] = True
    hud_mask[bottom:, :] = True
    hud_mask[top:bottom, :left] = True
    hud_mask[top:bottom, right:] = True
    hud_changed_ratio = float(np.mean(changed[hud_mask]))

    center_mask = np.zeros((height, width), dtype=bool)
    center_mask[round(height * 0.20):round(height * 0.80),
                round(width * 0.18):round(width * 0.82)] = True
    center_changed_ratio = float(np.mean(changed[center_mask]))

    # A reveal can change the center and hide some surrounding controls without
    # replacing most of the entire screen. Keep the center-only case rejected.
    broad_transition = (
        changed_ratio >= 0.10
        and hud_changed_ratio >= 0.06
        and mean_difference >= 7.0
    )
    overlay_transition = (
        changed_ratio >= 0.14
        and hud_changed_ratio >= 0.035
        and center_changed_ratio >= 0.20
        and mean_difference >= 9.0
    )
    detected = broad_transition or overlay_transition

    return {
        "detected": detected,
        "changed_ratio": changed_ratio,
        "hud_changed_ratio": hud_changed_ratio,
        "center_changed_ratio": center_changed_ratio,
        "mean_difference": mean_difference,
    }


@lru_cache(maxsize=1)
def _load_cutscene_star_templates():
    """Load and cache the star crops used by the low-cost cutscene trigger."""
    from tools.chromatic_detection import (
        _default_template_path,
        _extract_star_crop,
        _load_chromatic_star_template,
    )

    templates = []
    general_path = _default_template_path()
    if general_path is not None and general_path.is_file():
        image = cv2.imread(str(general_path), cv2.IMREAD_COLOR)
        if image is not None:
            crop = _extract_star_crop(image)
            if crop is not None:
                templates.append(("general", crop))

    chromatic = _load_chromatic_star_template()
    if chromatic is not None:
        templates.append(("Chromatic", chromatic))
    return tuple(templates)


def detect_star_cutscene(frame_gray, minimum_template_score: float = 0.42) -> dict:
    """Detect the star-on-obscured-background reveal without using the Roll UI.

    A candidate must match a known star silhouette, appear in the central
    reveal area, and sit on a predominantly dark, low-detail cutscene backdrop.
    This is intentionally stricter than a generic star/shape detector.
    """
    empty = {
        "detected": False,
        "reason": "No usable frame",
        "template_score": 0.0,
        "template": None,
        "box": None,
        "dark_ratio": 0.0,
        "background_mean": 0.0,
        "background_edge_ratio": 0.0,
        "star_contrast": 0.0,
        "shape_similarity": 0.0,
        "shape_precision": 0.0,
        "shape_recall": 0.0,
        "radial_points": None,
    }
    if (
        frame_gray is None
        or not isinstance(frame_gray, np.ndarray)
        or frame_gray.size == 0
    ):
        return empty

    frame = frame_gray
    if frame.ndim == 3:
        frame = cv2.cvtColor(frame[:, :, :3], cv2.COLOR_BGR2GRAY)
    elif frame.ndim != 2:
        return empty

    height, width = frame.shape[:2]
    scale = min(1.0, 960.0 / max(width, height))
    if scale < 1.0:
        frame = cv2.resize(
            frame,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    height, width = frame.shape[:2]

    from tools.chromatic_detection import _match_star

    templates = _load_cutscene_star_templates()
    if not templates:
        result = dict(empty)
        result["reason"] = "No star template is available"
        return result

    best = None
    for name, template in templates:
        match = _match_star(frame, template)
        if match is not None and (best is None or match[0] > best[0]):
            best = (match[0], match[1], name, template)

    if best is None:
        result = dict(empty)
        result["reason"] = "No star-shaped template match"
        return result

    score, box, template_name, matched_template = best
    x, y, box_width, box_height = box
    result = dict(empty)
    result.update({
        "template_score": float(score),
        "template": template_name,
        "box": tuple(int(value) for value in box),
    })
    if score < minimum_template_score:
        result["reason"] = "Star template match is too weak"
        return result

    center_x = (x + box_width / 2.0) / max(1, width)
    center_y = (y + box_height / 2.0) / max(1, height)
    aspect = box_width / max(1.0, float(box_height))
    height_ratio = box_height / max(1.0, float(height))
    if not (0.24 <= center_x <= 0.76 and 0.16 <= center_y <= 0.80):
        result["reason"] = "Star is outside the reveal center area"
        return result
    if not (0.58 <= aspect <= 1.72 and 0.10 <= height_ratio <= 0.58):
        result["reason"] = "Star size or proportions do not match a reveal"
        return result

    shape_check = _star_silhouette_check(
        frame,
        box,
        matched_template,
    )
    result.update({
        "shape_similarity": shape_check["shape_similarity"],
        "shape_precision": shape_check["shape_precision"],
        "shape_recall": shape_check["shape_recall"],
        "radial_points": shape_check["radial_points"],
    })
    if not shape_check["valid"]:
        result["reason"] = "Matched region does not have the expected star silhouette"
        return result

    # Exclude the star and its glow before evaluating the cutscene backdrop.
    margin_x = int(box_width * 1.20)
    margin_y = int(box_height * 1.20)
    left = max(0, x - margin_x)
    top = max(0, y - margin_y)
    right = min(width, x + box_width + margin_x)
    bottom = min(height, y + box_height + margin_y)
    background_mask = np.ones((height, width), dtype=bool)
    background_mask[top:bottom, left:right] = False
    background = frame[background_mask]
    if background.size < frame.size * 0.35:
        result["reason"] = "Not enough background remains around the star"
        return result

    dark_ratio = float(np.mean(background <= 80))
    background_mean = float(np.mean(background))
    edges = cv2.Canny(frame, 55, 125)
    background_edge_ratio = float(np.mean(edges[background_mask] > 0))
    star_patch = frame[y:y + box_height, x:x + box_width]
    star_contrast = float(
        np.percentile(star_patch, 95) - np.percentile(background, 85)
    )

    result.update({
        "dark_ratio": dark_ratio,
        "background_mean": background_mean,
        "background_edge_ratio": background_edge_ratio,
        "star_contrast": star_contrast,
    })

    # The reveal screen hides ordinary gameplay: mostly dark backdrop, few
    # background details, and a bright, stable star as the dominant object.
    conditions = (
        dark_ratio >= 0.58
        and background_mean <= 88.0
        and background_edge_ratio <= 0.10
        and star_contrast >= 35.0
    )
    result["detected"] = bool(conditions)
    result["reason"] = (
        "Star cutscene conditions matched"
        if conditions else
        "Star found, but the surrounding screen does not look like a reveal cutscene"
    )
    return result




def _star_silhouette_check(frame_gray, box, template_crop) -> dict:
    """Validate the matched patch as the actual star silhouette, not just edges."""
    result = {
        "valid": False,
        "shape_similarity": 0.0,
        "shape_precision": 0.0,
        "shape_recall": 0.0,
        "radial_points": None,
    }
    if (
        not isinstance(frame_gray, np.ndarray)
        or frame_gray.size == 0
        or not isinstance(box, (tuple, list))
        or len(box) != 4
        or not isinstance(template_crop, np.ndarray)
        or template_crop.size == 0
    ):
        return result

    from tools.chromatic_detection import _make_star_mask
    from tools.star_detection import radial_star_points

    x, y, width, height = (int(value) for value in box)
    frame_h, frame_w = frame_gray.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(frame_w, x + width), min(frame_h, y + height)
    if x1 - x0 < 24 or y1 - y0 < 24:
        return result

    patch = frame_gray[y0:y1, x0:x1]
    if patch.ndim == 3:
        patch = cv2.cvtColor(patch[:, :, :3], cv2.COLOR_BGR2GRAY)
    patch = np.asarray(patch, dtype=np.uint8)
    patch_h, patch_w = patch.shape[:2]

    border = max(2, min(patch_h, patch_w) // 10)
    border_pixels = np.concatenate((
        patch[:border, :].reshape(-1),
        patch[-border:, :].reshape(-1),
        patch[:, :border].reshape(-1),
        patch[:, -border:].reshape(-1),
    ))
    background_level = float(np.median(border_pixels))
    peak_level = float(np.percentile(patch, 98))
    contrast = peak_level - background_level
    if contrast < 22.0:
        return result

    threshold = int(np.clip(
        background_level + max(14.0, contrast * 0.20),
        18.0,
        245.0,
    ))
    candidate_binary = (patch >= threshold).astype(np.uint8)
    candidate_binary = cv2.morphologyEx(
        candidate_binary,
        cv2.MORPH_CLOSE,
        np.ones((3, 3), dtype=np.uint8),
        iterations=1,
    )
    contours, _hierarchy = cv2.findContours(
        candidate_binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if not contours:
        return result

    expected_area_ratio = float(np.mean(_make_star_mask(template_crop) > 0))
    candidates = []
    patch_area = float(patch_h * patch_w)
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < patch_area * 0.035 or area > patch_area * 0.88:
            continue
        moments = cv2.moments(contour)
        if moments["m00"] <= 0:
            continue
        center_x = moments["m10"] / moments["m00"]
        center_y = moments["m01"] / moments["m00"]
        offset = np.hypot(
            (center_x - patch_w / 2.0) / max(1.0, patch_w),
            (center_y - patch_h / 2.0) / max(1.0, patch_h),
        )
        if offset > 0.22:
            continue
        area_ratio = area / patch_area
        area_penalty = abs(area_ratio - expected_area_ratio)
        candidates.append((offset * 3.0 + area_penalty, contour, center_x, center_y))

    if not candidates:
        return result

    _candidate_cost, contour, center_x, center_y = min(
        candidates, key=lambda item: item[0]
    )
    radial_points = radial_star_points(
        contour,
        (float(center_x), float(center_y)),
    )
    if radial_points is None:
        return result

    expected_mask = _make_star_mask(template_crop)
    target_size = (96, 96)
    expected = cv2.resize(
        expected_mask.astype(np.uint8),
        target_size,
        interpolation=cv2.INTER_NEAREST,
    ) > 0
    actual_full = np.zeros((patch_h, patch_w), dtype=np.uint8)
    cv2.drawContours(actual_full, [contour], -1, 1, thickness=-1)
    actual = cv2.resize(
        actual_full,
        target_size,
        interpolation=cv2.INTER_NEAREST,
    ) > 0

    expected_area = int(np.count_nonzero(expected))
    actual_area = int(np.count_nonzero(actual))
    if expected_area < 24 or actual_area < 24:
        return result

    intersection = int(np.count_nonzero(expected & actual))
    union = expected_area + actual_area - intersection
    iou = intersection / max(1, union)

    tolerance_kernel = np.ones((5, 5), dtype=np.uint8)
    expected_tolerant = cv2.dilate(
        expected.astype(np.uint8), tolerance_kernel, iterations=1
    ) > 0
    actual_tolerant = cv2.dilate(
        actual.astype(np.uint8), tolerance_kernel, iterations=1
    ) > 0
    precision = float(
        np.count_nonzero(actual & expected_tolerant) / max(1, actual_area)
    )
    recall = float(
        np.count_nonzero(expected & actual_tolerant) / max(1, expected_area)
    )
    similarity = float(0.40 * iou + 0.30 * precision + 0.30 * recall)

    # A genuine reveal star should have several clear radial tips and a
    # silhouette that overlaps the supplied star mask. Rings, character
    # effects and random bright blobs are rejected even if their edges score.
    valid = (
        4 <= int(radial_points) <= 10
        and precision >= 0.42
        and recall >= 0.42
        and iou >= 0.20
        and similarity >= 0.34
    )
    result.update({
        "valid": bool(valid),
        "shape_similarity": similarity,
        "shape_precision": precision,
        "shape_recall": recall,
        "radial_points": int(radial_points),
    })
    return result


def detect_matrix_overdrive(
    frames: list[np.ndarray],
    baseline_hsv,
    match_position=(50, 50),
) -> dict:
    """Spot Matrix: Overdrive's delayed red phase at Matrix-like saturation."""
    result = {
        "detected": False,
        "reason": "not enough verification frames",
        "samples": 0,
        "red_samples": 0,
        "red_ratio": 0.0,
        "median_saturation": None,
        "baseline_saturation": None,
        "saturation_delta": None,
        "rgb_trace": [],
    }
    if (
        not isinstance(frames, (list, tuple))
        or not isinstance(baseline_hsv, (list, tuple, np.ndarray))
        or len(baseline_hsv) < 2
    ):
        result["reason"] = "Matrix baseline color unavailable"
        return result

    try:
        baseline_hue = float(baseline_hsv[0])
        baseline_saturation = float(baseline_hsv[1])
        px = float(match_position[0]) / 100.0
        py = float(match_position[1]) / 100.0
    except (TypeError, ValueError, IndexError):
        result["reason"] = "Matrix baseline color or position is invalid"
        return result

    result["baseline_saturation"] = baseline_saturation
    # A red baseline cannot prove a delayed transition into red.
    baseline_is_red = baseline_hue <= 10.0 or baseline_hue >= 170.0
    if baseline_is_red:
        result["reason"] = "baseline is already red; Overdrive transition is ambiguous"
        return result

    saturation_tolerance = max(16.0, min(42.0, baseline_saturation * 0.18))
    observations = []
    for frame in frames:
        if (
            not isinstance(frame, np.ndarray)
            or frame.size == 0
            or frame.ndim != 3
            or frame.shape[2] < 3
        ):
            continue
        height, width = frame.shape[:2]
        cx = int(np.clip(round(px * width), 0, width - 1))
        cy = int(np.clip(round(py * height), 0, height - 1))
        radius = max(3, int(round(min(width, height) * 0.035)))
        patch = frame[
            max(0, cy - radius):min(height, cy + radius + 1),
            max(0, cx - radius):min(width, cx + radius + 1),
            :3,
        ]
        if patch.size == 0:
            continue
        hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
        valid = (hsv[:, :, 1] >= max(35.0, baseline_saturation * 0.40)) & (
            hsv[:, :, 2] >= 35
        )
        if int(np.count_nonzero(valid)) < 4:
            continue
        hue = float(np.median(hsv[:, :, 0][valid]))
        saturation = float(np.median(hsv[:, :, 1][valid]))
        red = hue <= 10.0 or hue >= 170.0
        saturation_match = abs(saturation - baseline_saturation) <= saturation_tolerance
        observations.append({
            "hue": hue,
            "saturation": saturation,
            "red": bool(red),
            "saturation_match": bool(saturation_match),
        })

    if len(observations) < 4:
        result["reason"] = "fewer than four usable color samples"
        result["samples"] = len(observations)
        return result

    red_samples = sum(1 for item in observations if item["red"] and item["saturation_match"])
    median_saturation = float(np.median([
        item["saturation"] for item in observations
    ]))
    red_ratio = red_samples / len(observations)
    saturation_delta = abs(median_saturation - baseline_saturation)
    detected = (
        red_samples >= max(3, int(np.ceil(len(observations) * 0.55)))
        and red_ratio >= 0.55
        and saturation_delta <= saturation_tolerance
    )
    result.update({
        "detected": bool(detected),
        "reason": (
            "delayed red phase confirmed at Matrix-like saturation"
            if detected else
            "no sustained red phase at Matrix-like saturation"
        ),
        "samples": len(observations),
        "red_samples": red_samples,
        "red_ratio": red_ratio,
        "median_saturation": median_saturation,
        "saturation_delta": saturation_delta,
        "rgb_trace": [
            [round(item["hue"], 1), round(item["saturation"], 1)]
            for item in observations[:10]
        ],
    })
    return result


def _classify_virtual_fatal_color(rgb, tolerance=78.0):
    """Classify a sampled RGB triplet against the supplied Virtual: Fatal Error colors."""
    color = np.asarray(rgb, dtype=np.float32).reshape(-1)[:3]
    if color.size < 3:
        return None
    if float(np.min(color)) >= 182.0 and float(np.ptp(color)) <= 86.0:
        return "white"

    palette = {
        "red": np.array([0xCC, 0x3D, 0x3D], dtype=np.float32),
        "blue": np.array([0x3D, 0x4B, 0xCC], dtype=np.float32),
        "green": np.array([0x3D, 0xCC, 0x4B], dtype=np.float32),
    }
    name, distance = min(
        (
            (key, float(np.linalg.norm(color - target)))
            for key, target in palette.items()
        ),
        key=lambda item: item[1],
    )
    return name if distance <= tolerance else None


def _sequence_switches(labels, allowed):
    """Count color changes after ignoring unclassified/other frames."""
    sequence = [label for label in labels if label in allowed]
    return sum(
        1 for previous, current in zip(sequence, sequence[1:])
        if previous != current
    ), sequence


def detect_virtual_fatal_error(
    frames: list[np.ndarray],
    template_images=None,
    include_diagnostics: bool = True,
) -> dict:
    """Recognize Virtual: Fatal Error from its ordered star/background color sequence.

    Sequence supplied by the user:
      1. white star;
      2. star flickers between #CC3D3D and #3D4BCC;
      3. background flickers between #3DCC4B and #3D4BCC;
      4. the star settles on #3DCC4B.

    A candidate is returned after phase 2, allowing the UI to keep sampling
    instead of prematurely naming Matrix/Chromatic from an intermediate frame.
    """
    result = {
        "detected": False,
        "candidate": False,
        "reason": "not enough frames to verify the sequence",
        "samples": 0,
        "star_trace": [],
        "background_trace": [],
        "star_red_blue_switches": 0,
        "background_green_blue_switches": 0,
        "white_start": False,
        "final_green_star": False,
        "template_score": 0.0,
    }
    if not isinstance(frames, (list, tuple)) or len(frames) < 4:
        return result

    from tools.chromatic_detection import (
        _load_chromatic_star_template,
        _make_star_mask,
        _match_star,
    )

    if template_images is None:
        templates = _load_cutscene_star_templates()
    else:
        templates = tuple(template_images)
    if not templates:
        result["reason"] = "star templates unavailable"
        return result

    prepared = []
    for name, crop in templates:
        if not isinstance(crop, np.ndarray) or crop.size == 0:
            continue
        if crop.ndim == 3:
            crop = cv2.cvtColor(crop[:, :, :3], cv2.COLOR_RGB2GRAY)
        mask = _make_star_mask(crop)
        if mask is not None and mask.size:
            prepared.append((str(name), crop, mask))
    if not prepared:
        result["reason"] = "no usable star template"
        return result

    observations = []
    best_template_score = 0.0
    for frame_index, frame in enumerate(frames):
        if (
            not isinstance(frame, np.ndarray)
            or frame.size == 0
            or frame.ndim != 3
            or frame.shape[2] < 3
        ):
            continue

        best = None
        for name, crop, mask in prepared:
            match = _match_star(frame, crop)
            if match is not None and (
                best is None or match[0] > best[0]
            ):
                best = (match[0], match[1], name, mask)
        if best is None:
            continue

        score, box, template_name, template_mask = best
        best_template_score = max(best_template_score, float(score))
        if score < 0.34:
            continue

        x, y, width, height = (int(value) for value in box)
        patch = frame[y:y + height, x:x + width, :3]
        if patch.size == 0:
            continue
        resized_mask = cv2.resize(
            template_mask.astype(np.uint8),
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        ) > 0
        if int(np.count_nonzero(resized_mask)) < 20:
            continue

        star_pixels = patch[resized_mask].astype(np.float32)
        star_pixels = star_pixels[np.max(star_pixels, axis=1) >= 32]
        if star_pixels.shape[0] < 12:
            continue
        star_rgb = np.median(star_pixels, axis=0)

        frame_height, frame_width = frame.shape[:2]
        margin_x = max(width, int(width * 1.35))
        margin_y = max(height, int(height * 1.35))
        x0 = max(0, x - margin_x)
        y0 = max(0, y - margin_y)
        x1 = min(frame_width, x + width + margin_x)
        y1 = min(frame_height, y + height + margin_y)
        background_mask = np.ones((frame_height, frame_width), dtype=bool)
        background_mask[y0:y1, x0:x1] = False
        background_pixels = frame[:, :, :3][background_mask]
        if background_pixels.shape[0] < 64:
            continue
        background_rgb = np.median(
            background_pixels.astype(np.float32),
            axis=0,
        )

        star_label = _classify_virtual_fatal_color(star_rgb)
        background_label = _classify_virtual_fatal_color(background_rgb)
        observations.append({
            "frame": frame_index,
            "center": (
                x + width / 2.0,
                y + height / 2.0,
            ),
            "score": float(score),
            "star_label": star_label,
            "background_label": background_label,
            "star_rgb": [int(round(value)) for value in star_rgb],
            "background_rgb": [int(round(value)) for value in background_rgb],
        })

    result["template_score"] = best_template_score
    result["samples"] = len(observations)
    if len(observations) < 4:
        result["reason"] = (
            f"star was reliably sampled in only {len(observations)} frames"
        )
        return result

    centers = np.asarray([item["center"] for item in observations], dtype=np.float32)
    median_center = np.median(centers, axis=0)
    frame = next(
        item for item in frames
        if isinstance(item, np.ndarray) and item.ndim >= 2 and item.size
    )
    height, width = frame.shape[:2]
    location_limit = max(12.0, min(width, height) * 0.085)
    stable = [
        item for item, center in zip(observations, centers)
        if float(np.linalg.norm(center - median_center)) <= location_limit
    ]
    if len(stable) < max(4, int(np.ceil(len(observations) * 0.65))):
        result["reason"] = "star position was not stable enough across the sequence"
        return result

    star_labels = [item["star_label"] for item in stable]
    background_labels = [item["background_label"] for item in stable]
    star_switches, star_color_runs = _sequence_switches(
        star_labels, {"red", "blue"}
    )
    background_switches, background_color_runs = _sequence_switches(
        background_labels, {"green", "blue"}
    )

    white_start = any(label == "white" for label in star_labels[:4])
    has_star_red_blue = (
        "red" in star_color_runs
        and "blue" in star_color_runs
        and star_switches >= 2
    )
    candidate = white_start and has_star_red_blue

    first_background_phase = next(
        (
            index for index, label in enumerate(background_labels)
            if label in ("green", "blue")
        ),
        None,
    )
    star_flicker_end = max(
        (
            index for index, label in enumerate(star_labels)
            if label in ("red", "blue")
        ),
        default=-1,
    )
    background_phase_after_star = (
        first_background_phase is not None
        and first_background_phase >= 2
        and first_background_phase <= star_flicker_end + 3
    )
    background_sequence_valid = (
        background_phase_after_star
        and "green" in background_color_runs
        and "blue" in background_color_runs
        and background_switches >= 1
    )

    final_green_indices = [
        index for index, label in enumerate(star_labels)
        if label == "green"
    ]
    final_green_star = (
        len(final_green_indices) >= 2
        and final_green_indices[-1] >= len(star_labels) - 3
        and first_background_phase is not None
        and final_green_indices[-1] > first_background_phase
    )

    detected = (
        candidate
        and background_sequence_valid
        and final_green_star
        and len(stable) >= 10
    )
    result.update({
        "candidate": bool(candidate and not detected),
        "detected": bool(detected),
        "reason": (
            "Virtual: Fatal Error color sequence confirmed"
            if detected else
            "Virtual: Fatal Error candidate · waiting for background flicker and final green star"
            if candidate else
            "white-to-red/blue star flicker sequence not found"
        ),
        "star_red_blue_switches": int(star_switches),
        "background_green_blue_switches": int(background_switches),
        "white_start": bool(white_start),
        "background_phase_after_star": bool(background_phase_after_star),
        "background_sequence_valid": bool(background_sequence_valid),
        "final_green_star": bool(final_green_star),
        "star_trace": [
            {
                "color": item["star_label"] or "other",
                "rgb": item["star_rgb"],
            }
            for item in stable[:24]
        ],
        "background_trace": [
            {
                "color": item["background_label"] or "other",
                "rgb": item["background_rgb"],
            }
            for item in stable[:24]
        ],
        "stable_frames": len(stable),
        "votes": len(stable),
        "confidence": (
            0.98 if detected else
            0.72 if candidate else 0.0
        ),
    })
    return result

def analyze_star_color_gradient(frame_rgb, box) -> dict:
    """Measure a star's radial color gradient, including white cores and colored rays.

    The reveal trigger remains based on star shape and the obscured backdrop.
    This is supporting evidence: a star can be valid even when its colors are
    nearly uniform, but white-to-colored gradients are explicitly recognized.
    """
    result = {
        "detected": False,
        "has_white_core": False,
        "has_colored_rays": False,
        "gradient_strength": 0.0,
        "white_core_ratio": 0.0,
        "colored_ray_ratio": 0.0,
        "core_rgb": None,
        "outer_rgb": None,
        "description": "Color gradient unavailable",
    }
    if (
        not isinstance(frame_rgb, np.ndarray)
        or frame_rgb.size == 0
        or frame_rgb.ndim != 3
        or frame_rgb.shape[2] < 3
        or not isinstance(box, (tuple, list))
        or len(box) != 4
    ):
        return result

    x, y, width, height = (int(value) for value in box)
    image_height, image_width = frame_rgb.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(image_width, x + width), min(image_height, y + height)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return result

    patch = frame_rgb[y0:y1, x0:x1, :3]
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(patch, cv2.COLOR_RGB2LAB)
    patch_h, patch_w = patch.shape[:2]
    yy, xx = np.ogrid[:patch_h, :patch_w]
    nx = (xx - (patch_w - 1) / 2.0) / max(1.0, patch_w * 0.5)
    ny = (yy - (patch_h - 1) / 2.0) / max(1.0, patch_h * 0.5)
    radius = np.sqrt(nx * nx + ny * ny)

    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    bright = value >= 90
    core_zone = (radius <= 0.30) & bright
    outer_zone = (radius >= 0.38) & (radius <= 1.02) & bright
    if np.count_nonzero(core_zone) < 8 or np.count_nonzero(outer_zone) < 12:
        result["description"] = "Not enough visible star color"
        return result

    core_saturation = saturation[core_zone]
    outer_saturation = saturation[outer_zone]
    core_value = value[core_zone]
    outer_value = value[outer_zone]
    core_white = (core_saturation <= 72) & (core_value >= 165)
    outer_colored = (outer_saturation >= 48) & (outer_value >= 90)
    white_ratio = float(np.mean(core_white))
    colored_ratio = float(np.mean(outer_colored))

    core_lab = np.mean(lab[core_zone].astype(np.float32), axis=0)
    outer_lab = np.mean(lab[outer_zone].astype(np.float32), axis=0)
    gradient_strength = float(np.linalg.norm(core_lab - outer_lab))
    core_rgb = np.mean(patch[core_zone].astype(np.float32), axis=0)
    outer_rgb = np.mean(patch[outer_zone].astype(np.float32), axis=0)
    core_mean_value = float(np.mean(core_value))
    outer_mean_value = float(np.mean(outer_value))
    core_mean_saturation = float(np.mean(core_saturation))
    outer_mean_saturation = float(np.mean(outer_saturation))

    # Some stars have a pure white center; others use a bright pastel/white-ish
    # core that fades into more saturated rays. Accept either pattern.
    has_white_core = (
        white_ratio >= 0.16
        or (
            core_mean_value >= outer_mean_value + 14.0
            and core_mean_saturation <= outer_mean_saturation + 28.0
        )
    )
    has_colored_rays = colored_ratio >= 0.16
    gradient_detected = (
        has_white_core
        and has_colored_rays
        and gradient_strength >= 18.0
    )

    result.update({
        "detected": bool(gradient_detected),
        "has_white_core": bool(has_white_core),
        "has_colored_rays": bool(has_colored_rays),
        "gradient_strength": gradient_strength,
        "white_core_ratio": white_ratio,
        "colored_ray_ratio": colored_ratio,
        "core_rgb": [int(round(value)) for value in core_rgb],
        "outer_rgb": [int(round(value)) for value in outer_rgb],
        "core_mean_value": core_mean_value,
        "outer_mean_value": outer_mean_value,
        "core_mean_saturation": core_mean_saturation,
        "outer_mean_saturation": outer_mean_saturation,
        "description": (
            "White core with colored rays"
            if gradient_detected else
            "No clear white-to-color gradient"
        ),
    })
    return result
