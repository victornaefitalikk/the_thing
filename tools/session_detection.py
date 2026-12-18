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


def detect_star_cutscene(
    frame_gray,
    minimum_template_score: float = 0.36,
    search_phase: str = "normal",
    previous_box=None,
) -> dict:
    """Detect the star-on-obscured-background reveal without using the Roll UI.

    A candidate must match a known star silhouette anywhere in the usable window
    and sit on a predominantly dark, low-detail cutscene backdrop.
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

    # Keep tiny sizes searchable in every phase. Roll UI can be absent from
    # the very first captured frame, so the detector must not depend on a
    # candidate appearing before it starts its timed wide-search phases.
    phase_ratios = {
        "initial_wide": (
            0.025, 0.035, 0.045, 0.055, 0.075,
            0.10, 0.14, 0.20, 0.28, 0.38, 0.52, 0.68,
        ),
        "normal": (
            0.025, 0.035, 0.045, 0.055, 0.06,
            0.09, 0.12, 0.16, 0.22, 0.30, 0.40, 0.52, 0.66,
        ),
        "approach_wide": (
            0.025, 0.035, 0.05, 0.07, 0.09, 0.10,
            0.14, 0.18, 0.24, 0.32, 0.42, 0.55, 0.68, 0.78,
        ),
    }.get(search_phase, (
        0.025, 0.035, 0.045, 0.055, 0.06,
        0.09, 0.12, 0.16, 0.22, 0.30, 0.40, 0.52, 0.66,
    ))

    candidates = []
    for name, template in templates:
        matches = _match_star(
            frame,
            template,
            search_full_frame=True,
            target_height_ratios=phase_ratios,
            return_all_candidates=True,
        ) or []
        candidates.extend(
            (score, box, name, template)
            for score, box in matches
            if _is_growth_compatible(
                box,
                previous_box,
                keep_largest=(
                    search_phase == "approach_wide"
                ),
            )
        )

    if not candidates:
        result = dict(empty)
        result["reason"] = "No star-shaped template match"
        return result

    # Do not blindly choose the single highest correlation: small background
    # specks can resemble the star template. Test each scale's best match for
    # the actual silhouette and cutscene backdrop, then prefer the strongest
    # valid star with a clear contrast margin.
    best_debug = None
    valid_candidates = []
    candidates.sort(key=lambda item: item[0], reverse=True)
    for score, box, template_name, matched_template in candidates:
        x, y, box_width, box_height = (
            int(value) for value in box
        )
        candidate = dict(empty)
        candidate.update({
            "template_score": float(score),
            "template": template_name,
            "box": (x, y, box_width, box_height),
        })
        if score < minimum_template_score:
            if best_debug is None:
                candidate["reason"] = "Star template match is too weak"
                best_debug = candidate
            continue

        center_x = (x + box_width / 2.0) / max(1, width)
        center_y = (y + box_height / 2.0) / max(1, height)
        aspect = box_width / max(1.0, float(box_height))
        height_ratio = box_height / max(1.0, float(height))
        if not (
            0.02 <= center_x <= 0.98
            and 0.02 <= center_y <= 0.98
        ):
            if best_debug is None:
                candidate["reason"] = "Star is too close to the window edge"
                best_debug = candidate
            continue
        if not (
            0.45 <= aspect <= 2.10
            and 0.02 <= height_ratio <= 0.80
        ):
            if best_debug is None:
                candidate["reason"] = "Star size or proportions do not match a reveal"
                best_debug = candidate
            continue

        shape_check = _star_silhouette_check(
            frame,
            box,
            matched_template,
        )
        candidate.update({
            "shape_similarity": shape_check["shape_similarity"],
            "shape_precision": shape_check["shape_precision"],
            "shape_recall": shape_check["shape_recall"],
            "radial_points": shape_check["radial_points"],
        })
        if not shape_check["valid"]:
            if best_debug is None:
                candidate["reason"] = (
                    "Matched region does not have the expected star silhouette"
                )
                best_debug = candidate
            continue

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
            candidate["reason"] = "Not enough background remains around the star"
            if best_debug is None:
                best_debug = candidate
            continue

        dark_ratio = float(np.mean(background <= 80))
        background_mean = float(np.mean(background))
        background_std = float(np.std(background))
        edges = cv2.Canny(frame, 55, 125)
        background_edge_ratio = float(
            np.mean(edges[background_mask] > 0)
        )
        star_patch = frame[y:y + box_height, x:x + box_width]
        star_contrast = float(
            np.percentile(star_patch, 95)
            - np.percentile(background, 85)
        )
        candidate.update({
            "dark_ratio": dark_ratio,
            "background_mean": background_mean,
            "background_std": background_std,
            "background_edge_ratio": background_edge_ratio,
            "star_contrast": star_contrast,
        })

        dark_backdrop = (
            dark_ratio >= 0.42
            and background_mean <= 112.0
            and background_edge_ratio <= 0.14
            and star_contrast >= 24.0
        )
        smooth_colored_backdrop = (
            background_edge_ratio <= 0.085
            and background_std <= 48.0
            and star_contrast >= 12.0
        )
        if dark_backdrop or smooth_colored_backdrop:
            candidate["detected"] = True
            candidate["reason"] = "Star cutscene conditions matched"
            rank = (
                float(score)
                + min(120.0, max(0.0, star_contrast)) / 400.0
                + shape_check["shape_similarity"] * 0.10
            )
            valid_candidates.append((rank, candidate))
        elif best_debug is None:
            candidate["reason"] = (
                "Star found, but the surrounding screen does not look like a reveal cutscene"
            )
            best_debug = candidate

    if valid_candidates:
        result = max(valid_candidates, key=lambda item: item[0])[1]
        result["candidates_considered"] = len(candidates)
        return result

    result = best_debug if best_debug is not None else dict(empty)
    result["candidates_considered"] = len(candidates)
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
        and recall >= 0.30
        and iou >= 0.20
        and similarity >= 0.40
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


def _classify_virtual_fatal_color(rgb, tolerance=78.0, allow_dark=False):
    """Classify a star or dim background tint against the VFE color palette.

    Bright star pixels use the original RGB-distance check. The surrounding
    reveal backdrop is intentionally much darker, so its hue is measured in
    HSV instead of comparing its low brightness to the bright palette swatches.
    """
    color = np.asarray(rgb, dtype=np.float32).reshape(-1)[:3]
    if color.size < 3:
        return None
    if float(np.min(color)) >= 182.0 and float(np.ptp(color)) <= 86.0:
        return "white"

    if allow_dark:
        sample = np.clip(np.round(color), 0, 255).astype(np.uint8)
        hsv = cv2.cvtColor(sample.reshape(1, 1, 3), cv2.COLOR_RGB2HSV)[0, 0]
        hue, saturation, value = (float(component) for component in hsv)
        if saturation >= 42.0 and value >= 5.0:
            if hue <= 12.0 or hue >= 168.0:
                return "red"
            if 35.0 <= hue <= 86.0:
                return "green"
            if 96.0 <= hue <= 145.0:
                return "blue"
        return None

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


def _is_growth_compatible(box, previous_box, keep_largest=False) -> bool:
    """Reject smaller re-matches while a tracked reveal star is approaching."""
    if not keep_largest or previous_box is None:
        return True
    try:
        previous_width = int(previous_box[2])
        previous_height = int(previous_box[3])
        width = int(box[2])
        height = int(box[3])
    except (TypeError, ValueError, IndexError):
        return True
    # The search uses discrete scales, so a strict lower bound prevents a
    # high-scoring smaller core match from shrinking the visible tracking box.
    return width >= previous_width and height >= previous_height


def detect_virtual_fatal_error(
    frames: list[np.ndarray],
    template_images=None,
    include_diagnostics: bool = True,
    sample_interval_seconds: float = 1.0 / 30.0,
) -> dict:
    """Recognize the ordered Virtual: Fatal Error reveal sequence.

    The supplied video shows this order:
      1. a white star holds on the dark, star-speckled reveal screen;
      2. the star and dim backdrop pulse blue/red together;
      3. the star changes through blue/green and eventually holds green;
      4. only after that green hold, the backdrop flashes red while the star
         stays green, then the backdrop returns to green.

    The star may be offset from the screen center. Its full-frame position is
    tracked so its color can still be sampled when it blends into the backdrop.
    """
    result = {
        "detected": False,
        "candidate": False,
        "reason": "not enough frames to verify the sequence",
        "samples": 0,
        "stable_frames": 0,
        "star_trace": [],
        "background_trace": [],
        "star_blue_green_switches": 0,
        "star_red_blue_switches": 0,
        "star_red_green_switches": 0,
        "final_white_star": False,
        "final_blue_background": False,
        "background_blue_green_switches": 0,
        "background_red_green_switches": 0,
        "white_start": False,
        "background_stayed_blue_during_star_flicker": False,
        "background_followed_star": False,
        "background_phase_started_after_star": False,
        "final_green_star": False,
        "final_green_background": False,
        "template_score": 0.0,
        "star_box": None,
    }
    if not isinstance(frames, (list, tuple)) or len(frames) < 8:
        return result

    from tools.chromatic_detection import (
        _make_star_mask,
        _match_star,
    )

    templates = (
        _load_cutscene_star_templates()
        if template_images is None
        else tuple(template_images)
    )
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
    tracked_box = None
    tracked_template = None
    tracked_mask = None
    tracked_center = None
    # The reference template contains long asymmetric rays. Learn the true
    # star-core offset from its opening white phase and keep that anchor for
    # subsequent colors, even when the rays/glow blend into the backdrop.
    tracked_core_offset = None

    for frame_index, frame in enumerate(frames):
        if (
            not isinstance(frame, np.ndarray)
            or frame.size == 0
            or frame.ndim != 3
            or frame.shape[2] < 3
        ):
            continue

        best = None
        should_relocate = tracked_box is None or frame_index % 6 == 0
        if should_relocate:
            search_templates = (
                prepared
                if tracked_template is None
                else [
                    item for item in prepared
                    if item[0] == tracked_template
                ]
            )
            for name, crop, mask in search_templates:
                elapsed = frame_index * max(
                    0.001, float(sample_interval_seconds)
                )
                if elapsed < 1.15:
                    phase_ratios = (
                        0.025, 0.035, 0.045, 0.055, 0.075,
                        0.10, 0.14, 0.20, 0.28, 0.38, 0.52, 0.68,
                    )
                elif elapsed < 2.65:
                    phase_ratios = (
                        0.025, 0.035, 0.045, 0.055, 0.06,
                        0.09, 0.12, 0.16, 0.22, 0.30, 0.40, 0.52, 0.66,
                    )
                else:
                    phase_ratios = (
                        0.025, 0.035, 0.05, 0.07, 0.09, 0.10,
                        0.14, 0.18, 0.24, 0.32, 0.42, 0.55, 0.68, 0.78,
                    )
                matches = _match_star(
                    frame,
                    crop,
                    search_full_frame=True,
                    target_height_ratios=phase_ratios,
                    return_all_candidates=True,
                ) or []
                for match_score, match_box in matches:
                    if not _is_growth_compatible(
                        match_box,
                        tracked_box,
                        keep_largest=elapsed >= 2.65,
                    ):
                        continue
                    if tracked_center is not None:
                        match_center = (
                            match_box[0] + match_box[2] / 2.0,
                            match_box[1] + match_box[3] / 2.0,
                        )
                        distance = float(np.linalg.norm(
                            np.asarray(match_center, dtype=np.float32)
                            - np.asarray(tracked_center, dtype=np.float32)
                        ))
                        allowed_drift = max(
                            24.0,
                            min(frame_width, frame_height) * 0.16,
                        )
                        if distance > allowed_drift:
                            continue
                    candidate = (
                        match_score, match_box, name, mask, crop
                    )
                    if best is None or candidate[0] > best[0]:
                        best = candidate

        frame_height, frame_width = frame.shape[:2]
        accepted_match = None
        if best is not None:
            score, box, name, mask, crop = best
            center = (
                box[0] + box[2] / 2.0,
                box[1] + box[3] / 2.0,
            )
            if score >= 0.34:
                if tracked_center is None:
                    accepted_match = (score, box, name, mask, crop)
                else:
                    distance = float(np.linalg.norm(
                        np.asarray(center, dtype=np.float32)
                        - np.asarray(tracked_center, dtype=np.float32)
                    ))
                    allowed_drift = max(
                        24.0,
                        min(frame_width, frame_height) * 0.16,
                    )
                    if distance <= allowed_drift:
                        accepted_match = (score, box, name, mask, crop)

        if accepted_match is not None:
            score, box, name, mask, crop = accepted_match
            tracked_box = tuple(int(value) for value in box)
            tracked_template = name
            tracked_mask = mask
            tracked_center = (
                box[0] + box[2] / 2.0,
                box[1] + box[3] / 2.0,
            )
            tracked_score = float(score)
        elif tracked_box is not None:
            # The star can blend into a similarly colored background. Keep its
            # last verified position instead of forcing a centered re-detection.
            box = tracked_box
            name = tracked_template
            mask = tracked_mask
            tracked_score = 0.34
        else:
            continue

        best_template_score = max(best_template_score, tracked_score)
        x, y, width, height = (int(value) for value in box)
        if (
            x < 0 or y < 0
            or x + width > frame_width
            or y + height > frame_height
        ):
            continue

        patch = frame[y:y + height, x:x + width, :3]
        if patch.size == 0:
            continue
        resized_mask = cv2.resize(
            mask.astype(np.uint8),
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        ) > 0
        if int(np.count_nonzero(resized_mask)) < 20:
            continue

        # On the initial white phase, identify the brightest compact core.
        # This corrects any offset between the template crop and the real star.
        if tracked_core_offset is None:
            template_pixels = patch[resized_mask].astype(np.float32)
            template_luminance = (
                0.2126 * template_pixels[:, 0]
                + 0.7152 * template_pixels[:, 1]
                + 0.0722 * template_pixels[:, 2]
            )
            core_cutoff = float(np.percentile(template_luminance, 98.5))
            core_pixels = template_pixels[template_luminance >= core_cutoff]
            if core_pixels.shape[0] >= 4:
                core_rgb = np.median(core_pixels, axis=0)
                if (
                    float(np.min(core_rgb)) >= 182.0
                    and float(np.ptp(core_rgb)) <= 86.0
                ):
                    core_gray = cv2.cvtColor(
                        frame[y:y + height, x:x + width, :3],
                        cv2.COLOR_RGB2GRAY,
                    )
                    core_y, core_x = np.where(
                        resized_mask & (core_gray.astype(np.float32) >= core_cutoff)
                    )
                    if core_x.size >= 4:
                        # Store the anchor as a normalized offset so it
                        # follows the star as the detected box grows.
                        tracked_core_offset = (
                            float(np.mean(core_x) / max(1.0, width) - 0.5),
                            float(np.mean(core_y) / max(1.0, height) - 0.5),
                        )

        if tracked_core_offset is not None:
            offset_x, offset_y = tracked_core_offset
            x = int(round(x + offset_x * width))
            y = int(round(y + offset_y * height))
            x = max(0, min(frame_width - width, x))
            y = max(0, min(frame_height - height, y))
            patch = frame[y:y + height, x:x + width, :3]

        # Sample the saturated pixels across the star silhouette, including
        # its rays. The center can stay dark/green while the rays carry the
        # blue/red flicker that identifies Virtual: Fatal Error.
        star_hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
        chromatic_star_mask = (
            resized_mask
            & (star_hsv[:, :, 1] >= 42)
            & (star_hsv[:, :, 2] >= 20)
        )
        if int(np.count_nonzero(chromatic_star_mask)) >= 12:
            star_pixels = patch[chromatic_star_mask].astype(np.float32)
        else:
            # Fall back to the compact center for bright white or low-saturation
            # opening frames, then use the full template mask if it is too small.
            yy, xx = np.ogrid[:height, :width]
            nx = (xx - (width - 1) / 2.0) / max(1.0, width * 0.5)
            ny = (yy - (height - 1) / 2.0) / max(1.0, height * 0.5)
            core_region = (nx * nx + ny * ny) <= (0.34 * 0.34)
            core_mask = resized_mask & core_region
            if int(np.count_nonzero(core_mask)) < 12:
                core_mask = resized_mask
            star_pixels = patch[core_mask].astype(np.float32)
            star_pixels = star_pixels[np.max(star_pixels, axis=1) >= 32]
            if star_pixels.shape[0] < 12:
                continue
        star_rgb = np.median(star_pixels, axis=0)

        # Sample a local ring, independently from the star mask. The backdrop
        # has strong color tint but very low brightness, so it is hue-classified.
        margin_x = max(8, int(width * 0.72))
        margin_y = max(8, int(height * 0.72))
        x0 = max(0, x - margin_x)
        y0 = max(0, y - margin_y)
        x1 = min(frame_width, x + width + margin_x)
        y1 = min(frame_height, y + height + margin_y)
        local_background = frame[y0:y1, x0:x1, :3]
        if local_background.size == 0:
            continue
        background_mask = np.ones(local_background.shape[:2], dtype=bool)
        inner_x0 = max(0, x - x0)
        inner_y0 = max(0, y - y0)
        inner_x1 = min(local_background.shape[1], x + width - x0)
        inner_y1 = min(local_background.shape[0], y + height - y0)
        background_mask[inner_y0:inner_y1, inner_x0:inner_x1] = False
        background_pixels = local_background[background_mask]
        if background_pixels.shape[0] < 48:
            full_mask = np.ones((frame_height, frame_width), dtype=bool)
            full_mask[y:y + height, x:x + width] = False
            background_pixels = frame[:, :, :3][full_mask]
        if background_pixels.shape[0] < 48:
            continue
        background_rgb = np.median(
            background_pixels.astype(np.float32),
            axis=0,
        )

        observations.append({
            "frame": frame_index,
            "center": tracked_center,
            "score": float(tracked_score),
            "star_label": _classify_virtual_fatal_color(
                star_rgb, allow_dark=True
            ),
            "background_label": _classify_virtual_fatal_color(
                background_rgb, allow_dark=True
            ),
            "star_rgb": [int(round(value)) for value in star_rgb],
            "background_rgb": [
                int(round(value)) for value in background_rgb
            ],
            "box": [int(value) for value in box],
        })

    result["template_score"] = best_template_score
    result["samples"] = len(observations)
    if len(observations) < 8:
        result["reason"] = (
            f"star was reliably sampled in only {len(observations)} frames"
        )
        return result

    centers = np.asarray(
        [item["center"] for item in observations],
        dtype=np.float32,
    )
    median_center = np.median(centers, axis=0)
    first_frame = next(
        item for item in frames
        if isinstance(item, np.ndarray) and item.ndim >= 2 and item.size
    )
    frame_height, frame_width = first_frame.shape[:2]
    location_limit = max(18.0, min(frame_width, frame_height) * 0.12)
    stable = [
        item for item, center in zip(observations, centers)
        if float(np.linalg.norm(center - median_center)) <= location_limit
    ]
    if len(stable) < max(8, int(np.ceil(len(observations) * 0.70))):
        result["reason"] = "star position was not stable enough across the sequence"
        return result

    star_labels = [item["star_label"] for item in stable]
    background_labels = [item["background_label"] for item in stable]

    # The white opening flare is useful evidence, but live capture can begin
    # after it: Jane confirms the cutscene over multiple scans before sampling.
    # Keep the white flag for diagnostics, but let the colored sequence establish
    # its own starting point when that brief opening phase was missed.
    first_window = star_labels[:min(8, len(star_labels))]
    white_start = "white" in first_window
    first_white = next(
        (index for index, label in enumerate(star_labels) if label == "white"),
        None,
    )
    color_search_start = first_white + 1 if first_white is not None else 0
    first_color = next(
        (
            index for index in range(color_search_start, len(star_labels))
            if star_labels[index] in ("red", "blue", "green")
        ),
        None,
    )
    first_green = (
        next(
            (
                index for index in range(first_color, len(star_labels))
                if star_labels[index] == "green"
            ),
            None,
        )
        if first_color is not None else None
    )

    early_end = first_green if first_green is not None else len(star_labels)
    early_indices = [
        index for index in range(first_color or 0, early_end)
        if star_labels[index] in ("red", "blue")
    ]
    early_star_sequence = [star_labels[index] for index in early_indices]
    star_red_blue_switches, _ = _sequence_switches(
        early_star_sequence, {"red", "blue"}
    )
    has_star_red_blue_flicker = (
        "red" in early_star_sequence
        and "blue" in early_star_sequence
        and star_red_blue_switches >= 2
        and len(early_indices) >= 4
    )

    known_early_pairs = [
        index for index in early_indices
        if background_labels[index] in ("red", "blue")
    ]
    background_follow_ratio = (
        sum(
            background_labels[index] == star_labels[index]
            for index in known_early_pairs
        ) / len(known_early_pairs)
        if known_early_pairs else 0.0
    )
    background_follows_star = (
        len(known_early_pairs) >= 4
        and background_follow_ratio >= 0.65
    )

    candidate = (
        first_color is not None
        and has_star_red_blue_flicker
        and background_follows_star
    )

    # The repository VFE recording uses a second, equally distinctive route:
    # the star and backdrop alternate green/red together, then the star resolves
    # to white while the backdrop settles to blue. Detect this independently
    # from the older blue/red -> green -> red/green-background sequence.
    red_green_star_sequence = [
        label for label in star_labels if label in ("red", "green")
    ]
    star_red_green_switches, _ = _sequence_switches(
        red_green_star_sequence, {"red", "green"}
    )
    red_green_pairs = [
        index for index, (star_label, background_label) in enumerate(
            zip(star_labels, background_labels)
        )
        if (
            star_label in ("red", "green")
            and background_label in ("red", "green")
        )
    ]
    red_green_follow_ratio = (
        sum(
            star_labels[index] == background_labels[index]
            for index in red_green_pairs
        ) / len(red_green_pairs)
        if red_green_pairs else 0.0
    )
    red_green_candidate = (
        star_red_green_switches >= 3
        and len(red_green_pairs) >= 8
        and red_green_follow_ratio >= 0.70
    )

    last_red_green_star = max(
        (
            index for index, label in enumerate(star_labels)
            if label in ("red", "green")
        ),
        default=None,
    )
    final_white_run = 0
    for label in reversed(star_labels):
        if label == "white":
            final_white_run += 1
        else:
            break
    final_white_star = (
        final_white_run >= 6
        and last_red_green_star is not None
        and len(star_labels) - final_white_run > last_red_green_star
    )

    final_blue_run = 0
    for label in reversed(background_labels):
        if label == "blue":
            final_blue_run += 1
        else:
            break
    final_blue_background = (
        final_blue_run >= 8
        and last_red_green_star is not None
        and len(background_labels) - final_blue_run
        >= last_red_green_star - 5
    )

    if red_green_candidate:
        actual_vfe_detected = (
            final_white_star
            and final_blue_background
            and len(stable) >= 12
        )
        result.update({
            "candidate": True,
            "detected": bool(actual_vfe_detected),
            "star_red_green_switches": int(star_red_green_switches),
            "background_followed_star": True,
            "background_follow_ratio": float(red_green_follow_ratio),
            "final_white_star": bool(final_white_star),
            "final_blue_background": bool(final_blue_background),
            "background_phase_started_after_star": bool(
                final_white_star and final_blue_background
            ),
            "final_green_star": False,
            "final_green_background": False,
            "stable_frames": len(stable),
            "votes": len(stable),
            "star_box": list(stable[-1]["box"]),
            "star_trace": [
                {"color": item["star_label"] or "other", "rgb": item["star_rgb"]}
                for item in stable
            ],
            "background_trace": [
                {
                    "color": item["background_label"] or "other",
                    "rgb": item["background_rgb"],
                }
                for item in stable
            ],
            "confidence": 0.98 if actual_vfe_detected else 0.72,
            "reason": (
                "Virtual: Fatal Error color sequence confirmed"
                if actual_vfe_detected else
                "Virtual: Fatal Error candidate · waiting for final white star and blue backdrop"
            ),
        })
        return result

    result.update({
        "white_start": bool(white_start),
        "star_red_blue_switches": int(star_red_blue_switches),
        "background_followed_star": bool(background_follows_star),
        "background_stayed_blue_during_star_flicker": False,
        "background_follow_ratio": float(background_follow_ratio),
        "candidate": bool(candidate),
        "star_trace": [
            {"color": item["star_label"] or "other", "rgb": item["star_rgb"]}
            for item in stable
        ],
        "background_trace": [
            {
                "color": item["background_label"] or "other",
                "rgb": item["background_rgb"],
            }
            for item in stable
        ],
        "stable_frames": len(stable),
        "votes": len(stable),
        "star_box": list(stable[-1]["box"]),
    })

    if not candidate:
        result["reason"] = (
            "blue/red star flicker or matching backdrop tint not confirmed"
        )
        return result

    # The star may alternate blue/green after the earlier red/blue phase.
    # Find that transition separately from the later background-only flash.
    later_star = (
        star_labels[first_green:]
        if first_green is not None
        else []
    )
    blue_green_sequence = [
        label for label in later_star if label in ("blue", "green")
    ]
    star_blue_green_switches, _ = _sequence_switches(
        blue_green_sequence, {"blue", "green"}
    )
    has_star_blue_green_flicker = (
        "blue" in blue_green_sequence
        and "green" in blue_green_sequence
        and star_blue_green_switches >= 2
    )

    # Find the longest uninterrupted green-star run. A short flash of green
    # during the earlier flicker must not be mistaken for the final settled star.
    green_runs = []
    run_start = None
    for index in range(first_green or 0, len(star_labels)):
        if star_labels[index] == "green":
            if run_start is None:
                run_start = index
        elif run_start is not None:
            green_runs.append((run_start, index - 1))
            run_start = None
    if run_start is not None:
        green_runs.append((run_start, len(star_labels) - 1))

    final_green_start = None
    final_green_end = None
    if green_runs:
        final_green_start, final_green_end = max(
            green_runs,
            key=lambda run: run[1] - run[0] + 1,
        )
    final_green_length = (
        final_green_end - final_green_start + 1
        if final_green_start is not None else 0
    )
    final_green_star = final_green_length >= 6

    # The distinctive final event is a red backdrop flash after the star has
    # stayed green, followed by a green backdrop again while that star remains.
    late_red_indices = []
    if final_green_star:
        stable_green_start = final_green_start + 8
        # Do not clip this check to the end of the longest green run. A brief
        # star-color sampling dropout must not hide the later backdrop flash.
        late_red_indices = [
            index
            for index in range(stable_green_start, len(star_labels))
            if (
                background_labels[index] == "red"
                and star_labels[index] == "green"
            )
        ]

    last_late_red = min(late_red_indices, default=None)
    green_background_after_red = 0
    if last_late_red is not None:
        for index in range(last_late_red + 1, len(star_labels)):
            if (
                background_labels[index] == "green"
                and star_labels[index] == "green"
            ):
                green_background_after_red += 1
                if green_background_after_red >= 2:
                    break
            elif background_labels[index] in ("red", "blue"):
                green_background_after_red = 0

    background_phase_started_after_star = (
        last_late_red is not None
        and final_green_star
        and last_late_red >= final_green_start + 8
    )
    final_green_background = green_background_after_red >= 2

    bg_late_sequence = [
        label for label in background_labels[
            final_green_start:final_green_end + 1
        ]
        if label in ("red", "green")
    ] if final_green_star else []
    background_red_green_switches, _ = _sequence_switches(
        bg_late_sequence, {"red", "green"}
    )

    detected = (
        candidate
        and has_star_blue_green_flicker
        and final_green_star
        and background_phase_started_after_star
        and final_green_background
        and len(stable) >= 12
    )

    result.update({
        "detected": bool(detected),
        "reason": (
            "Virtual: Fatal Error color sequence confirmed"
            if detected else
            "Virtual: Fatal Error candidate · star phases confirmed; waiting "
            "for the late red/green background flash"
            if candidate else
            "Virtual: Fatal Error sequence is incomplete"
        ),
        "star_blue_green_switches": int(star_blue_green_switches),
        "background_blue_green_switches": int(
            _sequence_switches(
                [
                    label for label in background_labels
                    if label in ("blue", "green")
                ],
                {"blue", "green"},
            )[0]
        ),
        "background_red_green_switches": int(background_red_green_switches),
        "background_phase_started_after_star": bool(
            background_phase_started_after_star
        ),
        "final_green_star": bool(final_green_star),
        "final_green_background": bool(final_green_background),
        "star_green_run_frames": int(final_green_length),
        "late_background_red_samples": len(late_red_indices),
        "late_background_green_samples": int(green_background_after_red),
        "confidence": 0.98 if detected else 0.72 if candidate else 0.0,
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
    # The template matcher can return a tight box around the star core while
    # the colored rays extend beyond it. Expand small boxes for gradient
    # analysis so the outer color ring includes those rays, not just the core.
    if max(width, height) < 80:
        center_x = x + width / 2.0
        center_y = y + height / 2.0
        width = int(round(width * 2.0))
        height = int(round(height * 2.0))
        x = int(round(center_x - width / 2.0))
        y = int(round(center_y - height / 2.0))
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
