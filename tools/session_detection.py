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


def detect_cutscene_obscuration(frame_gray) -> dict:
    """Check whether the reveal backdrop actually hides normal gameplay and HUD.

    This is deliberately a cheap frame-level gate. It does not locate a star or
    run template matching; it only checks the outer scene around the fixed
    center sample for a dark, low-detail cutscene backdrop.
    """
    result = {
        "detected": False,
        "reason": "No usable frame",
        "dark_ratio": 0.0,
        "background_mean": 0.0,
        "background_std": 0.0,
        "background_edge_ratio": 0.0,
        "hud_edge_ratio": 0.0,
        "hud_bright_ratio": 0.0,
    }
    if (
        frame_gray is None
        or not isinstance(frame_gray, np.ndarray)
        or frame_gray.size == 0
    ):
        return result
    frame = frame_gray
    if frame.ndim == 3:
        frame = cv2.cvtColor(frame[:, :, :3], cv2.COLOR_RGB2GRAY)
    elif frame.ndim != 2:
        return result
    frame = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
    frame = cv2.GaussianBlur(frame, (5, 5), 0)

    height, width = frame.shape[:2]
    # Exclude the center where the star itself appears. Assess the surrounding
    # gameplay and HUD, which should be obscured during the actual reveal.
    center_mask = np.zeros((height, width), dtype=bool)
    center_mask[round(height * 0.25):round(height * 0.75),
                round(width * 0.30):round(width * 0.70)] = True
    background = frame[~center_mask]
    if background.size == 0:
        return result

    dark_ratio = float(np.mean(background <= 80))
    background_mean = float(np.mean(background))
    background_std = float(np.std(background))
    edges = cv2.Canny(frame, 55, 125)
    background_edge_ratio = float(np.mean(edges[~center_mask] > 0))

    # HUD and menu controls usually occupy the outside bands. The Sol/VFE
    # reveal has a near-empty perimeter; small capture/performance overlays
    # are tolerated, but visible gameplay UI is not.
    hud_mask = np.zeros((height, width), dtype=bool)
    top = round(height * 0.20)
    bottom = round(height * 0.80)
    left = round(width * 0.18)
    right = round(width * 0.82)
    hud_mask[:top, :] = True
    hud_mask[bottom:, :] = True
    hud_mask[top:bottom, :left] = True
    hud_mask[top:bottom, right:] = True
    hud_edge_ratio = float(np.mean(edges[hud_mask] > 0))
    hud_bright_ratio = float(np.mean(frame[hud_mask] >= 80))

    # A few isolated pixels are harmless, but repeated side-panel text, row
    # separators, and menu borders must fail even on a mostly black screen.
    dark_reveal = (
        dark_ratio >= 0.42
        and background_mean <= 112.0
        and background_edge_ratio <= 0.14
        and hud_edge_ratio <= 0.025
        and hud_bright_ratio <= 0.025
    )
    smooth_reveal = (
        background_std <= 48.0
        and background_edge_ratio <= 0.085
        and hud_edge_ratio <= 0.025
        and hud_bright_ratio <= 0.025
    )
    detected = bool(dark_reveal or smooth_reveal)
    result.update({
        "detected": detected,
        "reason": (
            "Reveal backdrop obscures normal gameplay"
            if detected else "Gameplay background or HUD remains visible"
        ),
        "dark_ratio": dark_ratio,
        "background_mean": background_mean,
        "background_std": background_std,
        "background_edge_ratio": background_edge_ratio,
        "hud_edge_ratio": hud_edge_ratio,
        "hud_bright_ratio": hud_bright_ratio,
    })
    return result


def analyze_cutscene_obscuration_sequence(
    frames,
    minimum_ratio: float = 0.80,
) -> dict:
    """Require the reveal backdrop to hide gameplay/UI across the capture.

    A single dark center object can animate in the Sol's RNG collection preview.
    Only frames whose *surrounding scene* is obscured count as reveal evidence.
    """
    result = {
        "detected": False,
        "reason": "No usable frames",
        "frames_checked": 0,
        "obscured_frames": 0,
        "obscuration_ratio": 0.0,
        "minimum_ratio": float(minimum_ratio),
        "median_hud_edge_ratio": 0.0,
        "median_hud_bright_ratio": 0.0,
        "obscured_frame_indices": [],
    }
    if not isinstance(frames, (list, tuple)) or not frames:
        return result

    checks = []
    for frame_index, frame in enumerate(frames):
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            continue
        checks.append((frame_index, detect_cutscene_obscuration(frame)))

    if not checks:
        return result

    obscured_indices = [
        index for index, item in checks if item.get("detected")
    ]
    obscured_count = len(obscured_indices)
    ratio = float(obscured_count) / float(len(checks))
    edge_values = [float(item.get("hud_edge_ratio", 0.0)) for _, item in checks]
    bright_values = [float(item.get("hud_bright_ratio", 0.0)) for _, item in checks]
    threshold = min(1.0, max(0.0, float(minimum_ratio)))
    detected = len(checks) >= 2 and ratio >= threshold
    result.update({
        "detected": bool(detected),
        "reason": (
            "Reveal backdrop consistently hides gameplay and UI"
            if detected else
            "Gameplay or game UI/menu remains visible in captured frames"
        ),
        "frames_checked": len(checks),
        "obscured_frames": obscured_count,
        "obscuration_ratio": round(ratio, 4),
        "minimum_ratio": threshold,
        "median_hud_edge_ratio": round(float(np.median(edge_values)), 4),
        "median_hud_bright_ratio": round(float(np.median(bright_values)), 4),
        "obscured_frame_indices": obscured_indices,
    })
    return result


def should_refresh_star_scan_baseline(
    transition_seen: bool,
    center_candidate_seen: bool,
    hold_started_at: float | None,
    now: float,
    max_hold_seconds: float = 8.0,
) -> bool:
    """Refresh when no reveal signal is active or its hold window has expired."""
    if not transition_seen and not center_candidate_seen:
        return True
    if hold_started_at is None:
        return False
    try:
        elapsed = float(now) - float(hold_started_at)
    except (TypeError, ValueError, OverflowError):
        return False
    return elapsed >= max(0.0, float(max_hold_seconds))


def should_scan_for_reveal(
    roll_button_was_seen: bool,
    roll_button_matched: bool,
    consecutive_misses: int,
    minimum_misses: int = 3,
) -> bool:
    """Only arm reveal detection after a known Roll UI disappears consistently."""
    try:
        misses = int(consecutive_misses)
        required = max(1, int(minimum_misses))
    except (TypeError, ValueError, OverflowError):
        return False
    return bool(
        roll_button_was_seen
        and not roll_button_matched
        and misses >= required
    )


def detect_center_star_color(frame_rgb) -> dict:
    """Read only the fixed center patch where the reveal star always appears."""
    result = {
        "detected": False, "reason": "No usable color frame", "rgb": None,
        "hsv": None, "coverage": 0.0, "contrast": 0.0, "box": None,
    }
    if (
        not isinstance(frame_rgb, np.ndarray) or frame_rgb.size == 0
        or frame_rgb.ndim != 3 or frame_rgb.shape[2] < 3
    ):
        return result
    height, width = frame_rgb.shape[:2]
    minimum_side = min(height, width)
    if minimum_side < 24:
        result["reason"] = "Captured frame is too small"
        return result
    side = min(49, max(7, int(round(minimum_side * 0.05))))
    half = side // 2
    center_x, center_y = width // 2, height // 2
    left, right = max(0, center_x - half), min(width, center_x + half + 1)
    top, bottom = max(0, center_y - half), min(height, center_y + half + 1)
    patch = frame_rgb[top:bottom, left:right, :3]
    if patch.size == 0:
        return result
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    saturation = hsv[:, :, 1].astype(np.float32)
    value = hsv[:, :, 2].astype(np.float32)
    visible = (value >= 72.0) | ((saturation >= 65.0) & (value >= 48.0))
    coverage = float(np.mean(visible))
    visible_count = int(np.count_nonzero(visible))
    if visible_count < 20:
        result["reason"] = "Center patch has too few visible pixels for a star"
        result["coverage"] = coverage
        return result
    selected_hsv = hsv[visible]
    selected_rgb = patch[visible]
    center_value = float(np.median(selected_hsv[:, 2]))
    # Use the outer screen border as backdrop, not a tiny ring around the star;
    # the star can grow well beyond the center sample during its reveal.
    band_x = max(2, int(round(width * 0.08)))
    band_y = max(2, int(round(height * 0.08)))
    background_pixels = np.concatenate((
        frame_rgb[:band_y, :, :3].reshape(-1, 3),
        frame_rgb[-band_y:, :, :3].reshape(-1, 3),
        frame_rgb[:, :band_x, :3].reshape(-1, 3),
        frame_rgb[:, -band_x:, :3].reshape(-1, 3),
    ), axis=0)
    background_hsv = cv2.cvtColor(
        background_pixels.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV
    )
    background_value = float(np.median(background_hsv[:, :, 2]))
    contrast = center_value - background_value
    center_hsv = [int(round(float(v))) for v in np.median(selected_hsv.astype(np.float32), axis=0)]
    center_rgb = [int(round(float(v))) for v in np.median(selected_rgb.astype(np.float32), axis=0)]
    # The opening star may occupy only a small fraction of this tiny patch.
    # The absolute pixel floor above still rejects the small center dot.
    detected = coverage >= 0.035 and center_value >= 72.0 and contrast >= 14.0
    result.update({
        "detected": bool(detected),
        "reason": "Center star color found" if detected else "Center color is not distinct enough from the background",
        "rgb": center_rgb, "hsv": center_hsv, "coverage": coverage,
        "contrast": float(contrast), "box": (left, top, right - left, bottom - top),
    })
    return result


@lru_cache(maxsize=1)
def _load_cutscene_star_templates():
    """Load the isolated Sol silhouette; fall back only on older installs."""
    from tools.chromatic_detection import (
        _default_template_path,
        _extract_star_crop,
        _load_chromatic_star_template,
        _load_sol_star_template,
    )

    sol_template = _load_sol_star_template()
    if sol_template is not None:
        # Mixing unrelated references makes partial/background correlations
        # compete with the actual supplied Sol silhouette.
        return (("Sol", sol_template),)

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


@lru_cache(maxsize=1)
def _load_vfe_star_templates():
    """Load the legacy VFE anchors; the Sol-only cutscene reference is separate.

    VFE footage has a different star appearance from the supplied Sol cutscene
    reference. Keep the previously working general/Chromatic anchors here, then
    switch to the actual per-roll white-star crop as soon as one is confirmed.
    """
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



@lru_cache(maxsize=1)
def _load_cutscene_star_template_features():
    """Precompute template edges once; they do not change between scans."""
    from tools.chromatic_detection import _edge_feature

    return tuple(
        (name, template, _edge_feature(template))
        for name, template in _load_cutscene_star_templates()
    )


def detect_star_cutscene(
    frame_gray,
    minimum_template_score: float = 0.36,
    search_phase: str = "normal",
    previous_box=None,
) -> dict:
    """Match the supplied star template in a centered ROI.

    This detector does not guess a star from an arbitrary bright contour.
    It matches the bundled star reference, constrains the match around the
    screen midpoint, then checks the complete thresholded silhouette against
    the same reference mask. Roll disappearance and HUD transition are handled
    by the outer reveal pipeline.
    """
    empty = {
        "detected": False,
        "reason": "No usable frame",
        "template_score": 0.0,
        "template": None,
        "box": None,
        "center_roi_box": None,
        "dark_ratio": 0.0,
        "background_mean": 0.0,
        "background_edge_ratio": 0.0,
        "star_contrast": 0.0,
        "shape_similarity": 0.0,
        "shape_precision": 0.0,
        "shape_recall": 0.0,
        "radial_points": None,
        "expected_radial_points": None,
        "trigger_mode": "star_template",
        "candidates_considered": 0,
    }
    if (
        not isinstance(frame_gray, np.ndarray)
        or frame_gray.size == 0
        or frame_gray.ndim not in (2, 3)
    ):
        return dict(empty)

    if frame_gray.ndim == 3:
        if frame_gray.shape[2] < 3:
            return dict(empty)
        frame = cv2.cvtColor(frame_gray[:, :, :3], cv2.COLOR_BGR2GRAY)
    else:
        frame = np.asarray(frame_gray, dtype=np.uint8)

    original_height, original_width = frame.shape[:2]
    if min(original_height, original_width) < 80:
        result = dict(empty)
        result["reason"] = "Frame is too small for star-template matching"
        return result

    # Bound matching cost on high-resolution captures. All returned boxes are
    # translated back into the original capture coordinates.
    scale = min(1.0, 1440.0 / float(max(original_width, original_height)))
    if scale < 1.0:
        frame = cv2.resize(
            frame,
            (
                max(1, int(round(original_width * scale))),
                max(1, int(round(original_height * scale))),
            ),
            interpolation=cv2.INTER_AREA,
        )

    height, width = frame.shape[:2]
    min_dimension = float(min(height, width))
    roi = frame
    roi_left = 0
    roi_top = 0
    center_roi_box = (
        0,
        0,
        int(round(original_width)),
        int(round(original_height)),
    )
    result = dict(empty)
    # This is now the full search canvas; candidate centers are constrained
    # separately below, so a large centered star is never cut by the ROI.
    result["center_roi_box"] = center_roi_box

    templates = _load_cutscene_star_template_features()
    if not templates:
        result["reason"] = "The supplied star templates could not be loaded"
        return result

    # Do not waste the tiny-size search on random 12px edge fragments. The
    # smallest searched scale remains small enough for the opening star, but
    # each candidate still has to pass the complete silhouette comparison.
    # These are full-frame height ratios from the previous working detector.
    # Tiny opening stars and large approach stars must both fit in the search.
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

    from tools.chromatic_detection import _edge_feature, _match_star

    search_feature = _edge_feature(roi)
    score_floor = max(0.30, float(minimum_template_score))
    center_tolerance = max(5.0, min_dimension * 0.055)
    accepted = []
    best_debug = None
    considered = 0
    silhouette_cache = {}

    for template_name, template, template_feature in templates:
        matches = _match_star(
            roi,
            template,
            template_feature=template_feature,
            search_full_frame=True,
            target_height_ratios=phase_ratios,
            return_all_candidates=True,
            search_feature=search_feature,
            candidate_center=(width / 2.0, height / 2.0),
            candidate_center_tolerance=center_tolerance,
        ) or []

        for score, local_box in matches:
            considered += 1
            score = float(score)
            if score < score_floor:
                continue

            local_x, local_y, box_width, box_height = (
                int(value) for value in local_box
            )
            box_frame = (
                roi_left + local_x,
                roi_top + local_y,
                box_width,
                box_height,
            )
            x, y, bw, bh = box_frame
            center_x = x + bw / 2.0
            center_y = y + bh / 2.0
            center_distance = float(np.hypot(
                center_x - width / 2.0,
                center_y - height / 2.0,
            ))
            box_original = (
                int(round(x / scale)),
                int(round(y / scale)),
                max(1, int(round(bw / scale))),
                max(1, int(round(bh / scale))),
            )

            candidate = {
                "template": template_name,
                "template_score": score,
                "box": box_original,
                "center_distance": center_distance / scale,
                "center_roi_box": center_roi_box,
                "trigger_mode": "star_template",
                "detected": False,
            }

            # The star should be around the exact midpoint of the game view.
            # A candidate in the surrounding HUD/gameplay area is diagnostic
            # only; it can never become the active star.
            silhouette = None
            if (
                center_distance <= center_tolerance
                and 0.50 <= bw / max(1.0, float(bh)) <= 2.0
                and bh >= 12
            ):
                if template_name not in silhouette_cache:
                    silhouette_cache[template_name] = _star_silhouette_check(
                        frame,
                        box_frame,
                        template,
                        centered_search=True,
                    )
                silhouette = silhouette_cache[template_name]
                candidate.update({
                    "shape_similarity": float(
                        silhouette.get("shape_similarity") or 0.0
                    ),
                    "shape_precision": float(
                        silhouette.get("shape_precision") or 0.0
                    ),
                    "shape_recall": float(
                        silhouette.get("shape_recall") or 0.0
                    ),
                    "radial_points": silhouette.get("radial_points"),
                    "expected_radial_points": silhouette.get(
                        "expected_radial_points"
                    ),
                    "silhouette_reason": silhouette.get("reason"),
                })
            else:
                candidate["silhouette_reason"] = (
                    "Candidate is outside the centered star position"
                )

            # Even rejected center candidates use the full contour bounds
            # in the live debugger, making it obvious whether the complete
            # star or only a small fragment was segmented.
            contour_box = (
                silhouette.get("contour_box")
                if isinstance(silhouette, dict) else None
            )
            contour_center = (
                silhouette.get("center")
                if isinstance(silhouette, dict) else None
            )
            if (
                isinstance(contour_box, (tuple, list))
                and len(contour_box) == 4
            ):
                cx, cy, cw, ch = (int(value) for value in contour_box)
                candidate["box"] = (
                    int(round(cx / scale)),
                    int(round(cy / scale)),
                    max(1, int(round(cw / scale))),
                    max(1, int(round(ch / scale))),
                )
                if (
                    isinstance(contour_center, (tuple, list))
                    and len(contour_center) == 2
                ):
                    candidate["center"] = (
                        float(contour_center[0] / scale),
                        float(contour_center[1] / scale),
                    )

            if silhouette is not None:
                candidate["silhouette_box"] = candidate.get("box")

            # Rank diagnostics only after replacing the template fragment box
            # with the complete centered contour bounds.
            debug_rank = (
                score
                + 0.12 * float(candidate.get("shape_similarity") or 0.0)
                - min(
                    0.30,
                    float(candidate.get("center_distance") or 0.0)
                    / max(1.0, min_dimension / scale) * 0.30,
                )
            )
            if (
                best_debug is None
                or debug_rank > best_debug.get("_debug_rank", -1.0)
            ):
                best_debug = {**candidate, "_debug_rank": debug_rank}

            if silhouette is None or not silhouette.get("valid"):
                continue

            validated_box_original = candidate.get("box") or box_original
            if not _is_growth_compatible(
                validated_box_original,
                previous_box,
                keep_largest=(search_phase == "approach_wide"),
            ):
                continue

            x, y, bw, bh = (
                int(round(value * scale))
                for value in validated_box_original
            )
            margin_x = max(2, int(round(bw * 0.12)))
            margin_y = max(2, int(round(bh * 1.15)))
            bg_left = max(0, x - margin_x)
            bg_top = max(0, y - margin_y)
            bg_right = min(width, x + bw + margin_x)
            bg_bottom = min(height, y + bh + margin_y)
            background_mask = np.ones((height, width), dtype=bool)
            background_mask[bg_top:bg_bottom, bg_left:bg_right] = False
            background = frame[background_mask]
            star_patch = frame[y:y + bh, x:x + bw]
            if background.size and star_patch.size:
                edges = cv2.Canny(frame, 55, 125)
                dark_ratio = float(np.mean(background <= 80))
                background_mean = float(np.mean(background))
                background_edge_ratio = float(
                    np.mean(edges[background_mask] > 0)
                )
                star_contrast = float(
                    np.percentile(star_patch, 95)
                    - np.percentile(background, 85)
                )
            else:
                dark_ratio = 0.0
                background_mean = 0.0
                background_edge_ratio = 0.0
                star_contrast = 0.0

            candidate.update({
                "detected": True,
                "reason": (
                    "Complete supplied star silhouette matched at screen center"
                ),
                "box": validated_box_original,
                "center": (
                    float(contour_center[0] / scale),
                    float(contour_center[1] / scale),
                ) if (
                    isinstance(contour_center, (tuple, list))
                    and len(contour_center) == 2
                ) else (
                    float(center_x / scale),
                    float(center_y / scale),
                ),
                "center_roi_box": center_roi_box,
                "dark_ratio": dark_ratio,
                "background_mean": background_mean,
                "background_edge_ratio": background_edge_ratio,
                "star_contrast": star_contrast,
                "shape_similarity": float(
                    silhouette.get("shape_similarity") or 0.0
                ),
                "shape_precision": float(
                    silhouette.get("shape_precision") or 0.0
                ),
                "shape_recall": float(
                    silhouette.get("shape_recall") or 0.0
                ),
                "radial_points": silhouette.get("radial_points"),
                "expected_radial_points": silhouette.get(
                    "expected_radial_points"
                ),
                "trigger_mode": "star_template",
                "candidates_considered": considered,
            })
            accepted.append(candidate)

    result["candidates_considered"] = considered
    if accepted:
        return max(
            accepted,
            key=lambda item: (
                0.65 * float(item.get("template_score") or 0.0)
                + 0.35 * float(item.get("shape_similarity") or 0.0)
                - min(
                    0.15,
                    float(item.get("center_distance") or 0.0)
                    / max(1.0, min(original_height, original_width) * 0.055)
                    * 0.15,
                )
            ),
        )

    if best_debug is not None:
        result.update({
            key: value for key, value in best_debug.items()
            if not key.startswith("_")
        })
        result["detected"] = False
        best_center_distance = best_debug.get("center_distance")
        is_centered_candidate = (
            best_center_distance is not None
            and np.isfinite(float(best_center_distance))
            and float(best_center_distance)
            <= max(5.0, min(original_height, original_width) * 0.055)
        )
        silhouette_reason = best_debug.get("silhouette_reason")
        result["reason"] = (
            str(silhouette_reason or (
                "A centered template candidate was found, but its complete "
                "silhouette did not pass reference validation"
            ))
            if is_centered_candidate
            else
            "Template candidates were found, but not at the screen center"
        )
    else:
        result["reason"] = (
            "No supplied star-template match in the centered search region"
        )
    return result

def _star_silhouette_check(
    frame_gray,
    box,
    template_crop,
    centered_search: bool = False,
) -> dict:
    """Validate a complete star silhouette against the isolated reference.

    Generic callers validate inside their supplied box. The cutscene detector
    can request a full centered context crop so a tiny match fragment does not
    limit the silhouette analysis to just one ray/core segment.
    """
    result = {
        "valid": False,
        "clipped": False,
        "shape_similarity": 0.0,
        "shape_precision": 0.0,
        "shape_recall": 0.0,
        "radial_points": None,
        "expected_radial_points": None,
        "ray_count_delta": None,
        "reason": "No usable silhouette candidate",
        "contour_box": None,
        "center": None,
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

    frame = frame_gray
    if frame.ndim == 3:
        if frame.shape[2] < 3:
            return result
        frame = cv2.cvtColor(frame[:, :, :3], cv2.COLOR_RGB2GRAY)
    elif frame.ndim != 2:
        return result
    frame = np.asarray(frame, dtype=np.uint8)

    frame_h, frame_w = frame.shape[:2]
    min_dimension = min(frame_h, frame_w)
    if min_dimension < 32:
        return result

    if centered_search:
        # The cutscene star is centered in the game view. Use the largest
        # centered square instead of trusting the matcher's tiny fragment box.
        side = min_dimension
        x0 = (frame_w - side) // 2
        y0 = (frame_h - side) // 2
        x1, y1 = x0 + side, y0 + side
    else:
        # Chromatic's general star may be near any valid tracked location.
        # Preserve its original bounded-box behavior.
        x, y, width, height = (int(value) for value in box)
        x0, y0 = max(0, x), max(0, y)
        x1 = min(frame_w, x + width)
        y1 = min(frame_h, y + height)
    patch = frame[y0:y1, x0:x1]
    if patch.size == 0:
        return result
    patch_h, patch_w = patch.shape[:2]
    patch_area = float(patch_h * patch_w)

    border = max(2, min(patch_h, patch_w) // 12)
    border_pixels = np.concatenate((
        patch[:border, :].reshape(-1),
        patch[-border:, :].reshape(-1),
        patch[:, :border].reshape(-1),
        patch[:, -border:].reshape(-1),
    ))
    background_level = float(np.median(border_pixels))
    peak_level = float(np.max(patch))
    contrast = peak_level - background_level
    if contrast < 22.0:
        result["reason"] = "Centered scene has too little star-to-background contrast"
        return result

    threshold = int(np.clip(
        background_level + max(12.0, contrast * 0.18),
        16.0,
        245.0,
    ))
    candidate_binary = (patch >= threshold).astype(np.uint8)
    if min(patch_h, patch_w) >= 18:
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
        result["reason"] = "No complete bright contour found around the screen center"
        return result

    expected_mask = (_make_star_mask(template_crop) > 0).astype(np.uint8)
    expected_contours, _expected_hierarchy = cv2.findContours(
        expected_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if not expected_contours:
        result["reason"] = "Reference template has no isolated star silhouette"
        return result
    expected_contour = max(expected_contours, key=cv2.contourArea)
    expected_moments = cv2.moments(expected_contour)
    if expected_moments["m00"] <= 0:
        result["reason"] = "Reference template has no measurable star center"
        return result
    expected_center = (
        expected_moments["m10"] / expected_moments["m00"],
        expected_moments["m01"] / expected_moments["m00"],
    )
    expected_radial_points = radial_star_points(
        expected_contour,
        (float(expected_center[0]), float(expected_center[1])),
    )
    if expected_radial_points is None:
        expected_radial_points = 8

    def normalize_silhouette(mask):
        """Crop to the actual shape, pad to square, and normalize its scale."""
        ys, xs = np.where(mask > 0)
        if xs.size < 12 or ys.size < 12:
            return None
        left, right = int(xs.min()), int(xs.max()) + 1
        top, bottom = int(ys.min()), int(ys.max()) + 1
        crop = mask[top:bottom, left:right]
        crop_h, crop_w = crop.shape[:2]
        square_side = max(crop_h, crop_w)
        if square_side < 4:
            return None
        square = np.zeros((square_side, square_side), dtype=np.uint8)
        offset_x = (square_side - crop_w) // 2
        offset_y = (square_side - crop_h) // 2
        square[
            offset_y:offset_y + crop_h,
            offset_x:offset_x + crop_w,
        ] = crop
        return cv2.resize(
            square,
            (96, 96),
            interpolation=cv2.INTER_NEAREST,
        ) > 0

    expected = normalize_silhouette(expected_mask)
    if expected is None:
        result["reason"] = "Reference star mask is too small to compare"
        return result

    expected_moments = cv2.moments(expected.astype(np.uint8))
    if expected_moments["m00"] <= 0:
        result["reason"] = "Reference star mask has no measurable center"
        return result
    expected_cx = expected_moments["m10"] / expected_moments["m00"]
    expected_cy = expected_moments["m01"] / expected_moments["m00"]

    best_candidate = None
    clipped_candidate_seen = False
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < max(12.0, patch_area * 0.00012) or area > patch_area * 0.78:
            continue

        moments = cv2.moments(contour)
        if moments["m00"] <= 0:
            continue
        center_x = moments["m10"] / moments["m00"]
        center_y = moments["m01"] / moments["m00"]
        center_offset = float(np.hypot(
            (center_x - patch_w / 2.0) / max(1.0, patch_w),
            (center_y - patch_h / 2.0) / max(1.0, patch_h),
        ))
        # Allow a little asymmetry in the eight-ray star, but not nearby HUD
        # icons or unrelated bright objects elsewhere in the center crop.
        if center_offset > 0.24:
            continue

        contour_x, contour_y, contour_width, contour_height = cv2.boundingRect(
            contour
        )
        edge_tolerance = max(1, int(round(min(patch_w, patch_h) * 0.008)))
        touches_edge = (
            contour_x <= edge_tolerance
            or contour_y <= edge_tolerance
            or contour_x + contour_width >= patch_w - edge_tolerance
            or contour_y + contour_height >= patch_h - edge_tolerance
        )
        if touches_edge:
            clipped_candidate_seen = True
            continue

        local_mask = np.zeros(
            (contour_height, contour_width),
            dtype=np.uint8,
        )
        shifted_contour = contour.copy()
        shifted_contour[:, 0, 0] -= contour_x
        shifted_contour[:, 0, 1] -= contour_y
        cv2.drawContours(
            local_mask,
            [shifted_contour],
            -1,
            1,
            thickness=-1,
        )
        actual = normalize_silhouette(local_mask)
        if actual is None:
            continue

        # Align centroids after independent scale normalization. This avoids
        # penalizing tiny rasterized stars for a one-pixel asymmetric offset.
        actual_moments = cv2.moments(actual.astype(np.uint8))
        if actual_moments["m00"] <= 0:
            continue
        actual_cx = actual_moments["m10"] / actual_moments["m00"]
        actual_cy = actual_moments["m01"] / actual_moments["m00"]
        shift_x = int(round(actual_cx - expected_cx))
        shift_y = int(round(actual_cy - expected_cy))
        expected_aligned = cv2.warpAffine(
            expected.astype(np.uint8),
            np.float32([[1, 0, shift_x], [0, 1, shift_y]]),
            (96, 96),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        ) > 0

        expected_area = int(np.count_nonzero(expected_aligned))
        actual_area = int(np.count_nonzero(actual))
        if expected_area < 24 or actual_area < 24:
            continue
        intersection = int(np.count_nonzero(expected_aligned & actual))
        union = expected_area + actual_area - intersection
        iou = intersection / max(1, union)

        tolerance_kernel = np.ones((5, 5), dtype=np.uint8)
        expected_tolerant = cv2.dilate(
            expected_aligned.astype(np.uint8),
            tolerance_kernel,
            iterations=1,
        ) > 0
        actual_tolerant = cv2.dilate(
            actual.astype(np.uint8),
            tolerance_kernel,
            iterations=1,
        ) > 0
        precision = float(
            np.count_nonzero(actual & expected_tolerant)
            / max(1, actual_area)
        )
        recall = float(
            np.count_nonzero(expected_aligned & actual_tolerant)
            / max(1, expected_area)
        )
        similarity = float(0.40 * iou + 0.30 * precision + 0.30 * recall)

        radial_points = radial_star_points(
            contour,
            (float(center_x), float(center_y)),
        )
        ray_delta = (
            abs(int(radial_points) - int(expected_radial_points))
            if radial_points is not None else None
        )
        low_resolution = max(contour_width, contour_height) <= 48
        if low_resolution:
            # Small rasterized stars may lose diagonal peaks. Their full-mask
            # agreement is the deciding factor; the overlap thresholds are
            # intentionally stricter than the large-star path.
            valid = (
                precision >= 0.55
                and recall >= 0.62
                and iou >= 0.38
                and similarity >= 0.53
            )
        else:
            valid = (
                radial_points is not None
                and 6 <= int(radial_points) <= 10
                and ray_delta is not None
                and ray_delta <= 1
                and precision >= 0.42
                and recall >= 0.30
                and iou >= 0.20
                and similarity >= 0.40
            )

        contour_box = (
            int(x0 + contour_x),
            int(y0 + contour_y),
            int(contour_width),
            int(contour_height),
        )
        candidate = {
            "valid": bool(valid),
            "clipped": False,
            "shape_similarity": similarity,
            "shape_precision": precision,
            "shape_recall": recall,
            "radial_points": (
                int(radial_points) if radial_points is not None else None
            ),
            "expected_radial_points": int(expected_radial_points),
            "ray_count_delta": ray_delta,
            "contour_box": contour_box,
            "center": (
                float(x0 + center_x),
                float(y0 + center_y),
            ),
            "center_offset": center_offset,
            "reason": (
                "Complete centered star silhouette matches the supplied reference"
                if valid else
                "Centered object does not match the complete reference silhouette"
            ),
        }
        rank = similarity - center_offset * 0.12
        if best_candidate is None or rank > best_candidate["_rank"]:
            best_candidate = {**candidate, "_rank": rank}

    if best_candidate is None:
        result["clipped"] = clipped_candidate_seen
        result["reason"] = (
            "Centered bright contour is clipped by the search boundary"
            if clipped_candidate_seen
            else "No complete centered bright contour matches the star reference"
        )
        return result

    result.update({
        key: value
        for key, value in best_candidate.items()
        if key != "_rank"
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

def _classify_vfe_star_color(rgb, tolerance=45.0):
    """Match VFE star colors by RGB proportions, even when captured dimly."""
    color = np.asarray(rgb, dtype=np.float32).reshape(-1)[:3]
    if color.size < 3:
        return None
    if float(np.min(color)) >= 182.0 and float(np.ptp(color)) <= 86.0:
        return "white"

    # The star fades into the dark reveal as it approaches. Exposure and
    # blending can scale all three channels down, so compare chromaticity
    # (channel proportions) instead of raw brightness.
    total = float(np.sum(np.maximum(color, 0.0)))
    if total < 40.0:
        return None
    chromaticity = color * (255.0 / total)
    palette = {
        "red": np.array([0xCC, 0x3D, 0x3D], dtype=np.float32),
        "blue": np.array([0x3D, 0x4B, 0xCC], dtype=np.float32),
        "green": np.array([0x3D, 0xCC, 0x4B], dtype=np.float32),
    }
    normalized_palette = {
        name: value * (255.0 / float(np.sum(value)))
        for name, value in palette.items()
    }
    name, distance = min(
        (
            (key, float(np.linalg.norm(chromaticity - target)))
            for key, target in normalized_palette.items()
        ),
        key=lambda item: item[1],
    )
    return name if distance <= tolerance else None




def _center_white_star_radial_shape(frame_rgb):
    """Recognize a white star inside a fixed center ROI without template search."""
    empty = {"points": None, "mask": None}
    if (
        not isinstance(frame_rgb, np.ndarray)
        or frame_rgb.size == 0
        or frame_rgb.ndim != 3
        or frame_rgb.shape[2] < 3
    ):
        return empty

    height, width = frame_rgb.shape[:2]
    side = max(25, min(181, int(round(min(height, width) * 0.20))))
    side = min(side, height, width)
    if side < 15:
        return empty
    half = side // 2
    center_x, center_y = width // 2, height // 2
    patch = frame_rgb[
        max(0, center_y - half):min(height, center_y + half + 1),
        max(0, center_x - half):min(width, center_x + half + 1),
        :3,
    ]
    if patch.size == 0:
        return empty

    pixels = patch.astype(np.int16)
    white_mask = (
        (np.min(pixels, axis=2) >= 172)
        & ((np.max(pixels, axis=2) - np.min(pixels, axis=2)) <= 92)
    ).astype(np.uint8)
    if int(np.count_nonzero(white_mask)) < 8:
        return empty
    white_mask = cv2.morphologyEx(
        white_mask,
        cv2.MORPH_CLOSE,
        np.ones((3, 3), dtype=np.uint8),
        iterations=1,
    )
    contours, _hierarchy = cv2.findContours(
        white_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if not contours:
        return empty

    from tools.star_detection import radial_star_points

    patch_height, patch_width = white_mask.shape[:2]
    patch_area = float(patch_height * patch_width)
    patch_center = (patch_width / 2.0, patch_height / 2.0)
    candidates = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < max(8.0, patch_area * 0.001) or area > patch_area * 0.72:
            continue
        moments = cv2.moments(contour)
        if moments["m00"] <= 0:
            continue
        contour_center = (
            moments["m10"] / moments["m00"],
            moments["m01"] / moments["m00"],
        )
        distance = float(np.hypot(
            contour_center[0] - patch_center[0],
            contour_center[1] - patch_center[1],
        ))
        if distance > min(patch_height, patch_width) * 0.18:
            continue
        x, y, box_width, box_height = cv2.boundingRect(contour)
        aspect = box_width / max(1.0, float(box_height))
        if not 0.45 <= aspect <= 2.2:
            continue
        points = radial_star_points(contour, contour_center)
        if points is None or not 4 <= int(points) <= 12:
            continue
        candidates.append((area, int(points), contour))

    if not candidates:
        return empty
    _area, points, contour = max(candidates, key=lambda item: item[0])
    star_mask = np.zeros_like(white_mask, dtype=np.uint8)
    cv2.drawContours(star_mask, [contour], -1, 1, thickness=-1)
    return {"points": points, "mask": star_mask.astype(bool)}


def detect_virtual_fatal_error_center_color(
    frames: list[np.ndarray],
    frame_times=None,
    sample_interval_seconds: float = 0.025,
    final_check: bool = False,
) -> dict:
    """Confirm a delayed blue/green change after a white opening-star sample.

    White only arms a provisional check. The center color must change to
    blue or green roughly 5.5–8.5 seconds after the first white sample.
    Red flickers are diagnostic only and never confirm the sequence.
    """
    result = {
        "detected": False,
        "candidate": False,
        "reason": "not enough centered star-color samples",
        "recognition_basis": "virtual_fatal_error_center_color_sequence",
        "white_start": False,
        "stable_frames": 0,
        "samples": len(frames) if isinstance(frames, (list, tuple)) else 0,
        "opening_white_samples": 0,
        "opening_samples": 0,
        "blue_window_samples": 0,
        "green_window_samples": 0,
        "red_window_samples": 0,
        "target_window_samples": 0,
        "target_color_samples": 0,
        "target_color_ratio": 0.0,
        "target_window_seconds": None,
        "white_start_seconds": None,
        "white_to_green_rgb_shift": 0.0,
        "white_rgb": None,
        "target_rgb": None,
        "star_trace": [],
        "match_position": [50, 50],
        "thresholds": {
            "center_patch": "fixed 5% center patch for color; 20% center ROI only for white-star shape",
            "minimum_opening_white_samples": 1,
            "opening_white_window_seconds": [0.0, 1.0],
            "opening_white_shape": "4–12 radial tips in a fixed center ROI",
            "blue_change_delay_seconds": [5.5, 8.5],
            "minimum_blue_or_green_samples": 3,
            "minimum_target_color_ratio": 0.25,
            "minimum_target_color_span_seconds": 0.06,
            "minimum_center_coverage": 0.035,
            "minimum_center_pixels": 20,
            "minimum_blue_green_pixels": "max(20, 3.5% of the small center patch)",
            "white_anchor_shape": "4–12 radial tips in a fixed center ROI",
        },
    }

    if not isinstance(frames, (list, tuple)) or len(frames) < 2:
        result["reason"] = "fewer than 2 reveal frames captured"
        return result

    obscuration = analyze_cutscene_obscuration_sequence(frames)
    result["cutscene_obscuration"] = obscuration
    if not obscuration["detected"]:
        result["reason"] = obscuration["reason"]
        return result

    obscured_indices = set(obscuration.get("obscured_frame_indices", []))
    observations = []
    for frame_index, frame in enumerate(frames):
        if (
            frame_index not in obscured_indices
            or not isinstance(frame, np.ndarray)
            or frame.size == 0
        ):
            continue

        elapsed = None
        if isinstance(frame_times, (list, tuple)) and frame_index < len(frame_times):
            try:
                elapsed = float(frame_times[frame_index])
            except (TypeError, ValueError, OverflowError):
                elapsed = None
        if elapsed is None or not np.isfinite(elapsed):
            elapsed = frame_index * max(0.001, float(sample_interval_seconds))
        if elapsed < 0.0:
            continue

        if frame.ndim != 3 or frame.shape[2] < 3:
            continue
        height, width = frame.shape[:2]
        minimum_side = min(height, width)
        if minimum_side < 24:
            continue
        # Use the same tiny center patch as the live trigger for color.
        # The larger ROI is reserved only for validating the opening star.
        color_side = min(
            49, max(7, int(round(minimum_side * 0.035)))
        )
        color_half = color_side // 2
        center_x, center_y = width // 2, height // 2
        patch = frame[
            max(0, center_y - color_half):min(height, center_y + color_half + 1),
            max(0, center_x - color_half):min(width, center_x + color_half + 1),
            :3,
        ]
        if patch.size == 0:
            continue
        hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
        saturation = hsv[:, :, 1].astype(np.float32)
        value = hsv[:, :, 2].astype(np.float32)
        visible = (value >= 72.0) | ((saturation >= 65.0) & (value >= 48.0))
        coverage = float(np.mean(visible))
        visible_count = int(np.count_nonzero(visible))
        if visible_count < 4 or coverage < 0.02:
            continue

        color = np.median(
            patch[visible].astype(np.float32),
            axis=0,
        )
        white_shape_points = None
        if float(np.min(color)) >= 182.0 and float(np.ptp(color)) <= 86.0:
            # A center glow or round map object is not enough. Only a compact
            # radial silhouette in the larger fixed center ROI may arm VFE.
            white_shape = _center_white_star_radial_shape(frame)
            if white_shape["points"] is None:
                continue
            white_shape_points = int(white_shape["points"])
            large_side = max(
                25, min(181, int(round(minimum_side * 0.20)))
            )
            large_half = large_side // 2
            large_patch = frame[
                max(0, center_y - large_half):min(height, center_y + large_half + 1),
                max(0, center_x - large_half):min(width, center_x + large_half + 1),
                :3,
            ]
            color = np.median(
                large_patch[white_shape["mask"]].astype(np.float32),
                axis=0,
            )
            label = "white"
        else:
            # Reject sparse center pixels instead of treating a map speck as
            # an observation of the reveal star.
            minimum_color_pixels = max(
                20, int(np.ceil(patch.size * 0.035))
            )
            if visible_count < minimum_color_pixels or coverage < 0.035:
                continue
            label = _classify_vfe_star_color(color, tolerance=32.0)
        if label is None:
            continue

        observations.append({
            "frame": int(frame_index),
            "elapsed_seconds": float(elapsed),
            "color": label,
            "rgb": [int(round(float(value))) for value in color],
            "coverage": coverage,
            "white_star_points": white_shape_points,
        })

    result["stable_frames"] = len(observations)
    result["star_trace"] = [
        {
            "frame": item["frame"],
            "time_seconds": round(item["elapsed_seconds"], 3),
            "color": item["color"],
            "rgb": item["rgb"],
            "coverage": round(item["coverage"], 3),
        }
        for item in observations[::max(1, len(observations) // 64 or 1)][:64]
    ]

    opening = [
        item for item in observations
        if 0.0 <= item["elapsed_seconds"] <= 1.0
    ]
    opening_white = [
        item for item in opening if item["color"] == "white"
    ]
    result["opening_samples"] = len(opening)
    result["opening_white_samples"] = len(opening_white)
    result["opening_white_shape_samples"] = sum(
        1 for item in opening_white
        if item.get("white_star_points") is not None
    )

    # One sample is enough only because every white anchor above has already
    # passed the local radial-tip check. This preserves short opening stars
    # without allowing a round white map glow to arm VFE.
    minimum_white_samples = 1
    white_ratio = (
        len(opening_white) / len(opening)
        if opening else 0.0
    )
    white_start = len(opening_white) >= minimum_white_samples
    result["white_start"] = bool(white_start)

    # Anchor the delay to the actual first white-star sample, not to the
    # beginning of capture. A white star only arms VFE; it must never confirm
    # the aura. Look for the later blue/green change roughly six seconds after
    # that white frame, allowing for slow screenshot delivery.
    white_start_seconds = (
        float(opening_white[0]["elapsed_seconds"])
        if opening_white else None
    )
    target_start = (
        white_start_seconds + 5.5
        if white_start_seconds is not None else float("inf")
    )
    target_end = (
        white_start_seconds + 8.5
        if white_start_seconds is not None else float("-inf")
    )
    target = [
        item for item in observations
        if target_start <= item["elapsed_seconds"] <= target_end
    ]
    blue = [item for item in target if item["color"] == "blue"]
    green = [item for item in target if item["color"] == "green"]
    red = [item for item in observations if (
        white_start_seconds is not None
        and white_start_seconds <= item["elapsed_seconds"] <= target_end
        and item["color"] == "red"
    )]
    target_colors = blue + green
    target_ratio = (
        len(target_colors) / len(target)
        if target else 0.0
    )
    target_rgb = (
        np.median(
            np.asarray([item["rgb"] for item in target_colors], dtype=np.float32),
            axis=0,
        )
        if target_colors else None
    )
    white_rgb = (
        np.median(
            np.asarray([item["rgb"] for item in opening_white], dtype=np.float32),
            axis=0,
        )
        if opening_white else None
    )
    shift = (
        float(np.linalg.norm(target_rgb - white_rgb))
        if target_rgb is not None and white_rgb is not None
        else 0.0
    )
    target_times = [
        float(item["elapsed_seconds"]) for item in target_colors
    ]
    target_span = (
        max(target_times) - min(target_times)
        if len(target_times) >= 2 else 0.0
    )

    result.update({
        "white_start_seconds": white_start_seconds,
        "target_window_seconds": (
            [round(target_start, 3), round(target_end, 3)]
            if white_start_seconds is not None else None
        ),
        "blue_window_samples": len(blue),
        "green_window_samples": len(green),
        "red_window_samples": len(red),
        "target_window_samples": len(target),
        "target_color_samples": len(target_colors),
        "target_color_ratio": float(target_ratio),
        "target_color_span_seconds": float(target_span),
        "white_ratio": float(white_ratio),
        "white_rgb": (
            [int(round(float(value))) for value in white_rgb]
            if white_rgb is not None else None
        ),
        "target_rgb": (
            [int(round(float(value))) for value in target_rgb]
            if target_rgb is not None else None
        ),
        "white_to_green_rgb_shift": float(shift),
        "white_to_target_rgb_shift": float(shift),
    })

    confirmed = (
        white_start
        and len(target_colors) >= 3
        and target_ratio >= 0.25
        and target_span >= 0.06
        and shift >= 90.0
    )
    result["detected"] = bool(confirmed)
    result["candidate"] = bool(white_start and not confirmed and not final_check)
    if confirmed:
        result.update({
            "name": "Virtual: Fatal Error",
            "confidence": 0.98,
            "visual_score": 0.98,
            "stability": target_ratio,
            "votes": len(target_colors),
            "reason": (
                "repeated white opening sample followed by a sustained "
                f"blue/green phase ({len(blue)} blue, {len(green)} green, "
                f"{target_ratio:.0%} target-color ratio) "
                f"{5.5:.1f}–{8.5:.1f} seconds later"
            ),
        })
    elif not white_start:
        result["reason"] = (
            "no repeated white opening-star signal at the center; "
            "VFE sequence not armed"
        )
    elif final_check:
        result["reason"] = (
            "radial white opening-star sample found; waiting for at least "
            "three blue/green samples 5.5–8.5 seconds later"
        )
    else:
        result["reason"] = (
            "radial white opening-star sample found; waiting about 6 seconds "
            "for a sustained blue/green phase"
        )
    return result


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


def _measure_white_star(crop, mask) -> dict:
    """Confirm that most visible pixels in the star silhouette are white.

    Dark antialiased edges and cutscene pixels can fall inside the shape mask,
    so measure white dominance among visible pixels while also requiring a
    meaningful fraction of the full mask to be white.
    """
    result = {
        "is_white": False,
        "white_ratio": 0.0,
        "white_visible_ratio": 0.0,
        "median_saturation": 255.0,
        "median_value": 0.0,
        "median_rgb": None,
        "pixels": 0,
    }
    if (
        not isinstance(crop, np.ndarray)
        or crop.size == 0
        or crop.ndim != 3
        or crop.shape[2] < 3
        or not isinstance(mask, np.ndarray)
        or mask.size == 0
    ):
        return result

    rgb = np.asarray(crop[:, :, :3], dtype=np.uint8)
    star_mask = np.asarray(mask, dtype=bool)
    if star_mask.shape != rgb.shape[:2]:
        star_mask = cv2.resize(
            star_mask.astype(np.uint8),
            (rgb.shape[1], rgb.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ) > 0
    star_pixels = rgb[star_mask]
    if star_pixels.shape[0] < 30:
        return result

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    star_hsv = hsv[star_mask]
    saturation = star_hsv[:, 1].astype(np.float32)
    value = star_hsv[:, 2].astype(np.float32)
    visible = value >= 100.0
    visible_count = int(np.count_nonzero(visible))
    if visible_count < 30:
        return result

    visible_saturation = saturation[visible]
    visible_value = value[visible]
    visible_rgb = star_pixels[visible].astype(np.float32)
    neutral_white = (
        (visible_saturation <= 90.0)
        & (visible_value >= 182.0)
    )
    white_count = int(np.count_nonzero(neutral_white))
    white_ratio = white_count / max(1, star_pixels.shape[0])
    white_visible_ratio = white_count / max(1, visible_count)
    median_saturation = float(np.median(visible_saturation))
    median_value = float(np.median(visible_value))
    median_rgb = np.median(visible_rgb, axis=0)
    channel_spread = float(np.ptp(median_rgb))

    # A small white glint on an RGB star cannot pass: at least 72% of visible
    # silhouette pixels must be neutral white, and white must cover a useful
    # portion of the complete silhouette as well.
    is_white = (
        white_count >= 30
        and white_ratio >= 0.20
        and white_visible_ratio >= 0.72
        and median_saturation <= 72.0
        and median_value >= 155.0
        and channel_spread <= 65.0
    )
    result.update({
        "is_white": bool(is_white),
        "white_ratio": float(white_ratio),
        "white_visible_ratio": float(white_visible_ratio),
        "median_saturation": median_saturation,
        "median_value": median_value,
        "median_rgb": [float(value) for value in median_rgb],
        "pixels": int(star_pixels.shape[0]),
    })
    return result


def detect_virtual_fatal_error(
    frames: list[np.ndarray],
    template_images=None,
    include_diagnostics: bool = True,
    sample_interval_seconds: float = 1.0 / 30.0,
    frame_timestamps_seconds=None,
    white_reference=None,
    include_frame_images: bool = False,
) -> dict:
    """Recognize VFE only from a tracked, genuinely white opening star.

    The star silhouette and white pixel dominance establish the opening
    reference. A later blue/green phase must belong to that same tracked star;
    red/blue-only late starts are intentionally rejected.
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
        "late_start": False,
        "background_stayed_blue_during_star_flicker": False,
        "background_followed_star": False,
        "background_phase_started_after_star": False,
        "final_green_star": False,
        "final_green_background": False,
        "template_score": 0.0,
        "star_box": None,
        "white_reference_white_ratio": 0.0,
        "white_reference_neutral_ratio": 0.0,
        "growth_confirmed": False,
    }
    if not isinstance(frames, (list, tuple)) or len(frames) < 8:
        return result

    from tools.chromatic_detection import (
        _make_star_mask,
        _match_star,
    )

    templates = (
        _load_vfe_star_templates()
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

    # Reuse the actual white opening-star crop when a previous live check
    # already saved it. This is the per-roll reference image, not a global
    # generic star template.
    opening_white_reference = None
    if isinstance(white_reference, dict):
        reference_crop = white_reference.get("crop")
        reference_mask = white_reference.get("mask")
        try:
            reference_elapsed = float(
                white_reference.get("elapsed_seconds", 0.0)
            )
            reference_box = tuple(
                int(value) for value in white_reference.get("box", ())
            )
            reference_rgb = [
                float(value) for value in white_reference.get("rgb", ())
            ]
        except (TypeError, ValueError):
            reference_crop = None
            reference_mask = None
            reference_box = ()
            reference_rgb = []
            reference_elapsed = 0.0

        if (
            isinstance(reference_crop, np.ndarray)
            and reference_crop.size
            and isinstance(reference_mask, np.ndarray)
            and reference_mask.size
            and len(reference_box) == 4
            and len(reference_rgb) == 3
        ):
            reference_mask = np.asarray(reference_mask, dtype=bool)
            white_metrics = _measure_white_star(
                reference_crop, reference_mask
            )
            if white_metrics["is_white"]:
                reference_gray = (
                    cv2.cvtColor(
                        reference_crop[:, :, :3], cv2.COLOR_RGB2GRAY
                    )
                    if reference_crop.ndim == 3
                    else reference_crop.copy()
                )
                if reference_mask.shape != reference_gray.shape[:2]:
                    reference_mask = cv2.resize(
                        reference_mask.astype(np.uint8),
                        (reference_gray.shape[1], reference_gray.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    ) > 0
                opening_white_reference = {
                    "crop": reference_crop.copy(),
                    "mask": reference_mask.copy(),
                    "box": reference_box,
                    "rgb": [
                        float(value)
                        for value in white_metrics["median_rgb"]
                    ],
                    "elapsed_seconds": reference_elapsed,
                    "white_metrics": white_metrics,
                }
                prepared = [
                    ("white-reference", reference_gray, reference_mask)
                ]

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

        frame_elapsed = (
            float(frame_timestamps_seconds[frame_index])
            if frame_timestamps_seconds is not None
            and frame_index < len(frame_timestamps_seconds)
            else frame_index * max(0.001, float(sample_interval_seconds))
        )
        if (
            opening_white_reference is not None
            and frame_elapsed < float(
                opening_white_reference["elapsed_seconds"]
            ) - 0.10
        ):
            continue

        # The white opening is short, so search every captured frame until
        # its 1.8s window closes. Once locked, refresh the full-frame location
        # only occasionally while color sampling continues on every frame.
        if (
            tracked_box is None
            and opening_white_reference is None
            and frame_elapsed > 1.8
        ):
            continue

        best = None
        should_relocate = (
            tracked_box is None or frame_index % 12 == 0
        )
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
                elapsed = frame_elapsed
                if elapsed < 1.15:
                    phase_ratios = (
                        0.008, 0.012, 0.018, 0.025, 0.035, 0.045, 0.055, 0.075,
                        0.10, 0.14, 0.20, 0.28, 0.38, 0.52, 0.68, 0.82, 0.90, 0.96, 0.985,
                    )
                elif elapsed < 2.65:
                    phase_ratios = (
                        0.008, 0.012, 0.018, 0.025, 0.035, 0.045, 0.055, 0.06,
                        0.09, 0.12, 0.16, 0.22, 0.30, 0.40, 0.52, 0.66, 0.82, 0.90, 0.96, 0.985,
                    )
                else:
                    phase_ratios = (
                        0.008, 0.012, 0.018, 0.025, 0.035, 0.05, 0.07, 0.09, 0.10,
                        0.14, 0.18, 0.24, 0.32, 0.42, 0.55, 0.68, 0.78, 0.88, 0.94,
                    )
                matches = _match_star(
                    frame,
                    crop,
                    search_full_frame=True,
                    target_height_ratios=phase_ratios,
                    return_all_candidates=True,
                ) or []
                matches.sort(key=lambda item: item[0], reverse=True)

                compatible = []
                for match_score, match_box in matches:
                    if not _is_growth_compatible(
                        match_box,
                        tracked_box,
                        keep_largest=elapsed >= 2.65,
                    ):
                        continue
                    # Validate the first lock as a real star silhouette.
                    # During approach, also validate larger re-matches before
                    # allowing a new scale to replace the previous star box.
                    if tracked_box is None or (
                        elapsed >= 2.65
                        and match_box[2] > tracked_box[2]
                        and match_box[3] > tracked_box[3]
                    ):
                        silhouette = _star_silhouette_check(
                            frame, match_box, crop
                        )
                        if not silhouette["valid"]:
                            continue
                    compatible.append((
                        float(match_score), match_box, name, mask, crop
                    ))

                if not compatible:
                    continue
                if elapsed >= 2.65 and tracked_box is not None:
                    # Correlation often prefers the bright inner core even
                    # after the whole star has expanded. Keep near-best
                    # correlations, then choose the largest valid silhouette
                    # so the tracking box follows the approaching star.
                    top_score = max(item[0] for item in compatible)
                    near_best = [
                        item for item in compatible
                        if item[0] >= max(0.34, top_score - 0.16)
                    ]
                    candidate = max(
                        near_best,
                        key=lambda item: (
                            int(item[1][2]) * int(item[1][3]),
                            item[0],
                        ),
                    )
                else:
                    candidate = max(compatible, key=lambda item: item[0])
                if best is None or candidate[0] > best[0]:
                    best = candidate

        frame_height, frame_width = frame.shape[:2]
        accepted_match = None
        if best is not None:
            score, box, name, mask, crop = best
            if tracked_core_offset is not None:
                center = (
                    box[0] + box[2] * (0.5 + tracked_core_offset[0]),
                    box[1] + box[3] * (0.5 + tracked_core_offset[1]),
                )
            else:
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
                        32.0,
                        min(frame_width, frame_height) * 0.34,
                    )
                    if distance <= allowed_drift:
                        accepted_match = (score, box, name, mask, crop)

        # Do not lock onto a random sparkle at reveal start. The first tracked
        # object must contain bright neutral pixels; its actual crop and mask
        # are saved and used as the shape reference for the rest of this roll.
        if (
            accepted_match is not None
            and tracked_box is None
            and opening_white_reference is None
        ):
            score, box, name, mask, crop = accepted_match
            bx, by, bw, bh = (int(value) for value in box)
            if frame_elapsed > 1.8:
                accepted_match = None
            else:
                snapshot = frame[by:by + bh, bx:bx + bw, :3].copy()
                snapshot_mask = cv2.resize(
                    mask.astype(np.uint8),
                    (bw, bh),
                    interpolation=cv2.INTER_NEAREST,
                ) > 0
                white_metrics = _measure_white_star(
                    snapshot, snapshot_mask
                )
                snapshot_hsv = cv2.cvtColor(
                    snapshot, cv2.COLOR_RGB2HSV
                )
                visible_snapshot = (
                    snapshot_mask & (snapshot_hsv[:, :, 2] >= 100)
                )
                if int(np.count_nonzero(visible_snapshot)) >= 30:
                    anchor_rgb = np.median(
                        snapshot[visible_snapshot].astype(np.float32),
                        axis=0,
                    )
                else:
                    anchor_rgb = np.median(
                        snapshot[snapshot_mask].astype(np.float32),
                        axis=0,
                    )
                anchor_label = _classify_vfe_star_color(anchor_rgb)
                # VFE cannot be armed by a colored star; its opening anchor
                # must be a genuinely white star silhouette.
                if anchor_label == "white":
                    # A white-looking median alone is not enough: a tiny
                    # white glint on a blue star must not arm the white path.
                    if not white_metrics["is_white"]:
                        accepted_match = None
                    else:
                        reference_gray = cv2.cvtColor(
                            snapshot, cv2.COLOR_RGB2GRAY
                        )
                        reference_mask = snapshot_mask.copy()
                        opening_white_reference = {
                            "crop": snapshot,
                            "mask": reference_mask,
                            "box": tuple(int(value) for value in box),
                            "rgb": [
                                float(value)
                                for value in white_metrics["median_rgb"]
                            ],
                            "elapsed_seconds": float(frame_elapsed),
                            "white_metrics": white_metrics,
                        }
                        prepared[:] = [(
                            "white-reference",
                            reference_gray,
                            reference_mask,
                        )]
                        accepted_match = (
                            score,
                            box,
                            "white-reference",
                            reference_mask,
                            reference_gray,
                        )
                else:
                    # A red/blue star is not sufficient evidence for VFE.
                    # Only a verified neutral-white star may arm this detector.
                    accepted_match = None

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
            # 98.5th-percentile pixels are too sparse on a tiny opening
            # star and can let one bright speck pull the anchor sideways.
            # Use a broader bright core and its median coordinate instead.
            core_cutoff = float(np.percentile(template_luminance, 95.0))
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
                            float(np.median(core_x) / max(1.0, width) - 0.5),
                            float(np.median(core_y) / max(1.0, height) - 0.5),
                        )

        if tracked_core_offset is not None:
            offset_x, offset_y = tracked_core_offset
            x = int(round(x + offset_x * width))
            y = int(round(y + offset_y * height))
            x = max(0, min(frame_width - width, x))
            y = max(0, min(frame_height - height, y))
            patch = frame[y:y + height, x:x + width, :3]
            # The match box can be deliberately larger than the bright core.
            # Track the same offset-adjusted point used for color sampling,
            # not the geometric center of the empty template padding.
            tracked_center = (
                float(x) + width / 2.0,
                float(y) + height / 2.0,
            )

        # The opening phase is white only when white dominates the complete
        # star silhouette. Never classify a tiny white highlight as a white
        # star; that is how RGB auras can otherwise arm the VFE path.
        star_hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
        white_metrics = _measure_white_star(patch, resized_mask)
        if frame_elapsed <= 1.8 and white_metrics["is_white"]:
            opening_white_pixels = (
                resized_mask
                & (star_hsv[:, :, 1] <= 90)
                & (star_hsv[:, :, 2] >= 182)
            )
            star_pixels = patch[opening_white_pixels].astype(np.float32)
        else:
            # After the opening phase, sample saturated pixels across the star
            # silhouette, including its rays, where VFE's blue/green changes
            # may be more visible than in the center.
            chromatic_star_mask = (
                resized_mask
                & (star_hsv[:, :, 1] >= 42)
                & (star_hsv[:, :, 2] >= 20)
            )
            if int(np.count_nonzero(chromatic_star_mask)) >= 12:
                star_pixels = patch[chromatic_star_mask].astype(np.float32)
            else:
                # Fall back to the compact center for dim/low-saturation phases.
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

        background_label = _classify_virtual_fatal_color(
            background_rgb, allow_dark=True
        )
        observations.append({
            "frame": frame_index,
            "elapsed_seconds": float(frame_elapsed),
            "center": tracked_center,
            "score": float(tracked_score),
            "template": str(name),
            "star_label": _classify_vfe_star_color(star_rgb),
            "background_label": background_label,
            "star_rgb": [int(round(value)) for value in star_rgb],
            "background_rgb": [
                int(round(value)) for value in background_rgb
            ],
            "box": [int(value) for value in box],
            "background_box": [
                int(x0), int(y0), int(x1 - x0), int(y1 - y0)
            ],
            "mask_pixels": int(np.count_nonzero(resized_mask)),
            "sample_pixels": int(star_pixels.shape[0]),
            "white_ratio": float(white_metrics.get("white_ratio", 0.0)),
            "white_visible_ratio": float(
                white_metrics.get("white_visible_ratio", 0.0)
            ),
            "median_saturation": float(
                white_metrics.get("median_saturation", 0.0)
            ),
            "median_value": float(white_metrics.get("median_value", 0.0)),
        })

    def attach_debug_frames(source_observations):
        """Attach a small set of annotated real frames for the debugger UI."""
        if not include_frame_images:
            return
        valid_frames = [
            (index, frame)
            for index, frame in enumerate(frames)
            if (
                isinstance(frame, np.ndarray)
                and frame.size
                and frame.ndim == 3
                and frame.shape[2] >= 3
            )
        ]
        if not valid_frames:
            result["debug_frames"] = []
            return

        count = min(28, len(valid_frames))
        selected_positions = np.linspace(
            0, len(valid_frames) - 1, num=count, dtype=int
        )
        selected_indices = {
            valid_frames[int(position)][0]
            for position in selected_positions
        }
        by_frame = {
            int(item["frame"]): item
            for item in source_observations
            if isinstance(item, dict) and "frame" in item
        }
        snapshots = []
        for frame_index, frame in valid_frames:
            if frame_index not in selected_indices:
                continue
            annotated = frame[:, :, :3].copy()
            observation = by_frame.get(frame_index)
            entry = {
                "frame_index": int(frame_index),
                "elapsed_seconds": (
                    float(frame_timestamps_seconds[frame_index])
                    if frame_timestamps_seconds is not None
                    and frame_index < len(frame_timestamps_seconds)
                    else float(frame_index) * max(
                        0.001, float(sample_interval_seconds)
                    )
                ),
                "image": annotated,
                "matched": observation is not None,
            }
            if observation is not None:
                x, y, width, height = (
                    int(value) for value in observation["box"]
                )
                cv2.rectangle(
                    annotated,
                    (x, y),
                    (x + width, y + height),
                    (40, 238, 145),
                    2,
                )
                background_box = observation.get("background_box")
                if background_box and len(background_box) == 4:
                    bx, by, bw, bh = (
                        int(value) for value in background_box
                    )
                    cv2.rectangle(
                        annotated,
                        (bx, by),
                        (bx + bw, by + bh),
                        (255, 190, 55),
                        1,
                    )
                center = observation.get("center")
                if isinstance(center, (tuple, list)) and len(center) == 2:
                    cv2.circle(
                        annotated,
                        (int(round(center[0])), int(round(center[1]))),
                        3,
                        (255, 255, 255),
                        -1,
                    )
                label = (
                    f'{observation.get("star_label") or "other"} '
                    f'RGB {observation.get("star_rgb")} '
                    f'{float(observation.get("score") or 0.0):.2f}'
                )
                cv2.putText(
                    annotated,
                    f'{entry["elapsed_seconds"]:.2f}s  {label}',
                    (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                crop = frame[
                    max(0, y):min(frame.shape[0], y + height),
                    max(0, x):min(frame.shape[1], x + width),
                    :3,
                ]
                entry.update({
                    key: value
                    for key, value in observation.items()
                    if key not in ("center", "frame")
                })
                entry["star_crop"] = crop.copy() if crop.size else None
            else:
                cv2.putText(
                    annotated,
                    f'{entry["elapsed_seconds"]:.2f}s  no valid star match',
                    (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
            entry["image"] = annotated
            snapshots.append(entry)
        result["debug_frames"] = snapshots
        result["debug_frame_count"] = len(snapshots)

    result["template_score"] = best_template_score
    result["samples"] = len(observations)
    if opening_white_reference is not None:
        white_metrics = opening_white_reference.get("white_metrics", {})
        result["white_reference_white_ratio"] = float(
            white_metrics.get("white_ratio", 0.0)
        )
        result["white_reference_neutral_ratio"] = float(
            white_metrics.get("white_visible_ratio", 0.0)
        )
    # The opening white star may only be visible for a few samples before
    # it blends into the dark reveal. One confirmed initial track is enough
    # to arm the timed white-to-green verification.
    result["_white_reference"] = opening_white_reference
    if len(observations) < 2:
        result["reason"] = (
            f"opening star was sampled in only {len(observations)} frames"
        )
        if opening_white_reference is not None:
            result["white_reference_saved"] = True
            result["white_reference_rgb"] = [
                int(round(value))
                for value in opening_white_reference["rgb"]
            ]
            result["white_reference_box"] = list(
                opening_white_reference["box"]
            )
            result["white_reference_elapsed_seconds"] = float(
                opening_white_reference["elapsed_seconds"]
            )
        attach_debug_frames(observations)
        return result

    centers = np.asarray(
        [item["center"] for item in observations],
        dtype=np.float32,
    )
    first_frame = next(
        item for item in frames
        if isinstance(item, np.ndarray) and item.ndim >= 2 and item.size
    )
    frame_height, frame_width = first_frame.shape[:2]
    # The reveal star may travel while growing. A global median rejects that
    # valid motion, so validate continuity between successive tracked samples
    # instead. The matcher already restricts each reacquisition around the
    # previous core; this catches abrupt jumps to unrelated background stars.
    location_limit = max(24.0, min(frame_width, frame_height) * 0.18)
    stable = []
    previous_center = None
    pending_item = None
    pending_center = None
    for item, center in zip(observations, centers):
        if previous_center is None:
            stable.append(item)
            previous_center = center
            continue

        distance_from_track = float(
            np.linalg.norm(center - previous_center)
        )
        if distance_from_track <= location_limit:
            # If a one-frame jump was followed by the old position again,
            # discard that pending outlier and keep the established track.
            stable.append(item)
            previous_center = center
            pending_item = None
            pending_center = None
            continue

        if (
            pending_center is not None
            and float(np.linalg.norm(center - pending_center)) <= location_limit
        ):
            # A new position that persists for consecutive samples is a real
            # reacquisition, not a one-frame sparkle. Accept both samples and
            # continue tracking from the new location.
            stable.extend((pending_item, item))
            previous_center = center
            pending_item = None
            pending_center = None
        else:
            pending_item = item
            pending_center = center

    result["position_tolerance_px"] = float(location_limit)
    result["position_trace"] = [
        {
            "frame": int(item["frame"]),
            "elapsed_seconds": round(float(item["elapsed_seconds"]), 3),
            "center": [
                round(float(value), 2) for value in item["center"]
            ],
            "box": [int(value) for value in item["box"]],
        }
        for item in observations[:64]
    ]
    if len(stable) < max(2, int(np.ceil(len(observations) * 0.70))):
        result["reason"] = (
            "star track jumped too far between successive samples "
            f"({len(stable)}/{len(observations)} continuous)"
        )
        attach_debug_frames(observations)
        return result
    stable_centers = np.asarray(
        [item["center"] for item in stable],
        dtype=np.float32,
    )
    median_center = np.median(stable_centers, axis=0)

    sample_interval = max(0.001, float(sample_interval_seconds))
    for item in stable:
        frame_index = int(item["frame"])
        item["elapsed_seconds"] = (
            float(frame_timestamps_seconds[frame_index])
            if frame_timestamps_seconds is not None
            and frame_index < len(frame_timestamps_seconds)
            else float(frame_index) * sample_interval
        )

    star_labels = [item["star_label"] for item in stable]
    background_labels = [item["background_label"] for item in stable]

    # VFE must begin with an actual tracked white star. Red/blue-only
    # late-start guesses are deliberately not accepted as an alternative.
    if opening_white_reference is not None:
        reference_elapsed = float(
            opening_white_reference["elapsed_seconds"]
        )
        baseline_label = "white"
        baseline_rgb = np.asarray(
            opening_white_reference["rgb"], dtype=np.float32
        )
        baseline_box = opening_white_reference["box"]
        late_start = False
    else:
        reference_elapsed = 0.0
        baseline_label = None
        baseline_rgb = None
        baseline_box = None
        late_start = False

    opening_samples = [
        item for item in stable
        if 0.0 <= item["elapsed_seconds"] - reference_elapsed <= 3.8
    ]
    white_samples = [
        item for item in opening_samples
        if item["star_label"] == "white"
    ]
    white_start = (
        baseline_label == "white"
        or bool(white_samples)
    )
    candidate = white_start or late_start

    # The white star is the identity anchor. Once that same tracked star
    # turns blue or green from about 7 seconds onward, VFE can be confirmed;
    # green is not mandatory because slow screenshot processing may still
    # show blue at the end of the capture window.
    if late_start:
        target_start = max(reference_elapsed + 2.0, 5.5)
    else:
        target_start = max(reference_elapsed + 4.25, 7.0)
    target_window = [
        item for item in stable
        if target_start <= item["elapsed_seconds"] <= 13.2
    ]
    target_color_samples = [
        item for item in target_window
        if item["star_label"] in ("green", "blue", "red", "white")
    ]
    green_samples = [
        item for item in target_window
        if item["star_label"] == "green"
    ]
    blue_samples = [
        item for item in target_window
        if item["star_label"] == "blue"
    ]
    final_color_samples = [
        item for item in target_window
        if item["star_label"] in ("green", "blue")
    ]
    final_color_ratio = (
        len(final_color_samples) / len(target_color_samples)
        if target_color_samples else 0.0
    )

    final_rgb = (
        np.median(
            np.asarray(
                [item["star_rgb"] for item in final_color_samples],
                dtype=np.float32,
            ),
            axis=0,
        )
        if final_color_samples else None
    )
    baseline_to_final_shift = (
        float(np.linalg.norm(final_rgb - baseline_rgb))
        if baseline_rgb is not None and final_rgb is not None
        else 0.0
    )

    # For a late red/blue anchor, growth is essential: Chromatic can use the
    # same RGB hues, but its reveal star does not advance toward the screen.
    baseline_candidates = [
        item for item in stable
        if reference_elapsed <= item["elapsed_seconds"] <= reference_elapsed + 0.75
    ]
    base_size = (
        max(
            baseline_candidates,
            key=lambda item: float(item["box"][2]) * float(item["box"][3]),
        )["box"]
        if baseline_candidates else baseline_box
    )
    target_boxes = [
        item["box"] for item in final_color_samples
        if isinstance(item.get("box"), (tuple, list))
        and len(item["box"]) == 4
    ]
    if (
        isinstance(base_size, (tuple, list))
        and len(base_size) == 4
        and target_boxes
    ):
        base_width = max(1.0, float(base_size[2]))
        base_height = max(1.0, float(base_size[3]))
        largest_width = max(float(box[2]) for box in target_boxes)
        largest_height = max(float(box[3]) for box in target_boxes)
        width_growth = largest_width / base_width
        height_growth = largest_height / base_height
        size_growth_ratio = min(width_growth, height_growth)
    else:
        width_growth = 1.0
        height_growth = 1.0
        size_growth_ratio = 1.0
    growth_confirmed = (
        size_growth_ratio >= 1.28
        and width_growth >= 1.20
        and height_growth >= 1.20
    )

    # The recorded VFE animation has a second strong signature even when
    # template matching only follows its small bright core: an early red/blue
    # flicker, then a sustained green hold as the star approaches, and finally
    # blue again. This ordered progression is an alternative to box growth;
    # a simple static-size RGB sweep still cannot pass on color presence alone.
    pre_approach_window = [
        item for item in stable
        if reference_elapsed
        <= item["elapsed_seconds"]
        <= reference_elapsed + 1.35
    ]
    star_pre_red_blue = [
        item["star_label"] for item in pre_approach_window
        if item["star_label"] in ("red", "blue")
    ]
    background_pre_red_blue = [
        item["background_label"] for item in pre_approach_window
        if item["background_label"] in ("red", "blue")
    ]
    star_pre_switches, star_pre_sequence = _sequence_switches(
        star_pre_red_blue, {"red", "blue"}
    )
    background_pre_switches, background_pre_sequence = _sequence_switches(
        background_pre_red_blue, {"red", "blue"}
    )

    def longest_label_hold(items, field, expected):
        longest = 0.0
        run_start = None
        run_last = None
        for sample in items:
            sample_time = float(sample["elapsed_seconds"])
            if sample[field] == expected:
                if run_last is None or sample_time - run_last > 0.18:
                    if run_start is not None and run_last is not None:
                        longest = max(longest, run_last - run_start)
                    run_start = sample_time
                run_last = sample_time
            elif run_start is not None:
                longest = max(longest, run_last - run_start)
                run_start = None
                run_last = None
        if run_start is not None and run_last is not None:
            longest = max(longest, run_last - run_start)
        return longest

    star_green_hold = longest_label_hold(
        target_window, "star_label", "green"
    )
    background_green_hold = longest_label_hold(
        target_window, "background_label", "green"
    )
    star_ordered_sequence = (
        star_pre_switches >= 2
        and len(set(star_pre_sequence)) == 2
        and star_green_hold >= 1.0
    )
    background_ordered_sequence = (
        background_pre_switches >= 2
        and len(set(background_pre_sequence)) == 2
        and background_green_hold >= 1.0
    )
    # The tracked box can shrink to the bright core while the real star/glow
    # extends beyond it. In that case the immediately surrounding pixels
    # retain the same cutscene color pulses. Accept that corroborating ring
    # only when it independently carries the full early-flicker + green-hold
    # sequence; a generic blue/green RGB cycle is still insufficient.
    ordered_late_sequence = (
        late_start
        and (star_ordered_sequence or background_ordered_sequence)
    )
    pre_red_blue_switches = max(
        star_pre_switches, background_pre_switches
    )
    longest_green_hold = max(
        star_green_hold, background_green_hold
    )

    if late_start:
        final_color_at_target = (
            len(final_color_samples) >= 2
            and final_color_ratio >= 0.45
            and (growth_confirmed or ordered_late_sequence)
        )
    else:
        final_color_at_target = (
            len(final_color_samples) >= 2
            and final_color_ratio >= 0.45
            and baseline_to_final_shift >= 60.0
        )
    detected = candidate and final_color_at_target and len(stable) >= 8

    red_blue_sequence = [
        label for label in star_labels if label in ("red", "blue")
    ]
    star_red_blue_switches, _ = _sequence_switches(
        red_blue_sequence, {"red", "blue"}
    )
    red_green_sequence = [
        label for label in star_labels if label in ("red", "green")
    ]
    star_red_green_switches, _ = _sequence_switches(
        red_green_sequence, {"red", "green"}
    )
    result.update({
        "detected": bool(detected),
        "candidate": bool(candidate),
        "thresholds": {
            "minimum_template_score": 0.34,
            "minimum_stable_samples": 8,
            "initial_white_star_max_seconds": 1.8,
            "target_window_start_seconds": round(float(target_start), 2),
            "target_window_end_seconds": 13.2,
            "minimum_blue_or_green_samples": 2,
            "minimum_late_color_ratio": 0.45,
            "minimum_late_growth_ratio": 1.28,
            "minimum_width_height_growth_ratio": 1.20,
            "minimum_early_red_blue_switches": 2,
            "minimum_green_hold_seconds": 1.0,
            "white_to_later_color_shift": 60.0,
            "star_rgb_chromaticity_tolerance": 45.0,
        },
        "reason": (
            "VFE red/blue flicker followed by a green hold confirmed"
            if detected and ordered_late_sequence else
            "Virtual: Fatal Error white-to-blue/green transition confirmed"
            if detected and not late_start else
            "VFE star growth with late blue/green phase confirmed"
            if detected else
            "Late red/blue VFE star found · waiting for green/blue approach growth"
            if late_start else
            "White opening star tracked · waiting for blue/green near 8 seconds"
            if candidate else
            "Initial VFE white/red/blue star anchor not confirmed"
        ),
        "white_start": bool(white_start),
        "late_start": bool(late_start),
        "baseline_color": baseline_label,
        "baseline_rgb": (
            [int(round(value)) for value in baseline_rgb]
            if baseline_rgb is not None else None
        ),
        "size_growth_ratio": float(size_growth_ratio),
        "width_growth_ratio": float(width_growth),
        "height_growth_ratio": float(height_growth),
        "growth_confirmed": bool(growth_confirmed),
        "ordered_late_sequence": bool(ordered_late_sequence),
        "star_ordered_sequence": bool(star_ordered_sequence),
        "background_ordered_sequence": bool(background_ordered_sequence),
        "pre_red_blue_switches": int(pre_red_blue_switches),
        "star_pre_red_blue_switches": int(star_pre_switches),
        "background_pre_red_blue_switches": int(background_pre_switches),
        "green_hold_seconds": float(longest_green_hold),
        "star_green_hold_seconds": float(star_green_hold),
        "background_green_hold_seconds": float(background_green_hold),
        "final_color_at_target": bool(final_color_at_target),
        "white_reference_saved": bool(opening_white_reference is not None),
        "white_reference_rgb": (
            [int(round(value)) for value in opening_white_reference["rgb"]]
            if opening_white_reference is not None else None
        ),
        "white_reference_box": (
            list(opening_white_reference["box"])
            if opening_white_reference is not None else None
        ),
        "white_reference_elapsed_seconds": (
            float(opening_white_reference["elapsed_seconds"])
            if opening_white_reference is not None else None
        ),
        "_white_reference": opening_white_reference,
        "final_green_star": bool(len(green_samples) >= 2 and final_color_at_target),
        "green_at_target": bool(len(green_samples) >= 2 and final_color_at_target),
        "blue_at_target": bool(len(blue_samples) >= 2 and final_color_at_target),
        "green_window_samples": len(green_samples),
        "blue_window_samples": len(blue_samples),
        "green_window_ratio": float(final_color_ratio),
        "white_to_green_rgb_shift": float(baseline_to_final_shift),
        "star_red_blue_switches": int(star_red_blue_switches),
        "star_red_green_switches": int(star_red_green_switches),
        "background_followed_star": False,
        "background_follow_ratio": 0.0,
        "background_phase_started_after_star": bool(final_color_at_target),
        "final_green_background": False,
        "stable_frames": len(stable),
        "votes": len(stable),
        "star_box": list(stable[-1]["box"]),
        "star_trace": [
            {
                "time_seconds": round(item["elapsed_seconds"], 3),
                "color": item["star_label"] or "other",
                "rgb": item["star_rgb"],
            }
            for item in stable
        ],
        "background_trace": [
            {
                "time_seconds": round(item["elapsed_seconds"], 3),
                "color": item["background_label"] or "other",
                "rgb": item["background_rgb"],
            }
            for item in stable
        ],
        "confidence": 0.98 if detected else 0.72 if candidate else 0.0,
    })
    attach_debug_frames(stable)
    return result


def choose_reveal_detection(
    chromatic: dict,
    virtual_fatal: dict,
    final_check: bool = False,
) -> str:
    """Resolve overlapping temporal signatures from the same reveal.

    A saved white-star reference followed by blue/green is the specific VFE
    signature, so it wins over a generic multi-color cycle. Otherwise a
    confirmed Chromatic animation takes priority. Early VFE candidates defer
    the decision until the later phase has been captured.
    """
    if virtual_fatal.get("detected"):
        return "virtual_fatal_error"
    if virtual_fatal.get("candidate") and not final_check:
        return "virtual_fatal_error_candidate"
    if chromatic.get("detected"):
        return "chromatic"
    if chromatic.get("chromatic_candidate"):
        return "chromatic_candidate"
    return "none"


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
