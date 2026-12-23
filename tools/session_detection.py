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
    # In many reveal cutscenes the game world remains visually similar while
    # the HUD disappears and a relatively small central effect appears. The
    # old 10–14% whole-screen thresholds could miss that transition entirely.
    # Require changes in both the HUD perimeter and center so center-only
    # gameplay animations still cannot arm a full-frame reference capture.
    hud_removal_transition = (
        changed_ratio >= 0.025
        and hud_changed_ratio >= 0.045
        and center_changed_ratio >= 0.012
        and mean_difference >= 4.0
    )
    detected = (
        broad_transition or overlay_transition or hud_removal_transition
    )

    return {
        "detected": detected,
        "changed_ratio": changed_ratio,
        "hud_changed_ratio": hud_changed_ratio,
        "center_changed_ratio": center_changed_ratio,
        "mean_difference": mean_difference,
    }


def should_start_nonstar_reveal_capture(
    transition_hits: int,
    roll_button_was_seen: bool,
    roll_button_matched: bool,
    previous_roll_misses: int,
    cutscene_obscured_hits: int = 0,
) -> bool:
    """Start no-star capture after a confirmed Roll disappearance and reveal evidence.

    Either repeated scene-change evidence against the stable gameplay frame or
    repeated backdrop obscuration can confirm a non-star reveal. Requiring the
    Roll UI to have been seen and then missed keeps ordinary scene changes from
    starting captures by themselves.
    """
    try:
        transitions = max(0, int(transition_hits))
        misses = max(0, int(previous_roll_misses))
        obscured_hits = max(0, int(cutscene_obscured_hits))
    except (TypeError, ValueError, OverflowError):
        return False

    reveal_evidence = transitions >= 2 or obscured_hits >= 2
    return bool(
        reveal_evidence
        and roll_button_was_seen
        and not roll_button_matched
        and misses >= 1
    )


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

def should_rebase_star_scan_baseline(
    baseline_exists: bool,
    transition_seen: bool,
    center_candidate_seen: bool,
    hold_started_at: float | None,
    baseline_updated_at: float | None,
    now: float,
    max_stable_age_seconds: float = 8.0,
) -> bool:
    """Keep a stable gameplay anchor long enough to detect gradual reveals.

    While there is no active candidate, do not replace a fresh baseline on
    every poll: doing so makes gradual HUD fades invisible. Rebase after the
    stable window expires. If a transition/candidate was active, preserve the
    existing hold/re-arm behavior from should_refresh_star_scan_baseline().
    """
    if not baseline_exists:
        return True

    if transition_seen or center_candidate_seen or hold_started_at is not None:
        return should_refresh_star_scan_baseline(
            transition_seen=transition_seen,
            center_candidate_seen=center_candidate_seen,
            hold_started_at=hold_started_at,
            now=now,
            max_hold_seconds=max_stable_age_seconds,
        )

    if baseline_updated_at is None:
        return True
    try:
        age = float(now) - float(baseline_updated_at)
        maximum_age = max(0.0, float(max_stable_age_seconds))
    except (TypeError, ValueError, OverflowError):
        return True
    return age >= maximum_age


def should_stop_aura_reveal_capture(
    elapsed_seconds: float,
    captured_frames: int,
    consecutive_clear_frames: int,
    minimum_elapsed_seconds: float = 0.35,
    minimum_captured_frames: int = 4,
    required_clear_frames: int = 2,
) -> bool:
    """Stop sampling shortly after the reveal backdrop/HUD returns.

    Callers increment consecutive_clear_frames only after at least one
    obscured reveal frame has been captured. A few consecutive clear frames
    tolerate brief transition flashes without appending normal gameplay to
    the recognition batch.
    """
    try:
        elapsed = float(elapsed_seconds)
        captured = max(0, int(captured_frames))
        clear = max(0, int(consecutive_clear_frames))
        minimum_elapsed = max(0.0, float(minimum_elapsed_seconds))
        minimum_frames = max(0, int(minimum_captured_frames))
        required_clear = max(1, int(required_clear_frames))
    except (TypeError, ValueError, OverflowError):
        return False

    return bool(
        elapsed >= minimum_elapsed
        and captured >= minimum_frames
        and clear >= required_clear
    )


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
    """Detect the centered reveal star using brightness and per-pixel color contrast.

    The December 19 workflow deliberately samples the fixed center and validates
    it against the cutscene backdrop/scene transition. This version keeps that
    behavior but also recognizes stars whose pixels contain multiple hues or a
    dark-to-bright color gradient instead of one dominant color.
    """
    result = {
        "detected": False,
        "reason": "No usable color frame",
        "rgb": None,
        "hsv": None,
        "coverage": 0.0,
        "contrast": 0.0,
        "color_contrast": 0.0,
        "rgb_spread": 0.0,
        "hue_span": 0.0,
        "hue_bins": 0,
        "gradient_detected": False,
        "visible_pixels": 0,
        "box": None,
    }
    if (
        not isinstance(frame_rgb, np.ndarray)
        or frame_rgb.size == 0
        or frame_rgb.ndim != 3
        or frame_rgb.shape[2] < 3
    ):
        return result

    height, width = frame_rgb.shape[:2]
    minimum_side = min(height, width)
    if minimum_side < 24:
        result["reason"] = "Captured frame is too small"
        return result

    # Preserve the small Dec-19 center sample for tiny opening stars. The
    # bounded 49px maximum still follows the center as the star expands.
    side = min(49, max(7, int(round(minimum_side * 0.035))))
    half = side // 2
    center_x, center_y = width // 2, height // 2
    left = max(0, center_x - half)
    right = min(width, center_x + half + 1)
    top = max(0, center_y - half)
    bottom = min(height, center_y + half + 1)
    patch = np.ascontiguousarray(frame_rgb[top:bottom, left:right, :3])
    if patch.size == 0:
        return result

    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    saturation = hsv[:, :, 1].astype(np.float32)
    value = hsv[:, :, 2].astype(np.float32)

    # Use the outer screen border as the reveal backdrop reference. The
    # surrounding ring is avoided because the star can grow past the center
    # sample, and gradients may extend to its edge.
    band_x = max(2, int(round(width * 0.08)))
    band_y = max(2, int(round(height * 0.08)))
    background_pixels = np.concatenate((
        frame_rgb[:band_y, :, :3].reshape(-1, 3),
        frame_rgb[-band_y:, :, :3].reshape(-1, 3),
        frame_rgb[:, :band_x, :3].reshape(-1, 3),
        frame_rgb[:, -band_x:, :3].reshape(-1, 3),
    ), axis=0)
    background_pixels = np.ascontiguousarray(background_pixels)
    background_hsv = cv2.cvtColor(
        background_pixels.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV
    )
    background_value = float(np.median(background_hsv[:, :, 2]))

    # Compare each center pixel with the surrounding scene in perceptual Lab
    # space. This catches saturated/multi-hue star gradients even when their
    # median brightness is close to (or below) the backdrop brightness.
    patch_lab = cv2.cvtColor(patch, cv2.COLOR_RGB2LAB).astype(np.float32)
    background_lab = cv2.cvtColor(
        background_pixels.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB
    ).reshape(-1, 3).astype(np.float32)
    backdrop_lab = np.median(background_lab, axis=0)
    color_distance = np.linalg.norm(
        patch_lab - backdrop_lab.reshape(1, 1, 3), axis=2
    )

    # A bright backdrop must not make the whole center patch count as star.
    # Require a per-pixel lift over the outer scene for neutral/white pixels;
    # colored pixels can qualify through their Lab distance instead.
    luminance_visible = (
        (value >= 72.0) & (value >= background_value + 10.0)
    )
    saturated_visible = (
        (saturation >= 65.0)
        & (value >= 48.0)
        & (color_distance >= 12.0)
    )
    gradient_visible = (color_distance >= 18.0) & (value >= 42.0)
    visible = luminance_visible | saturated_visible | gradient_visible
    coverage = float(np.mean(visible))
    visible_count = int(np.count_nonzero(visible))
    result.update({
        "coverage": coverage,
        "visible_pixels": visible_count,
        "box": (left, top, right - left, bottom - top),
    })
    if visible_count < 20:
        result["reason"] = "Center patch has too few visible pixels for a star"
        return result

    selected_hsv = hsv[visible]
    selected_rgb = patch[visible].astype(np.float32)
    selected_distance = color_distance[visible]
    center_value = float(np.median(selected_hsv[:, 2]))
    luma_contrast = center_value - background_value
    median_color_contrast = float(np.median(selected_distance))

    center_hsv = [
        int(round(float(value)))
        for value in np.median(selected_hsv.astype(np.float32), axis=0)
    ]
    center_rgb = [
        int(round(float(value)))
        for value in np.median(selected_rgb, axis=0)
    ]

    rgb_low = np.percentile(selected_rgb, 10, axis=0)
    rgb_high = np.percentile(selected_rgb, 90, axis=0)
    rgb_spread = float(np.linalg.norm(rgb_high - rgb_low))

    saturated_hues = selected_hsv[:, 0][selected_hsv[:, 1] >= 35]
    hue_span = 0.0
    hue_bins = 0
    if saturated_hues.size:
        hues = np.sort(saturated_hues.astype(np.float32))
        circular_gaps = np.diff(np.concatenate((
            hues, np.asarray([hues[0] + 180.0], dtype=np.float32)
        )))
        hue_span = max(0.0, 180.0 - float(np.max(circular_gaps)))
        hue_bins = int(np.unique(np.floor(hues / 12.0)).size)

    gradient_detected = bool(
        median_color_contrast >= 18.0
        and (
            hue_span >= 8.0
            or hue_bins >= 2
            or rgb_spread >= 24.0
        )
    )
    median_saturation = float(np.median(selected_hsv[:, 1]))
    luminance_signal = (
        center_value >= 72.0
        and luma_contrast >= 14.0
    )
    color_gradient_signal = (
        center_value >= 48.0
        and median_color_contrast >= 20.0
        and (
            gradient_detected
            or median_saturation >= 65.0
        )
    )
    detected = bool(
        coverage >= 0.035
        and (luminance_signal or color_gradient_signal)
    )

    result.update({
        "detected": detected,
        "reason": (
            "Center star color/gradient found"
            if detected else
            "Center color is not distinct enough from the backdrop"
        ),
        "rgb": center_rgb,
        "hsv": center_hsv,
        "coverage": coverage,
        "contrast": float(luma_contrast),
        "color_contrast": median_color_contrast,
        "rgb_spread": rgb_spread,
        "hue_span": float(hue_span),
        "hue_bins": hue_bins,
        "gradient_detected": gradient_detected,
        "visible_pixels": visible_count,
        "box": (left, top, right - left, bottom - top),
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
    """Load legacy anchors plus the isolated Sol silhouette for VFE tracking.

    The actual per-roll white crop replaces these after the first verified
    white frame, so extra startup templates only broaden initial acquisition.
    """
    from tools.chromatic_detection import (
        _default_template_path,
        _extract_star_crop,
        _load_chromatic_star_template,
        _load_sol_star_template,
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

    # The repository's VFE reference also contains an isolated eight-ray star.
    # Keep this as an additional acquisition template, not a replacement for
    # the legacy VFE anchors.
    sol = _load_sol_star_template()
    if sol is not None:
        templates.append(("Sol", sol))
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
    """Detect a complete known star silhouette without assuming a dark backdrop.

    The template match and measured radial silhouette are the identity gate.
    Background luminance/detail are returned only as diagnostics because aura
    cutscenes can be bright, colored, or visually busy.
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
        edges = cv2.Canny(frame, 55, 125)
        star_patch = frame[y:y + box_height, x:x + box_width]
        if background.size:
            dark_ratio = float(np.mean(background <= 80))
            background_mean = float(np.mean(background))
            background_std = float(np.std(background))
            background_edge_ratio = float(
                np.mean(edges[background_mask] > 0)
            )
            star_contrast = float(
                np.percentile(star_patch, 95)
                - np.percentile(background, 85)
            )
        else:
            # Very large approach frames can leave little background outside
            # the star's padded box. That is diagnostic, not a failed match.
            dark_ratio = 0.0
            background_mean = 0.0
            background_std = 0.0
            background_edge_ratio = 0.0
            star_contrast = 0.0
        candidate.update({
            "dark_ratio": dark_ratio,
            "background_mean": background_mean,
            "background_std": background_std,
            "background_edge_ratio": background_edge_ratio,
            "star_contrast": star_contrast,
        })

        # The VFE opening is a bright white star on a dark, star-speckled
        # backdrop. That backdrop can have more edges than the later smooth
        # blue phase, so give a genuinely bright, high-contrast star its own
        # carefully bounded path instead of waiting for the blue transition.
        white_star_brightness = float(np.percentile(star_patch, 92))
        white_star_bright_ratio = float(np.mean(star_patch >= 185.0))
        bright_white_star = (
            white_star_brightness >= 205.0
            and white_star_bright_ratio >= 0.12
            and float(shape_check["shape_similarity"]) >= 0.44
        )

        candidate["dark_backdrop"] = bool(
            dark_ratio >= 0.42
            and background_mean <= 112.0
            and background_edge_ratio <= 0.14
            and star_contrast >= 24.0
        )
        candidate["smooth_backdrop"] = bool(
            background_edge_ratio <= 0.085
            and background_std <= 48.0
        )
        candidate["white_star_brightness"] = white_star_brightness
        candidate["white_star_bright_ratio"] = white_star_bright_ratio

        # Once the exact template and complete silhouette pass, accept it.
        # Brightness and visual detail of the aura backdrop are irrelevant.
        candidate["detected"] = True
        candidate["reason"] = (
            "Star silhouette matched; background brightness/detail ignored"
        )
        rank = (
            float(score)
            + min(120.0, max(0.0, star_contrast)) / 800.0
            + shape_check["shape_similarity"] * 0.10
        )
        valid_candidates.append((rank, candidate))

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
        "clipped": False,
        "shape_similarity": 0.0,
        "shape_precision": 0.0,
        "shape_recall": 0.0,
        "radial_points": None,
        "contour_box": None,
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
    if x1 - x0 < 12 or y1 - y0 < 12:
        return result

    patch = frame_gray[y0:y1, x0:x1]
    if patch.ndim == 3:
        # Captured reveal frames are RGB, not BGR.
        patch = cv2.cvtColor(patch[:, :, :3], cv2.COLOR_RGB2GRAY)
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
    # A 3x3 close can erase the thin rays of a very small star. Keep the
    # raw threshold silhouette at tiny scales and only close larger patches.
    morphology_size = 3 if min(patch_h, patch_w) >= 18 else 1
    if morphology_size > 1:
        candidate_binary = cv2.morphologyEx(
            candidate_binary,
            cv2.MORPH_CLOSE,
            np.ones((morphology_size, morphology_size), dtype=np.uint8),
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
        # The asymmetric rays can shift the star core away from the crop
        # center. Permit that offset; the mask is translated to the measured
        # center below before comparing the actual silhouette.
        if offset > 0.38:
            continue
        area_ratio = area / patch_area
        area_penalty = abs(area_ratio - expected_area_ratio)
        candidates.append((offset * 3.0 + area_penalty, contour, center_x, center_y))

    if not candidates:
        return result

    _candidate_cost, contour, center_x, center_y = min(
        candidates, key=lambda item: item[0]
    )
    contour_x, contour_y, contour_width, contour_height = cv2.boundingRect(
        contour
    )
    result["contour_box"] = (
        int(x0 + contour_x),
        int(y0 + contour_y),
        int(contour_width),
        int(contour_height),
    )
    # A template box that cuts through even one of the long Sol rays must
    # never be accepted. Returning this flag lets the multi-peak matcher try
    # a larger scale at the same location instead of sampling a cropped star.
    edge_tolerance = max(1, int(round(min(patch_w, patch_h) * 0.012)))
    touches_edge = (
        contour_x <= edge_tolerance
        or contour_y <= edge_tolerance
        or contour_x + contour_width >= patch_w - edge_tolerance
        or contour_y + contour_height >= patch_h - edge_tolerance
    )
    if touches_edge:
        result["clipped"] = True
        return result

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
    # Compare shapes after aligning the expected-mask centroid with the
    # measured contour centroid. This handles both an offset live star and
    # any slight asymmetry in the supplied template crop.
    expected_moments = cv2.moments(expected.astype(np.uint8))
    if expected_moments["m00"] > 0:
        expected_center_x = expected_moments["m10"] / expected_moments["m00"]
        expected_center_y = expected_moments["m01"] / expected_moments["m00"]
    else:
        expected_center_x = target_size[0] / 2.0
        expected_center_y = target_size[1] / 2.0
    actual_center_x = center_x / max(1.0, patch_w) * target_size[0]
    actual_center_y = center_y / max(1.0, patch_h) * target_size[1]
    shift_x = int(round(actual_center_x - expected_center_x))
    shift_y = int(round(actual_center_y - expected_center_y))
    translation = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    expected = cv2.warpAffine(
        expected.astype(np.uint8),
        translation,
        target_size,
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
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
        "clipped": False,
        "shape_similarity": similarity,
        "contour_box": result["contour_box"],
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
        "red_window_samples": len([
            item for item in observations
            if (
                white_start_seconds is not None
                and white_start_seconds <= item["elapsed_seconds"]
                <= white_start_seconds + 9.75
                and item["color"] == "red"
            )
        ]),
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
        "best_candidate_score": 0.0,
        "best_candidate_box": None,
        "best_candidate_template": None,
        "star_box": None,
        "white_reference_white_ratio": 0.0,
        "white_reference_neutral_ratio": 0.0,
        "growth_confirmed": False,
        "ordered_late_sequence": False,
        "blue_window_samples": 0,
        "green_window_samples": 0,
        "red_window_samples": 0,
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
        initial_candidates = []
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
                if matches and matches[0][0] > float(
                    result.get("best_candidate_score") or 0.0
                ):
                    result["best_candidate_score"] = float(matches[0][0])
                    result["best_candidate_box"] = [
                        int(value) for value in matches[0][1]
                    ]
                    result["best_candidate_template"] = str(name)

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
                        # The real VFE opening has intense bloom/rays around
                        # the white eight-ray core. That can distort the
                        # thresholded contour even when the full template
                        # correlation is strong. Never accept a clipped box;
                        # for a non-clipped strong match, let the independent
                        # full-mask white-pixel check below make the final
                        # decision. Weak or clipped shape matches remain out.
                        if (
                            not silhouette["valid"]
                            and float(match_score) < 0.34
                        ):
                            continue
                    compatible.append((
                        float(match_score), match_box, name, mask, crop
                    ))

                if not compatible:
                    continue
                if tracked_box is None and opening_white_reference is None:
                    initial_candidates.extend(compatible)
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
                    # A weak late re-match can pass silhouette validation but
                    # still fall below the near-best floor. Keep the last
                    # verified track rather than calling max() on an empty set.
                    if not near_best:
                        continue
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
        if tracked_box is None and opening_white_reference is None:
            # The highest edge correlation can be a bright UI speck or only
            # part of the reveal. Try every candidate from every template and
            # let the full-mask white-pixel check select the real opening star.
            if frame_elapsed <= 1.8:
                seen_candidates = set()
                attempts = []
                ranked_initial = sorted(
                    initial_candidates,
                    key=lambda item: float(item[0]),
                    reverse=True,
                )
                for score, box, name, mask, crop in ranked_initial:
                    box_key = tuple(int(value) for value in box)
                    candidate_key = (str(name), box_key)
                    if candidate_key in seen_candidates:
                        continue
                    seen_candidates.add(candidate_key)
                    if float(score) < 0.34:
                        continue

                    bx, by, bw, bh = box_key
                    if (
                        bx < 0 or by < 0
                        or bx + bw > frame_width
                        or by + bh > frame_height
                        or bw < 12 or bh < 12
                    ):
                        continue

                    snapshot = frame[by:by + bh, bx:bx + bw, :3].copy()
                    if snapshot.size == 0:
                        continue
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
                    anchor_pixels = snapshot[
                        snapshot_mask
                        & (snapshot_hsv[:, :, 1] <= 90)
                        & (snapshot_hsv[:, :, 2] >= 182)
                    ]
                    if anchor_pixels.shape[0] >= 30:
                        anchor_rgb = np.median(
                            anchor_pixels.astype(np.float32), axis=0
                        )
                    elif int(np.count_nonzero(visible_snapshot)) >= 30:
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
                    attempts.append({
                        "score": float(score),
                        "template": str(name),
                        "box": list(box_key),
                        "anchor_label": anchor_label,
                        "anchor_rgb": [
                            int(round(float(value))) for value in anchor_rgb
                        ],
                        "white_ratio": float(white_metrics["white_ratio"]),
                        "white_visible_ratio": float(
                            white_metrics["white_visible_ratio"]
                        ),
                        "median_saturation": float(
                            white_metrics["median_saturation"]
                        ),
                        "median_value": float(white_metrics["median_value"]),
                        "is_white": bool(white_metrics["is_white"]),
                    })

                    # A colored aura with a small white glint must not arm VFE.
                    if (
                        anchor_label != "white"
                        or not white_metrics["is_white"]
                    ):
                        continue

                    reference_gray = cv2.cvtColor(
                        snapshot, cv2.COLOR_RGB2GRAY
                    )
                    reference_mask = snapshot_mask.copy()
                    opening_white_reference = {
                        "crop": snapshot,
                        "mask": reference_mask,
                        "box": box_key,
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
                        float(score),
                        box_key,
                        "white-reference",
                        reference_mask,
                        reference_gray,
                    )
                    break
                result["opening_candidate_attempts"] = attempts[:12]
        elif best is not None:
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
        # The reference recording changes from white into its late blue phase
        # around this point. The center-color verifier uses the same 5.5s
        # minimum delay; waiting until 7s loses valid blue-only captures.
        target_start = max(reference_elapsed + 4.25, 5.5)
    # Keep an early observation window for diagnostics so a partial capture
    # can report that the star has already turned blue, but do not confirm from
    # that early blue alone. The recorded reveal's decisive blue/green phase
    # begins around 7 seconds after the opening white anchor.
    observation_window = [
        item for item in stable
        if target_start <= item["elapsed_seconds"] <= 13.2
    ]
    confirmation_start = (
        target_start if late_start else max(target_start, reference_elapsed + 7.0)
    )
    target_window = [
        item for item in observation_window
        if confirmation_start <= item["elapsed_seconds"] <= 13.2
    ]
    target_color_samples = [
        item for item in target_window
        if item["star_label"] in ("green", "blue", "red", "white")
    ]
    green_samples = [
        item for item in target_window
        if item["star_label"] == "green"
    ]
    # Report blue seen in the broader observation window so partial captures
    # can show a provisional phase; keep a separate target-only list for the
    # actual confirmation flags.
    blue_samples = [
        item for item in observation_window
        if item["star_label"] == "blue"
    ]
    target_blue_samples = [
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
        "blue_at_target": bool(len(target_blue_samples) >= 2 and final_color_at_target),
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
