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
            best = (match[0], match[1], name)

    if best is None:
        result = dict(empty)
        result["reason"] = "No star-shaped template match"
        return result

    score, box, template_name = best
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
