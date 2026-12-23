"""Dedicated Roll-button template matching for Jane."""
from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np


ROLL_MATCH_THRESHOLD = 0.82
ROLL_TEMPLATE_SCALES = (
    0.70, 0.82, 0.95, 1.00, 1.08, 1.22, 1.38, 1.56, 1.76, 1.98, 2.22, 2.48,
)


def _gray(image: np.ndarray | None) -> np.ndarray | None:
    if not isinstance(image, np.ndarray) or image.size == 0:
        return None
    if image.ndim == 2:
        return np.asarray(image, dtype=np.uint8)
    if image.ndim == 3 and image.shape[2] >= 3:
        return cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    return None


def load_roll_button_template(base_dir: str | Path | None = None) -> np.ndarray | None:
    """Decode the bundled Roll reference from the local assets directory."""
    root = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parents[1]
    path = root / "assets" / "roll_button_template.jpg.b64"
    try:
        encoded = path.read_text(encoding="ascii").strip()
        raw = base64.b64decode(encoded, validate=True)
        image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is None or image.size == 0 or min(image.shape[:2]) < 8:
            return None
        if float(np.std(image)) < 3.0:
            return None
        return image
    except (OSError, ValueError, cv2.error):
        return None


def find_roll_button_match(
    screen_image: np.ndarray,
    template: np.ndarray | None,
    display_scale: float = 1.0,
    return_details: bool = False,
):
    """Find the strongest candidate, then validate brightness and edge structure.

    The previous matcher trusted a single normalized correlation value. Flat
    gradients and unrelated UI panels could score surprisingly well. This
    version requires grayscale and edge agreement at the same location.
    """
    details = {
        "box": None,
        "scale": None,
        "threshold": ROLL_MATCH_THRESHOLD,
        "template_available": bool(
            isinstance(template, np.ndarray) and template.size
        ),
        "gray_score": 0.0,
        "edge_score": 0.0,
        "texture_ratio": 0.0,
    }
    screen = _gray(screen_image)
    reference = _gray(template)
    if screen is None or reference is None:
        return (False, 0.0, details) if return_details else (False, 0.0)

    try:
        display_scale = float(display_scale)
    except (TypeError, ValueError, OverflowError):
        display_scale = 1.0
    display_scale = float(np.clip(display_scale, 0.10, 1.0))
    if display_scale < 0.999:
        reference = cv2.resize(
            reference,
            (
                max(8, int(round(reference.shape[1] * display_scale))),
                max(8, int(round(reference.shape[0] * display_scale))),
            ),
            interpolation=cv2.INTER_AREA,
        )

    frame_h, frame_w = screen.shape[:2]
    reference_h, reference_w = reference.shape[:2]
    reference_std = float(np.std(reference))
    reference_edges = cv2.Canny(reference, 55, 145)
    if reference_std < 3.0 or float(np.mean(reference_edges > 0)) < 0.002:
        return (False, 0.0, details) if return_details else (False, 0.0)

    screen_edges = cv2.Canny(screen, 55, 145)
    best_score = -1.0
    best_gray = 0.0
    best_edge = 0.0
    best_texture = 0.0
    best_box = None
    best_scale = None

    for factor in ROLL_TEMPLATE_SCALES:
        width = max(8, int(round(reference_w * factor)))
        height = max(8, int(round(reference_h * factor)))
        if width > frame_w or height > frame_h:
            continue
        interpolation = cv2.INTER_AREA if factor < 1.0 else cv2.INTER_CUBIC
        scaled_gray = cv2.resize(reference, (width, height), interpolation=interpolation)
        scaled_edges = cv2.Canny(scaled_gray, 55, 145)
        if float(np.mean(scaled_edges > 0)) < 0.002:
            continue
        try:
            gray_response = cv2.matchTemplate(
                screen, scaled_gray, cv2.TM_CCOEFF_NORMED
            )
            edge_response = cv2.matchTemplate(
                screen_edges, scaled_edges, cv2.TM_CCOEFF_NORMED
            )
        except cv2.error:
            continue

        combined = np.nan_to_num(
            0.68 * gray_response + 0.32 * edge_response,
            nan=-1.0, posinf=-1.0, neginf=-1.0,
        )
        _minimum, maximum, _minimum_location, location = cv2.minMaxLoc(combined)
        score = float(maximum)
        x, y = int(location[0]), int(location[1])
        patch = screen[y:y + height, x:x + width]
        patch_std = float(np.std(patch)) if patch.size else 0.0
        texture_ratio = min(patch_std, reference_std) / max(1.0, reference_std)
        gray_score = float(gray_response[y, x])
        edge_score = float(edge_response[y, x])

        if score > best_score:
            best_score = score
            best_gray = gray_score
            best_edge = edge_score
            best_texture = texture_ratio
            best_box = (x, y, width, height)
            best_scale = float(factor)

    if best_box is not None:
        details.update({
            "box": best_box,
            "scale": best_scale,
            "score": float(max(0.0, best_score)),
            "display_scale": display_scale,
            "gray_score": best_gray,
            "edge_score": best_edge,
            "texture_ratio": best_texture,
        })

    matched = bool(
        best_box is not None
        and best_score >= ROLL_MATCH_THRESHOLD
        and best_gray >= 0.76
        and best_edge >= 0.42
        and best_texture >= 0.48
    )
    if return_details:
        return matched, max(0.0, float(best_score)), details
    return matched, max(0.0, float(best_score))


def same_candidate_location(previous_box, current_box, frame_shape) -> bool:
    """Confirm that consecutive Roll matches refer to the same UI element."""
    if (
        not isinstance(previous_box, (tuple, list)) or len(previous_box) != 4
        or not isinstance(current_box, (tuple, list)) or len(current_box) != 4
        or not isinstance(frame_shape, (tuple, list)) or len(frame_shape) < 2
    ):
        return False
    try:
        px, py, pw, ph = (float(value) for value in previous_box)
        cx, cy, cw, ch = (float(value) for value in current_box)
        frame_h, frame_w = float(frame_shape[0]), float(frame_shape[1])
    except (TypeError, ValueError, OverflowError):
        return False
    if min(pw, ph, cw, ch, frame_h, frame_w) <= 0:
        return False
    center_a = (px + pw / 2.0, py + ph / 2.0)
    center_b = (cx + cw / 2.0, cy + ch / 2.0)
    distance = float(np.hypot(
        (center_a[0] - center_b[0]) / frame_w,
        (center_a[1] - center_b[1]) / frame_h,
    ))
    area_a, area_b = pw * ph, cw * ch
    area_ratio = max(area_a, area_b) / max(1.0, min(area_a, area_b))
    return bool(distance <= 0.045 and area_ratio <= 2.8)
