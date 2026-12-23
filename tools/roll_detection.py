"""Dedicated Roll-button template matching for Jane."""
from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np


# A text-only match is more specific than comparing the whole rounded
# button. Jane looks for the actual "ROLL" word in the lower-center UI band.
ROLL_MATCH_THRESHOLD = 0.82
ROLL_TEMPLATE_SCALES = (
    0.62, 0.72, 0.82, 0.92, 1.00, 1.10, 1.22, 1.36,
    1.52, 1.72, 1.94, 2.18, 2.44, 2.72,
)


def extract_roll_label_template(template: np.ndarray | None) -> np.ndarray | None:
    """Extract only the visible Roll word from the stored button reference."""
    reference = _gray(template)
    if reference is None:
        return None
    height, width = reference.shape[:2]
    if width < 24 or height < 12:
        return None
    # The label is centered inside the button. Exclude the corner decorations,
    # outer border and tiny luck subtitle so they cannot influence the match.
    x0, x1 = int(round(width * 0.24)), int(round(width * 0.74))
    y0, y1 = int(round(height * 0.12)), int(round(height * 0.70))
    crop = reference[y0:y1, x0:x1]
    if crop.size == 0 or min(crop.shape[:2]) < 6 or float(np.std(crop)) < 3.0:
        return None
    return np.ascontiguousarray(crop)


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
    """Find the literal ROLL label, not any similarly shaped UI icon.

    The matcher searches only the lower-center UI band where the Roll control
    lives. It compares a crop of the word from the bundled reference at several
    scales. The returned box encloses the text itself for a clear debug overlay.
    """
    details = {
        "box": None,
        "scale": None,
        "threshold": ROLL_MATCH_THRESHOLD,
        "template_available": bool(
            isinstance(template, np.ndarray) and template.size
        ),
        "matcher": "roll_label_text",
        "label": "ROLL",
        "text_score": 0.0,
        "search_region": None,
    }
    screen = _gray(screen_image)
    reference = extract_roll_label_template(template)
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
    # The Roll button sits below the game center; searching this area avoids
    # unrelated top-corner icons and general HUD text.
    left = int(round(frame_w * 0.16))
    right = int(round(frame_w * 0.84))
    top = int(round(frame_h * 0.52))
    bottom = int(round(frame_h * 0.98))
    search = screen[top:bottom, left:right]
    details["search_region"] = (left, top, right - left, bottom - top)
    ref_h, ref_w = reference.shape[:2]

    best_score = -1.0
    best_box = None
    best_scale = None
    for factor in ROLL_TEMPLATE_SCALES:
        width = max(8, int(round(ref_w * factor)))
        height = max(6, int(round(ref_h * factor)))
        if width > search.shape[1] or height > search.shape[0]:
            continue
        interpolation = cv2.INTER_AREA if factor < 1.0 else cv2.INTER_CUBIC
        scaled = cv2.resize(reference, (width, height), interpolation=interpolation)
        try:
            response = cv2.matchTemplate(
                search, scaled, cv2.TM_CCOEFF_NORMED
            )
        except cv2.error:
            continue
        response = np.nan_to_num(
            response, nan=-1.0, posinf=-1.0, neginf=-1.0
        )
        _minimum, maximum, _minimum_location, location = cv2.minMaxLoc(response)
        score = float(maximum)
        if score > best_score:
            best_score = score
            best_box = (
                left + int(location[0]),
                top + int(location[1]),
                width,
                height,
            )
            best_scale = float(factor)

    if best_box is not None:
        details.update({
            "box": best_box,
            "scale": best_scale,
            "score": float(max(0.0, best_score)),
            "display_scale": display_scale,
            "text_score": float(max(0.0, best_score)),
        })

    matched = bool(
        best_box is not None
        and best_score >= ROLL_MATCH_THRESHOLD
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
