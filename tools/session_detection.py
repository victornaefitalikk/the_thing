"""Detect a full reveal-screen transition relative to the normal Roblox HUD."""
from __future__ import annotations

import cv2
import numpy as np


def detect_reveal_transition(reference_gray, current_gray) -> dict:
    """Compare Roblox frames and report whether the normal HUD/screen changed.

    The perimeter is checked separately because ordinary game controls tend
    to live around the edges. A meaningful whole-frame change is also required,
    so a tiny button animation alone cannot start reveal sampling.
    """
    if (
        reference_gray is None
        or current_gray is None
        or not hasattr(reference_gray, "size")
        or not hasattr(current_gray, "size")
        or reference_gray.size == 0
        or current_gray.size == 0
    ):
        return {
            "detected": False,
            "changed_ratio": 0.0,
            "hud_changed_ratio": 0.0,
            "mean_difference": 0.0,
        }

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
    changed = difference >= 22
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

    detected = (
        changed_ratio >= 0.18
        and hud_changed_ratio >= 0.14
        and mean_difference >= 12.0
    )
    return {
        "detected": detected,
        "changed_ratio": changed_ratio,
        "hud_changed_ratio": hud_changed_ratio,
        "mean_difference": mean_difference,
    }
