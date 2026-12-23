"""Local-only star shape and center-color extraction for Jane."""
from __future__ import annotations

import math

import cv2
import numpy as np


def radial_star_points(contour: np.ndarray, center: tuple[float, float]) -> int | None:
    """Estimate radial tips in a segmented silhouette."""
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
    for candidate in candidates:
        if all(
            min((candidate - existing) % bins, (existing - candidate) % bins) >= 9
            for existing in kept
        ):
            kept.append(candidate)

    count = len(kept)
    return count if 4 <= count <= 12 else None


def center_star_roi(
    frame_shape,
    fraction: float = 0.20,
    max_side: int | None = 181,
) -> tuple[int, int, int, int] | None:
    """Return the square centered on the actual Roblox reveal-star position."""
    if not isinstance(frame_shape, (tuple, list)) or len(frame_shape) < 2:
        return None
    try:
        frame_h, frame_w = int(frame_shape[0]), int(frame_shape[1])
        fraction = float(fraction)
    except (TypeError, ValueError, OverflowError):
        return None
    if min(frame_h, frame_w) < 24 or not np.isfinite(fraction):
        return None
    fraction = float(np.clip(fraction, 0.05, 1.0))
    side = max(25, int(round(min(frame_h, frame_w) * fraction)))
    if max_side is not None:
        side = min(side, max(25, int(max_side)))
    side = min(side, frame_h, frame_w)
    left = (frame_w - side) // 2
    top = (frame_h - side) // 2
    return left, top, side, side


def detect_center_star_shape(
    frame: np.ndarray,
    roi_fraction: float = 0.20,
    max_roi_side: int | None = 181,
) -> dict:
    """Detect the reveal's radial star only around the exact screen midpoint.

    This intentionally does not perform a whole-screen search. It segments the
    bright/contrasting object in the centered ROI, then requires a concave
    multi-tip radial silhouette. Round glows and microphone-shaped UI glyphs
    therefore fail even when they are bright and high-contrast.
    """
    empty = {
        "detected": False,
        "reason": "No usable frame",
        "box": None,
        "center": None,
        "roi_box": None,
        "radial_points": None,
        "solidity": None,
        "score": 0.0,
        "contrast": 0.0,
        "threshold": None,
    }
    if (
        not isinstance(frame, np.ndarray)
        or frame.size == 0
        or frame.ndim not in (2, 3)
    ):
        return empty
    if frame.ndim == 3:
        if frame.shape[2] < 3:
            return empty
        gray = cv2.cvtColor(frame[:, :, :3], cv2.COLOR_BGR2GRAY)
    else:
        gray = np.asarray(frame, dtype=np.uint8)

    roi_box = center_star_roi(
        gray.shape, fraction=roi_fraction, max_side=max_roi_side
    )
    if roi_box is None:
        result = dict(empty)
        result["reason"] = "Frame is too small for a center star ROI"
        return result

    left, top, width, height = roi_box
    patch = gray[top:top + height, left:left + width]
    if patch.size == 0:
        return empty

    border = max(2, int(round(min(width, height) * 0.10)))
    border_pixels = np.concatenate((
        patch[:border, :].reshape(-1),
        patch[-border:, :].reshape(-1),
        patch[:, :border].reshape(-1),
        patch[:, -border:].reshape(-1),
    ))
    background_level = float(np.median(border_pixels))
    peak_level = float(np.percentile(patch, 99.5))
    contrast = peak_level - background_level
    if contrast < 20.0:
        result = dict(empty)
        result.update({
            "reason": "Center ROI has insufficient star-to-background contrast",
            "roi_box": roi_box,
            "contrast": contrast,
        })
        return result

    threshold = int(np.clip(
        background_level + max(12.0, contrast * 0.18),
        10.0,
        248.0,
    ))
    binary = (patch >= threshold).astype(np.uint8)
    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        np.ones((3, 3), dtype=np.uint8),
        iterations=1,
    )
    contours, _hierarchy = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if not contours:
        result = dict(empty)
        result.update({
            "reason": "No bright silhouette inside the center ROI",
            "roi_box": roi_box,
            "contrast": contrast,
            "threshold": threshold,
        })
        return result

    from tools.star_detection import radial_star_points

    patch_area = float(width * height)
    patch_center = (width / 2.0, height / 2.0)
    candidates = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < max(8.0, patch_area * 0.001) or area > patch_area * 0.72:
            continue

        moments = cv2.moments(contour)
        if moments["m00"] <= 0:
            continue
        center_x = float(moments["m10"] / moments["m00"])
        center_y = float(moments["m01"] / moments["m00"])
        center_distance = float(np.hypot(
            center_x - patch_center[0],
            center_y - patch_center[1],
        ))
        if center_distance > min(width, height) * 0.18:
            continue

        contour_x, contour_y, box_w, box_h = cv2.boundingRect(contour)
        aspect = box_w / max(1.0, float(box_h))
        if not 0.45 <= aspect <= 2.20:
            continue

        hull = cv2.convexHull(contour)
        hull_area = float(cv2.contourArea(hull))
        if hull_area <= 0.0:
            continue
        solidity = area / hull_area
        # A star has deep valleys between rays. Rounded capsules, circles and
        # most status glyphs remain close to their convex hull.
        if solidity > 0.90:
            continue

        radial_points = radial_star_points(
            contour, (center_x, center_y)
        )
        if radial_points is None or not 6 <= int(radial_points) <= 10:
            continue

        # Do not accept a clipped silhouette: all rays must fit in the center
        # ROI so the radial profile is measured from the real shape.
        if (
            contour_x <= 1
            or contour_y <= 1
            or contour_x + box_w >= width - 1
            or contour_y + box_h >= height - 1
        ):
            continue

        approximation = cv2.approxPolyDP(
            contour,
            max(1.0, cv2.arcLength(contour, True) * 0.018),
            True,
        )
        if len(approximation) < 8:
            continue

        center_score = max(
            0.0,
            1.0 - center_distance / max(1.0, min(width, height) * 0.18),
        )
        concavity_score = float(np.clip((0.90 - solidity) / 0.70, 0.0, 1.0))
        size_score = float(np.clip(area / max(1.0, patch_area * 0.25), 0.0, 1.0))
        ray_score = float(np.clip(1.0 - abs(int(radial_points) - 8) / 4.0, 0.0, 1.0))
        score = (
            0.35 * center_score
            + 0.35 * concavity_score
            + 0.15 * size_score
            + 0.15 * ray_score
        )
        candidates.append((
            score, area, center_x, center_y,
            contour_x, contour_y, box_w, box_h,
            int(radial_points), solidity,
        ))

    if not candidates:
        result = dict(empty)
        result.update({
            "reason": "No radial multi-tip star inside the center ROI",
            "roi_box": roi_box,
            "contrast": contrast,
            "threshold": threshold,
        })
        return result

    (
        score, _area, center_x, center_y,
        contour_x, contour_y, box_w, box_h,
        radial_points, solidity,
    ) = max(candidates, key=lambda item: (item[0], item[1]))
    result = dict(empty)
    result.update({
        "detected": True,
        "reason": "Centered radial star silhouette found",
        "box": (
            int(left + contour_x),
            int(top + contour_y),
            int(box_w),
            int(box_h),
        ),
        "center": (
            float(left + center_x),
            float(top + center_y),
        ),
        "roi_box": roi_box,
        "radial_points": int(radial_points),
        "solidity": float(solidity),
        "score": float(score),
        "contrast": float(contrast),
        "threshold": int(threshold),
    })
    return result


def detect_star(frame: np.ndarray) -> dict | None:
    """Detect a centered star-like contour and read its center color.

    The returned center_hsv is OpenCV HSV: hue 0-179, saturation/value 0-255.
    This module reads supplied frames only; it performs no network access.
    """
    if (
        not isinstance(frame, np.ndarray)
        or frame.size == 0
        or frame.ndim != 3
        or frame.shape[2] < 3
    ):
        return None

    height, width = frame.shape[:2]
    x0, x1 = int(width * 0.16), int(width * 0.84)
    y0, y1 = int(height * 0.10), int(height * 0.90)
    roi = frame[y0:y1, x0:x1]
    if roi.size == 0:
        return None

    hsv = cv2.cvtColor(roi[:, :, :3], cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(roi[:, :, :3], cv2.COLOR_BGR2GRAY)
    masks = [
        cv2.inRange(hsv, np.array([0, 0, 178]), np.array([179, 255, 255])),
        cv2.inRange(hsv, np.array([0, 48, 90]), np.array([179, 255, 255])),
        cv2.inRange(gray, 0, 58),
    ]
    kernel = np.ones((3, 3), np.uint8)
    candidates = []
    roi_area = float(roi.shape[0] * roi.shape[1])
    roi_center = (roi.shape[1] / 2.0, roi.shape[0] / 2.0)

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

            point_count = radial_star_points(contour, (cx, cy))
            if point_count is None:
                point_count = round(vertices / 2)
            if point_count < 4 or point_count > 12:
                continue

            center_score = max(0.0, 1.0 - distance / 0.24)
            concavity_score = max(
                0.0, min(1.0, (0.985 - solidity) / 0.42)
            )
            size_score = min(1.0, area / (roi_area * 0.035))
            vertex_score = 1.0 if vertices in (8, 10, 12, 16, 20, 24) else 0.68
            score = (
                0.42 * center_score
                + 0.27 * concavity_score
                + 0.19 * size_score
                + 0.12 * vertex_score
            )

            x, y, box_w, box_h = cv2.boundingRect(contour)
            x += x0
            y += y0
            crop_margin = int(max(box_w, box_h) * 0.62)
            left = max(0, x - crop_margin)
            top = max(0, y - crop_margin)
            right = min(width, x + box_w + crop_margin)
            bottom = min(height, y + box_h + crop_margin)

            hue_values = hsv[:, :, 0][mask > 0]
            saturation_values = hsv[:, :, 1][mask > 0]
            hue = (
                float(np.median(hue_values))
                if hue_values.size and float(np.median(saturation_values)) > 35
                else None
            )

            center_radius = max(2, int(max(box_w, box_h) * 0.16))
            center_x, center_y = int(round(cx)), int(round(cy))
            center_patch = hsv[
                max(0, center_y - center_radius):min(roi.shape[0], center_y + center_radius + 1),
                max(0, center_x - center_radius):min(roi.shape[1], center_x + center_radius + 1),
            ]
            center_hsv = (
                [int(value) for value in np.median(
                    center_patch.reshape(-1, 3), axis=0
                )]
                if center_patch.size else None
            )

            candidates.append({
                "score": float(score),
                "point_count": int(point_count),
                "bbox": [int(x), int(y), int(box_w), int(box_h)],
                "padded_bbox": [int(left), int(top), int(right - left), int(bottom - top)],
                "hue": hue,
                "center_hsv": center_hsv,
                "solidity": float(solidity),
                "mask_mode": ("bright", "saturated", "dark")[mask_index],
            })

    if not candidates:
        return None
    candidates.sort(key=lambda item: item["score"], reverse=True)
    return candidates[0]
