"""Local-only star shape and center-color extraction for Jane."""
from __future__ import annotations

import math

import cv2
import numpy as np


class StarCutsceneLatch:
    """Keep one reveal latched until normal gameplay has clearly returned."""

    def __init__(self, clear_scans_required: int = 8):
        self.clear_scans_required = max(1, int(clear_scans_required))
        self.latched = False
        self.clear_scans = 0

    def reset(self) -> None:
        self.latched = False
        self.clear_scans = 0

    def arm(self) -> None:
        self.latched = True
        self.clear_scans = 0

    def observe(
        self,
        *,
        star_detected: bool,
        cutscene_obscured: bool,
    ) -> bool:
        """Release the latch after consecutive unobscured, star-free scans."""
        if not self.latched:
            return False
        if star_detected or cutscene_obscured:
            self.clear_scans = 0
            return False
        self.clear_scans += 1
        if self.clear_scans < self.clear_scans_required:
            return False
        self.reset()
        return True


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
