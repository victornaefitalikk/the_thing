"""Conservative multi-frame aura recognition using user-managed local references.

Jane compares the observed star's point geometry and center color, together
with local image features and agreement across frames. It never downloads or
queries aura data from the web.
"""
from __future__ import annotations

import json
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np


def _center_crops(frame: np.ndarray) -> list[np.ndarray]:
    height, width = frame.shape[:2]
    crops = []
    for fraction in (0.72, 0.56, 0.42):
        crop_w = max(1, int(width * fraction))
        crop_h = max(1, int(height * fraction))
        left = (width - crop_w) // 2
        top = (height - crop_h) // 2
        crops.append(frame[top:top + crop_h, left:left + crop_w])
    return crops


def _context_crop(
    image: np.ndarray,
    margin_fraction: float = 0.04,
) -> np.ndarray:
    """Retain almost the entire cutscene screenshot while excluding only its outer edge."""
    if (
        not isinstance(image, np.ndarray)
        or image.size == 0
        or image.ndim < 2
    ):
        return image
    height, width = image.shape[:2]
    margin_x = min(max(0, int(round(width * margin_fraction))), max(0, width // 10))
    margin_y = min(max(0, int(round(height * margin_fraction))), max(0, height // 10))
    if width - 2 * margin_x < 16 or height - 2 * margin_y < 16:
        return image
    return image[
        margin_y:height - margin_y,
        margin_x:width - margin_x,
    ]


def _context_tile_histograms(
    image: np.ndarray,
    grid_size: int = 3,
) -> list[np.ndarray]:
    """Describe the full screenshot as spatial HSV tiles, retaining gradient layout."""
    if (
        not isinstance(image, np.ndarray)
        or image.size == 0
        or image.ndim != 3
        or image.shape[2] < 3
        or grid_size < 2
    ):
        return []
    hsv = cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2HSV)
    height, width = hsv.shape[:2]
    histograms = []
    for row in range(grid_size):
        y0 = row * height // grid_size
        y1 = (row + 1) * height // grid_size
        for col in range(grid_size):
            x0 = col * width // grid_size
            x1 = (col + 1) * width // grid_size
            tile = hsv[y0:y1, x0:x1]
            if tile.size == 0:
                continue
            histogram = cv2.calcHist(
                [tile], [0, 1, 2], None,
                [18, 8, 6], [0, 180, 0, 256, 0, 256],
            )
            cv2.normalize(
                histogram, histogram, alpha=1.0,
                norm_type=cv2.NORM_L1,
            )
            histograms.append(histogram)
    return histograms


def _context_tiles_similarity(
    first: list[np.ndarray] | None,
    second: list[np.ndarray] | None,
) -> float | None:
    """Compare corresponding screenshot regions rather than only global color totals."""
    if not first or not second or len(first) != len(second):
        return None
    scores = [_hist_similarity(left, right) for left, right in zip(first, second)]
    return float(np.mean(scores)) if scores else None


def _hsv_histogram(image: np.ndarray) -> np.ndarray | None:
    if image is None or image.size == 0:
        return None
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    saturation = hsv[:, :, 1]
    mask = cv2.inRange(saturation, 28, 255)
    if cv2.countNonZero(mask) < 32:
        mask = None
    hist = cv2.calcHist([hsv], [0, 1], mask, [24, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
    return hist


def _hist_similarity(first: np.ndarray | None, second: np.ndarray | None) -> float:
    if first is None or second is None:
        return 0.0
    correlation = float(
        cv2.compareHist(first, second, cv2.HISTCMP_CORREL)
    )
    return float(np.clip((correlation + 1.0) / 2.0, 0.0, 1.0))


def _spatial_lab_signature(
    image: np.ndarray,
    grid_size: int = 4,
) -> np.ndarray | None:
    """Keep coarse color placement instead of collapsing a reveal into one histogram."""
    if (
        not isinstance(image, np.ndarray)
        or image.size == 0
        or image.ndim != 3
        or image.shape[2] < 3
        or grid_size < 2
    ):
        return None

    cell_size = 12
    resized = cv2.resize(
        image[:, :, :3],
        (grid_size * cell_size, grid_size * cell_size),
        interpolation=cv2.INTER_AREA,
    )
    lab = cv2.cvtColor(resized, cv2.COLOR_RGB2LAB).astype(np.float32)
    return lab.reshape(
        grid_size, cell_size, grid_size, cell_size, 3
    ).mean(axis=(1, 3))


def _channel_pattern_similarity(
    first: np.ndarray,
    second: np.ndarray,
    minimum_variation: float = 1.0,
) -> float:
    """Compare the spatial pattern per channel, ignoring global brightness/contrast."""
    similarities = []
    for channel in range(first.shape[2]):
        left = first[:, :, channel].astype(np.float32).reshape(-1)
        right = second[:, :, channel].astype(np.float32).reshape(-1)
        left -= float(np.mean(left))
        right -= float(np.mean(right))
        left_norm = float(np.linalg.norm(left))
        right_norm = float(np.linalg.norm(right))
        if left_norm < minimum_variation and right_norm < minimum_variation:
            continue
        if left_norm < minimum_variation or right_norm < minimum_variation:
            similarities.append(0.0)
            continue
        correlation = float(np.dot(left, right) / (left_norm * right_norm))
        similarities.append(float(np.clip((correlation + 1.0) / 2.0, 0.0, 1.0)))
    return float(np.mean(similarities)) if similarities else 0.5


def _best_aligned_pattern_similarity(
    first: np.ndarray,
    second: np.ndarray,
) -> float:
    """Allow a one-cell reveal shift without allowing a reversed gradient to match."""
    height, width = first.shape[:2]
    best = 0.0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            first_y0, first_y1 = max(0, dy), min(height, height + dy)
            first_x0, first_x1 = max(0, dx), min(width, width + dx)
            second_y0, second_y1 = max(0, -dy), min(height, height - dy)
            second_x0, second_x1 = max(0, -dx), min(width, width - dx)
            if first_y1 - first_y0 < 2 or first_x1 - first_x0 < 2:
                continue
            left = first[first_y0:first_y1, first_x0:first_x1]
            right = second[second_y0:second_y1, second_x0:second_x1]
            score = _channel_pattern_similarity(left, right)
            coverage = (left.shape[0] * left.shape[1]) / float(height * width)
            best = max(best, score * (0.85 + 0.15 * coverage))
    return float(np.clip(best, 0.0, 1.0))


def _spatial_lab_similarity(
    first: np.ndarray | None,
    second: np.ndarray | None,
) -> float | None:
    """Compare where the gradient colors sit, tolerant of global tint and glow changes."""
    if first is None or second is None:
        return None
    if (
        not isinstance(first, np.ndarray)
        or not isinstance(second, np.ndarray)
        or first.shape != second.shape
        or first.ndim != 3
        or first.shape[2] != 3
    ):
        return None
    return _best_aligned_pattern_similarity(first, second)


def _best_aligned_gradient_similarity(
    first: np.ndarray,
    second: np.ndarray,
    minimum_gradient: float = 8.0,
) -> float:
    """Compare local Lab gradient vectors by direction, not raw magnitude."""
    height, width = first.shape[:2]
    best = 0.0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            first_y0, first_y1 = max(0, dy), min(height, height + dy)
            first_x0, first_x1 = max(0, dx), min(width, width + dx)
            second_y0, second_y1 = max(0, -dy), min(height, height - dy)
            second_x0, second_x1 = max(0, -dx), min(width, width - dx)
            if first_y1 <= first_y0 or first_x1 <= first_x0:
                continue

            left_grid = first[first_y0:first_y1, first_x0:first_x1]
            right_grid = second[second_y0:second_y1, second_x0:second_x1]
            coverage = (
                left_grid.shape[0] * left_grid.shape[1]
            ) / float(height * width)
            left = left_grid.reshape(-1, 3)
            right = right_grid.reshape(-1, 3)
            left_magnitude = np.linalg.norm(left, axis=1)
            right_magnitude = np.linalg.norm(right, axis=1)
            left_active = left_magnitude >= minimum_gradient
            right_active = right_magnitude >= minimum_gradient
            shared = left_active & right_active
            one_sided = left_active ^ right_active

            edge_scores = []
            if np.any(shared):
                cosine = np.sum(left[shared] * right[shared], axis=1) / (
                    left_magnitude[shared] * right_magnitude[shared]
                )
                edge_scores.extend(
                    np.clip((cosine + 1.0) / 2.0, 0.0, 1.0).tolist()
                )
            # A transition present in only one image is evidence of a
            # different gradient structure, but soft glow can fade edges.
            if np.any(one_sided):
                edge_scores.extend([0.20] * int(np.count_nonzero(one_sided)))

            if not edge_scores:
                score = 1.0
            else:
                score = float(np.mean(edge_scores))
            best = max(best, score * (0.85 + 0.15 * coverage))
    return float(np.clip(best, 0.0, 1.0))


def _spatial_gradient_similarity(
    first: np.ndarray | None,
    second: np.ndarray | None,
) -> float | None:
    """Compare gradient direction and shape without requiring identical intensity."""
    if first is None or second is None:
        return None
    if (
        not isinstance(first, np.ndarray)
        or not isinstance(second, np.ndarray)
        or first.shape != second.shape
        or first.ndim != 3
        or first.shape[2] != 3
        or min(first.shape[:2]) < 2
    ):
        return None

    first_float = first.astype(np.float32)
    second_float = second.astype(np.float32)
    first_horizontal = np.diff(first_float, axis=1)
    second_horizontal = np.diff(second_float, axis=1)
    first_vertical = np.diff(first_float, axis=0)
    second_vertical = np.diff(second_float, axis=0)

    active_axis_scores = []
    for first_edges, second_edges in (
        (first_horizontal, second_horizontal),
        (first_vertical, second_vertical),
    ):
        first_magnitude = float(np.max(np.linalg.norm(first_edges, axis=2)))
        second_magnitude = float(np.max(np.linalg.norm(second_edges, axis=2)))
        # Do not dilute a horizontal gradient with an axis that has no
        # transition in either image. An axis that has a gradient in only
        # one image still participates and is penalized.
        if max(first_magnitude, second_magnitude) < 8.0:
            continue
        active_axis_scores.append(
            _best_aligned_gradient_similarity(first_edges, second_edges)
        )
    return (
        float(np.mean(active_axis_scores))
        if active_axis_scores else 0.5
    )


def _center_gradient_signature(
    image: np.ndarray,
    grid_size: int = 8,
    inner_fraction: float = 0.36,
    outer_fraction: float = 0.68,
) -> dict | None:
    """Describe the center star's spatial color gradient relative to its backdrop."""
    if (
        not isinstance(image, np.ndarray)
        or image.size == 0
        or image.ndim != 3
        or image.shape[2] < 3
        or grid_size < 4
    ):
        return None

    height, width = image.shape[:2]
    minimum_side = min(height, width)
    if minimum_side < 12:
        return None

    lab = cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    center_x, center_y = width // 2, height // 2
    inner_side = max(8, int(round(minimum_side * inner_fraction)))
    outer_side = max(inner_side + 4, int(round(minimum_side * outer_fraction)))
    inner_half, outer_half = inner_side // 2, outer_side // 2
    ix0, ix1 = max(0, center_x - inner_half), min(width, center_x + inner_half + 1)
    iy0, iy1 = max(0, center_y - inner_half), min(height, center_y + inner_half + 1)
    ox0, ox1 = max(0, center_x - outer_half), min(width, center_x + outer_half + 1)
    oy0, oy1 = max(0, center_y - outer_half), min(height, center_y + outer_half + 1)

    ring_mask = np.zeros((height, width), dtype=bool)
    ring_mask[oy0:oy1, ox0:ox1] = True
    ring_mask[iy0:iy1, ix0:ix1] = False
    backdrop_pixels = lab[ring_mask]
    if backdrop_pixels.size == 0:
        return None
    backdrop_lab = np.median(backdrop_pixels, axis=0)

    patch_lab = lab[iy0:iy1, ix0:ix1]
    delta = patch_lab - backdrop_lab.reshape(1, 1, 3)
    magnitude = np.linalg.norm(delta, axis=2)
    active = magnitude >= 10.0
    coverage = float(np.mean(magnitude >= 12.0))
    strength = float(np.percentile(magnitude, 85))
    if np.count_nonzero(active) < 4:
        active = magnitude >= 6.0

    grid_lab = cv2.resize(
        delta, (grid_size, grid_size), interpolation=cv2.INTER_AREA
    ).astype(np.float32)
    grid_magnitude = np.linalg.norm(grid_lab, axis=2)
    active_grid = grid_magnitude >= 6.0
    mean_delta = (
        np.mean(grid_lab[active_grid], axis=0)
        if np.count_nonzero(active_grid) >= 3
        else np.mean(grid_lab.reshape(-1, 3), axis=0)
    )

    hsv_patch = cv2.cvtColor(
        image[iy0:iy1, ix0:ix1, :3], cv2.COLOR_RGB2HSV
    )
    selected_hsv = hsv_patch[active]
    center_hsv = (
        [int(round(float(value))) for value in np.median(
            selected_hsv.astype(np.float32), axis=0
        )]
        if selected_hsv.size else None
    )
    return {
        "grid": grid_lab,
        "mean_delta": np.asarray(mean_delta, dtype=np.float32),
        "strength": strength,
        "coverage": coverage,
        "center_hsv": center_hsv,
        "box": (ix0, iy0, ix1 - ix0, iy1 - iy0),
    }


def _center_gradient_similarity(
    first: dict | None,
    second: dict | None,
) -> float | None:
    """Compare star gradient layout, direction and palette independently."""
    if not isinstance(first, dict) or not isinstance(second, dict):
        return None
    left, right = first.get("grid"), second.get("grid")
    if (
        not isinstance(left, np.ndarray)
        or not isinstance(right, np.ndarray)
        or left.shape != right.shape
        or left.ndim != 3
        or left.shape[2] != 3
    ):
        return None

    pattern_score = _spatial_lab_similarity(left, right)
    gradient_score = _spatial_gradient_similarity(left, right)
    if pattern_score is None:
        pattern_score = 0.5
    if gradient_score is None:
        gradient_score = 0.5

    first_mean = np.asarray(first.get("mean_delta"), dtype=np.float32).reshape(-1)
    second_mean = np.asarray(second.get("mean_delta"), dtype=np.float32).reshape(-1)
    if first_mean.shape != (3,) or second_mean.shape != (3,):
        palette_score = 0.5
    else:
        palette_distance = float(np.linalg.norm(first_mean - second_mean))
        palette_score = float(np.exp(-palette_distance / 72.0))

    first_strength = max(0.0, float(first.get("strength") or 0.0))
    second_strength = max(0.0, float(second.get("strength") or 0.0))
    strength_score = float(np.exp(
        -abs(np.log((first_strength + 8.0) / (second_strength + 8.0))) * 0.30
    ))
    return float(np.clip(
        0.40 * pattern_score
        + 0.25 * gradient_score
        + 0.25 * palette_score
        + 0.10 * strength_score,
        0.0,
        1.0,
    ))


def _center_star_background_histograms(
    image: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Describe the center star area and the ring immediately around it.

    The core and ring are kept separate so a matching star colour on a
    different reveal backdrop does not look like the same aura.
    """
    if (
        not isinstance(image, np.ndarray)
        or image.size == 0
        or image.ndim != 3
        or image.shape[2] < 3
    ):
        return None, None

    height, width = image.shape[:2]
    minimum_side = min(height, width)
    if minimum_side < 8:
        return None, None

    hsv = cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2HSV)
    center_x, center_y = width // 2, height // 2
    outer_side = max(8, int(round(minimum_side * 0.68)))
    inner_side = max(4, int(round(minimum_side * 0.28)))
    outer_half = outer_side // 2
    inner_half = inner_side // 2

    outer_mask = np.zeros((height, width), dtype=np.uint8)
    inner_mask = np.zeros((height, width), dtype=np.uint8)
    outer_mask[
        max(0, center_y - outer_half):min(height, center_y + outer_half + 1),
        max(0, center_x - outer_half):min(width, center_x + outer_half + 1),
    ] = 255
    inner_mask[
        max(0, center_y - inner_half):min(height, center_y + inner_half + 1),
        max(0, center_x - inner_half):min(width, center_x + inner_half + 1),
    ] = 255
    ring_mask = cv2.subtract(outer_mask, inner_mask)

    saturation_mask = cv2.inRange(hsv[:, :, 1], 28, 255)

    def histogram(region_mask: np.ndarray) -> np.ndarray | None:
        selected = cv2.bitwise_and(region_mask, saturation_mask)
        if cv2.countNonZero(selected) < 32:
            selected = region_mask
        if cv2.countNonZero(selected) < 8:
            return None
        result = cv2.calcHist(
            [hsv], [0, 1], selected, [24, 8], [0, 180, 0, 256]
        )
        cv2.normalize(result, result, alpha=1.0, norm_type=cv2.NORM_L1)
        return result

    return histogram(inner_mask), histogram(ring_mask)


def _recognition_worker_count(task_count: int) -> int:
    """Use several CPU workers for frame matching while leaving UI headroom."""
    if task_count <= 1:
        return 1
    cpu_count = max(1, int(os.cpu_count() or 4))
    if cpu_count <= 2:
        return min(task_count, cpu_count)
    return min(task_count, 6, cpu_count - 1)


def _resize_recognition_frame(
    image: np.ndarray,
    maximum_dimension: int = 420,
) -> np.ndarray:
    if (
        not isinstance(image, np.ndarray)
        or image.size == 0
        or image.ndim not in (2, 3)
    ):
        return image
    longest = max(image.shape[:2])
    if longest <= maximum_dimension:
        return image
    scale = maximum_dimension / float(longest)
    return cv2.resize(
        image,
        (
            max(1, int(round(image.shape[1] * scale))),
            max(1, int(round(image.shape[0] * scale))),
        ),
        interpolation=cv2.INTER_AREA,
    )


_CENTER_CROP_QUERY_FRACTIONS = (0.52,)
_CENTER_CROP_REFERENCE_FRACTIONS = (0.24, 0.32, 0.42, 0.52, 0.66, 0.82)
_CENTER_CROP_CONTEXT_FRACTIONS = (0.52,)
_CENTER_CROP_SIZE = 128


def _center_crop_signatures(
    image: np.ndarray,
    fractions: tuple[float, ...] = _CENTER_CROP_QUERY_FRACTIONS,
) -> list[dict]:
    """Build multi-scale signatures from the exact center of a cutscene."""
    if (
        not isinstance(image, np.ndarray)
        or image.size == 0
        or image.ndim != 3
        or image.shape[2] < 3
    ):
        return []

    height, width = image.shape[:2]
    minimum_side = min(height, width)
    if minimum_side < 8:
        return []

    center_x, center_y = width // 2, height // 2
    signatures = []
    for fraction in fractions:
        side = max(8, min(minimum_side, int(round(minimum_side * fraction))))
        half = side // 2
        x0 = max(0, center_x - half)
        y0 = max(0, center_y - half)
        x1 = min(width, x0 + side)
        y1 = min(height, y0 + side)
        patch = image[y0:y1, x0:x1, :3]
        if patch.size == 0:
            continue
        patch = cv2.resize(
            patch,
            (_CENTER_CROP_SIZE, _CENTER_CROP_SIZE),
            interpolation=cv2.INTER_AREA,
        )
        lab = cv2.cvtColor(patch, cv2.COLOR_RGB2LAB).astype(np.float32)
        hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV).astype(np.float32)
        spatial_lab = _spatial_lab_signature(patch, grid_size=12)

        # The whole crop contains a lot of dark sky. Also record the brighter
        # pixels near the exact center so star hue, vividness and relative size
        # are not diluted by the surrounding background.
        center_y0 = patch.shape[0] // 4
        center_y1 = max(center_y0 + 1, patch.shape[0] - center_y0)
        center_x0 = patch.shape[1] // 4
        center_x1 = max(center_x0 + 1, patch.shape[1] - center_x0)
        center_hsv = hsv[center_y0:center_y1, center_x0:center_x1]
        center_lab = lab[center_y0:center_y1, center_x0:center_x1]
        center_value = center_hsv[:, :, 2]
        brightness_floor = max(
            24.0, float(np.percentile(center_value, 70))
        )
        core_mask = center_value >= brightness_floor
        if int(np.count_nonzero(core_mask)) < 8:
            core_mask = np.zeros(center_value.shape, dtype=bool)
            brightest_count = min(
                center_value.size,
                max(8, int(math.ceil(center_value.size * 0.12))),
            )
            brightest_indices = np.argpartition(
                center_value.reshape(-1), -brightest_count
            )[-brightest_count:]
            core_mask.reshape(-1)[brightest_indices] = True

        core_hsv_pixels = center_hsv[core_mask]
        core_lab_pixels = center_lab[core_mask]
        core_hsv = (
            np.median(core_hsv_pixels, axis=0)
            if core_hsv_pixels.size else np.median(center_hsv.reshape(-1, 3), axis=0)
        )
        core_lab = (
            np.median(core_lab_pixels, axis=0)
            if core_lab_pixels.size else np.median(center_lab.reshape(-1, 3), axis=0)
        )
        signatures.append({
            "fraction": float(fraction),
            "spatial_lab": spatial_lab,
            "gradient_lab": spatial_lab,
            "hist": _hsv_histogram(patch),
            "mean_lab": np.mean(lab, axis=(0, 1)),
            "mean_hsv": np.mean(hsv, axis=(0, 1)),
            "core_hsv": np.asarray(core_hsv, dtype=np.float32),
            "core_lab": np.asarray(core_lab, dtype=np.float32),
            "core_coverage": float(np.mean(core_mask)),
        })
    return signatures


def _center_crop_similarity(
    first: list[dict] | None,
    second: list[dict] | None,
    same_scale: bool = False,
) -> float:
    """Compare fixed center crops using vectorized Lab, gradient and color cues."""
    if not first or not second:
        return 0.0

    best = 0.0
    for left in first:
        for right in second:
            if (
                same_scale
                and abs(
                    float(left.get("fraction", -1.0))
                    - float(right.get("fraction", -2.0))
                ) > 1e-6
            ):
                continue

            left_grid = left.get("spatial_lab")
            right_grid = right.get("spatial_lab")
            if (
                not isinstance(left_grid, np.ndarray)
                or not isinstance(right_grid, np.ndarray)
                or left_grid.shape != right_grid.shape
            ):
                continue

            # The crops are already center-aligned. A direct cell comparison
            # avoids the expensive shifted-grid search used by the old matcher.
            cell_delta = np.linalg.norm(
                left_grid.astype(np.float32) - right_grid.astype(np.float32),
                axis=2,
            )
            pattern_score = float(np.exp(-float(np.mean(cell_delta)) / 46.0))

            left_dx = np.diff(left_grid.astype(np.float32), axis=1)
            right_dx = np.diff(right_grid.astype(np.float32), axis=1)
            left_dy = np.diff(left_grid.astype(np.float32), axis=0)
            right_dy = np.diff(right_grid.astype(np.float32), axis=0)
            gradient_delta = (
                float(np.mean(np.linalg.norm(left_dx - right_dx, axis=2)))
                + float(np.mean(np.linalg.norm(left_dy - right_dy, axis=2)))
            ) * 0.5
            gradient_score = float(np.exp(-gradient_delta / 42.0))

            histogram_score = _hist_similarity(
                left.get("hist"), right.get("hist")
            )
            left_mean = np.asarray(
                left.get("mean_lab"), dtype=np.float32
            ).reshape(-1)
            right_mean = np.asarray(
                right.get("mean_lab"), dtype=np.float32
            ).reshape(-1)
            if left_mean.shape == (3,) and right_mean.shape == (3,):
                palette_distance = float(np.linalg.norm(left_mean - right_mean))
                palette_score = float(np.exp(-palette_distance / 82.0))
            else:
                palette_score = 0.5

            left_hsv = np.asarray(
                left.get("mean_hsv"), dtype=np.float32
            ).reshape(-1)
            right_hsv = np.asarray(
                right.get("mean_hsv"), dtype=np.float32
            ).reshape(-1)
            if left_hsv.shape == (3,) and right_hsv.shape == (3,):
                hue_delta = abs(float(left_hsv[0] - right_hsv[0]))
                hue_delta = min(hue_delta, 180.0 - hue_delta)
                hue_score = float(np.exp(-hue_delta / 24.0))
                saturation_score = float(np.exp(
                    -abs(float(left_hsv[1] - right_hsv[1])) / 38.0
                ))
                value_score = float(np.exp(
                    -abs(float(left_hsv[2] - right_hsv[2])) / 58.0
                ))
                hsv_palette_score = (
                    0.42 * hue_score
                    + 0.42 * saturation_score
                    + 0.16 * value_score
                )
            else:
                hsv_palette_score = 0.5

            left_core = np.asarray(
                left.get("core_hsv"), dtype=np.float32
            ).reshape(-1)
            right_core = np.asarray(
                right.get("core_hsv"), dtype=np.float32
            ).reshape(-1)
            if left_core.shape == (3,) and right_core.shape == (3,):
                core_hue_delta = abs(float(left_core[0] - right_core[0]))
                core_hue_delta = min(core_hue_delta, 180.0 - core_hue_delta)
                core_hue_score = float(np.exp(-core_hue_delta / 18.0))
                core_saturation_score = float(np.exp(
                    -abs(float(left_core[1] - right_core[1])) / 30.0
                ))
                core_value_score = float(np.exp(
                    -abs(float(left_core[2] - right_core[2])) / 48.0
                ))
            else:
                core_hue_score = core_saturation_score = core_value_score = 0.5
            coverage_delta = abs(
                float(left.get("core_coverage") or 0.0)
                - float(right.get("core_coverage") or 0.0)
            )
            core_coverage_score = float(np.exp(-coverage_delta / 0.12))
            core_score = (
                0.30 * core_hue_score
                + 0.32 * core_saturation_score
                + 0.16 * core_value_score
                + 0.22 * core_coverage_score
            )

            # Color at the bright star core is deliberately weighted apart
            # from dark sky pixels across the rest of the crop.
            score = (
                0.27 * pattern_score
                + 0.27 * gradient_score
                + 0.16 * histogram_score
                + 0.08 * palette_score
                + 0.08 * hsv_palette_score
                + 0.14 * core_score
            )
            best = max(best, float(score))
    return float(np.clip(best, 0.0, 1.0))


def _orb_descriptors(image: np.ndarray):
    if image is None or image.size == 0:
        return None
    image = _resize_recognition_frame(image, maximum_dimension=420)
    if image.ndim == 3 and image.shape[2] > 3:
        image = image[:, :, :3]
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    orb = cv2.ORB_create(
        nfeatures=500,
        scaleFactor=1.2,
        nlevels=7,
        edgeThreshold=15,
        fastThreshold=12,
    )
    _keypoints, descriptors = orb.detectAndCompute(gray, None)
    return descriptors


def _orb_similarity(
    first: np.ndarray | None,
    second: np.ndarray | None,
    matcher,
) -> float:
    if first is None or second is None or len(first) < 2 or len(second) < 2:
        return 0.0
    try:
        pairs = matcher.knnMatch(first, second, k=2)
    except cv2.error:
        return 0.0
    good = [
        left for pair in pairs if len(pair) == 2
        for left, right in [pair]
        if left.distance < 0.76 * right.distance
    ]
    return float(min(1.0, len(good) / 22.0))


def _radial_star_points(contour: np.ndarray, center: tuple[float, float]) -> int | None:
    """Estimate the number of radial tips in a segmented silhouette."""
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

    # Fill tiny angular gaps before smoothing the radial outline.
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
    min_separation = 9
    for candidate in candidates:
        if all(
            min(
                (candidate - existing) % bins,
                (existing - candidate) % bins,
            ) >= min_separation
            for existing in kept
        ):
            kept.append(candidate)

    count = len(kept)
    return count if 4 <= count <= 12 else None


def _detect_star_geometry(
    frame: np.ndarray,
) -> tuple[int | None, float | None, list[int] | None]:
    """Estimate star points, outer hue and the color at the star's center."""
    if (
        not isinstance(frame, np.ndarray)
        or frame.size == 0
        or frame.ndim != 3
        or frame.shape[2] < 3
    ):
        return None, None, None

    height, width = frame.shape[:2]
    x0, x1 = int(width * 0.16), int(width * 0.84)
    y0, y1 = int(height * 0.10), int(height * 0.90)
    roi = frame[y0:y1, x0:x1]
    if roi.size == 0:
        return None, None, None

    hsv = cv2.cvtColor(roi[:, :, :3], cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(roi[:, :, :3], cv2.COLOR_RGB2GRAY)
    masks = [
        cv2.inRange(hsv, np.array([0, 0, 178]), np.array([179, 255, 255])),
        cv2.inRange(hsv, np.array([0, 48, 90]), np.array([179, 255, 255])),
        cv2.inRange(gray, 0, 58),
    ]
    kernel = np.ones((3, 3), np.uint8)
    roi_area = float(roi.shape[0] * roi.shape[1])
    roi_center = (roi.shape[1] / 2.0, roi.shape[0] / 2.0)
    candidates = []

    for mask_index, raw_mask in enumerate(masks):
        mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        contours, _hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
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
            approximation = cv2.approxPolyDP(contour, max(1.0, perimeter * 0.018), True)
            vertices = len(approximation)
            if vertices < 7 or vertices > 36:
                continue
            hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
            if hull_area <= 0:
                continue
            solidity = area / hull_area
            if solidity > 0.985:
                continue

            point_count = _radial_star_points(contour, (cx, cy))
            if point_count is None:
                point_count = round(vertices / 2)
            if point_count < 4 or point_count > 12:
                continue

            center_score = max(0.0, 1.0 - distance / 0.24)
            concavity_score = max(0.0, min(1.0, (0.985 - solidity) / 0.42))
            size_score = min(1.0, area / (roi_area * 0.035))
            vertex_score = 1.0 if vertices in (8, 10, 12, 16, 20, 24) else 0.68
            score = 0.42 * center_score + 0.27 * concavity_score + 0.19 * size_score + 0.12 * vertex_score

            contour_mask = np.zeros(roi.shape[:2], dtype=np.uint8)
            cv2.drawContours(contour_mask, [contour], -1, 255, thickness=-1)
            saturated = cv2.inRange(hsv, np.array([0, 35, 60]), np.array([179, 255, 255]))
            selected = cv2.bitwise_and(contour_mask, saturated)
            hues = hsv[:, :, 0][selected > 0]
            hue = float(np.median(hues)) if hues.size else None

            box_x, box_y, box_w, box_h = cv2.boundingRect(contour)
            radius = max(2, int(max(box_w, box_h) * 0.16))
            center_x, center_y = int(round(cx)), int(round(cy))
            center_patch = hsv[
                max(0, center_y - radius):min(roi.shape[0], center_y + radius + 1),
                max(0, center_x - radius):min(roi.shape[1], center_x + radius + 1),
            ]
            center_hsv = (
                [int(value) for value in np.median(center_patch.reshape(-1, 3), axis=0)]
                if center_patch.size else None
            )
            candidates.append((score, int(point_count), hue, center_hsv))

    if not candidates:
        return None, None, None
    candidates.sort(key=lambda item: item[0], reverse=True)
    _score, points, hue, center_hsv = candidates[0]
    return points, hue, center_hsv


def _center_color_similarity(
    first: list[int] | tuple[int, ...] | None,
    second: list[int] | tuple[int, ...] | None,
) -> float | None:
    """Compare two OpenCV HSV center-color samples on a tolerant 0-1 scale."""
    if first is None or second is None or len(first) < 3 or len(second) < 3:
        return None
    h1, s1, v1 = [float(value) for value in first[:3]]
    h2, s2, v2 = [float(value) for value in second[:3]]
    hue_delta = abs(h1 - h2)
    hue_delta = min(hue_delta, 180.0 - hue_delta)
    # Roblox glow, bloom and compression can shift the sampled hue slightly.
    hue_score = max(0.0, 1.0 - hue_delta / 32.0)
    saturation_score = max(0.0, 1.0 - abs(s1 - s2) / 200.0)
    value_score = max(0.0, 1.0 - abs(v1 - v2) / 200.0)
    if min(s1, s2) < 30:
        return 0.55 * value_score + 0.45 * saturation_score
    return 0.60 * hue_score + 0.20 * saturation_score + 0.20 * value_score


def _center_color_samples_from_hsv(
    hsv: np.ndarray,
    fractions: tuple[float, ...] = (0.03, 0.05, 0.08, 0.12),
    center: tuple[float, float] = (0.5, 0.5),
) -> list[list[int]]:
    """Sample positions from a frame already converted to HSV."""
    if not isinstance(hsv, np.ndarray) or hsv.size == 0 or hsv.ndim != 3 or hsv.shape[2] < 3:
        return []
    height, width = hsv.shape[:2]
    minimum_side = min(height, width)
    samples: list[list[int]] = []
    center_x = min(width - 1, max(0, int(round(width * center[0]))))
    center_y = min(height - 1, max(0, int(round(height * center[1]))))
    for fraction in fractions:
        side = max(3, int(round(minimum_side * fraction)))
        half = side // 2
        patch = hsv[
            max(0, center_y - half):min(height, center_y + half + 1),
            max(0, center_x - half):min(width, center_x + half + 1),
        ]
        if patch.size == 0:
            continue
        pixels = patch.reshape(-1, 3)
        chromatic = pixels[(pixels[:, 1] >= 28) & (pixels[:, 2] >= 28)]
        if len(chromatic) >= max(4, len(pixels) // 12):
            hue_counts = np.bincount(chromatic[:, 0], minlength=180)
            peak_hue = int(np.argmax(hue_counts))
            hue_delta = np.abs(chromatic[:, 0].astype(np.int16) - peak_hue)
            hue_delta = np.minimum(hue_delta, 180 - hue_delta)
            same_color = chromatic[hue_delta <= 9]
            if len(same_color) == 0:
                same_color = chromatic
            samples.append([
                peak_hue,
                int(round(float(np.median(same_color[:, 1])))),
                int(round(float(np.median(same_color[:, 2])))),
            ])
        else:
            median = np.median(pixels, axis=0)
            samples.append([int(round(float(value))) for value in median])
    return samples


def _center_color_samples(
    image: np.ndarray,
    fractions: tuple[float, ...] = (0.03, 0.05, 0.08, 0.12),
    center: tuple[float, float] = (0.5, 0.5),
) -> list[list[int]]:
    """Convert only the small center patches to HSV, not the complete frame."""
    if (
        not isinstance(image, np.ndarray)
        or image.size == 0
        or image.ndim != 3
        or image.shape[2] < 3
    ):
        return []

    height, width = image.shape[:2]
    minimum_side = min(height, width)
    center_x = min(width - 1, max(0, int(round(width * center[0]))))
    center_y = min(height - 1, max(0, int(round(height * center[1]))))
    samples: list[list[int]] = []

    for fraction in fractions:
        side = max(3, int(round(minimum_side * fraction)))
        half = side // 2
        patch = image[
            max(0, center_y - half):min(height, center_y + half + 1),
            max(0, center_x - half):min(width, center_x + half + 1),
            :3,
        ]
        if patch.size == 0:
            continue

        # HSV conversion is confined to at most a few dozen pixels per side.
        hsv_patch = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
        pixels = hsv_patch.reshape(-1, 3)
        chromatic = pixels[(pixels[:, 1] >= 28) & (pixels[:, 2] >= 28)]
        if len(chromatic) >= max(4, len(pixels) // 12):
            hue_counts = np.bincount(chromatic[:, 0], minlength=180)
            peak_hue = int(np.argmax(hue_counts))
            hue_delta = np.abs(chromatic[:, 0].astype(np.int16) - peak_hue)
            hue_delta = np.minimum(hue_delta, 180 - hue_delta)
            same_color = chromatic[hue_delta <= 9]
            if len(same_color) == 0:
                same_color = chromatic
            samples.append([
                peak_hue,
                int(round(float(np.median(same_color[:, 1])))),
                int(round(float(np.median(same_color[:, 2])))),
            ])
        else:
            median = np.median(pixels, axis=0)
            samples.append([int(round(float(value))) for value in median])
    return samples

def detect_rare_roll(frames: list[np.ndarray]) -> dict | None:
    """Detect a repeated 8-point star or a stable star-center color.

    Either signal can trigger a generic alert. Exact aura names still require a
    match against the user's own local image references.
    """
    valid_frames = [
        frame for frame in frames
        if isinstance(frame, np.ndarray) and frame.size
    ]
    if len(valid_frames) < 3:
        return None

    observations = []
    for frame in valid_frames:
        points, hue, center_hsv = _detect_star_geometry(frame)
        if points is not None:
            observations.append({
                "points": points,
                "hue": hue,
                "center_hsv": center_hsv,
            })
    if len(observations) < 2:
        return None

    minimum_votes = max(2, int(math.ceil(min(len(valid_frames), 10) * 0.20)))
    eight_point_indices = {
        index for index, item in enumerate(observations)
        if abs(int(item["points"]) - 8) <= 1
    }

    best_color_indices: set[int] = set()
    for item in observations:
        color = item.get("center_hsv")
        if color is None:
            continue
        matching = {
            index for index, other in enumerate(observations)
            if (
                _center_color_similarity(color, other.get("center_hsv")) is not None
                and _center_color_similarity(color, other.get("center_hsv")) >= 0.84
            )
        }
        if len(matching) > len(best_color_indices):
            best_color_indices = matching

    positive_indices = eight_point_indices | best_color_indices
    votes = len(positive_indices)
    stability = votes / len(observations)
    if votes < minimum_votes or stability < 0.55:
        return None

    winning = [observations[index] for index in sorted(positive_indices)]
    winning_points = (
        8 if len(eight_point_indices) >= len(best_color_indices) and eight_point_indices
        else int(round(float(np.median([item["points"] for item in winning]))))
    )
    hues = [item["hue"] for item in winning if item["hue"] is not None]
    median_hue = None
    if hues:
        angles = np.asarray(hues, dtype=np.float32) * (2.0 * math.pi / 180.0)
        median_hue = float(
            (math.atan2(float(np.mean(np.sin(angles))), float(np.mean(np.cos(angles))))
             % (2.0 * math.pi)) * (180.0 / (2.0 * math.pi))
        )

    center_colors = [
        item["center_hsv"] for item in winning
        if item.get("center_hsv") is not None
    ]
    center_color = (
        [int(round(float(value))) for value in np.median(
            np.asarray(center_colors, dtype=np.float32), axis=0
        )]
        if center_colors else None
    )
    return {
        "detected": True,
        "star_points": int(winning_points),
        "eight_point_votes": int(len(eight_point_indices)),
        "center_color_votes": int(len(best_color_indices)),
        "votes": int(votes),
        "positive_frames": len(observations),
        "samples": len(valid_frames),
        "stability": float(stability),
        "hue": median_hue,
        "center_hsv": center_color,
        "kind": "local_star_shape_or_center_color",
    }


def _background_signature(frame: np.ndarray) -> tuple[float, float]:
    """Return mean edge brightness and saturation as reveal context."""
    height, width = frame.shape[:2]
    band_x = max(1, int(width * 0.08))
    band_y = max(1, int(height * 0.08))
    edge_pixels = np.concatenate(
        (
            frame[:band_y, :, :].reshape(-1, 3),
            frame[-band_y:, :, :].reshape(-1, 3),
            frame[:, :band_x, :].reshape(-1, 3),
            frame[:, -band_x:, :].reshape(-1, 3),
        ),
        axis=0,
    )
    hsv = cv2.cvtColor(edge_pixels.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV)
    return (
        float(np.mean(hsv[:, :, 2])),
        float(np.mean(hsv[:, :, 1])),
    )


def _center_context_contrast(frame: np.ndarray) -> float:
    """Measure whether the center object stands out from its immediate backdrop."""
    if (
        not isinstance(frame, np.ndarray)
        or frame.size == 0
        or frame.ndim != 3
        or frame.shape[2] < 3
    ):
        return 0.0
    height, width = frame.shape[:2]
    minimum_side = min(height, width)
    outer_side = max(9, int(round(minimum_side * 0.36)))
    inner_side = max(5, int(round(minimum_side * 0.16)))
    cx, cy = width // 2, height // 2

    def crop(side):
        half = side // 2
        return frame[
            max(0, cy - half):min(height, cy + half + 1),
            max(0, cx - half):min(width, cx + half + 1),
            :3,
        ]

    outer = crop(outer_side)
    inner = crop(inner_side)
    if outer.size == 0 or inner.size == 0:
        return 0.0

    outer_half = outer.shape[0] // 2
    inner_half_y = inner.shape[0] // 2
    inner_half_x = inner.shape[1] // 2
    ring_parts = [
        outer[:max(0, outer_half - inner_half_y), :, :],
        outer[min(outer.shape[0], outer_half + inner_half_y + 1):, :, :],
        outer[:, :max(0, outer.shape[1] // 2 - inner_half_x), :],
        outer[:, min(outer.shape[1], outer.shape[1] // 2 + inner_half_x + 1):, :],
    ]
    ring_parts = [part.reshape(-1, 3) for part in ring_parts if part.size]
    if not ring_parts:
        return 0.0
    ring = np.concatenate(ring_parts, axis=0)
    center_color = np.median(inner.reshape(-1, 3), axis=0)
    surrounding_color = np.median(ring, axis=0)
    return float(np.linalg.norm(center_color - surrounding_color))



class AuraReferenceLibrary:
    def __init__(self, library_dir: str | Path):
        self.library_dir = Path(library_dir)
        self.catalog_path = self.library_dir / "catalog.json"
        self.auras: list[dict] = []
        self.reference_count = 0
        self.error: str | None = None
        self._orb = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self._matcher_local = threading.local()
        self.last_diagnostics: dict = {}
        self._load()

    @property
    def ready(self) -> bool:
        return bool(self.auras and self.reference_count)

    def _load(self) -> None:
        if not self.catalog_path.exists():
            self.error = "Local aura catalog not found"
            return
        try:
            catalog = json.loads(self.catalog_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            self.error = f"Could not read aura catalog: {exc}"
            return

        name_metadata = {}
        names_items = []
        names_path = self.library_dir / "aura_names.json"
        if names_path.exists():
            try:
                names_payload = json.loads(names_path.read_text(encoding="utf-8"))
                names_items = [
                    item for item in names_payload.get("auras", [])
                    if isinstance(item, dict) and item.get("name")
                ]
                for item in names_items:
                    keys = [item.get("name"), item.get("slug")]
                    keys.extend(item.get("aliases", []))
                    for key in keys:
                        if isinstance(key, str) and key.strip():
                            name_metadata[key.strip().casefold()] = item
            except (OSError, json.JSONDecodeError, TypeError):
                names_items = []

        catalog_entries = []
        for entry in catalog.get("auras", []):
            if not isinstance(entry, dict):
                continue
            local_images = [
                image for image in entry.get("images", [])
                if isinstance(image, dict)
                and "wiki" not in str(image.get("kind", "")).casefold()
                and not any(
                    image.get(key)
                    for key in (
                        "source_page", "wiki_file_page", "image_url",
                        "media_url", "source_video_url",
                    )
                )
            ]
            if local_images:
                entry["images"] = local_images
                entry.pop("cutscenes", None)
                catalog_entries.append(entry)

        local_names = {
            str(entry.get("name") or entry.get("slug", "")).casefold()
            for entry in catalog_entries
        }
        names_items = [
            item for item in names_items
            if item.get("source") == "user supplied"
            or str(item.get("name") or "").casefold() in local_names
            or item.get("reference_images")
        ]
        name_metadata = {}
        for item in names_items:
            keys = [item.get("name"), item.get("slug")]
            keys.extend(item.get("aliases", []))
            for key in keys:
                if isinstance(key, str) and key.strip():
                    name_metadata[key.strip().casefold()] = item

        existing_names = {
            str(item.get("name") or item.get("slug", "")).casefold()
            for item in catalog_entries
        }
        for item in names_items:
            custom_name = str(item.get("name", "")).strip()
            if custom_name and custom_name.casefold() not in existing_names:
                custom_slug = item.get("slug") or custom_name.lower().replace(" ", "-")
                catalog_entries.append({
                    "name": custom_name,
                    "slug": custom_slug,
                    "tier": item.get("tier"),
                    "images": [],
                })
                existing_names.add(custom_name.casefold())

        for entry in catalog_entries:
            aura_name = entry.get("name") or entry.get("slug", "Unknown")
            metadata = (
                name_metadata.get(str(aura_name).casefold())
                or name_metadata.get(str(entry.get("slug", "")).casefold())
                or {}
            )
            references = []
            image_entries = list(entry.get("images", []))
            for relative in metadata.get("reference_images", []):
                if isinstance(relative, str) and relative.strip():
                    image_entries.append({
                        "file": relative,
                        "kind": "custom aura reference",
                    })
            image_entries = [
                image_entry for image_entry in image_entries
                if isinstance(image_entry, dict)
                and "wiki" not in str(image_entry.get("kind", "")).casefold()
                and not any(
                    image_entry.get(key)
                    for key in (
                        "source_page", "wiki_file_page", "image_url",
                        "media_url", "source_video_url",
                    )
                )
            ]
            for image_entry in image_entries:
                relative = image_entry.get("file")
                if not relative:
                    continue
                image_path = (self.library_dir / relative).resolve()
                try:
                    image_path.relative_to(self.library_dir.resolve())
                except ValueError:
                    continue
                image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if image is None:
                    continue

                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                scale = min(1.0, 420.0 / max(image.shape[:2]))
                if scale < 1.0:
                    image = cv2.resize(
                        image,
                        (max(1, round(image.shape[1] * scale)),
                         max(1, round(image.shape[0] * scale))),
                        interpolation=cv2.INTER_AREA,
                    )

                reference_kind = str(
                    image_entry.get("kind") or "unknown"
                ).casefold()
                reference_star_points = image_entry.get("star_points")
                detected_reference_center = None
                detected_points = None
                detected_hue = None
                detected_center = None
                if "context" in reference_kind:
                    # Full-frame references often contain a centered star but
                    # very little texture (for example, a star on a dark sky).
                    # Record its geometry and tighter center samples so the
                    # star recognizer can provide a fallback when ORB has too
                    # few feature correspondences.
                    (
                        detected_points,
                        detected_hue,
                        detected_center,
                    ) = _detect_star_geometry(image)
                    detected_reference_center = detected_center
                    if reference_star_points is None:
                        reference_star_points = detected_points

                sample_fractions = (
                    (0.025, 0.04, 0.06, 0.08, 0.12)
                    if "context" in reference_kind
                    else (0.10, 0.18, 0.26)
                )
                reference_center_hsv = image_entry.get("center_hsv")
                if reference_center_hsv is None:
                    reference_center_hsv = _center_color_samples(
                        image, fractions=sample_fractions
                    )
                color_samples = (
                    reference_center_hsv
                    if isinstance(reference_center_hsv, list)
                    and reference_center_hsv
                    and isinstance(reference_center_hsv[0], list)
                    else _center_color_samples(
                        image, fractions=sample_fractions
                    )
                )
                if (
                    isinstance(reference_center_hsv, list)
                    and len(reference_center_hsv) >= 3
                    and not isinstance(reference_center_hsv[0], list)
                ):
                    color_samples.append(reference_center_hsv)
                if detected_reference_center is not None:
                    color_samples.append(detected_reference_center)
                # The visual matcher consumes these precomputed reference
                # features. Keeping them with each reference avoids rebuilding
                # ORB descriptors every frame and fixes the old color-only path.
                reference_feature_image = (
                    _context_crop(image)
                    if "context" in reference_kind
                    else image
                )
                reference_histogram = _hsv_histogram(reference_feature_image)
                reference_star_histogram, reference_background_ring_histogram = (
                    _center_star_background_histograms(image)
                )
                reference_center_gradient = _center_gradient_signature(image)
                reference_descriptors = _orb_descriptors(reference_feature_image)
                reference_background_luma, reference_background_saturation = (
                    _background_signature(image)
                )

                if (
                    detected_points is None
                    or detected_hue is None
                    or detected_center is None
                ):
                    extra_points, extra_hue, extra_center = _detect_star_geometry(image)
                    if detected_points is None:
                        detected_points = extra_points
                    if detected_hue is None:
                        detected_hue = extra_hue
                    if detected_center is None:
                        detected_center = extra_center
                if reference_star_points is None:
                    reference_star_points = detected_points
                if detected_reference_center is None:
                    detected_reference_center = detected_center

                if color_samples:
                    center_hsv = [
                        float(value)
                        for value in np.median(
                            np.asarray(color_samples, dtype=np.float32),
                            axis=0,
                        )
                    ]
                else:
                    center_hsv = None
                dominant_hue = (
                    float(detected_hue)
                    if detected_hue is not None
                    else (
                        float(center_hsv[0])
                        if center_hsv is not None and len(center_hsv) >= 3
                        else None
                    )
                )

                references.append({
                    "kind": image_entry.get("kind", "unknown"),
                    "star_points": reference_star_points,
                    "center_color_samples": color_samples,
                    "center_hsv": center_hsv,
                    "dominant_hue": dominant_hue,
                    "hist": reference_histogram,
                    "star_hist": reference_star_histogram,
                    "center_gradient": reference_center_gradient,
                    "center_crop_signatures": _center_crop_signatures(
                        image,
                        fractions=(
                            _CENTER_CROP_CONTEXT_FRACTIONS
                            if "context" in reference_kind
                            else _CENTER_CROP_REFERENCE_FRACTIONS
                        ),
                    ),
                    "center_crop_same_scale": "context" in reference_kind,
                    "background_ring_hist": reference_background_ring_histogram,
                    "context_hist": (
                        reference_histogram
                        if "context" in reference_kind else None
                    ),
                    "context_tiles": (
                        _context_tile_histograms(reference_feature_image)
                        if "context" in reference_kind else None
                    ),
                    "center_hist": (
                        _hsv_histogram(_center_crops(image)[1])
                        if "context" in reference_kind else None
                    ),
                    "spatial_lab": (
                        _spatial_lab_signature(reference_feature_image)
                        if "context" in reference_kind else None
                    ),
                    "descriptors": reference_descriptors,
                    "background_luma": reference_background_luma,
                    "background_saturation": reference_background_saturation,
                })


            if references:
                self.auras.append({
                    "name": metadata.get("name") or aura_name,
                    "slug": entry.get("slug", ""),
                    "tier": metadata.get("tier") or entry.get("tier"),
                    "rarity": metadata.get("rarity"),
                    "references": references,
                })
                self.reference_count += len(references)

        if not self.ready:
            self.error = "Aura catalog has no readable reference images"

    def _frame_signature(self, frame: np.ndarray) -> dict:
        # Match the reference loader's 420px working size. Full-resolution
        # 1080p/4K frames were rebuilding identical features at far higher cost.
        analysis_frame = _resize_recognition_frame(frame, maximum_dimension=420)
        crops = _center_crops(analysis_frame)
        context_image = _context_crop(analysis_frame)

        crop_features = []
        for index, crop in enumerate(crops):
            crop_features.append({
                "hist": _hsv_histogram(crop),
                # Only the middle crop is used by non-context references.
                "descriptors": (
                    _orb_descriptors(crop) if index == 1 else None
                ),
            })

        star_histogram, background_ring_histogram = (
            _center_star_background_histograms(analysis_frame)
        )
        center_gradient = _center_gradient_signature(analysis_frame)
        star_points, star_hue, center_hsv = _detect_star_geometry(
            analysis_frame
        )
        observed_center_samples = _center_color_samples(
            analysis_frame, fractions=(0.025, 0.04, 0.06), center=(0.5, 0.5)
        )
        visible_center_samples = [
            sample for sample in observed_center_samples
            if int(sample[2]) >= 72
            or (int(sample[1]) >= 65 and int(sample[2]) >= 48)
        ]
        if center_hsv is None and visible_center_samples:
            center_hsv = visible_center_samples[len(visible_center_samples) // 2]
        if center_hsv is None and center_gradient is not None:
            center_hsv = center_gradient.get("center_hsv")
        if star_hue is None and center_hsv is not None:
            star_hue = float(center_hsv[0])

        center_contrast = _center_context_contrast(analysis_frame)
        background_luma, background_saturation = _background_signature(
            analysis_frame
        )
        return {
            "crops": crop_features,
            "context_hist": _hsv_histogram(context_image),
            "context_tiles": _context_tile_histograms(context_image),
            "center_hist": crop_features[1]["hist"],
            "context_descriptors": _orb_descriptors(context_image),
            "star_hist": star_histogram,
            "center_gradient": center_gradient,
            "center_gradient_strength": (
                float(center_gradient.get("strength") or 0.0)
                if center_gradient is not None else 0.0
            ),
            "center_gradient_coverage": (
                float(center_gradient.get("coverage") or 0.0)
                if center_gradient is not None else 0.0
            ),
            "background_ring_hist": background_ring_histogram,
            "spatial_lab": _spatial_lab_signature(context_image),
            "star_points": star_points,
            "star_hue": star_hue,
            "center_hsv": center_hsv,
            "center_contrast": center_contrast,
            "background_luma": background_luma,
            "background_saturation": background_saturation,
        }

    def _thread_matcher(self):
        """Return a BFMatcher owned by the current worker thread."""
        local = getattr(self, "_matcher_local", None)
        if local is None:
            return self._orb
        matcher = getattr(local, "matcher", None)
        if matcher is None:
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            local.matcher = matcher
        return matcher

    def _coarse_reference_score(self, signature: dict, reference: dict) -> float:
        context_hist = signature.get("context_hist")
        reference_context_hist = reference.get("context_hist")
        if context_hist is not None and reference_context_hist is not None:
            full_frame_color_score = _hist_similarity(
                context_hist, reference_context_hist
            )
            query_center_hist = signature.get("center_hist")
            reference_center_hist = reference.get("center_hist")
            if query_center_hist is not None and reference_center_hist is not None:
                center_color_score = _hist_similarity(
                    query_center_hist, reference_center_hist
                )
            else:
                center_color_score = max(
                    _hist_similarity(crop["hist"], reference["hist"])
                    for crop in signature["crops"]
                )
            tile_score = _context_tiles_similarity(
                signature.get("context_tiles"),
                reference.get("context_tiles"),
            )
            if tile_score is None:
                tile_score = full_frame_color_score
            color_score = (
                0.28 * full_frame_color_score
                + 0.52 * tile_score
                + 0.20 * center_color_score
            )
        else:
            color_score = max(
                _hist_similarity(crop["hist"], reference["hist"])
                for crop in signature["crops"]
            )

        # Compare the central star region separately from the ring around it.
        # Missing legacy features remain neutral rather than penalizing older
        # references that have not yet been rebuilt.
        star_hist_score = _hist_similarity(
            signature.get("star_hist"), reference.get("star_hist")
        )
        if signature.get("star_hist") is None or reference.get("star_hist") is None:
            star_hist_score = 0.5
        background_ring_score = _hist_similarity(
            signature.get("background_ring_hist"),
            reference.get("background_ring_hist"),
        )
        if (
            signature.get("background_ring_hist") is None
            or reference.get("background_ring_hist") is None
        ):
            background_ring_score = 0.5

        luma_delta = abs(
            signature["background_luma"] - reference["background_luma"]
        ) / 255.0
        saturation_delta = abs(
            signature["background_saturation"]
            - reference["background_saturation"]
        ) / 255.0
        background_level_score = max(
            0.0, 1.0 - (0.7 * luma_delta + 0.3 * saturation_delta)
        )

        spatial_score = _spatial_lab_similarity(
            signature.get("spatial_lab"), reference.get("spatial_lab")
        )
        gradient_score = _spatial_gradient_similarity(
            signature.get("spatial_lab"), reference.get("spatial_lab")
        )
        center_gradient_score = _center_gradient_similarity(
            signature.get("center_gradient"),
            reference.get("center_gradient"),
        )
        if spatial_score is None:
            spatial_score = 0.5
        if gradient_score is None:
            gradient_score = 0.5
        if center_gradient_score is None:
            center_gradient_score = 0.5

        # Compare the star itself separately from the full-scene gradient.
        regional_star_score = (
            0.34 * color_score
            + 0.15 * star_hist_score
            + 0.18 * spatial_score
            + 0.11 * gradient_score
            + 0.22 * center_gradient_score
        )
        background_score = (
            0.58 * background_level_score + 0.42 * background_ring_score
        )

        star_hue_score = 0.5
        if (
            signature.get("star_hue") is not None
            and reference.get("dominant_hue") is not None
        ):
            hue_delta = abs(
                signature["star_hue"] - reference["dominant_hue"]
            )
            hue_delta = min(hue_delta, 180.0 - hue_delta)
            star_hue_score = max(0.0, 1.0 - hue_delta / 90.0)

        return (
            0.62 * regional_star_score
            + 0.28 * background_score
            + 0.10 * star_hue_score
        )

    def _score_reference(self, signature: dict, reference: dict) -> float:
        coarse_score = self._coarse_reference_score(signature, reference)
        reference_kind = str(reference.get("kind", "")).casefold()
        if "context" in reference_kind:
            query_descriptors = signature.get("context_descriptors")
            if query_descriptors is None:
                query_descriptors = signature["crops"][1]["descriptors"]
        else:
            query_descriptors = signature["crops"][1]["descriptors"]
        orb_score = _orb_similarity(
            query_descriptors,
            reference["descriptors"],
            self._thread_matcher(),
        )

        # Point geometry and center color are independent cues. Use both when
        # available; either can still contribute when the other is unclear.
        star_features = []
        observed_points = signature["star_points"]
        reference_points = reference["star_points"]
        if observed_points is not None and reference_points is not None:
            star_features.append(
                1.0 if abs(int(observed_points) - int(reference_points)) <= 1
                else 0.0
            )
        center_color_score = _center_color_similarity(
            signature.get("center_hsv"),
            reference.get("center_hsv"),
        )
        if center_color_score is not None:
            star_features.append(center_color_score)
        center_gradient_score = _center_gradient_similarity(
            signature.get("center_gradient"),
            reference.get("center_gradient"),
        )
        if center_gradient_score is not None:
            star_features.append(center_gradient_score)
        star_score = float(np.mean(star_features)) if star_features else 0.5

        reference_kind = str(reference.get("kind", "")).lower()
        if "star crop" in reference_kind:
            # A manually supplied star crop has no surrounding scene context.
            # Preserve a strong direct color or geometry match instead of
            # averaging it down with a weaker gradient feature.
            star_score = max(star_features) if star_features else 0.5
            return 0.10 * coarse_score + 0.05 * orb_score + 0.85 * star_score
        if "star full context" in reference_kind:
            return 0.60 * coarse_score + 0.20 * orb_score + 0.20 * star_score
        return 0.70 * coarse_score + 0.22 * orb_score + 0.08 * star_score


    def _score_aura(self, signature: dict, aura: dict) -> float:
        visual_score = max(
            self._score_reference(signature, reference)
            for reference in aura["references"]
        )

        # The per-image star comparison above is supporting evidence only.
        # Do not assume all auras in a rarity tier share an identical cutscene.
        return float(np.clip(visual_score, 0.0, 1.0))

    def _recognize_center_color_candidate(self, frames: list[np.ndarray]) -> dict | None:
        """Return a diagnostic-only nearest center-color candidate.

        Color similarity alone is not sufficient to assign an aura name: many
        reveals share similar star colors, and a nearest-neighbor always exists.
        The live recognizer below uses multi-frame visual references instead.
        
        The reveal star is searched in a small grid around the screen center.
        The same location must produce a consistent candidate across frames.
        This remains a single pass over the local library per reveal.
        """
        if not self.ready or len(frames) < 2:
            return None

        positions = tuple(
            (x, y)
            for y in (0.38, 0.44, 0.50, 0.56, 0.62)
            for x in (0.38, 0.44, 0.50, 0.56, 0.62)
        )
        sample_fractions = (0.025, 0.04, 0.065, 0.09)
        frame_results: list[dict] = []
        positional_totals: dict[tuple[int, tuple[float, float]], list[float]] = {}
        positional_colors: dict[tuple[int, tuple[float, float]], list[list[int]]] = {}

        for frame in frames:
            if not isinstance(frame, np.ndarray) or frame.size == 0:
                continue

            # Convert the full frame once, not once for every grid position.
            hsv_frame = cv2.cvtColor(frame[:, :, :3], cv2.COLOR_RGB2HSV)
            frame_best_by_aura: dict[int, tuple[float, tuple[float, float], list[int]]] = {}
            for position in positions:
                observed_colors = _center_color_samples_from_hsv(
                    hsv_frame,
                    fractions=sample_fractions,
                    center=position,
                )
                if not observed_colors:
                    continue

                for aura_index, aura in enumerate(self.auras):
                    best_score = 0.0
                    best_observed = None
                    for reference in aura["references"]:
                        reference_colors = reference.get("center_color_samples", [])
                        for observed in observed_colors:
                            for reference_color in reference_colors:
                                similarity = _center_color_similarity(
                                    observed, reference_color
                                )
                                if similarity is not None and similarity > best_score:
                                    best_score = similarity
                                    best_observed = observed

                    key = (aura_index, position)
                    positional_totals.setdefault(key, []).append(best_score)
                    if best_observed is not None:
                        positional_colors.setdefault(key, []).append(best_observed)

                    previous = frame_best_by_aura.get(aura_index)
                    if previous is None or best_score > previous[0]:
                        frame_best_by_aura[aura_index] = (
                            best_score, position, best_observed or [0, 0, 0]
                        )

            if frame_best_by_aura:
                winner = max(
                    frame_best_by_aura,
                    key=lambda index: frame_best_by_aura[index][0],
                )
                frame_results.append({
                    "winner": winner,
                    "score": frame_best_by_aura[winner][0],
                    "position": frame_best_by_aura[winner][1],
                })

        if not frame_results:
            return None

        ranked_positions = []
        for (aura_index, position), values in positional_totals.items():
            strongest = sorted(values, reverse=True)[:3]
            score = float(np.mean(strongest)) if strongest else 0.0
            ranked_positions.append((score, aura_index, position))
        ranked_positions.sort(reverse=True, key=lambda item: item[0])
        if not ranked_positions:
            return None

        best_score, best_index, best_position = ranked_positions[0]
        aura_votes: dict[int, int] = {}
        for frame_result in frame_results:
            winner = frame_result["winner"]
            aura_votes[winner] = aura_votes.get(winner, 0) + 1

        runner_up_scores = {}
        for score, aura_index, _position in ranked_positions:
            if aura_index != best_index:
                runner_up_scores[aura_index] = max(
                    score, runner_up_scores.get(aura_index, 0.0)
                )
        second_score = max(runner_up_scores.values(), default=0.0)
        vote_count = aura_votes.get(best_index, 0)
        stability = vote_count / len(frame_results)
        key = (best_index, best_position)
        colors = positional_colors.get(key, [])
        observed_hsv = (
            [int(round(float(value))) for value in np.median(
                np.asarray(colors, dtype=np.float32), axis=0
            )]
            if colors else None
        )
        top_matches = []
        seen = set()
        for score, aura_index, _position in ranked_positions:
            if aura_index in seen:
                continue
            seen.add(aura_index)
            candidate = self.auras[aura_index]
            top_matches.append({
                "name": candidate["name"],
                "score": float(score),
                "votes": int(aura_votes.get(aura_index, 0)),
            })
            if len(top_matches) >= 3:
                break

        aura = self.auras[best_index]
        return {
            "name": aura["name"],
            "tier": aura.get("tier"),
            "recognition_basis": "center_color_grid",
            "confidence": best_score,
            "visual_score": best_score,
            "stability": stability,
            "margin": best_score - second_score,
            "rarity": aura.get("rarity"),
            "votes": vote_count,
            "samples": len(frame_results),
            "star_points": None,
            "observed_hsv": observed_hsv,
            "match_position": [
                int(round(best_position[0] * 100)),
                int(round(best_position[1] * 100)),
            ],
            "top_matches": top_matches,
        }
    def _coarse_aura_upper_bound(self, signature: dict, aura: dict) -> float:
        """Upper bound an aura's final score without running ORB matching."""
        upper_bounds = []
        for reference in aura.get("references", []):
            coarse = self._coarse_reference_score(signature, reference)
            kind = str(reference.get("kind", "")).casefold()
            if "star crop" in kind:
                upper = 0.46 * coarse + 0.54
            elif "star full context" in kind:
                upper = 0.60 * coarse + 0.40
            else:
                upper = 0.70 * coarse + 0.30
            upper_bounds.append(float(upper))
        return max(upper_bounds, default=0.0)

    def _parallel_map(self, function, values):
        values = list(values)
        workers = _recognition_worker_count(len(values))
        if workers <= 1:
            return [function(value) for value in values]
        with ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="JaneAuraMatch",
        ) as executor:
            return list(executor.map(function, values))

    def _score_frame_signature(self, signature: dict) -> dict:
        # Each frame is independent. The outer ThreadPoolExecutor evaluates
        # several of these at once, with a separate BFMatcher per worker.
        ranked_bounds = [
            (self._coarse_aura_upper_bound(signature, aura), index)
            for index, aura in enumerate(self.auras)
        ]
        ranked_bounds.sort(reverse=True)
        exact_scores = []

        for rank_position, (_upper_bound, aura_index) in enumerate(ranked_bounds):
            score = float(self._score_aura(signature, self.auras[aura_index]))
            exact_scores.append((score, aura_index))
            if len(exact_scores) < 2:
                continue

            current_ranked = sorted(exact_scores, reverse=True)
            second_exact_score = current_ranked[1][0]
            next_upper_bound = (
                ranked_bounds[rank_position + 1][0]
                if rank_position + 1 < len(ranked_bounds)
                else -1.0
            )
            if second_exact_score > next_upper_bound + 1e-9:
                break

        exact_scores.sort(reverse=True)
        if not exact_scores:
            return {
                "winner": None,
                "score": 0.0,
                "margin": 0.0,
                "star_points": signature.get("star_points"),
                "star_hue": signature.get("star_hue"),
                "center_hsv": signature.get("center_hsv"),
                "background_luma": signature.get("background_luma", 0.0),
                "background_saturation": signature.get("background_saturation", 0.0),
                "top_candidates": [],
            }

        best_score, best_index = exact_scores[0]
        next_score = exact_scores[1][0] if len(exact_scores) > 1 else 0.0
        margin = best_score - next_score
        return {
            # Keep the best candidate from this frame even when the
            # per-frame margin is small. Animated cutscenes can make two
            # references temporarily look alike; the sequence-level consensus
            # below decides whether one identity is consistently stronger.
            "winner": best_index if best_score >= 0.54 else None,
            "score": best_score,
            "margin": margin,
            "star_points": signature.get("star_points"),
            "star_hue": signature.get("star_hue"),
            "center_hsv": signature.get("center_hsv"),
            "background_luma": signature.get("background_luma", 0.0),
            "background_saturation": signature.get("background_saturation", 0.0),
            "top_candidates": [
                (index, score) for score, index in exact_scores[:3]
            ],
        }

    def _recognize_center_crops(self, frames: list[np.ndarray]) -> dict | None:
        """Quickly rank frames by the center crop, ignoring unrelated HUD frames."""
        aura_references = [
            [
                (
                    reference.get("center_crop_signatures"),
                    bool(reference.get("center_crop_same_scale")),
                )
                for reference in aura.get("references", [])
                if (
                    reference.get("center_crop_signatures")
                    and reference.get("center_crop_same_scale")
                )
            ]
            for aura in self.auras
        ]
        if not any(aura_references):
            return None

        frame_results: list[dict] = []
        for frame_number, frame in enumerate(frames):
            analysis_frame = _resize_recognition_frame(
                frame, maximum_dimension=420
            )
            # One 72px center crop per frame; no shape detection and no
            # repeated crop-scale comparisons on gameplay/HUD frames.
            query_signatures = _center_crop_signatures(analysis_frame)
            if not query_signatures:
                continue

            scores = []
            for references in aura_references:
                best_score = max(
                    (
                        _center_crop_similarity(
                            query_signatures,
                            reference_signatures,
                            same_scale=same_scale,
                        )
                        for reference_signatures, same_scale in references
                    ),
                    default=0.0,
                )
                scores.append(float(best_score))
            if not scores:
                continue

            ranked_scores = sorted(scores, reverse=True)
            best_score = ranked_scores[0]
            second_score = ranked_scores[1] if len(ranked_scores) > 1 else 0.0
            frame_results.append({
                "frame_number": frame_number,
                "scores": scores,
                "best_score": best_score,
                "frame_margin": best_score - second_score,
                "winner": (
                    int(np.argmax(scores))
                    if best_score - second_score >= 0.08 else None
                ),
            })

        if not frame_results:
            self.last_diagnostics = {
                "reason": "No usable center crops could be compared.",
                "top_matches": [],
                "frames": 0,
                "frames_dropped": len(frames),
            }
            return None

        # Gameplay/HUD frames normally have a much weaker match to every
        # saved aura center. Keep only the strongest center-crop candidates.
        # This is a ranking pass, not a star detector: gradients and unusual
        # silhouettes are accepted whenever their actual crop matches.
        strongest_score = max(item["best_score"] for item in frame_results)
        frame_floor = max(0.82, strongest_score - 0.12)
        candidates = [
            item for item in frame_results
            if item["best_score"] >= frame_floor
        ]
        candidates.sort(
            key=lambda item: (item["best_score"], item["frame_margin"]),
            reverse=True,
        )
        candidates = candidates[:8]

        if not candidates:
            self.last_diagnostics = {
                "reason": "No frame's center crop resembled a saved aura reference.",
                "top_matches": [],
                "frames": len(frame_results),
                "frames_dropped": len(frame_results),
            }
            return None

        frame_count = len(candidates)
        aggregate = []
        vote_counts = []
        for aura_index in range(len(self.auras)):
            values = [
                float(item["scores"][aura_index])
                for item in candidates
            ]
            # Score every selected reveal-like frame equally. Do not let one
            # unusually similar HUD frame dominate by trimming each aura's
            # weakest observations independently.
            aggregate.append(float(np.mean(values)))
            vote_counts.append(sum(
                1 for item in candidates if item["winner"] == aura_index
            ))

        ranked = sorted(
            range(len(self.auras)),
            key=lambda index: aggregate[index],
            reverse=True,
        )
        best_index = ranked[0]
        best_score = float(aggregate[best_index])
        second_score = (
            float(aggregate[ranked[1]]) if len(ranked) > 1 else 0.0
        )
        margin = best_score - second_score
        stability = vote_counts[best_index] / frame_count

        top_matches = [
            {
                "name": self.auras[index]["name"],
                "score": float(aggregate[index]),
                "votes": int(vote_counts[index]),
                "top_frames": int(vote_counts[index]),
            }
            for index in ranked[:3]
        ]
        dropped_frames = max(0, len(frame_results) - frame_count)

        if best_score < 0.82:
            self.last_diagnostics = {
                "reason": (
                    f"Best center-crop match was {best_score:.1%} "
                    "(need 82%)."
                ),
                "top_matches": top_matches,
                "frames": frame_count,
                "frames_considered": len(frame_results),
                "frames_dropped": dropped_frames,
                "score": best_score,
                "margin": margin,
            }
            return None
        if len(ranked) > 1 and margin < 0.10:
            self.last_diagnostics = {
                "reason": (
                    f"winner led the runner-up by {margin:.1%} "
                    "(need a clear 10% center-crop margin)."
                ),
                "top_matches": top_matches,
                "frames": frame_count,
                "frames_considered": len(frame_results),
                "frames_dropped": dropped_frames,
                "score": best_score,
                "margin": margin,
            }
            return None

        decisive_votes = int(vote_counts[best_index])
        required_decisive_votes = max(2, int(math.ceil(frame_count * 0.60)))
        if frame_count > 1 and decisive_votes < required_decisive_votes:
            self.last_diagnostics = {
                "reason": (
                    f"only {decisive_votes}/{frame_count} reveal-like frames "
                    f"clearly favored this aura (need {required_decisive_votes})."
                ),
                "top_matches": top_matches,
                "frames": frame_count,
                "frames_considered": len(frame_results),
                "frames_dropped": dropped_frames,
                "score": best_score,
                "margin": margin,
                "decisive_votes": decisive_votes,
                "required_decisive_votes": required_decisive_votes,
            }
            return None

        # A lone frame is accepted only for an exceptionally clear match.
        if frame_count == 1:
            only = candidates[0]
            if best_score < 0.97 or only["frame_margin"] < 0.14:
                self.last_diagnostics = {
                    "reason": (
                        "Only one clean reveal frame was found and its center "
                        "match was not decisive enough."
                    ),
                    "top_matches": top_matches,
                    "frames": frame_count,
                    "frames_considered": len(frame_results),
                    "frames_dropped": dropped_frames,
                    "score": best_score,
                    "margin": margin,
                }
                return None

        aura = self.auras[best_index]
        self.last_diagnostics = {
            "reason": "Nearest center crop reference confirmed.",
            "top_matches": top_matches,
            "frames": frame_count,
            "frames_considered": len(frame_results),
            "frames_dropped": dropped_frames,
            "score": best_score,
            "margin": margin,
            "votes": int(vote_counts[best_index]),
            "decisive_votes": decisive_votes,
            "required_decisive_votes": required_decisive_votes,
            "stability": stability,
        }
        return {
            "name": aura["name"],
            "tier": aura.get("tier"),
            "rarity": aura.get("rarity"),
            "recognition_basis": "center_star_color",
            "verification_basis": "center_crop_nearest",
            "confidence": best_score,
            "visual_score": best_score,
            "stability": stability,
            "margin": margin,
            "votes": int(vote_counts[best_index]),
            "samples": frame_count,
            "frames_considered": len(frame_results),
            "frames_dropped": dropped_frames,
            "star_points": None,
            "center_hsv": None,
            "background_luma": 0.0,
            "match_position": [50, 50],
            "top_matches": top_matches,
        }

    def _recognize_image_references(self, frames: list[np.ndarray]) -> dict | None:
        self.last_diagnostics = {
            "reason": "At least four usable reveal frames are required.",
            "top_matches": [],
            "frames": 0,
        }
        if not (self.auras and self.reference_count) or len(frames) < 4:
            return None

        valid_frames = [
            frame for frame in frames
            if isinstance(frame, np.ndarray) and frame.size
        ]
        signatures = self._parallel_map(self._frame_signature, valid_frames)
        if len(signatures) < 4:
            self.last_diagnostics = {
                "reason": "Fewer than four usable frame signatures were produced.",
                "top_matches": [],
                "frames": len(signatures),
            }
            return None

        # Use multiple CPU workers for both feature extraction and catalogue
        # matching. Per-frame cutoffs are deliberately modest; the final name
        # still needs repeated votes, an aggregate score, and a clear margin.
        # This tolerates animation/capture variation without accepting a
        # single-frame match as an aura identity.
        per_frame = self._parallel_map(
            self._score_frame_signature, signatures
        )

        votes: dict[int, int] = {}
        scores: dict[int, list[float]] = {}
        top_frame_counts: dict[int, int] = {}
        top_frame_scores: dict[int, list[float]] = {}
        for result in per_frame:
            for rank, (candidate_index, candidate_score) in enumerate(
                result.get("top_candidates", [])
            ):
                if rank == 0:
                    top_frame_counts[candidate_index] = (
                        top_frame_counts.get(candidate_index, 0) + 1
                    )
                    top_frame_scores.setdefault(candidate_index, []).append(
                        float(candidate_score)
                    )
            winner = result["winner"]
            if winner is not None:
                votes[winner] = votes.get(winner, 0) + 1
                scores.setdefault(winner, []).append(result["score"])

        def build_top_matches(indices):
            return [
                {
                    "name": self.auras[index]["name"],
                    "score": float(np.mean(
                        top_frame_scores.get(index)
                        or scores.get(index)
                        or [0.0]
                    )),
                    "top_frames": int(top_frame_counts.get(index, 0)),
                    "votes": int(votes.get(index, 0)),
                }
                for index in indices
            ]

        diagnostic_indices = sorted(
            set(top_frame_counts) | set(votes),
            key=lambda index: (
                votes.get(index, 0),
                top_frame_counts.get(index, 0),
                float(np.mean(
                    top_frame_scores.get(index)
                    or scores.get(index)
                    or [0.0]
                )),
            ),
            reverse=True,
        )
        top_matches = build_top_matches(diagnostic_indices[:3])

        if len(per_frame) < 4:
            self.last_diagnostics = {
                "reason": "Fewer than four valid frames survived signature extraction.",
                "top_matches": top_matches,
                "frames": len(per_frame),
            }
            return None

        ranked = sorted(
            votes,
            key=lambda index: (
                votes[index] / len(per_frame),
                float(np.mean(scores[index])),
            ),
            reverse=True,
        )
        if not ranked:
            self.last_diagnostics = {
                "reason": (
                    "No frame produced a decisive aura match: each needs at "
                    "least 54% similarity and a 6-point lead over its runner-up."
                ),
                "top_matches": top_matches,
                "frames": len(per_frame),
                "thresholds": {
                    "per_frame_score": 0.54,
                    "runner_up_margin": 0.06,
                },
            }
            return None

        best_index = ranked[0]
        second_votes = votes[ranked[1]] if len(ranked) > 1 else 0
        stability = votes[best_index] / len(per_frame)
        mean_score = float(np.mean(scores[best_index]))
        best_margin = float(np.mean([
            result["margin"]
            for result in per_frame
            if result["winner"] == best_index
        ]))
        confidence = 0.70 * mean_score + 0.30 * stability

        winning_references = self.auras[best_index].get("references", [])
        winning_has_context = any(
            "context" in str(reference.get("kind", "")).casefold()
            for reference in winning_references
        )
        winning_has_star_reference = any(
            reference.get("star_points") is not None
            for reference in winning_references
        )
        geometry_votes = sum(
            1 for signature in signatures
            if signature.get("star_points") is not None
        )
        minimum_geometry_votes = max(2, int(math.ceil(len(signatures) * 0.20)))
        center_gradient_votes = sum(
            1 for signature in signatures
            if (
                float(signature.get("center_gradient_strength") or 0.0) >= 12.0
                and float(signature.get("center_gradient_coverage") or 0.0) >= 0.035
            )
        )
        center_presence_votes = sum(
            1 for signature in signatures
            if (
                signature.get("center_hsv") is not None
                and (
                    float(signature.get("center_contrast") or 0.0) >= 24.0
                    or (
                        float(signature.get("center_gradient_strength") or 0.0) >= 12.0
                        and float(signature.get("center_gradient_coverage") or 0.0) >= 0.035
                    )
                )
            )
        )
        minimum_center_votes = max(2, int(math.ceil(len(signatures) * 0.50)))
        required_votes = max(3, int(math.ceil(len(per_frame) * 0.50)))

        rejection_reasons = []
        if (
            winning_has_star_reference
            and geometry_votes < minimum_geometry_votes
            and center_gradient_votes < minimum_geometry_votes
        ):
            rejection_reasons.append(
                f"star geometry appeared in {geometry_votes}/{len(signatures)} "
                f"frames and gradient evidence in {center_gradient_votes}/"
                f"{len(signatures)} frames (need {minimum_geometry_votes})"
            )
        if (
            not winning_has_context
            and not winning_has_star_reference
            and center_presence_votes < minimum_center_votes
        ):
            rejection_reasons.append(
                f"center star evidence appeared in {center_presence_votes}/"
                f"{len(signatures)} frames (need {minimum_center_votes})"
            )
        if votes[best_index] < required_votes:
            rejection_reasons.append(
                f"best candidate won {votes[best_index]}/{len(per_frame)} frames "
                f"(need {required_votes})"
            )
        if stability < 0.50:
            rejection_reasons.append(
                f"frame agreement was {stability:.0%} (need 50%)"
            )
        if mean_score < 0.54:
            rejection_reasons.append(
                f"average similarity was {mean_score:.0%} (need 54%)"
            )
        if len(ranked) > 1 and votes[best_index] <= second_votes:
            rejection_reasons.append(
                f"top candidates tied on frame votes ({votes[best_index]} each)"
            )
        if best_margin < 0.06 - 1e-9:
            rejection_reasons.append(
                f"winner led the runner-up by {best_margin:.1%} (need 6%)"
            )

        if rejection_reasons:
            self.last_diagnostics = {
                "reason": "; ".join(rejection_reasons),
                "top_matches": build_top_matches(ranked[:3]),
                "frames": len(per_frame),
                "score": mean_score,
                "margin": best_margin,
                "votes": votes[best_index],
                "required_votes": required_votes,
                "stability": stability,
                "geometry_votes": geometry_votes,
                "center_gradient_votes": center_gradient_votes,
                "center_presence_votes": center_presence_votes,
                "thresholds": {
                    "average_score": 0.54,
                    "frame_agreement": 0.50,
                    "runner_up_margin": 0.06,
                },
            }
            return None

        winning_frames = [
            result for result in per_frame
            if result["winner"] == best_index
        ]
        star_votes = [
            result["star_points"] for result in winning_frames
            if result["star_points"] is not None
        ]
        star_points = None
        if star_votes:
            star_points = max(set(star_votes), key=star_votes.count)

        aura = self.auras[best_index]
        self.last_diagnostics = {
            "reason": "Aura confirmed.",
            "top_matches": build_top_matches(ranked[:3]),
            "frames": len(per_frame),
            "score": mean_score,
            "margin": best_margin,
            "votes": votes[best_index],
            "stability": stability,
        }
        return {
            "name": aura["name"],
            "tier": aura.get("tier"),
            "recognition_basis": "image_references",
            "confidence": confidence,
            "visual_score": mean_score,
            "stability": stability,
            "margin": best_margin,
            "rarity": aura.get("rarity"),
            "votes": votes[best_index],
            "samples": len(per_frame),
            "star_points": star_points,
            "center_hsv": (
                [int(round(float(value))) for value in np.median(
                    np.asarray([
                        item["center_hsv"] for item in winning_frames
                        if item.get("center_hsv") is not None
                    ], dtype=np.float32),
                    axis=0,
                )]
                if any(item.get("center_hsv") is not None for item in winning_frames)
                else None
            ),
            "background_luma": float(np.mean([
                item["background_luma"] for item in winning_frames
            ])),
        }

    def recognize(self, frames: list[np.ndarray]) -> dict | None:
        """Name ordinary auras only from repeated local visual-reference matches.

        Center color is supporting evidence, not an identity signal: several
        auras share similar colors. Chromatic and Virtual: Fatal Error are
        recognized by their dedicated sequence detectors before this method.
        """
        if not self.ready or not isinstance(frames, (list, tuple)):
            return None

        usable = [
            frame for frame in frames
            if isinstance(frame, np.ndarray)
            and frame.size
            and frame.ndim == 3
            and frame.shape[2] >= 3
        ]
        if len(usable) < 4:
            return None

        captured_count = len(usable)
        # The fast center-only path is reserved for full cutscene
        # screenshots. User-added isolated star crops keep the dedicated
        # reference matcher so their different framing is not miscompared.
        has_center_crop_references = any(
            reference.get("center_crop_signatures")
            and reference.get("center_crop_same_scale")
            for aura in self.auras
            for reference in aura.get("references", [])
        )

        if has_center_crop_references:
            # Use up to 24 actual capture frames so brief reveals aren't lost
            # among HUD/gameplay pre-roll. The center matcher filters them.
            maximum_center_frames = 24
            if len(usable) > maximum_center_frames:
                indexes = np.linspace(
                    0, len(usable) - 1, maximum_center_frames,
                    dtype=np.float64,
                )
                selected = [usable[int(round(index))] for index in indexes]
            else:
                selected = usable
            result = self._recognize_center_crops(selected)
        else:
            maximum_analysis_frames = 8
            if captured_count > maximum_analysis_frames:
                indexes = np.linspace(
                    0, captured_count - 1, maximum_analysis_frames,
                    dtype=np.float64,
                )
                selected_indexes = sorted({
                    int(round(index)) for index in indexes
                })
                selected = [usable[index] for index in selected_indexes]
            else:
                selected = usable
            result = self._recognize_image_references(selected)
        if result is None:
            return None

        # Keep the existing UI/API basis label stable. The actual name is
        # accepted by the local visual matcher above, with center-star features
        # used as a secondary verification signal.
        result["recognition_basis"] = "center_star_color"
        if result.get("verification_basis") != "center_crop_nearest":
            result["verification_basis"] = "local_visual_references"
        result["match_position"] = [50, 50]
        result["analysis_frames"] = len(selected)
        result["captured_frames"] = captured_count
        return result
