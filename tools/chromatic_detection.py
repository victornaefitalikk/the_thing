"""Chromatic-specific star-template and RGB-animation recognition.

This detector intentionally separates shape matching from color tracking:
the template locates the reveal star in grayscale, then only that matched
region is sampled for RGB changes across the captured reveal frames.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def _default_template_path() -> Path | None:
    root = Path(__file__).resolve().parents[1]
    candidates = (
        root / "star)template.png",
        root / "startemplate.png",
        root / "star_template.png",
        root / "assets" / "startemplate.png",
        root / "assets" / "star_template.png",
    )
    return next((path for path in candidates if path.is_file()), None)


def _extract_star_crop(template: np.ndarray) -> np.ndarray | None:
    """Crop the largest bright, center-near component from the screenshot template."""
    if not isinstance(template, np.ndarray) or template.size == 0:
        return None

    if template.ndim == 3:
        gray = cv2.cvtColor(template[:, :, :3], cv2.COLOR_BGR2GRAY)
    elif template.ndim == 2:
        gray = template
    else:
        return None

    height, width = gray.shape[:2]
    if min(height, width) < 32:
        return None

    softened = cv2.GaussianBlur(gray, (5, 5), 0)
    threshold = max(18, int(round(float(np.max(softened)) * 0.12)))
    _threshold, binary = cv2.threshold(
        softened, threshold, 255, cv2.THRESH_BINARY
    )
    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    if count <= 1:
        return None

    image_center = np.array([width / 2.0, height / 2.0], dtype=np.float32)
    candidates = []
    for index in range(1, count):
        x, y, box_width, box_height, area = [
            int(value) for value in stats[index]
        ]
        if area < max(20, int(width * height * 0.00008)):
            continue
        center = centroids[index].astype(np.float32)
        distance = float(np.linalg.norm(
            (center - image_center) / np.array([width, height], dtype=np.float32)
        ))
        # Prefer the largest substantial bright component near the template center.
        candidates.append((area / (1.0 + 8.0 * distance), x, y, box_width, box_height))

    if not candidates:
        return None

    _score, x, y, box_width, box_height = max(candidates, key=lambda item: item[0])

    # Keep a little dark space around the star for stable edge matching while
    # avoiding the smaller decorative points elsewhere in the screenshot.
    pad_x = max(8, int(round(box_width * 0.16)))
    pad_y = max(8, int(round(box_height * 0.16)))
    left = max(0, x - pad_x)
    top = max(0, y - pad_y)
    right = min(width, x + box_width + pad_x)
    bottom = min(height, y + box_height + pad_y)
    crop = gray[top:bottom, left:right]
    if crop.size == 0 or min(crop.shape[:2]) < 24:
        return None
    return crop.copy()


def _edge_feature(gray: np.ndarray) -> np.ndarray:
    """Create a brightness-normalized edge-strength image."""
    softened = cv2.GaussianBlur(gray, (5, 5), 1.0)
    horizontal = cv2.Sobel(softened, cv2.CV_32F, 1, 0, ksize=3)
    vertical = cv2.Sobel(softened, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(horizontal, vertical)
    return cv2.normalize(
        magnitude, None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)


def _match_star(
    frame: np.ndarray,
    template_crop: np.ndarray,
) -> tuple[float, tuple[int, int, int, int]] | None:
    """Find the star by shape in a center-weighted search area."""
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        return None

    if frame.ndim == 3:
        gray = cv2.cvtColor(frame[:, :, :3], cv2.COLOR_RGB2GRAY)
    elif frame.ndim == 2:
        gray = frame
    else:
        return None

    frame_height, frame_width = gray.shape[:2]
    if frame_height < 80 or frame_width < 80:
        return None

    # The reveal star is centered; excluding the outer HUD reduces false matches.
    left = int(frame_width * 0.12)
    right = int(frame_width * 0.88)
    top = int(frame_height * 0.08)
    bottom = int(frame_height * 0.92)
    search_gray = gray[top:bottom, left:right]
    search_feature = _edge_feature(search_gray)

    template_height, template_width = template_crop.shape[:2]
    template_feature_base = _edge_feature(template_crop)
    best_score = -1.0
    best_box = None

    # Scale the supplied screenshot crop to several plausible on-screen star sizes.
    for target_height_ratio in (0.22, 0.27, 0.32, 0.37, 0.42, 0.47, 0.52, 0.57):
        target_height = max(24, int(round(frame_height * target_height_ratio)))
        scale = target_height / float(template_height)
        target_width = max(24, int(round(template_width * scale)))
        if target_width >= search_gray.shape[1] or target_height >= search_gray.shape[0]:
            continue

        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        scaled = cv2.resize(
            template_feature_base, (target_width, target_height),
            interpolation=interpolation,
        )
        response = cv2.matchTemplate(
            search_feature, scaled, cv2.TM_CCOEFF_NORMED
        )
        _minimum, maximum, _min_location, max_location = cv2.minMaxLoc(response)
        score = float(maximum)
        if score > best_score:
            match_x, match_y = max_location
            best_score = score
            best_box = (
                left + match_x,
                top + match_y,
                target_width,
                target_height,
            )

    if best_box is None:
        return None
    return best_score, best_box


def _sample_star_rgb(
    frame: np.ndarray,
    box: tuple[int, int, int, int],
) -> tuple[list[float], float, float] | None:
    """Read the dominant saturated RGB signal only from the matched star patch."""
    x, y, width, height = box
    patch = frame[y:y + height, x:x + width]
    if patch.size == 0 or patch.ndim != 3 or patch.shape[2] < 3:
        return None

    rgb = patch[:, :, :3]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    value = hsv[:, :, 2]
    # Keep the brighter pixels of the star, not the surrounding dark screenshot.
    brightness_cutoff = max(12, int(round(float(np.percentile(value, 68)))))
    mask = (value >= brightness_cutoff) & (hsv[:, :, 1] >= 42)
    selected = rgb[mask]
    selected_hsv = hsv[mask]
    if selected.shape[0] < max(10, int(rgb.shape[0] * rgb.shape[1] * 0.002)):
        return None

    median_rgb = np.median(selected.astype(np.float32), axis=0)
    median_hue = float(np.median(selected_hsv[:, 0]))
    median_saturation = float(np.median(selected_hsv[:, 1]))
    return (
        [float(value) for value in median_rgb],
        median_hue,
        median_saturation,
    )


def _hue_distance(first: float, second: float) -> float:
    difference = abs(first - second)
    return min(difference, 180.0 - difference)


def detect_chromatic_star(
    frames: list[np.ndarray],
    template_path: str | Path | None = None,
    template_image: np.ndarray | None = None,
    minimum_template_score: float = 0.30,
) -> dict | None:
    """Identify Chromatic by matching its star and verifying animated RGB change.

    A match requires at least three frames with a stable star-template match and
    a real color shift in the pixels belonging to that star. A static colorful
    star is not enough.
    """
    if not isinstance(frames, (list, tuple)) or len(frames) < 3:
        return None

    if template_image is None:
        path = Path(template_path) if template_path else _default_template_path()
        if path is None or not path.is_file():
            return None
        template_image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if template_image is None:
        return None

    template_crop = _extract_star_crop(template_image)
    if template_crop is None:
        return None

    observations = []
    for frame in frames:
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            continue
        match = _match_star(frame, template_crop)
        if match is None:
            continue

        template_score, box = match
        if template_score < minimum_template_score:
            continue

        color_sample = _sample_star_rgb(frame, box)
        if color_sample is None:
            continue

        observations.append({
            "score": template_score,
            "box": box,
            "rgb": color_sample[0],
            "hue": color_sample[1],
            "saturation": color_sample[2],
        })

    if len(observations) < 3:
        return None

    boxes = np.asarray([item["box"] for item in observations], dtype=np.float32)
    centers = boxes[:, :2] + boxes[:, 2:] / 2.0
    median_center = np.median(centers, axis=0)
    reference_frame = next(
        frame for frame in frames
        if isinstance(frame, np.ndarray) and frame.size and frame.ndim >= 2
    )
    frame_height, frame_width = reference_frame.shape[:2]
    location_limit = max(8.0, min(frame_width, frame_height) * 0.10)
    stable = [
        item for item, center in zip(observations, centers)
        if float(np.linalg.norm(center - median_center)) <= location_limit
    ]
    if len(stable) < 3:
        return None

    hues = [item["hue"] for item in stable]
    rgb_values = np.asarray([item["rgb"] for item in stable], dtype=np.float32)
    hue_change = max(
        (_hue_distance(first, second)
         for index, first in enumerate(hues)
         for second in hues[index + 1:]),
        default=0.0,
    )
    rgb_change = max(
        (float(np.linalg.norm(first - second))
         for index, first in enumerate(rgb_values)
         for second in rgb_values[index + 1:]),
        default=0.0,
    )
    median_saturation = float(np.median([item["saturation"] for item in stable]))

    # Either a clear hue sweep or a sizeable RGB-channel shift qualifies.
    # Saturation must be present so lighting/bloom flicker is not mistaken for it.
    animated = (
        median_saturation >= 48.0
        and (hue_change >= 18.0 or rgb_change >= 48.0)
    )
    if not animated:
        return None

    average_template_score = float(np.mean([item["score"] for item in stable]))
    median_rgb = [
        int(round(float(value)))
        for value in np.median(rgb_values, axis=0)
    ]
    first_box = stable[0]["box"]
    match_position = [
        int(round((median_center[0] / max(1, frame_width)) * 100)),
        int(round((median_center[1] / max(1, frame_height)) * 100)),
    ]
    return {
        "name": "Chromatic",
        "tier": None,
        "rarity": None,
        "recognition_basis": "chromatic_star_rgb",
        "confidence": average_template_score,
        "visual_score": average_template_score,
        "stability": len(stable) / max(1, len(observations)),
        "votes": len(stable),
        "samples": len(observations),
        "star_template_score": average_template_score,
        "rgb_change": rgb_change,
        "hue_change": hue_change,
        "median_saturation": median_saturation,
        "observed_rgb": median_rgb,
        "match_position": match_position,
        "match_box": [int(value) for value in first_box],
    }
