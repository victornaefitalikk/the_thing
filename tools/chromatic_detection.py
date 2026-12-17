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
    """Take a stable central crop around the large star in the supplied screenshot.

    The template is a full reveal screenshot, not a tightly cropped sprite.
    A fixed normalized crop preserves the faint long rays that connected-
    component thresholding can accidentally split or merge with the glow.
    """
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

    left = int(round(width * 0.22))
    right = int(round(width * 0.78))
    top = int(round(height * 0.08))
    bottom = int(round(height * 0.82))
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
    """Find the star by normalized edge shape in the central reveal area."""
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

    left = int(frame_width * 0.08)
    right = int(frame_width * 0.92)
    top = int(frame_height * 0.04)
    bottom = int(frame_height * 0.96)
    search_gray = gray[top:bottom, left:right]
    search_feature = _edge_feature(search_gray)

    template_height, template_width = template_crop.shape[:2]
    template_feature_base = _edge_feature(template_crop)
    best_score = -1.0
    best_box = None

    # Use a wide scale range because Roblox UI scaling and capture dimensions vary.
    for target_height_ratio in (0.18, 0.24, 0.30, 0.36, 0.42, 0.48, 0.54, 0.60, 0.66):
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
) -> tuple[list[float], float, float, list[float]] | None:
    """Read RGB and a hue histogram only from bright, saturated star pixels."""
    x, y, width, height = box
    patch = frame[y:y + height, x:x + width]
    if patch.size == 0 or patch.ndim != 3 or patch.shape[2] < 3:
        return None

    rgb = patch[:, :, :3]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    value = hsv[:, :, 2]
    saturation = hsv[:, :, 1]

    # Filter out the black padding/background while retaining colored glow.
    brightness_cutoff = max(10, int(round(float(np.percentile(value, 58)))))
    mask = (value >= brightness_cutoff) & (saturation >= 30)
    selected = rgb[mask]
    selected_hsv = hsv[mask]
    if selected.shape[0] < max(6, int(rgb.shape[0] * rgb.shape[1] * 0.001)):
        return None

    mean_rgb = np.mean(selected.astype(np.float32), axis=0)
    median_hue = float(np.median(selected_hsv[:, 0]))
    median_saturation = float(np.median(selected_hsv[:, 1]))
    hue_histogram = np.histogram(
        selected_hsv[:, 0], bins=18, range=(0, 180)
    )[0].astype(np.float32)
    hue_histogram /= max(1.0, float(hue_histogram.sum()))
    return (
        [float(value) for value in mean_rgb],
        median_hue,
        median_saturation,
        [float(value) for value in hue_histogram],
    )

def _hue_distance(first: float, second: float) -> float:
    difference = abs(first - second)
    return min(difference, 180.0 - difference)


def detect_chromatic_star(
    frames: list[np.ndarray],
    template_path: str | Path | None = None,
    template_image: np.ndarray | None = None,
    minimum_template_score: float = 0.20,
    include_diagnostics: bool = False,
) -> dict | None:
    """Find the template star, then verify RGB animation inside that star.

    Diagnostics can be returned for failed matches so the UI can distinguish
    template misses from missing RGB movement.
    """
    diagnostics = {
        "detected": False,
        "reason": "not enough reveal frames",
        "template_score": 0.0,
        "matched_frames": 0,
        "color_frames": 0,
        "rgb_change": 0.0,
        "hue_change": 0.0,
        "hue_histogram_change": 0.0,
        "median_saturation": 0.0,
        "samples": len(frames) if isinstance(frames, (list, tuple)) else 0,
    }

    def failed(reason: str):
        diagnostics["reason"] = reason
        return diagnostics if include_diagnostics else None

    if not isinstance(frames, (list, tuple)) or len(frames) < 3:
        return failed("fewer than 3 frames captured")

    if template_image is None:
        path = Path(template_path) if template_path else _default_template_path()
        if path is None or not path.is_file():
            return failed("star template file not found")
        template_image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if template_image is None or not isinstance(template_image, np.ndarray):
        return failed("star template could not be loaded")

    template_crop = _extract_star_crop(template_image)
    if template_crop is None:
        return failed("could not crop the star from the template")

    observations = []
    best_score = -1.0
    matched_frames = 0
    color_failures = 0

    for frame in frames:
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            continue
        match = _match_star(frame, template_crop)
        if match is None:
            continue

        template_score, box = match
        best_score = max(best_score, template_score)
        if template_score < minimum_template_score:
            continue
        matched_frames += 1

        color_sample = _sample_star_rgb(frame, box)
        if color_sample is None:
            color_failures += 1
            continue

        observations.append({
            "score": template_score,
            "box": box,
            "rgb": color_sample[0],
            "hue": color_sample[1],
            "saturation": color_sample[2],
            "hue_histogram": color_sample[3],
        })

    diagnostics["template_score"] = max(0.0, float(best_score))
    diagnostics["matched_frames"] = matched_frames
    diagnostics["color_frames"] = len(observations)
    if len(observations) < 3:
        if matched_frames < 3:
            return failed(
                f"star template matched only {matched_frames}/{len(frames)} frames"
            )
        return failed(
            f"star found, but color pixels were unavailable in {len(observations)}/{matched_frames} frames"
        )

    boxes = np.asarray([item["box"] for item in observations], dtype=np.float32)
    centers = boxes[:, :2] + boxes[:, 2:] / 2.0
    median_center = np.median(centers, axis=0)
    valid_frame = next(
        frame for frame in frames
        if isinstance(frame, np.ndarray) and frame.size and frame.ndim >= 2
    )
    frame_height, frame_width = valid_frame.shape[:2]
    location_limit = max(12.0, min(frame_width, frame_height) * 0.12)
    stable = [
        item for item, center in zip(observations, centers)
        if float(np.linalg.norm(center - median_center)) <= location_limit
    ]
    if len(stable) < 3:
        return failed(f"star position was unstable across frames ({len(stable)} stable)")

    hues = [item["hue"] for item in stable]
    rgb_values = np.asarray([item["rgb"] for item in stable], dtype=np.float32)
    hue_histograms = np.asarray(
        [item["hue_histogram"] for item in stable], dtype=np.float32
    )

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
    histogram_change = max(
        (
            float(np.sum(np.abs(first - second)) / 2.0)
            for index, first in enumerate(hue_histograms)
            for second in hue_histograms[index + 1:]
        ),
        default=0.0,
    )
    median_saturation = float(np.median([item["saturation"] for item in stable]))

    diagnostics.update({
        "rgb_change": rgb_change,
        "hue_change": hue_change,
        "hue_histogram_change": histogram_change,
        "median_saturation": median_saturation,
        "stable_frames": len(stable),
    })

    # RGB mean, dominant hue, or hue-distribution movement can independently
    # reveal an animation. This catches gradients where a single median hue
    # would stay almost unchanged.
    animated = (
        median_saturation >= 32.0
        and (
            hue_change >= 12.0
            or rgb_change >= 32.0
            or histogram_change >= 0.12
        )
    )
    if not animated:
        return failed("star matched, but RGB/hue movement was too small")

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
    result = {
        "detected": True,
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
        "hue_histogram_change": histogram_change,
        "median_saturation": median_saturation,
        "observed_rgb": median_rgb,
        "match_position": match_position,
        "match_box": [int(value) for value in first_box],
    }
    return result
