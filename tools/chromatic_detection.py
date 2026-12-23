"""Chromatic-specific star-template and RGB-animation recognition.

This detector intentionally separates shape matching from color tracking:
the template locates the reveal star in grayscale, then only that matched
region is sampled for RGB changes across the captured reveal frames.
"""
from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np

from tools.session_detection import (
    _star_silhouette_check,
    analyze_cutscene_obscuration_sequence,
)


# Minimum normalized edge-template correlation for accepting a star candidate.
MINIMUM_STAR_TEMPLATE_SCORE = 0.42

# User-provided Chromatic swatch: RGB(179, 65, 154).
# The hue is a broad phase anchor, never an exact RGB requirement.
CHROMATIC_BASE_RGB = (179, 65, 154)
CHROMATIC_BASE_HUE = 156.0
CHROMATIC_BASE_HUE_TOLERANCE = 32.0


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


def _load_sol_star_template() -> np.ndarray | None:
    """Load the supplied Sol reveal star as a clean, isolated silhouette."""
    path = Path(__file__).resolve().parents[1] / "the_sol_star.png"
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        return None

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # The supplied reference has a green backdrop and a white eight-ray star.
    # Select only the neutral bright foreground so the backdrop never becomes
    # part of the matching template.
    foreground = (
        (hsv[:, :, 2] >= 170)
        & (hsv[:, :, 1] <= 82)
    ).astype(np.uint8)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        foreground, connectivity=8
    )
    if count <= 1:
        return None

    component_areas = stats[1:, cv2.CC_STAT_AREA]
    selected = 1 + int(np.argmax(component_areas))
    if int(stats[selected, cv2.CC_STAT_AREA]) < 500:
        return None

    component = (labels == selected).astype(np.uint8) * 255
    x = int(stats[selected, cv2.CC_STAT_LEFT])
    y = int(stats[selected, cv2.CC_STAT_TOP])
    width = int(stats[selected, cv2.CC_STAT_WIDTH])
    height = int(stats[selected, cv2.CC_STAT_HEIGHT])
    # Keep enough empty margin that the live star's outer rays never
    # coincide with the template edge. This gives the matcher room for glow,
    # scaling differences and small capture offsets instead of clipping tips.
    margin = max(14, int(round(max(width, height) * 0.055)))
    side = max(width, height) + margin * 2

    # A square black canvas preserves the full asymmetric eight-ray shape
    # with a little breathing room around its longest horizontal/vertical rays.
    template = np.zeros((side, side), dtype=np.uint8)
    crop = component[y:y + height, x:x + width]
    offset_x = (side - width) // 2
    offset_y = (side - height) // 2
    template[offset_y:offset_y + height, offset_x:offset_x + width] = crop
    template = cv2.GaussianBlur(template, (3, 3), 0.55)
    return template


def _load_chromatic_star_template() -> np.ndarray | None:
    """Load the user-provided Chromatic star crop stored as a text asset."""
    path = Path(__file__).resolve().parents[1] / "assets" / "chromatic_star_template.png.b64"
    try:
        encoded = path.read_text(encoding="ascii").strip()
        image_bytes = base64.b64decode(encoded, validate=True)
        image = cv2.imdecode(
            np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_GRAYSCALE
        )
        if image is None or image.size == 0:
            return None
        return image
    except (OSError, ValueError, cv2.error):
        return None


def _extract_star_crop(template: np.ndarray) -> np.ndarray | None:
    """Extract a tight, centered crop around the bright reveal star.

    The reference is a full screenshot, so a fixed rectangle leaves the star
    off-center and makes template matching spend most of its score on empty
    background. Locate the bright connected component in the central reveal
    area, then add enough padding to preserve its rays and glow.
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

    softened = cv2.GaussianBlur(gray, (5, 5), 0)
    # The star may be offset inside the game window. Search almost the
    # entire image; the largest bright component still wins over tiny specks.
    roi_left = int(width * 0.05)
    roi_right = int(width * 0.95)
    roi_top = int(height * 0.05)
    roi_bottom = int(height * 0.95)
    roi = softened[roi_top:roi_bottom, roi_left:roi_right]
    if roi.size == 0:
        return None

    peak = float(np.percentile(roi, 99.9))
    threshold = max(32, int(round(peak * 0.20)))
    binary = (roi >= threshold).astype(np.uint8)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    if count <= 1:
        return None

    roi_h, roi_w = roi.shape[:2]
    center = np.array([roi_w / 2.0, roi_h / 2.0], dtype=np.float32)
    candidates = []
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area < max(16, int(roi_w * roi_h * 0.00015)):
            continue
        point = centroids[index].astype(np.float32)
        distance = float(np.linalg.norm(
            (point - center) / np.array([roi_w, roi_h], dtype=np.float32)
        ))
        candidates.append((area / (1.0 + 4.0 * distance), index))

    if not candidates:
        return None

    _score, selected = max(candidates, key=lambda item: item[0])
    component_mask = labels == selected
    x = int(stats[selected, cv2.CC_STAT_LEFT])
    y = int(stats[selected, cv2.CC_STAT_TOP])
    box_w = int(stats[selected, cv2.CC_STAT_WIDTH])
    box_h = int(stats[selected, cv2.CC_STAT_HEIGHT])

    # The connected glow can have a long, uneven ray. Centering the crop on
    # its bounding-box midpoint shifts the actual star core and makes the
    # color sampler read the surrounding aura instead of the star. Use the
    # brightest pixels inside the selected component to locate the true core.
    component_values = roi[component_mask]
    core_threshold = max(
        threshold,
        int(round(float(np.percentile(component_values, 96)))),
    )
    core_y, core_x = np.where(
        component_mask & (roi >= core_threshold)
    )
    if core_x.size < 4:
        yy, xx = np.where(component_mask)
        weights = np.maximum(
            roi[component_mask].astype(np.float32) - threshold,
            1.0,
        )
        core_x = np.asarray([
            int(round(float(np.average(xx, weights=weights))))
        ])
        core_y = np.asarray([
            int(round(float(np.average(yy, weights=weights))))
        ])

    center_x = float(np.mean(core_x)) + roi_left
    center_y = float(np.mean(core_y)) + roi_top
    pad = max(12, int(round(max(box_w, box_h) * 0.22)))
    side = max(box_w, box_h) + 2 * pad

    # Keep the crop square and centered on the star core. This preserves the
    # rays without letting an asymmetric glow move the detection anchor.
    left = int(round(center_x - side / 2.0))
    top = int(round(center_y - side / 2.0))
    left = max(0, min(max(0, width - side), left))
    top = max(0, min(max(0, height - side), top))
    right = min(width, left + side)
    bottom = min(height, top + side)
    crop = gray[top:bottom, left:right]
    if crop.size == 0 or min(crop.shape[:2]) < 24:
        return None
    return crop.copy()

def _make_star_mask(template_crop: np.ndarray) -> np.ndarray:
    """Create a binary mask for the bright central star, excluding the backdrop."""
    softened = cv2.GaussianBlur(template_crop, (5, 5), 0)
    threshold = max(24, int(round(float(np.max(softened)) * 0.10)))
    binary = (softened >= threshold).astype(np.uint8)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    if count <= 1:
        return binary

    height, width = binary.shape[:2]
    center = np.array([width / 2.0, height / 2.0], dtype=np.float32)
    candidates = []
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area < max(12, int(width * height * 0.0002)):
            continue
        point = centroids[index].astype(np.float32)
        distance = float(np.linalg.norm(
            (point - center) / np.array([width, height], dtype=np.float32)
        ))
        candidates.append((area / (1.0 + 16.0 * distance), area, index))

    if not candidates:
        return binary

    _score, _area, selected_label = max(candidates, key=lambda item: item[0])
    mask = (labels == selected_label).astype(np.uint8)
    return cv2.dilate(mask, np.ones((5, 5), dtype=np.uint8), iterations=1)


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
    template_feature: np.ndarray | None = None,
    search_full_frame: bool = False,
    target_height_ratios=None,
    return_all_candidates: bool = False,
    search_feature: np.ndarray | None = None,
):
    """Find a star by normalized edge shape; optionally search every frame edge."""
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

    if search_full_frame:
        left, right, top, bottom = 0, frame_width, 0, frame_height
    else:
        left = int(frame_width * 0.08)
        right = int(frame_width * 0.92)
        top = int(frame_height * 0.04)
        bottom = int(frame_height * 0.96)
    search_gray = gray[top:bottom, left:right]
    if (
        not isinstance(search_feature, np.ndarray)
        or search_feature.shape != search_gray.shape
    ):
        search_feature = _edge_feature(search_gray)

    template_height, template_width = template_crop.shape[:2]
    template_feature_base = (
        template_feature if template_feature is not None
        else _edge_feature(template_crop)
    )
    best_score = -1.0
    best_box = None
    candidates = []

    # The opening star can be genuinely tiny in the first frames. A 24px
    # floor made the matcher search for a star larger than the real one on
    # Jane's 560px verification captures. Allow a 12px template and search
    # overlapping small scales before moving up through the approach.
    # Log-spaced sizes retain the tiny opening star and near-fullscreen
    # approach while avoiding many redundant template scales.
    ratios = target_height_ratios or (
        0.012, 0.018, 0.025, 0.035, 0.045, 0.06,
        0.085, 0.11, 0.14, 0.18, 0.23, 0.29, 0.36, 0.44,
        0.53, 0.62, 0.70, 0.78, 0.86, 0.92, 0.96, 0.985,
    )
    searched_sizes = set()
    for target_height_ratio in ratios:
        target_height = max(12, int(round(frame_height * target_height_ratio)))
        if target_height in searched_sizes:
            continue
        searched_sizes.add(target_height)
        scale = target_height / float(template_height)
        target_width = max(12, int(round(template_width * scale)))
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
        if return_all_candidates:
            # Keep several spatial peaks per scale. The best correlation is
            # often a tiny central glint/dot; the full star may be the next
            # peak elsewhere in the frame. A local-maximum map avoids
            # returning thousands of adjacent pixels from one broad peak.
            peak_kernel_size = max(
                3, min(9, (min(target_width, target_height) // 5) | 1)
            )
            peak_kernel = np.ones(
                (peak_kernel_size, peak_kernel_size), dtype=np.uint8
            )
            local_maximum = cv2.dilate(response, peak_kernel)
            peak_floor = max(0.16, score - 0.20)
            peak_mask = (
                (response >= local_maximum - 1e-6)
                & (response >= peak_floor)
            )
            peak_y, peak_x = np.where(peak_mask)
            peak_scores = response[peak_y, peak_x]
            order = np.argsort(peak_scores)[::-1]
            selected_centers = []
            per_scale_count = 0
            minimum_separation = max(
                5.0, min(target_width, target_height) * 0.42
            )
            for peak_index in order:
                match_x = int(peak_x[peak_index])
                match_y = int(peak_y[peak_index])
                candidate_score = float(peak_scores[peak_index])
                if any(
                    np.hypot(match_x - old_x, match_y - old_y)
                    < minimum_separation
                    for old_x, old_y in selected_centers
                ):
                    continue
                selected_centers.append((match_x, match_y))
                box = (
                    left + match_x,
                    top + match_y,
                    target_width,
                    target_height,
                )
                candidates.append((candidate_score, box))
                per_scale_count += 1
                if per_scale_count >= 5:
                    break
        else:
            match_x, match_y = max_location
            box = (
                left + match_x,
                top + match_y,
                target_width,
                target_height,
            )
            candidates.append((score, box))
        if score > best_score:
            best_score = score
            best_box = (
                left + max_location[0],
                top + max_location[1],
                target_width,
                target_height,
            )

    if return_all_candidates:
        candidates.sort(key=lambda item: item[0], reverse=True)
        return candidates
    if best_box is None:
        return None
    return best_score, best_box

def _match_star_near_box(
    frame: np.ndarray,
    template_crop: np.ndarray,
    template_feature: np.ndarray,
    previous_box,
    scale_factors=(
        0.62, 0.76, 0.90, 1.0, 1.14, 1.32, 1.55, 1.82, 2.15, 2.45,
    ),
    return_all_candidates: bool = False,
):
    """Track the already-found star in a compact region instead of rescanning the screen."""
    if (
        not isinstance(frame, np.ndarray)
        or frame.size == 0
        or frame.ndim not in (2, 3)
        or not isinstance(previous_box, (tuple, list))
        or len(previous_box) != 4
    ):
        return None

    frame_height, frame_width = frame.shape[:2]
    px, py, previous_width, previous_height = (
        int(value) for value in previous_box
    )
    if previous_width <= 0 or previous_height <= 0:
        return None

    # Keep a generous local search window so natural movement and growth do
    # not require a costly full-screen template scan on every captured frame.
    region_width = max(144, int(round(max(previous_width, previous_height) * 8.5)))
    region_height = max(144, int(round(max(previous_width, previous_height) * 8.5)))
    center_x = px + previous_width / 2.0
    center_y = py + previous_height / 2.0
    left = max(0, min(frame_width - 1, int(round(center_x - region_width / 2.0))))
    top = max(0, min(frame_height - 1, int(round(center_y - region_height / 2.0))))
    right = min(frame_width, left + region_width)
    bottom = min(frame_height, top + region_height)

    # Shift the crop back inside the frame when the star is near an edge.
    left = max(0, right - region_width)
    top = max(0, bottom - region_height)
    region = frame[top:bottom, left:right]
    region_h, region_w = region.shape[:2]
    if region_h < 80 or region_w < 80:
        return None

    target_height_ratios = tuple(
        max(12.0, previous_height * float(factor)) / float(region_h)
        for factor in scale_factors
    )
    match = _match_star(
        region,
        template_crop,
        template_feature,
        search_full_frame=True,
        target_height_ratios=target_height_ratios,
        return_all_candidates=return_all_candidates,
    )
    if match is None:
        return None
    if return_all_candidates:
        return [
            (
                float(score),
                (
                    int(left + box[0]),
                    int(top + box[1]),
                    int(box[2]),
                    int(box[3]),
                ),
            )
            for score, box in match
        ]
    score, (match_x, match_y, match_width, match_height) = match
    return (
        float(score),
        (
            int(left + match_x),
            int(top + match_y),
            int(match_width),
            int(match_height),
        ),
    )


def _sample_star_rgb(
    frame: np.ndarray,
    box: tuple[int, int, int, int],
    template_mask: np.ndarray,
    allow_white: bool = False,
) -> tuple[list[float], float | None, float, list[float]] | None:
    """Read RGB from the star silhouette, optionally accepting a white star.

    Chromatic recognition keeps its saturated-pixel requirement. The manual
    inspector can opt into a bright, low-saturation fallback so a white
    opening star still produces an RGB sample even though its hue is undefined.
    """
    x, y, width, height = box
    patch = frame[y:y + height, x:x + width]
    if patch.size == 0 or patch.ndim != 3 or patch.shape[2] < 3:
        return None

    rgb = patch[:, :, :3]
    mask = cv2.resize(
        template_mask.astype(np.uint8),
        (width, height),
        interpolation=cv2.INTER_NEAREST,
    ) > 0
    if not np.any(mask):
        return None

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    selected_hsv = hsv[mask]
    selected_rgb = rgb[mask]
    # Ignore dim edge/background pixels: compression and anti-aliasing can
    # give near-black pixels a misleading hue even when the star itself is white.
    saturated = (
        (selected_hsv[:, 1] >= 48)
        & (selected_hsv[:, 2] >= 64)
    )
    chromatic_hsv = selected_hsv[saturated]
    chromatic_rgb = selected_rgb[saturated]

    # A white opening star can contain a few saturated anti-aliasing/noise
    # pixels. When the full masked sample is still mostly neutral, prefer its
    # bright neutral RGB values instead of assigning a meaningless hue to
    # those isolated pixels.
    if (
        allow_white
        and float(np.median(selected_hsv[:, 1])) < 48.0
    ):
        bright_neutral = (
            (selected_hsv[:, 2] >= 145)
            & (selected_hsv[:, 1] < 48)
        )
        neutral_rgb = selected_rgb[bright_neutral]
        neutral_hsv = selected_hsv[bright_neutral]
        if neutral_rgb.shape[0] >= 4:
            mean_rgb = np.mean(neutral_rgb.astype(np.float32), axis=0)
            median_saturation = float(np.median(neutral_hsv[:, 1]))
            return (
                [float(value) for value in mean_rgb],
                None,
                median_saturation,
                [0.0] * 18,
            )

    if chromatic_rgb.shape[0] >= 12:
        mean_rgb = np.mean(chromatic_rgb.astype(np.float32), axis=0)
        median_hue = float(np.median(chromatic_hsv[:, 0]))
        median_saturation = float(np.median(chromatic_hsv[:, 1]))
        hue_histogram = np.histogram(
            chromatic_hsv[:, 0], bins=18, range=(0, 180)
        )[0].astype(np.float32)
        hue_histogram /= max(1.0, float(hue_histogram.sum()))
        return (
            [float(value) for value in mean_rgb],
            median_hue,
            median_saturation,
            [float(value) for value in hue_histogram],
        )

    if not allow_white:
        return None

    # White/light-gray star pixels have little useful hue information, but
    # their RGB values are still meaningful for inspection. Restrict the
    # fallback to bright, weakly saturated pixels inside the star mask.
    bright_neutral = (
        (selected_hsv[:, 2] >= 145)
        & (selected_hsv[:, 1] < 48)
    )
    neutral_rgb = selected_rgb[bright_neutral]
    neutral_hsv = selected_hsv[bright_neutral]
    if neutral_rgb.shape[0] < 4:
        return None

    mean_rgb = np.mean(neutral_rgb.astype(np.float32), axis=0)
    median_saturation = float(np.median(neutral_hsv[:, 1]))
    return (
        [float(value) for value in mean_rgb],
        None,
        median_saturation,
        [0.0] * 18,
    )


def _hue_distance(first: float, second: float) -> float:
    difference = abs(first - second)
    return min(difference, 180.0 - difference)


def _circular_hue_span(hues: list[float]) -> float:
    """Return the smallest arc on OpenCV's 0-180 hue circle covering all samples."""
    if len(hues) < 2:
        return 0.0
    values = sorted(float(value) % 180.0 for value in hues)
    gaps = [
        values[index + 1] - values[index]
        for index in range(len(values) - 1)
    ]
    gaps.append(values[0] + 180.0 - values[-1])
    return max(0.0, 180.0 - max(gaps))



def inspect_star_frame(
    frame: np.ndarray,
    template_path: str | Path | None = None,
) -> dict:
    """Inspect one live frame and return the best star candidate for the UI."""
    result = {
        "detected": False, "reason": "No usable frame",
        "template_score": 0.0, "box": None, "rgb": None,
        "hue": None, "saturation": None, "annotated": None, "crop": None, "overlay_label": None,
    }
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        return result
    sol_crop = (
        _load_sol_star_template()
        if template_path is None
        else None
    )
    if sol_crop is not None:
        variants = [("Sol", sol_crop)]
    else:
        path = Path(template_path) if template_path else _default_template_path()
        if path is None or not path.is_file():
            result["reason"] = "Star template file not found"
            return result
        template_image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if template_image is None:
            result["reason"] = "Star template could not be loaded"
            return result
        template_crop = _extract_star_crop(template_image)
        if template_crop is None:
            result["reason"] = "Could not crop the star from the template"
            return result
        variants = [("general", template_crop)]
        chromatic_crop = _load_chromatic_star_template()
        if chromatic_crop is not None:
            variants.append(("Chromatic", chromatic_crop))

    best = None
    try:
        from tools.session_detection import _star_silhouette_check
    except ImportError:
        _star_silhouette_check = None

    for variant_name, variant_crop in variants:
        matches = _match_star(
            frame,
            variant_crop,
            return_all_candidates=True,
        ) or []
        matches.sort(key=lambda item: item[0], reverse=True)
        for score, candidate_box in matches:
            x, y, width, height = (
                int(value) for value in candidate_box
            )
            if variant_name == "Sol":
                if min(width, height) < 20:
                    continue
                if _star_silhouette_check is not None:
                    shape = _star_silhouette_check(
                        frame, candidate_box, variant_crop
                    )
                    if not shape.get("valid"):
                        continue
            if best is None or score > best[0]:
                best = (
                    score, candidate_box, variant_name, variant_crop
                )
            # Candidates are sorted best-first for each template.
            break

    annotated = frame.copy()
    result["annotated"] = annotated
    if best is None:
        result["reason"] = "No matching eight-ray star silhouette found"
        return result

    score, box, template_name, matched_template = best
    x, y, width, height = box
    crop = frame[y:y + height, x:x + width].copy()
    result.update({
        "detected": score >= MINIMUM_STAR_TEMPLATE_SCORE,
        "reason": ("Star template accepted" if score >= MINIMUM_STAR_TEMPLATE_SCORE else
                   f"Best candidate is below the {MINIMUM_STAR_TEMPLATE_SCORE:.0%} match threshold"),
        "template_score": float(score),
        "template_name": template_name,
        "box": tuple(int(value) for value in box),
        "crop": crop,
    })
    accepted = score >= MINIMUM_STAR_TEMPLATE_SCORE
    overlay_color = (70, 235, 145) if accepted else (245, 165, 70)
    overlay_label = (
        f"STAR {score:.1%}" if accepted else f"CANDIDATE {score:.1%}"
    )
    result["overlay_label"] = overlay_label
    cv2.rectangle(
        annotated, (x, y), (x + width, y + height),
        overlay_color, max(2, round(min(frame.shape[:2]) / 300)),
    )
    cv2.putText(
        annotated, overlay_label, (x, max(22, y - 10)),
        cv2.FONT_HERSHEY_SIMPLEX, max(0.55, min(frame.shape[:2]) / 1000.0),
        overlay_color, 2, cv2.LINE_AA,
    )
    # Inspect star should report a white opening star even when its pixels
    # have too little saturation to define a meaningful hue.
    sample = _sample_star_rgb(
        frame,
        box,
        _make_star_mask(matched_template),
        allow_white=True,
    )
    if sample is not None:
        result.update({
            "rgb": [int(round(value)) for value in sample[0]],
            "hue": (
                float(sample[1]) if sample[1] is not None else None
            ),
            "saturation": float(sample[2]),
            "sample_kind": (
                "saturated star color"
                if sample[1] is not None
                else "bright white/neutral star pixels"
            ),
        })
    else:
        result["reason"] += " · color sample unavailable"
    return result


def detect_chromatic_star(
    frames: list[np.ndarray],
    template_path: str | Path | None = None,
    template_image: np.ndarray | None = None,
    minimum_template_score: float = MINIMUM_STAR_TEMPLATE_SCORE,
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
        "template_variant": None,
        "matched_frames": 0,
        "color_frames": 0,
        "rgb_change": 0.0,
        "hue_change": 0.0,
        "hue_histogram_change": 0.0,
        "median_saturation": 0.0,
        "rgb_color_shift": 0.0,
        "rgb_color_path": 0.0,
        "rgb_color_steps": 0,
        "chromatic_candidate": False,
        "rgb_trace": [],
        "frame_trace": [],
        "thresholds": {
            "minimum_template_score": float(minimum_template_score),
            "minimum_stable_frames": "max(5, min(12, ceil(total_frames * 0.12)))",
            "candidate": {
                "median_saturation": 60.0,
                "rgb_color_shift": 48.0,
                "rgb_color_path": 70.0,
                "rgb_color_steps": 3,
                "hue_span": 22.0,
                "hue_sectors": 2,
                "hue_motion": 24.0,
                "sequential_hue_steps": 3,
            },
            "confirmed": {
                "median_saturation": 60.0,
                "rgb_color_shift": 72.0,
                "rgb_color_path": 110.0,
                "rgb_color_steps": 4,
                "hue_span": 35.0,
                "hue_sectors": 3,
                "hue_motion": 36.0,
                "sequential_hue_steps": 4,
            },
        },
        "samples": len(frames) if isinstance(frames, (list, tuple)) else 0,
    }

    def failed(reason: str):
        diagnostics["reason"] = reason
        return diagnostics if include_diagnostics else None

    if not isinstance(frames, (list, tuple)) or len(frames) < 3:
        return failed("fewer than 3 frames captured")

    has_chromatic_reference = False
    template_images = []
    if template_image is not None:
        if isinstance(template_image, np.ndarray):
            template_images.append(("provided", template_image))
    elif template_path is not None:
        # An explicitly supplied template path is used as requested by tests
        # and diagnostic callers; do not silently mix in the Chromatic asset.
        path = Path(template_path)
        if path.is_file():
            primary_image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if primary_image is not None:
                primary_crop = _extract_star_crop(primary_image)
                if primary_crop is not None:
                    template_images.append(("general", primary_crop))
    else:
        # The supplied Sol silhouette is the single source of truth for
        # automatic reveal matching. Do not let unrelated generic templates
        # or tiny bright dots outrank the requested eight-ray star.
        sol_reference = _load_sol_star_template()
        if sol_reference is not None:
            template_images.append(("Sol", sol_reference))
        else:
            # Older installations without the supplied image keep a safe
            # compatibility fallback until the app update is installed.
            chromatic_reference = _load_chromatic_star_template()
            if chromatic_reference is not None:
                template_images.append(("Chromatic", chromatic_reference))
                has_chromatic_reference = True
            path = _default_template_path()
            if path is not None and path.is_file():
                primary_image = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if primary_image is not None:
                    primary_crop = _extract_star_crop(primary_image)
                    if primary_crop is not None:
                        template_images.append(("general", primary_crop))

    if not template_images:
        return failed("star template file not found or could not be loaded")

    template_variants = []
    for variant_name, variant_crop in template_images:
        if not isinstance(variant_crop, np.ndarray) or variant_crop.size == 0:
            continue
        if variant_crop.ndim == 3:
            variant_crop = _extract_star_crop(variant_crop)
            if variant_crop is None:
                continue
        template_variants.append({
            "name": variant_name,
            "crop": variant_crop,
            "mask": _make_star_mask(variant_crop),
            "feature": _edge_feature(variant_crop),
        })
    if not template_variants:
        return failed("no usable star template variants")

    observations = []
    best_score = -1.0
    matched_frames = 0
    color_failures = 0
    tracked_box = None
    tracked_variant = None
    local_track_matches = 0
    full_search_matches = 0
    local_search_attempts = 0
    # A broad search initializes the track and periodically refreshes scale.
    # Every intervening frame is sampled at a locally tracked box, preserving
    # fast hue changes without repeatedly scanning the complete Roblox window.
    full_search_interval = 8

    def variant_score_threshold(variant):
        # Once the dedicated Sol candidate has passed the eight-ray silhouette
        # check, tolerate slightly weaker edge correlation during animated
        # VFE/Chromatic color changes. Shape validation remains mandatory.
        if variant.get("name") == "Sol":
            return min(float(minimum_template_score), 0.32)
        return float(minimum_template_score)

    def choose_valid_silhouette(frame, candidates, variant):
        """Reject partial rays/dots and keep the highest-scoring full star."""
        if not candidates:
            return None
        ordered = sorted(
            candidates, key=lambda item: item[0], reverse=True
        )
        # The Sol template is the dedicated eight-ray silhouette reference:
        # validate its actual contour so round dots/partial peaks cannot pass.
        # Explicit/general templates are also used by the Chromatic sequence
        # tests and legacy installations; they retain their original normalized
        # edge-match behavior instead of being constrained by the Sol mask.
        if variant.get("name") != "Sol":
            candidate_score, candidate_box = ordered[0]
            return (
                float(candidate_score),
                tuple(int(value) for value in candidate_box),
                variant,
            )
        for candidate_score, candidate_box in ordered:
            shape = _star_silhouette_check(
                frame, candidate_box, variant["crop"]
            )
            if shape.get("valid"):
                return (
                    float(candidate_score),
                    tuple(int(value) for value in candidate_box),
                    variant,
                )
        return None

    for frame_index, frame in enumerate(frames):
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            continue
        best_match = None
        use_full_search = (
            tracked_box is None
            or tracked_variant is None
            or frame_index % full_search_interval == 0
        )

        if not use_full_search:
            local_search_attempts += 1
            if tracked_variant.get("name") == "Sol":
                local_matches = _match_star_near_box(
                    frame,
                    tracked_variant["crop"],
                    tracked_variant["feature"],
                    tracked_box,
                    return_all_candidates=True,
                ) or []
                local_match = choose_valid_silhouette(
                    frame, local_matches, tracked_variant
                )
            else:
                local_result = _match_star_near_box(
                    frame,
                    tracked_variant["crop"],
                    tracked_variant["feature"],
                    tracked_box,
                )
                local_match = (
                    (
                        float(local_result[0]),
                        tuple(int(value) for value in local_result[1]),
                        tracked_variant,
                    )
                    if local_result is not None else None
                )
            if (
                local_match is not None
                and local_match[0] >= variant_score_threshold(tracked_variant)
            ):
                best_match = local_match
                local_track_matches += 1

        if use_full_search or best_match is None:
            global_best = None
            for variant in template_variants:
                if variant.get("name") == "Sol":
                    matches = _match_star(
                        frame,
                        variant["crop"],
                        variant["feature"],
                        search_full_frame=True,
                        return_all_candidates=True,
                    ) or []
                    match = choose_valid_silhouette(
                        frame, matches, variant
                    )
                else:
                    global_result = _match_star(
                        frame,
                        variant["crop"],
                        variant["feature"],
                        search_full_frame=True,
                    )
                    match = (
                        (
                            float(global_result[0]),
                            tuple(int(value) for value in global_result[1]),
                            variant,
                        )
                        if global_result is not None else None
                    )
                if match is not None and (
                    global_best is None or match[0] > global_best[0]
                ):
                    global_best = match

            if global_best is not None:
                # If local tracking was still valid, do not let a periodic
                # full-frame scan jump to an unrelated bright object.
                if best_match is not None and tracked_box is not None:
                    old_x, old_y, old_w, old_h = tracked_box
                    new_x, new_y, new_w, new_h = global_best[1]
                    old_center = np.asarray(
                        [old_x + old_w / 2.0, old_y + old_h / 2.0],
                        dtype=np.float32,
                    )
                    new_center = np.asarray(
                        [new_x + new_w / 2.0, new_y + new_h / 2.0],
                        dtype=np.float32,
                    )
                    max_refresh_drift = max(
                        72.0, min(frame.shape[:2]) * 0.30
                    )
                    if float(np.linalg.norm(new_center - old_center)) <= max_refresh_drift:
                        best_match = global_best
                else:
                    best_match = global_best
                if best_match is global_best or (
                    best_match is not None
                    and best_match[2] is global_best[2]
                    and best_match[1] == global_best[1]
                ):
                    full_search_matches += 1

        if best_match is None:
            continue

        template_score, box, selected_variant = best_match
        best_score = max(best_score, template_score)
        if template_score < variant_score_threshold(selected_variant):
            continue
        matched_frames += 1

        color_sample = _sample_star_rgb(
            frame, box, selected_variant["mask"]
        )
        if color_sample is None:
            color_failures += 1
            continue

        # Reuse the matched template/scale on the next frame, so RGB is
        # measured for every captured frame rather than waiting for another
        # costly all-screen scan.
        tracked_box = tuple(int(value) for value in box)
        tracked_variant = selected_variant

        observations.append({
            "frame": int(frame_index),
            "score": float(template_score),
            "box": [int(value) for value in box],
            "template_name": selected_variant["name"],
            "rgb": color_sample[0],
            "hue": color_sample[1],
            "saturation": color_sample[2],
            "hue_histogram": color_sample[3],
        })

    diagnostics["template_score"] = max(0.0, float(best_score))
    diagnostics["matched_frames"] = matched_frames
    diagnostics["color_frames"] = len(observations)
    diagnostics["tracking"] = {
        "local_track_matches": int(local_track_matches),
        "local_search_attempts": int(local_search_attempts),
        "periodic_or_recovery_full_matches": int(full_search_matches),
        "full_search_interval_frames": int(full_search_interval),
        "sampling_policy": "Every captured frame is color-sampled; local ROI tracking between wider template searches.",
    }
    trace_count = min(64, len(observations))
    trace_indices = (
        np.linspace(0, len(observations) - 1, num=trace_count, dtype=int)
        if trace_count else []
    )
    diagnostics["frame_trace"] = [
        {
            "frame_index": int(item["frame"]),
            "template_score": float(item["score"]),
            "template": str(item["template_name"]),
            "box": item["box"],
            "rgb": [
                int(round(float(channel))) for channel in item["rgb"]
            ],
            "hue": (
                round(float(item["hue"]), 2)
                if item["hue"] is not None else None
            ),
            "saturation": round(float(item["saturation"]), 2),
        }
        for index, item in enumerate(observations)
        if index in set(int(value) for value in trace_indices)
    ]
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
    # The star is not guaranteed to remain visible in every captured frame.
    # Cap the absolute sample floor so long buffered VFE/Chromatic captures do
    # not require a match in 40% of unrelated or star-hidden frames.
    minimum_stable_frames = max(
        5,
        min(12, int(np.ceil(len(frames) * 0.12))),
    )
    if len(stable) < minimum_stable_frames:
        return failed(
            f"star position was unstable or missing across frames "
            f"({len(stable)}/{len(frames)} stable; need {minimum_stable_frames})"
        )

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
    hue_span = _circular_hue_span(hues)
    rgb_change = max(
        (float(np.linalg.norm(first - second))
         for index, first in enumerate(rgb_values)
         for second in rgb_values[index + 1:]),
        default=0.0,
    )
    # Normalize RGB by total intensity before measuring color movement.
    # This rejects brightness pulsing (same hue, different brightness) while
    # retaining real red/green/blue/purple transitions.
    rgb_totals = np.maximum(rgb_values.sum(axis=1, keepdims=True), 1.0)
    chromaticity = (rgb_values / rgb_totals) * 255.0
    rgb_chroma_steps = np.linalg.norm(np.diff(chromaticity, axis=0), axis=1)
    rgb_color_shift = max(
        (float(np.linalg.norm(first - second))
         for index, first in enumerate(chromaticity)
         for second in chromaticity[index + 1:]),
        default=0.0,
    )
    rgb_color_path = float(np.sum(rgb_chroma_steps))
    rgb_color_steps = int(np.count_nonzero(rgb_chroma_steps >= 8.0))
    trace_count = min(8, len(rgb_values))
    trace_indices = np.linspace(
        0, len(rgb_values) - 1, num=trace_count, dtype=int
    )
    rgb_trace = [
        [int(round(float(channel))) for channel in rgb_values[index]]
        for index in trace_indices
    ]
    histogram_change = max(
        (
            float(np.sum(np.abs(first - second)) / 2.0)
            for index, first in enumerate(hue_histograms)
            for second in hue_histograms[index + 1:]
        ),
        default=0.0,
    )
    median_saturation = float(np.median([item["saturation"] for item in stable]))
    base_hue_distance = min(
        (_hue_distance(hue, CHROMATIC_BASE_HUE) for hue in hues),
        default=180.0,
    )
    base_hue_match = (
        not has_chromatic_reference
        or base_hue_distance <= CHROMATIC_BASE_HUE_TOLERANCE
    )
    template_votes = {}
    for item in stable:
        name = item["template_name"]
        template_votes[name] = template_votes.get(name, 0) + 1
    winning_template = max(template_votes, key=template_votes.get)

    hue_sectors = {
        int((float(hue) % 180.0) // 20.0)
        for hue in hues
    }
    # Chromatic can sweep smoothly, so adjacent frames may differ by only a
    # few hue units. Count small real transitions and measure their cumulative
    # path instead of requiring abrupt jumps between sampled frames.
    hue_steps = [
        _hue_distance(first, second)
        for first, second in zip(hues, hues[1:])
    ]
    hue_motion = float(sum(hue_steps))
    sequential_hue_steps = sum(1 for step in hue_steps if step >= 2.0)

    diagnostics.update({
        "rgb_change": rgb_change,
        "rgb_color_shift": rgb_color_shift,
        "rgb_color_path": rgb_color_path,
        "rgb_color_steps": rgb_color_steps,
        "rgb_trace": rgb_trace,
        "hue_change": hue_change,
        "hue_span": hue_span,
        "hue_sectors": len(hue_sectors),
        "sequential_hue_steps": sequential_hue_steps,
        "hue_motion": hue_motion,
        "hue_histogram_change": histogram_change,
        "median_saturation": median_saturation,
        "chromatic_base_hue": CHROMATIC_BASE_HUE,
        "chromatic_base_hue_distance": base_hue_distance,
        "chromatic_base_color_match": base_hue_match,
        "template_variant": winning_template,
        "stable_frames": len(stable),
    })

    # Require a genuine multi-color sweep inside the star mask. RGB/brightness
    # changes alone are deliberately insufficient.
    # A candidate is deliberately broader than a final identification.
    # If the star is clearly cycling through different hues, do not let an
    # ordinary one-frame color matcher mislabel it as Starscourge/another aura.
    chromatic_candidate = (
        median_saturation >= 60.0
        and rgb_color_shift >= 48.0
        and rgb_color_path >= 70.0
        and rgb_color_steps >= 3
        and hue_span >= 22.0
        and len(hue_sectors) >= 2
        and hue_motion >= 24.0
        and sequential_hue_steps >= 3
    )
    diagnostics["chromatic_candidate"] = chromatic_candidate

    # Final confirmation requires a larger, sustained color sweep across the
    # star, plus the supplied Chromatic base-color anchor when available.
    animated = (
        median_saturation >= 60.0
        and rgb_color_shift >= 72.0
        and rgb_color_path >= 110.0
        and rgb_color_steps >= 4
        and hue_span >= 35.0
        and len(hue_sectors) >= 3
        and hue_motion >= 36.0
        and sequential_hue_steps >= 4
        and base_hue_match
    )
    # Some genuine smooth sweeps traverse fewer hue sectors but still show
    # substantial normalized RGB movement, many sequential hue steps, and
    # the user-provided Chromatic base-color anchor. Permit that pattern only
    # after the star template itself has been stably tracked.
    smooth_sweep_animated = (
        median_saturation >= 60.0
        and rgb_color_shift >= 72.0
        and rgb_color_path >= 110.0
        and rgb_color_steps >= 4
        and hue_span >= 22.0
        and len(hue_sectors) >= 2
        and hue_motion >= 24.0
        and sequential_hue_steps >= 6
        and base_hue_match
        and len(stable) >= max(8, minimum_stable_frames)
    )
    animated = animated or smooth_sweep_animated
    if not animated:
        if chromatic_candidate:
            return failed(
                "strong RGB color cycling detected; waiting for full Chromatic confirmation"
            )
        if not base_hue_match:
            return failed(
                "RGB sweep did not pass near the provided Chromatic base-color sample"
            )
        return failed(
            "star matched, but no sustained multi-color hue sweep was detected"
        )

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
        "template_variant": winning_template,
        "chromatic_base_hue_distance": base_hue_distance,
        "confidence": average_template_score,
        "visual_score": average_template_score,
        "stability": len(stable) / max(1, len(observations)),
        "votes": len(stable),
        "samples": len(observations),
        "star_template_score": average_template_score,
        "rgb_change": rgb_change,
        "rgb_color_shift": rgb_color_shift,
        "rgb_color_path": rgb_color_path,
        "rgb_color_steps": rgb_color_steps,
        "rgb_trace": rgb_trace,
        "hue_change": hue_change,
        "hue_span": hue_span,
        "hue_sectors": len(hue_sectors),
        "sequential_hue_steps": sequential_hue_steps,
        "hue_motion": hue_motion,
        "hue_histogram_change": histogram_change,
        "median_saturation": median_saturation,
        "observed_rgb": median_rgb,
        "match_position": match_position,
        "match_box": [int(value) for value in first_box],
        "frame_trace": diagnostics["frame_trace"],
        "thresholds": diagnostics["thresholds"],
        "matched_frames": int(matched_frames),
        "color_frames": int(len(observations)),
        "tracking": diagnostics["tracking"],
    }
    return result

def _sample_center_chromatic_color(frame: np.ndarray):
    """Read the saturated color at the fixed reveal center, without shape search."""
    if (
        not isinstance(frame, np.ndarray)
        or frame.size == 0
        or frame.ndim != 3
        or frame.shape[2] < 3
    ):
        return None

    height, width = frame.shape[:2]
    minimum_side = min(height, width)
    if minimum_side < 24:
        return None

    side = min(49, max(7, int(round(minimum_side * 0.035))))
    half = side // 2
    center_x, center_y = width // 2, height // 2
    patch = frame[
        max(0, center_y - half):min(height, center_y + half + 1),
        max(0, center_x - half):min(width, center_x + half + 1),
        :3,
    ]
    if patch.size == 0:
        return None

    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    pixels = hsv.reshape(-1, 3)
    chromatic = (pixels[:, 1] >= 48) & (pixels[:, 2] >= 64)
    minimum_pixels = max(4, int(np.ceil(len(pixels) * 0.12)))
    if int(np.count_nonzero(chromatic)) < minimum_pixels:
        return None

    selected_hsv = pixels[chromatic]
    hues = selected_hsv[:, 0].astype(np.int16)
    hue_counts = np.bincount(hues, minlength=180)
    peak_hue = int(np.argmax(hue_counts))
    signed_delta = ((hues - peak_hue + 90) % 180) - 90
    same_color = np.abs(signed_delta) <= 10
    if int(np.count_nonzero(same_color)) < minimum_pixels:
        same_color = np.ones(len(selected_hsv), dtype=bool)

    selected_hsv = selected_hsv[same_color]
    rgb_pixels = patch.reshape(-1, 3)[chromatic][same_color]
    hue_offsets = ((selected_hsv[:, 0].astype(np.int16) - peak_hue + 90) % 180) - 90
    hue = float((peak_hue + np.median(hue_offsets)) % 180.0)
    saturation = float(np.median(selected_hsv[:, 1]))
    value = float(np.median(selected_hsv[:, 2]))
    rgb = np.median(rgb_pixels.astype(np.float32), axis=0)

    if saturation < 48.0 or value < 64.0:
        return None

    return {
        "hue": hue,
        "saturation": saturation,
        "value": value,
        "rgb": rgb,
    }


def detect_chromatic_center_color(
    frames: list[np.ndarray],
    frame_times=None,
    include_diagnostics: bool = False,
) -> dict | None:
    """Recognize Chromatic from the center star's changing color only.

    The reveal star is sampled at the exact frame center in every frame.
    No star template, contour, location grid, or screen-wide search is used.
    """
    diagnostics = {
        "detected": False,
        "name": None,
        "reason": "not enough centered color samples",
        "recognition_basis": "chromatic_center_color_sequence",
        "center_color_samples": 0,
        "matched_frames": 0,
        "color_frames": 0,
        "samples": len(frames) if isinstance(frames, (list, tuple)) else 0,
        "rgb_change": 0.0,
        "rgb_color_shift": 0.0,
        "rgb_color_path": 0.0,
        "rgb_color_steps": 0,
        "hue_change": 0.0,
        "hue_span": 0.0,
        "hue_sectors": 0,
        "sequential_hue_steps": 0,
        "hue_motion": 0.0,
        "median_saturation": 0.0,
        "chromatic_base_hue": CHROMATIC_BASE_HUE,
        "chromatic_base_hue_distance": 180.0,
        "chromatic_candidate": False,
        "rgb_trace": [],
        "frame_trace": [],
        "thresholds": {
            "center": "fixed frame center · 3.5% of shortest frame dimension",
            "minimum_center_color_pixels": "max(4, 12% of center patch)",
            "minimum_stable_frames": "max(5, min(12, ceil(total_frames * 0.12)))",
            "candidate": {
                "median_saturation": 60.0,
                "rgb_color_shift": 48.0,
                "rgb_color_path": 70.0,
                "rgb_color_steps": 3,
                "hue_span": 22.0,
                "hue_sectors": 2,
                "hue_motion": 24.0,
                "sequential_hue_steps": 3,
            },
            "confirmed": {
                "median_saturation": 60.0,
                "rgb_color_shift": 72.0,
                "rgb_color_path": 110.0,
                "rgb_color_steps": 4,
                "hue_span": 35.0,
                "hue_sectors": 3,
                "hue_motion": 36.0,
                "sequential_hue_steps": 4,
            },
        },
    }

    def failed(reason: str):
        diagnostics["reason"] = reason
        return diagnostics if include_diagnostics else None

    if not isinstance(frames, (list, tuple)) or len(frames) < 3:
        return failed("fewer than 3 reveal frames captured")

    obscuration = analyze_cutscene_obscuration_sequence(frames)
    diagnostics["cutscene_obscuration"] = obscuration
    if not obscuration["detected"]:
        return failed(obscuration["reason"])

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
        if elapsed is not None and not np.isfinite(elapsed):
            elapsed = None
        # Chromatic's fast color sweep belongs to the opening reveal window.
        # Later VFE red/blue/green phases must not turn into a false Chromatic.
        if elapsed is not None and elapsed > 4.5:
            continue

        sample = _sample_center_chromatic_color(frame)
        if sample is None:
            continue
        observations.append({
            "frame": int(frame_index),
            "elapsed_seconds": elapsed,
            **sample,
        })

    diagnostics["center_color_samples"] = len(observations)
    diagnostics["matched_frames"] = len(observations)
    diagnostics["color_frames"] = len(observations)

    minimum_stable_frames = max(
        5,
        min(12, int(np.ceil(len(frames) * 0.12))),
    )
    if len(observations) < minimum_stable_frames:
        return failed(
            f"only {len(observations)} centered color samples; "
            f"need {minimum_stable_frames}"
        )

    hues = [float(item["hue"]) for item in observations]
    rgb_values = np.asarray(
        [item["rgb"] for item in observations],
        dtype=np.float32,
    )
    hue_steps = [
        _hue_distance(first, second)
        for first, second in zip(hues, hues[1:])
    ]
    hue_array = np.asarray(hues, dtype=np.float32)
    hue_differences = np.abs(hue_array[:, None] - hue_array[None, :])
    hue_differences = np.minimum(hue_differences, 180.0 - hue_differences)
    hue_change = float(np.max(hue_differences)) if hue_differences.size else 0.0
    hue_span = _circular_hue_span(hues)
    hue_motion = float(sum(hue_steps))
    sequential_hue_steps = sum(1 for step in hue_steps if step >= 2.0)
    hue_sectors = {
        int((hue % 180.0) // 20.0)
        for hue in hues
    }

    rgb_totals = np.maximum(
        rgb_values.sum(axis=1, keepdims=True),
        1.0,
    )
    chromaticity = (rgb_values / rgb_totals) * 255.0
    rgb_chroma_steps = np.linalg.norm(
        np.diff(chromaticity, axis=0),
        axis=1,
    )
    chroma_differences = (
        chromaticity[:, None, :] - chromaticity[None, :, :]
    )
    rgb_color_shift = (
        float(np.max(np.linalg.norm(chroma_differences, axis=2)))
        if chroma_differences.size else 0.0
    )
    rgb_color_path = float(np.sum(rgb_chroma_steps))
    rgb_color_steps = int(np.count_nonzero(rgb_chroma_steps >= 8.0))
    rgb_differences = rgb_values[:, None, :] - rgb_values[None, :, :]
    rgb_change = (
        float(np.max(np.linalg.norm(rgb_differences, axis=2)))
        if rgb_differences.size else 0.0
    )
    median_saturation = float(np.median([
        item["saturation"] for item in observations
    ]))
    base_hue_distance = min(
        (_hue_distance(hue, CHROMATIC_BASE_HUE) for hue in hues),
        default=180.0,
    )

    chromatic_candidate = (
        median_saturation >= 60.0
        and rgb_color_shift >= 48.0
        and rgb_color_path >= 70.0
        and rgb_color_steps >= 3
        and hue_span >= 22.0
        and len(hue_sectors) >= 2
        and hue_motion >= 24.0
        and sequential_hue_steps >= 3
    )
    detected = (
        median_saturation >= 60.0
        and rgb_color_shift >= 72.0
        and rgb_color_path >= 110.0
        and rgb_color_steps >= 4
        and hue_span >= 35.0
        and len(hue_sectors) >= 3
        and hue_motion >= 36.0
        and sequential_hue_steps >= 4
    )

    trace_count = min(8, len(observations))
    trace_indices = np.linspace(
        0, len(observations) - 1, num=trace_count, dtype=int
    )
    rgb_trace = [
        [int(round(float(channel))) for channel in observations[index]["rgb"]]
        for index in trace_indices
    ]
    trace_index_set = set(int(value) for value in trace_indices)
    frame_trace = [
        {
            "frame_index": int(item["frame"]),
            "elapsed_seconds": (
                round(float(item["elapsed_seconds"]), 3)
                if item["elapsed_seconds"] is not None else None
            ),
            "hue": round(float(item["hue"]), 2),
            "saturation": round(float(item["saturation"]), 2),
            "rgb": [
                int(round(float(channel))) for channel in item["rgb"]
            ],
        }
        for index, item in enumerate(observations)
        if index in trace_index_set
    ]

    diagnostics.update({
        "detected": bool(detected),
        "name": "Chromatic" if detected else None,
        "reason": (
            "center star color sequence confirmed"
            if detected else
            "strong center color sweep found · awaiting full confirmation"
            if chromatic_candidate else
            "center color did not show a sustained multi-color sweep"
        ),
        "chromatic_candidate": bool(chromatic_candidate and not detected),
        "rgb_change": float(rgb_change),
        "rgb_color_shift": float(rgb_color_shift),
        "rgb_color_path": float(rgb_color_path),
        "rgb_color_steps": int(rgb_color_steps),
        "hue_change": float(hue_change),
        "hue_span": float(hue_span),
        "hue_sectors": int(len(hue_sectors)),
        "sequential_hue_steps": int(sequential_hue_steps),
        "hue_motion": float(hue_motion),
        "median_saturation": float(median_saturation),
        "chromatic_base_hue_distance": float(base_hue_distance),
        "rgb_trace": rgb_trace,
        "frame_trace": frame_trace,
        "confidence": 0.98 if detected else 0.72 if chromatic_candidate else 0.0,
        "visual_score": 0.98 if detected else 0.0,
        "stability": 1.0,
        "votes": int(len(observations)),
        "samples": int(len(frames)),
        "match_position": [50, 50],
    })
    return diagnostics if include_diagnostics or detected else None

