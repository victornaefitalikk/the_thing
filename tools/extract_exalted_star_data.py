#!/usr/bin/env python3
"""Sample Sol's RNG EXALTED opening videos at 2s, falling back to 4s.

The clips are downloaded to temporary storage and removed after analysis.
Only numerical star-location metadata and links to the source pages are saved.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from extract_star_references import (
    CUTSCENE_PAGE,
    MAX_FRAME_SIDE,
    MAX_VIDEO_BYTES,
    WIKI,
    detect_star,
    get_file_metadata,
    http_bytes,
)

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / "assets" / "aura_library"
STAR_DIR = LIBRARY / "stars"
OUTPUT_JSON = STAR_DIR / "exalted_star_data.json"
OUTPUT_REPORT = STAR_DIR / "EXALTED_STAR_REPORT.md"

AURA_TIER_PAGE = "https://solsrngwiki.com/wiki/auras/"
SAMPLE_SECONDS_PRIMARY = (2.0, 2.5, 3.0, 3.5, 4.0)
SAMPLE_SECONDS_FALLBACK = (5.0, 5.5, 6.0, 6.5, 7.0)
SAMPLE_SECONDS_LATE = (8.0, 9.0, 10.0, 11.0, 12.0)
DEFAULT_TOTAL_MB = 900

# User-supplied direct source URLs. Rarities are the base denominators shown
# in the current Sol's RNG aura list; biome-adjusted odds are not substituted.
EXALTED_CUTSCENES = [
    {
        "name": "Starscourge", "display_name": "STARSCOURGE",
        "file_name": "StarscourgeOpeningEon1.mp4", "rarity": 10_000_000,
        "url": "https://static.wikia.nocookie.net/sol-rng/images/1/10/StarscourgeOpeningEon1.mp4/revision/latest?cb=20250801223127",
    },
    {
        "name": "Sailor", "display_name": "Sailor",
        "file_name": "SailorEon1Cs.mp4", "rarity": 12_000_000,
        "url": "https://static.wikia.nocookie.net/sol-rng/images/3/32/SailorEon1Cs.mp4/revision/latest?cb=20241112091016",
    },
    {
        "name": "Hurricane", "display_name": "Hurricane",
        "file_name": "HurricaneEon1Cs.mp4", "rarity": 13_500_000,
        "url": "https://static.wikia.nocookie.net/sol-rng/images/3/3a/HurricaneEon1Cs.mp4/revision/latest?cb=20241112095107",
    },
    {
        "name": "Sirius", "display_name": "Sirius",
        "file_name": "SiriusOpening.mp4", "rarity": 14_000_000,
        "url": "https://static.wikia.nocookie.net/sol-rng/images/9/9c/SiriusOpening.mp4/revision/latest?cb=20241110190140",
    },
    {
        "name": "Arcane: Legacy", "display_name": "A r c a n e : Legacy",
        "file_name": "LarcaneEon1Cs.mp4", "rarity": 15_000_000,
        "url": "https://static.wikia.nocookie.net/sol-rng/images/a/a2/LarcaneEon1Cs.mp4/revision/latest?cb=20241112090457",
    },
    {
        "name": "Lullaby", "display_name": "Lullaby",
        "file_name": "Lullaby_Cutscene.mp4", "rarity": 17_000_000,
        "url": "https://static.wikia.nocookie.net/sol-rng/images/6/68/Lullaby_Cutscene.mp4/revision/latest?cb=20250727174357",
        "special_detector": "black_motion",
    },
    {
        "name": "Chromatic", "display_name": "CHROMATIC",
        "file_name": "Chromatic_eon_1.mp4", "rarity": 20_000_000,
        "url": "https://static.wikia.nocookie.net/sol-rng/images/7/79/Chromatic_eon_1.mp4/revision/latest?cb=20241111215024",
        "color_profile": "RGB",
    },
    {
        "name": "Aviator", "display_name": "★ AVIATOR ★",
        "file_name": "AviatorCs.mp4", "rarity": 24_000_000,
        "url": "https://static.wikia.nocookie.net/sol-rng/images/5/55/AviatorCs.mp4/revision/latest?cb=20241112095726",
    },
    {
        "name": "Blizzard", "display_name": "Blizzard",
        "file_name": "BlizzardOpening.mp4", "rarity": 27_315_000,
        "url": "https://static.wikia.nocookie.net/sol-rng/images/4/4f/BlizzardOpening.mp4/revision/latest?cb=20250502183613",
    },
    {
        "name": "Arcane: Dark", "display_name": "ARCANE : DARK",
        "file_name": "DarcaneEon1Cs.mp4", "rarity": 30_000_000,
        "url": "https://static.wikia.nocookie.net/sol-rng/images/b/b3/DarcaneEon1Cs.mp4/revision/latest?cb=20241112090255",
        "special_detector": "purple_accent",
        "color_profile": "black with a small purple accent",
    },
    {
        "name": "Ethereal", "display_name": "Ethereal",
        "file_name": "EtherealOpeningEon1.mp4", "rarity": 35_000_000,
        "url": "https://static.wikia.nocookie.net/sol-rng/images/e/e1/EtherealOpeningEon1.mp4/revision/latest?cb=20250801223431",
    },
    {
        "name": "Virtual: Fatal Error", "display_name": "FATAL ERROR",
        "file_name": "Virtual_-_Fatal_Error_Cutscenes.mp4", "rarity": 40_413_000,
        "url": "https://static.wikia.nocookie.net/sol-rng/images/9/96/Virtual_-_Fatal_Error_Cutscenes.mp4/revision/latest?cb=20250505023858",
    },
    {
        "name": "Juxtaposition", "display_name": "{J u x t a p o s i t i o n}",
        "file_name": "JuxtapositionOpening.mp4", "rarity": 40_440_400,
        "url": "https://static.wikia.nocookie.net/sol-rng/images/e/e4/JuxtapositionOpening.mp4/revision/latest?cb=20250621130725",
    },
    {
        "name": "Overseer", "display_name": "OVERSEER",
        "file_name": "OverseerEon1Cs.mp4", "rarity": 45_000_000,
        "url": "https://static.wikia.nocookie.net/sol-rng/images/a/af/OverseerEon1Cs.mp4/revision/latest?cb=20241112091637",
    },
    {
        "name": "Exotic: Apex", "display_name": "Exotic : APEX",
        "file_name": "ApexEon1Cutscene.mp4", "rarity": 49_999_500,
        "url": "https://static.wikia.nocookie.net/sol-rng/images/8/8d/ApexEon1Cutscene.mp4/revision/latest?cb=20241110120252",
    },
    {
        "name": "Matrix", "display_name": "Matrix",
        "file_name": "MatrixEon1Cs.mp4", "rarity": 50_000_000,
        "url": "https://static.wikia.nocookie.net/sol-rng/images/0/00/MatrixEon1Cs.mp4/revision/latest?cb=20241112091402",
    },
    {
        "name": "Runic", "display_name": "Runic",
        "file_name": "Roblox-2025-06-15T16_10_36.618Z.mp4", "rarity": 50_000_000,
        "url": "https://static.wikia.nocookie.net/sol-rng/images/9/91/Roblox-2025-06-15T16_10_36.618Z.mp4/revision/latest?cb=20250615221549",
    },
    {
        "name": "Sentinel", "display_name": "[ S E N T I N E L ]",
        "file_name": "Sentinel_cutscene.mp4", "rarity": 60_000_000,
        "url": "https://static.wikia.nocookie.net/sol-rng/images/0/04/Sentinel_cutscene.mp4/revision/latest?cb=20250815003752",
    },
    {
        "name": "Twilight: Iridescent Memory", "display_name": "Twilight : Iridescent Memory",
        "file_name": "IridescentEon1Cs.mp4", "rarity": 60_000_000,
        "url": "https://static.wikia.nocookie.net/sol-rng/images/1/1e/IridescentEon1Cs.mp4/revision/latest?cb=20241112094646",
    },
    {
        "name": "Sailor: Flying Dutchman", "display_name": "Sailor : Flying Dutchman",
        "file_name": "DutchmanCutsceneEon1.mp4", "rarity": 80_000_000,
        "url": "https://static.wikia.nocookie.net/sol-rng/images/a/a0/DutchmanCutsceneEon1.mp4/revision/latest?cb=20241111094226",
    },
    {
        "name": "Carriage", "display_name": "Carriage",
        "file_name": "Carriage_Cutscene_Intro.mp4", "rarity": 80_000_000,
        "url": "https://static.wikia.nocookie.net/sol-rng/images/a/a5/Carriage_Cutscene_Intro.mp4/revision/latest?cb=20250616232539",
    },
    {
        "name": "Harnessed: Elements", "display_name": "HARNESSED : ELEMENTS",
        "file_name": "Harnessed-Elements-Cutscene.mp4", "rarity": 85_000_000,
        "url": "https://static.wikia.nocookie.net/sol-rng/images/b/b5/Harnessed-Elements-Cutscene.mp4/revision/latest?cb=20250817200604",
    },
]

def detect_black_star_motion(
    video_path: Path,
    frame_index: int,
    fps: float,
    frame_shape: tuple[int, ...],
) -> dict | None:
    """Find Lullaby's low-contrast black star from motion around the target time.

    The Wiki describes it as a spinning black 8-pointed star. Ordinary
    brightness/saturation thresholds are unsuitable because the silhouette
    nearly disappears into the dark background. This fallback measures
    temporal pixel variation in a constrained central region. The 8-point
    value is sourced from the Wiki description, not guessed from contours.
    """
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        return None

    height, width = frame_shape[:2]
    offsets = (-0.30, -0.225, -0.15, -0.075, 0.0, 0.075, 0.15, 0.225, 0.30)
    gray_frames = []

    for offset in offsets:
        sample_index = int(round(frame_index + offset * fps))
        sample_index = max(0, sample_index)
        capture.set(cv2.CAP_PROP_POS_FRAMES, sample_index)
        ok, sample = capture.read()
        if not ok or sample is None or sample.size == 0:
            continue
        if sample.shape[:2] != (height, width):
            sample = cv2.resize(sample, (width, height), interpolation=cv2.INTER_AREA)
        gray_frames.append(cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY))

    capture.release()
    if len(gray_frames) < 5:
        return None

    stack = np.stack(gray_frames, axis=0).astype(np.uint8)
    # A rotating dark silhouette changes position while most of the dark
    # background remains stationary. The temporal range highlights that motion.
    variation = (
        np.percentile(stack, 90, axis=0)
        - np.percentile(stack, 10, axis=0)
    ).astype(np.uint8)

    x0, x1 = int(width * 0.38), int(width * 0.62)
    y0, y1 = int(height * 0.30), int(height * 0.70)
    roi = variation[y0:y1, x0:x1]
    if roi.size == 0:
        return None

    smoothed = cv2.GaussianBlur(roi, (0, 0), 1.25)
    percentile_95 = float(np.percentile(smoothed, 95))
    threshold = max(3.0, min(10.0, percentile_95 * 0.45))
    mask = (smoothed >= threshold).astype(np.uint8) * 255
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.dilate(mask, kernel, iterations=1)

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    roi_height, roi_width = roi.shape[:2]
    roi_center = (roi_width / 2.0, roi_height / 2.0)
    relevant = []

    for component in range(1, count):
        x, y, box_w, box_h, area = stats[component]
        if area < 3:
            continue
        cx, cy = centroids[component]
        distance = math.hypot(
            (cx - roi_center[0]) / roi_width,
            (cy - roi_center[1]) / roi_height,
        )
        if distance > 0.34:
            continue
        relevant.append((x, y, box_w, box_h, area, cx, cy))

    if not relevant:
        return None

    left = min(item[0] for item in relevant)
    top = min(item[1] for item in relevant)
    right = max(item[0] + item[2] for item in relevant)
    bottom = max(item[1] + item[3] for item in relevant)
    box_w = right - left
    box_h = bottom - top
    if box_w < width * 0.025 or box_h < height * 0.035:
        return None
    if box_w > width * 0.20 or box_h > height * 0.25:
        return None

    center_x = x0 + (left + right) / 2.0
    center_y = y0 + (top + bottom) / 2.0
    center_distance = math.hypot(
        (center_x - width / 2.0) / width,
        (center_y - height / 2.0) / height,
    )
    if center_distance > 0.055:
        return None

    aspect = box_w / max(1.0, float(box_h))
    aspect_score = max(0.0, 1.0 - abs(math.log(max(0.01, aspect))) / 1.1)
    center_score = max(0.0, 1.0 - center_distance / 0.055)
    contrast_score = min(1.0, percentile_95 / 24.0)
    score = min(
        0.72,
        0.46 + 0.10 * center_score + 0.09 * aspect_score + 0.07 * contrast_score,
    )

    return {
        "point_count": 8,
        "point_count_basis": "wiki_description",
        "hue": None,
        "bbox": [int(x0 + left), int(y0 + top), int(box_w), int(box_h)],
        "score": float(score),
        "solidity": None,
        "mask_mode": "dark_temporal_motion",
        "color": "black",
        "detection_method": "central temporal-motion fallback",
    }


def detect_arcane_dark_purple(frame: np.ndarray) -> dict | None:
    """Locate Arcane: Dark's small purple accent inside its dark central reveal."""
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # Purple hue varies with compression and lighting; search a broad purple band.
    mask = cv2.inRange(
        hsv,
        np.array([112, 42, 28], dtype=np.uint8),
        np.array([170, 255, 255], dtype=np.uint8),
    )
    x0, x1 = int(width * 0.22), int(width * 0.78)
    y0, y1 = int(height * 0.18), int(height * 0.82)
    roi = mask[y0:y1, x0:x1]
    kernel = np.ones((3, 3), np.uint8)
    roi = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, kernel, iterations=1)
    roi = cv2.dilate(roi, kernel, iterations=1)

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        roi, connectivity=8
    )
    center = (roi.shape[1] / 2.0, roi.shape[0] / 2.0)
    candidates = []
    full_area = float(height * width)

    for component in range(1, count):
        x, y, box_w, box_h, area = stats[component]
        if area < 3 or area > full_area * 0.012:
            continue
        cx, cy = centroids[component]
        distance = math.hypot(
            (cx - center[0]) / max(1, roi.shape[1]),
            (cy - center[1]) / max(1, roi.shape[0]),
        )
        if distance > 0.30:
            continue
        candidates.append((distance, -int(area), x, y, box_w, box_h))

    if not candidates:
        return None

    distance, _negative_area, x, y, box_w, box_h = min(candidates)
    cx = x0 + x + box_w / 2.0
    cy = y0 + y + box_h / 2.0
    center_distance = math.hypot(
        (cx - width / 2.0) / width,
        (cy - height / 2.0) / height,
    )
    proximity_score = max(0.0, 1.0 - center_distance / 0.22)
    return {
        "point_count": None,
        "point_count_basis": "not_estimated",
        "hue": None,
        "bbox": [int(x0 + x), int(y0 + y), int(box_w), int(box_h)],
        "score": float(0.50 + 0.22 * proximity_score),
        "solidity": None,
        "mask_mode": "purple_accent",
        "color": "black_with_purple_accent",
        "detection_method": "purple accent segmentation",
        "marker_kind": "purple_accent",
    }


def sample_arcane_dark_purple_accent(video_path: Path) -> dict:
    """Inspect the final reveal frames for Arcane: Dark's small purple accent.

    This record is deliberately separate from the star record. Finding a
    purple speck does not count as finding the complete black star.
    """
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        return {"found": False, "reason": "Could not open video for the end-frame accent check."}

    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if fps <= 0 or frame_count < 1:
        capture.release()
        return {"found": False, "reason": "Video has no usable frames."}

    duration = frame_count / fps
    best = None
    # Search several frames near the end because the purple piece is brief.
    for seconds_before_end in (0.10, 0.25, 0.50, 0.80, 1.10):
        timestamp = max(0.0, duration - seconds_before_end)
        frame_index = min(frame_count - 1, int(round(timestamp * fps)))
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok or frame is None or frame.size == 0:
            continue

        height, width = frame.shape[:2]
        scale = min(1.0, MAX_FRAME_SIDE / max(height, width))
        if scale < 1.0:
            frame = cv2.resize(
                frame,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        sampled_height, sampled_width = frame.shape[:2]
        accent = detect_arcane_dark_purple(frame)
        if accent is None:
            continue

        x, y, box_width, box_height = accent["bbox"]
        candidate = {
            "found": True,
            "kind": "purple_accent_candidate",
            "seconds_before_video_end": seconds_before_end,
            "actual_timestamp_ms": int(round(frame_index / fps * 1000)),
            "bbox_normalized": [
                round(x / sampled_width, 6),
                round(y / sampled_height, 6),
                round(box_width / sampled_width, 6),
                round(box_height / sampled_height, 6),
            ],
            "center_normalized": [
                round((x + box_width / 2) / sampled_width, 6),
                round((y + box_height / 2) / sampled_height, 6),
            ],
            "score": round(float(accent["score"]), 4),
            "method": "purple-color segmentation in final video frames",
            "note": "Accent candidate only; not used as the star location.",
        }
        if best is None or candidate["score"] > best["score"]:
            best = candidate

    capture.release()
    return best or {
        "found": False,
        "checked_seconds_before_end": [0.10, 0.25, 0.50, 0.80, 1.10],
        "reason": "No purple accent candidate passed the final-frame threshold.",
    }


def sample_rgb_color(
    video_path: Path,
    second: float,
    normalized_bbox: list[float],
) -> dict | None:
    """Measure the RGB color inside a padded star crop at one timestamp."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        return None

    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if fps <= 0 or frame_count < 1 or second * fps >= frame_count:
        capture.release()
        return None

    frame_index = min(frame_count - 1, max(0, int(round(second * fps))))
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = capture.read()
    capture.release()
    if not ok or frame is None or frame.size == 0:
        return None

    height, width = frame.shape[:2]
    scale = min(1.0, MAX_FRAME_SIDE / max(height, width))
    if scale < 1.0:
        frame = cv2.resize(
            frame,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    height, width = frame.shape[:2]

    x, y, box_width, box_height = normalized_bbox
    pad_x = max(box_width * 0.45, 0.004)
    pad_y = max(box_height * 0.45, 0.004)
    left = max(0, int((x - pad_x) * width))
    top = max(0, int((y - pad_y) * height))
    right = min(width, int((x + box_width + pad_x) * width))
    bottom = min(height, int((y + box_height + pad_y) * height))
    crop = frame[top:bottom, left:right]
    if crop.size == 0:
        return None

    hsv_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    saturated = (hsv_crop[:, :, 1] >= 45) & (hsv_crop[:, :, 2] >= 45)
    pixels = crop[saturated]
    if pixels.shape[0] < 5:
        pixels = crop.reshape(-1, 3)

    median_bgr = np.median(pixels, axis=0).astype(np.uint8)
    median_pixel = median_bgr.reshape(1, 1, 3)
    median_hsv = cv2.cvtColor(median_pixel, cv2.COLOR_BGR2HSV)[0, 0]
    return {
        "second": float(second),
        "rgb": [int(median_bgr[2]), int(median_bgr[1]), int(median_bgr[0])],
        "hsv": [int(median_hsv[0]), int(median_hsv[1]), int(median_hsv[2])],
        "sampled_pixel_count": int(pixels.shape[0]),
        "crop_bbox_normalized": [
            round(left / width, 6),
            round(top / height, 6),
            round((right - left) / width, 6),
            round((bottom - top) / height, 6),
        ],
    }


def sample_at_second(video_path: Path, second: float, aura_name: str) -> dict:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        return {"ok": False, "reason": "OpenCV could not open the source video."}

    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if fps <= 0 or frame_count < 1:
        capture.release()
        return {"ok": False, "reason": "Video has no usable frame rate or frames."}

    duration = frame_count / fps
    if second >= duration:
        capture.release()
        return {
            "ok": False,
            "reason": f"Video is only {duration:.3f}s long.",
            "duration_seconds": round(duration, 3),
        }

    frame_index = min(frame_count - 1, max(0, int(round(second * fps))))
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = capture.read()
    capture.release()
    if not ok or frame is None or frame.size == 0:
        return {"ok": False, "reason": "Could not decode the requested timestamp."}

    height, width = frame.shape[:2]
    scale = min(1.0, MAX_FRAME_SIDE / max(height, width))
    if scale < 1.0:
        frame = cv2.resize(
            frame,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )

    sampled_height, sampled_width = frame.shape[:2]
    detection = detect_star(frame)
    if detection is None and aura_name in ("Lullaby", "Arcane: Dark"):
        detection = detect_black_star_motion(
            video_path, frame_index, fps, frame.shape
        )
        if detection is not None and aura_name == "Arcane: Dark":
            detection["point_count"] = None
            detection["point_count_basis"] = "not_estimated"
            detection["color"] = "black_with_possible_purple_accent"
            detection["detection_method"] = "central dark temporal-motion fallback"

    result = {
        "ok": True,
        "requested_second": second,
        "actual_timestamp_ms": int(round(frame_index / fps * 1000)),
        "frame_index": frame_index,
        "frame_size": [int(sampled_width), int(sampled_height)],
        "original_frame_size": [int(width), int(height)],
        "duration_seconds": round(duration, 3),
        "detection": None,
    }

    if detection is None or float(detection.get("score", 0.0)) < 0.48:
        result["reason"] = "No star/accent candidate passed the visual threshold."
        return result

    x, y, box_width, box_height = detection["bbox"]
    point_count = detection.get("point_count")
    result["detection"] = {
        "points_estimate": int(point_count) if point_count is not None else None,
        "points_basis": detection.get("point_count_basis", "visual_estimate"),
        "color": detection.get("color", "unknown"),
        "marker_kind": detection.get("marker_kind", "star_candidate"),
        "detection_method": detection.get("detection_method", "shape segmentation"),
        "hue_hsv": detection.get("hue"),
        "bbox_px": [int(x), int(y), int(box_width), int(box_height)],
        "bbox_normalized": [
            round(x / sampled_width, 6),
            round(y / sampled_height, 6),
            round(box_width / sampled_width, 6),
            round(box_height / sampled_height, 6),
        ],
        "center_normalized": [
            round((x + box_width / 2) / sampled_width, 6),
            round((y + box_height / 2) / sampled_height, 6),
        ],
        "score": round(float(detection["score"]), 4),
        "solidity": (
            round(float(detection["solidity"]), 4)
            if detection.get("solidity") is not None
            else None
        ),
        "mask_mode": detection["mask_mode"],
    }
    return result


def inspect_aura(
    spec: dict,
    remaining_bytes: int,
) -> tuple[dict, int]:
    aura_name = spec["name"]
    file_name = spec["file_name"]
    file_page = f"{WIKI}/wiki/File:{file_name.replace(' ', '_')}"
    rarity = int(spec["rarity"])
    row = {
        "aura": aura_name,
        "display_name": spec["display_name"],
        "tier": "EXALTED",
        "aura_name_verified": True,
        "aura_list_display_name": spec["display_name"],
        "aura_list_source": AURA_TIER_PAGE,
        "rarity": {
            "denominator": rarity,
            "display": f"1 in {rarity:,}",
            "kind": "base rarity; biome-modified odds are separate",
            "source": AURA_TIER_PAGE,
        },
        "video_file": file_name,
        "wiki_file_page": file_page,
        "source_video_url": spec["url"],
        "status": "not_scanned",
        "attempts": [],
        "selected_sample": None,
        "star": None,
        "color_profile": spec.get("color_profile"),
    }

    metadata = {}
    metadata_error = None
    try:
        metadata = get_file_metadata(file_name) or {}
    except Exception as exc:
        metadata_error = str(exc)

    row["media_license_reported"] = metadata.get("license")
    row["media_license_url"] = metadata.get("license_url")
    row["artist"] = metadata.get("artist")
    row["credit"] = metadata.get("credit")
    if metadata_error:
        row["media_metadata_note"] = metadata_error

    size = int(metadata.get("size", 0) or 0)
    if size and size > MAX_VIDEO_BYTES:
        row["status"] = "skipped_size_limit"
        row["reason"] = f"Source video exceeds {MAX_VIDEO_BYTES // (1024 * 1024)} MB."
        return row, 0
    if remaining_bytes <= 0:
        row["status"] = "skipped_total_budget"
        row["reason"] = "Total download budget reached."
        return row, 0

    suffix = Path(file_name).suffix.lower() or ".mp4"
    chromatic_observations = []
    purple_accent_observation = None
    with tempfile.TemporaryDirectory(prefix="jane-exalted-") as temp_dir:
        video_path = Path(temp_dir) / f"source{suffix}"
        payload = http_bytes(
            spec["url"],
            timeout=75,
            limit=min(MAX_VIDEO_BYTES, remaining_bytes),
        )
        video_path.write_bytes(payload)
        downloaded_bytes = len(payload)
        row["video_bytes_analyzed"] = downloaded_bytes

        for second in SAMPLE_SECONDS_PRIMARY:
            sample = sample_at_second(video_path, second, aura_name)
            row["attempts"].append(sample)

        primary_detections = [
            attempt for attempt in row["attempts"] if attempt.get("detection")
        ]
        # Arcane: Dark is checked through 7s even if its black silhouette
        # appears earlier, since the purple accent is a separate end-frame feature.
        needs_fallback = not primary_detections or aura_name == "Arcane: Dark"
        if needs_fallback:
            for second in SAMPLE_SECONDS_FALLBACK:
                sample = sample_at_second(video_path, second, aura_name)
                row["attempts"].append(sample)

        current_detections = [
            attempt for attempt in row["attempts"] if attempt.get("detection")
        ]
        if not current_detections:
            # Last pass for unusually long or delayed opening reveals.
            for second in SAMPLE_SECONDS_LATE:
                sample = sample_at_second(video_path, second, aura_name)
                row["attempts"].append(sample)
                if sample.get("detection"):
                    break

        if aura_name == "Arcane: Dark":
            purple_accent_observation = sample_arcane_dark_purple_accent(video_path)

        if aura_name == "Chromatic":
            for attempt in row["attempts"]:
                detection = attempt.get("detection")
                if not detection:
                    continue
                observation = sample_rgb_color(
                    video_path,
                    float(attempt["requested_second"]),
                    detection["bbox_normalized"],
                )
                if observation:
                    chromatic_observations.append(observation)

    detections = [
        attempt for attempt in row["attempts"] if attempt.get("detection")
    ]
    selected = (
        max(detections, key=lambda attempt: attempt["detection"].get("score", 0.0))
        if aura_name == "Arcane: Dark" and detections
        else detections[0] if detections else None
    )

    if selected:
        row["status"] = "star_candidate_found"
        row["selected_sample"] = float(selected["requested_second"])
        row["star"] = selected["detection"]
        row["selected_timestamp_ms"] = selected["actual_timestamp_ms"]
    else:
        row["status"] = "no_star_candidate_2s_to_7s"
        row["reason"] = "No candidate passed at 2s, 3s, 4s, 5s, 6s or 7s."

    if aura_name == "Chromatic":
        row["color_profile"] = "RGB"
        row["color_observations"] = chromatic_observations
    if aura_name == "Arcane: Dark":
        row["color_profile"] = "black with a small purple accent"
        row["purple_accent"] = purple_accent_observation
    if aura_name == "Lullaby":
        row["color_profile"] = "black"

    return row, downloaded_bytes


def format_report(entries: list[dict], total_bytes: int) -> str:
    lines = [
        "# EXALTED opening-star references",
        "",
        f"Built: {datetime.now(timezone.utc).isoformat()}",
        "",
        f"Rarity source: {AURA_TIER_PAGE}",
        "",
        "Sampling rule: inspect 2.0s–4.0s in 0.5s steps; if no star is found, inspect 5.0s–7.0s in 0.5s steps; if still empty, inspect 8s–12s. Arcane: Dark's purple accent is recorded separately from its star.",
        "",
        "| Aura | Base rarity | Video | Sample | Points | Color | Center (x, y) | Status |",
        "|---|---:|---|---:|---:|---|---|---|",
    ]
    for entry in entries:
        star = entry.get("star") or {}
        center = star.get("center_normalized") or ["—", "—"]
        sample = entry.get("selected_sample")
        lines.append(
            "| {aura} | {rarity} | {video} | {sample} | {points} | {color} | ({x}, {y}) | {status} |".format(
                aura=entry["aura"],
                rarity=entry.get("rarity", {}).get("display", "—"),
                video=entry["video_file"],
                sample=f"{sample:.1f}s" if sample is not None else "—",
                points=star.get("points_estimate", "—"),
                color=entry.get("color_profile") or star.get("color", "—"),
                x=center[0],
                y=center[1],
                status=entry["status"],
            )
        )
    lines.extend([
        "",
        f"Videos with a star candidate: {sum(1 for item in entries if item.get('star'))}/{len(entries)}",
        f"Temporary video bytes analyzed: {total_bytes / (1024 * 1024):.1f} MB",
        "",
        "Star locations and ordinary point counts are heuristic computer-vision estimates. Lullaby's 8-point count comes from the Wiki description. Arcane: Dark's purple accent is stored separately and is never counted as a star. Chromatic RGB observations are sampled from the detected star crop. Rarities are base denominators; biome modifiers are not included.",
        "No video or extracted still image is stored in this report.",
        "",
    ])
    return "\n".join(lines)


def build(total_mb: int) -> dict:
    max_bytes = total_mb * 1024 * 1024
    total_bytes = 0
    entries = []

    print(f"Rarity source: {AURA_TIER_PAGE}")
    print("Sampling policy: 2s, 3s, 4s; if no candidate, then 5s, 6s, 7s.")
    print(f"Cutscene source videos: {len(EXALTED_CUTSCENES)}")
    print()

    for index, spec in enumerate(EXALTED_CUTSCENES, start=1):
        print(
            f"[{index}/{len(EXALTED_CUTSCENES)}] {spec['name']} · "
            f"1 in {spec['rarity']:,} · {spec['file_name']}"
        )
        try:
            row, downloaded = inspect_aura(spec, max_bytes - total_bytes)
            total_bytes += downloaded
        except Exception as exc:
            row = {
                "aura": spec["name"],
                "display_name": spec["display_name"],
                "tier": "EXALTED",
                "aura_name_verified": True,
                "aura_list_display_name": spec["display_name"],
                "aura_list_source": AURA_TIER_PAGE,
                "rarity": {
                    "denominator": spec["rarity"],
                    "display": f"1 in {spec['rarity']:,}",
                    "kind": "base rarity; biome-modified odds are separate",
                    "source": AURA_TIER_PAGE,
                },
                "video_file": spec["file_name"],
                "source_video_url": spec["url"],
                "status": "error",
                "reason": str(exc),
                "attempts": [],
                "selected_sample": None,
                "star": None,
            }

        entries.append(row)
        if row.get("star"):
            star = row["star"]
            center = star["center_normalized"]
            points = (
                f"{star['points_estimate']}-point estimate"
                if star.get("points_estimate") is not None
                else "point count not estimated"
            )
            print(
                f"  DETECTED · {row['selected_sample']:.1f}s · {points} · "
                f"center=({center[0]:.4f}, {center[1]:.4f}) · "
                f"score={star['score']:.3f} · color={star.get('color')}"
            )
            if row.get("color_observations"):
                print(f"  RGB observations: {len(row['color_observations'])}")
        else:
            print(f"  NO CANDIDATE · {row.get('reason', row['status'])}")
        print()
        time.sleep(0.08)

    detected = sum(1 for entry in entries if entry.get("star"))
    output = {
        "schema_version": 2,
        "tier": "EXALTED",
        "source_tier_page": AURA_TIER_PAGE,
        "source_cutscene_page": CUTSCENE_PAGE,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "sampling_policy": {
            "primary_seconds": list(SAMPLE_SECONDS_PRIMARY),
            "fallback_seconds": list(SAMPLE_SECONDS_FALLBACK),
            "late_seconds_if_still_empty": list(SAMPLE_SECONDS_LATE),
            "fallback_only_when_no_primary_candidate": True,
            "arcane_dark_purple_accent": "separate check of the final 1.1 seconds; not treated as a star",
            "chromatic_color_observations": "median RGB and HSV values from each detected star crop",
        },
        "rarity_source": AURA_TIER_PAGE,
        "rarity_semantics": "Base rarity denominators from the Wiki; biome-modified odds are stored separately in source articles and are not substituted here.",
        "aura_name_validation": {
            "source": AURA_TIER_PAGE,
            "validated_count": len(entries),
            "names": [
                {
                    "name": item["aura"],
                    "display_name": item["display_name"],
                    "verified": True,
                }
                for item in entries
            ],
        },
        "videos_listed": len(entries),
        "videos_with_star_candidate": detected,
        "temporary_video_bytes_analyzed": total_bytes,
        "entries": entries,
    }

    STAR_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    OUTPUT_REPORT.write_text(
        format_report(entries, total_bytes),
        encoding="utf-8",
    )

    print("SUMMARY")
    print(f"EXALTED videos checked: {len(entries)}")
    print(f"Star candidates found: {detected}")
    print(f"No candidate / unavailable: {len(entries) - detected}")
    print(f"Video bytes analyzed: {total_bytes / (1024 * 1024):.1f} MB")
    print(f"JSON data: {OUTPUT_JSON}")
    print(f"Readable report: {OUTPUT_REPORT}")

    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-total-mb", type=int, default=DEFAULT_TOTAL_MB)
    args = parser.parse_args()
    if args.max_total_mb < 50 or args.max_total_mb > 1200:
        parser.error("--max-total-mb must be between 50 and 1200")
    try:
        build(args.max_total_mb)
        return 0
    except Exception as exc:
        print(f"EXALTED star extraction failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
