"""Independent frame-batch reveal detection for Jane."""
from __future__ import annotations

import math

import cv2
import numpy as np

from tools.session_detection import (
    detect_center_star_color,
    detect_cutscene_obscuration,
    detect_reveal_transition,
    detect_star_cutscene,
)


def _record_rgb(record: dict) -> np.ndarray | None:
    color = record.get("color")
    if isinstance(color, np.ndarray) and color.size:
        if color.ndim == 3 and color.shape[2] >= 3:
            return color[:, :, :3]
    bgra = record.get("bgra")
    if isinstance(bgra, np.ndarray) and bgra.size and bgra.ndim == 3 and bgra.shape[2] >= 4:
        try:
            return cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGB)
        except cv2.error:
            return None
    return None


def same_star_candidate_location(previous_box, current_box, frame_shape) -> bool:
    """Check that a one-frame star candidate persists at the same screen location."""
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
    distance = math.hypot(
        (center_a[0] - center_b[0]) / frame_w,
        (center_a[1] - center_b[1]) / frame_h,
    )
    area_a, area_b = pw * ph, cw * ch
    area_ratio = max(area_a, area_b) / max(1.0, min(area_a, area_b))
    return bool(distance <= 0.055 and area_ratio <= 8.0)


def _same_star_location(first: dict, second: dict, frame_shape) -> bool:
    first_box = first.get("shape", {}).get("box")
    second_box = second.get("shape", {}).get("box")
    if (
        not isinstance(first_box, (tuple, list)) or len(first_box) != 4
        or not isinstance(second_box, (tuple, list)) or len(second_box) != 4
    ):
        return False
    try:
        x1, y1, w1, h1 = (float(value) for value in first_box)
        x2, y2, w2, h2 = (float(value) for value in second_box)
        frame_h, frame_w = float(frame_shape[0]), float(frame_shape[1])
        t1 = float(first.get("captured_at") or 0.0)
        t2 = float(second.get("captured_at") or 0.0)
    except (TypeError, ValueError, OverflowError):
        return False
    if min(w1, h1, w2, h2, frame_h, frame_w) <= 0 or abs(t2 - t1) > 1.75:
        return False
    center1 = (x1 + w1 / 2.0, y1 + h1 / 2.0)
    center2 = (x2 + w2 / 2.0, y2 + h2 / 2.0)
    distance = math.hypot(
        (center1[0] - center2[0]) / frame_w,
        (center1[1] - center2[1]) / frame_h,
    )
    area1, area2 = w1 * h1, w2 * h2
    growth_ratio = max(area1, area2) / max(1.0, min(area1, area2))
    return bool(distance <= 0.055 and growth_ratio <= 8.0)


def _consistent_star_group(hits: list[dict], frame_shape) -> list[dict]:
    best = []
    for seed in hits:
        group = [
            candidate for candidate in hits
            if _same_star_location(seed, candidate, frame_shape)
        ]
        if len(group) > len(best):
            best = group
    return sorted(best, key=lambda item: item["index"])


def _strong_single_frame(shape: dict) -> bool:
    return bool(
        float(shape.get("template_score") or 0.0) >= 0.82
        and float(shape.get("shape_similarity") or 0.0) >= 0.78
        and float(shape.get("star_contrast") or 0.0) >= 56.0
        and float(shape.get("dark_ratio") or 0.0) >= 0.58
        and float(shape.get("background_mean") or 255.0) <= 116.0
        and float(shape.get("background_edge_ratio") or 1.0) <= 0.10
    )


def analyze_reveal_batch(
    records: list[dict],
    baseline_frame: np.ndarray | None,
    *,
    search_phase: str = "normal",
    previous_box=None,
) -> dict:
    """Validate star, no-star, and baseline evidence separately.

    A star reveal requires two spatially stable silhouettes on obscured frames,
    or one unusually strong silhouette. A no-star reveal requires three
    obscured frames that also show a broad transition from the stable baseline.
    The Roll button is intentionally not consulted here.
    """
    result = {
        "star_cutscene": {
            "detected": False,
            "reason": "No fresh frames to inspect",
            "trigger_mode": "star_template",
            "template_score": 0.0,
            "shape_similarity": 0.0,
            "star_contrast": 0.0,
            "dark_ratio": 0.0,
            "background_edge_ratio": 0.0,
            "box": None,
            "batch_hits": 0,
        },
        "star_capture_frames": [],
        "star_capture_started_at": None,
        "center_candidate_seen": False,
        "baseline_transition_seen": False,
        "cutscene_obscured_seen": False,
        "baseline_hold_started_at": None,
        "baseline_candidate": None,
    }
    if not isinstance(records, (list, tuple)) or not records:
        return result

    star_hits = []
    full_frame_hits = []
    best_star_debug = None
    frame_shape = None
    latest_clean_frame = None

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            continue
        gray = record.get("gray")
        if not isinstance(gray, np.ndarray) or gray.size == 0:
            continue
        frame_shape = gray.shape[:2]

        obscuration = detect_cutscene_obscuration(gray)
        if not obscuration.get("detected"):
            latest_clean_frame = gray
            if result["cutscene_obscured_seen"]:
                continue
            continue

        result["cutscene_obscured_seen"] = True
        transition = {}
        if isinstance(baseline_frame, np.ndarray) and baseline_frame.size:
            transition = detect_reveal_transition(baseline_frame, gray)
            if transition.get("detected"):
                result["baseline_transition_seen"] = True
                if result["baseline_hold_started_at"] is None:
                    result["baseline_hold_started_at"] = float(
                        record.get("captured_at") or 0.0
                    )
                full_frame_hits.append({
                    "index": index,
                    "captured_at": float(record.get("captured_at") or 0.0),
                    "transition": transition,
                    "obscuration": obscuration,
                })

        shape = detect_star_cutscene(
            gray,
            search_phase=search_phase,
            previous_box=previous_box if search_phase == "approach_wide" else None,
        )
        if not shape.get("detected"):
            if (
                best_star_debug is None
                or float(shape.get("template_score") or 0.0)
                > float(best_star_debug.get("template_score") or 0.0)
            ):
                best_star_debug = shape
            continue

        rgb = _record_rgb(record)
        center_color = detect_center_star_color(rgb) if rgb is not None else {}
        star_hits.append({
            "index": index,
            "captured_at": float(record.get("captured_at") or 0.0),
            "shape": shape,
            "color": center_color,
            "transition": transition,
            "obscuration": obscuration,
        })

    if not result["cutscene_obscured_seen"] and latest_clean_frame is not None:
        result["baseline_candidate"] = latest_clean_frame

    result["center_candidate_seen"] = bool(star_hits)
    if frame_shape is None:
        result["star_cutscene"]["reason"] = "No usable grayscale frames"
        return result

    consistent_hits = _consistent_star_group(star_hits, frame_shape)
    selected_hits = consistent_hits if len(consistent_hits) >= 2 else []
    if not selected_hits and len(star_hits) == 1 and _strong_single_frame(star_hits[0]["shape"]):
        selected_hits = [star_hits[0]]

    if selected_hits:
        first_index = selected_hits[0]["index"]
        strongest = max(
            selected_hits,
            key=lambda item: (
                float(item["shape"].get("template_score") or 0.0)
                + 0.10 * float(item["shape"].get("shape_similarity") or 0.0)
                + min(
                    120.0,
                    max(0.0, float(item["shape"].get("star_contrast") or 0.0)),
                ) / 1200.0
            ),
        )
        shape = strongest["shape"]
        color = strongest["color"] if isinstance(strongest["color"], dict) else {}
        star_result = dict(shape)
        star_result.update({
            "detected": True,
            "reason": (
                "Star silhouette confirmed in multiple obscured frames"
                if len(selected_hits) >= 2
                else "Exceptionally strong single-frame star silhouette"
            ),
            "trigger_mode": "star_template",
            "template": shape.get("template"),
            "template_score": float(shape.get("template_score") or 0.0),
            "dark_ratio": float(shape.get("dark_ratio") or 0.0),
            "background_edge_ratio": float(shape.get("background_edge_ratio") or 0.0),
            "star_contrast": float(shape.get("star_contrast") or 0.0),
            "shape_similarity": float(shape.get("shape_similarity") or 0.0),
            "shape_precision": float(shape.get("shape_precision") or 0.0),
            "shape_recall": float(shape.get("shape_recall") or 0.0),
            "box": shape.get("box"),
            "center_box": color.get("box"),
            "center_rgb": color.get("rgb"),
            "center_hsv": color.get("hsv"),
            "center_coverage": color.get("coverage"),
            "center_contrast": color.get("contrast"),
            "transition": strongest["transition"],
            "obscuration": strongest["obscuration"],
            "batch_hits": len(selected_hits),
        })
        result["star_cutscene"] = star_result
        result["star_capture_started_at"] = selected_hits[0]["captured_at"]
        captured = []
        for record in records[first_index:]:
            if not isinstance(record, dict):
                continue
            rgb = _record_rgb(record)
            if rgb is not None:
                captured.append({
                    "captured_at": float(record.get("captured_at") or 0.0),
                    "color": rgb,
                })
        result["star_capture_frames"] = captured
        return result

    # A single properly validated star is a pending candidate, not a reveal.
    # main.py requires it to persist in the next scan before starting capture.
    if star_hits:
        candidate_hit = max(
            star_hits,
            key=lambda item: (
                float(item["shape"].get("template_score") or 0.0)
                + 0.10 * float(item["shape"].get("shape_similarity") or 0.0)
            ),
        )
        shape = candidate_hit["shape"]
        color = candidate_hit["color"] if isinstance(candidate_hit["color"], dict) else {}
        candidate_result = dict(shape)
        candidate_result.update({
            "detected": True,
            "candidate_only": True,
            "needs_confirmation": True,
            "reason": "One obscured star silhouette found; waiting for the next scan to confirm it",
            "trigger_mode": "star_template",
            "template": shape.get("template"),
            "template_score": float(shape.get("template_score") or 0.0),
            "dark_ratio": float(shape.get("dark_ratio") or 0.0),
            "background_edge_ratio": float(shape.get("background_edge_ratio") or 0.0),
            "star_contrast": float(shape.get("star_contrast") or 0.0),
            "shape_similarity": float(shape.get("shape_similarity") or 0.0),
            "shape_precision": float(shape.get("shape_precision") or 0.0),
            "shape_recall": float(shape.get("shape_recall") or 0.0),
            "box": shape.get("box"),
            "center_box": color.get("box"),
            "center_rgb": color.get("rgb"),
            "center_hsv": color.get("hsv"),
            "center_coverage": color.get("coverage"),
            "center_contrast": color.get("contrast"),
            "transition": candidate_hit["transition"],
            "obscuration": candidate_hit["obscuration"],
            "batch_hits": 1,
        })
        result["star_cutscene"] = candidate_result
        result["star_capture_started_at"] = candidate_hit["captured_at"]
        captured = []
        for record in records[candidate_hit["index"]:]:
            if not isinstance(record, dict):
                continue
            rgb = _record_rgb(record)
            if rgb is not None:
                captured.append({
                    "captured_at": float(record.get("captured_at") or 0.0),
                    "color": rgb,
                })
        result["star_capture_frames"] = captured
        return result

    if len(full_frame_hits) >= 3:
        hit_times = [item["captured_at"] for item in full_frame_hits]
        if max(hit_times) - min(hit_times) >= 0.10:
            first_hit = full_frame_hits[0]
            first_index = first_hit["index"]
            result["star_cutscene"] = {
                "detected": True,
                "reason": "Repeated obscured scene transition; using full-frame aura references",
                "trigger_mode": "full_frame_context",
                "batch_hits": len(full_frame_hits),
                "transition": first_hit["transition"],
                "obscuration": first_hit["obscuration"],
            }
            result["star_capture_started_at"] = first_hit["captured_at"]
            captured = []
            for record in records[first_index:]:
                if not isinstance(record, dict):
                    continue
                rgb = _record_rgb(record)
                if rgb is not None:
                    captured.append({
                        "captured_at": float(record.get("captured_at") or 0.0),
                        "color": rgb,
                    })
            result["star_capture_frames"] = captured
            return result

    if best_star_debug is not None:
        candidate = dict(best_star_debug)
        candidate["detected"] = False
        candidate["reason"] = (
            "Star candidate did not remain in one location across multiple obscured frames"
            if star_hits else str(best_star_debug.get("reason") or "Star silhouette not confirmed")
        )
        result["star_cutscene"].update(candidate)
    elif not result["cutscene_obscured_seen"]:
        result["star_cutscene"]["reason"] = "Gameplay background or HUD remains visible"
    elif not result["baseline_transition_seen"]:
        result["star_cutscene"]["reason"] = "No broad transition from the stable gameplay screen"
    else:
        result["star_cutscene"]["reason"] = "Waiting for a consistent star silhouette"
    return result
