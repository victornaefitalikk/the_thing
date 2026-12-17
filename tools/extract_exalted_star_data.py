#!/usr/bin/env python3
"""Sample Sol's RNG EXALTED opening videos at 2s, falling back to 4s.

The clips are downloaded to temporary storage and removed after analysis.
Only numerical star-location metadata and links to the source pages are saved.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2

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

AURA_TIER_PAGE = f"{WIKI}/wiki/Auras#EXALTED"
SAMPLE_SECONDS = (2.0, 4.0)
DEFAULT_TOTAL_MB = 350

# Video titles listed in the EXALTED section's Opening Cutscene table.
EXALTED_CUTSCENES = [
    ("Starscourge", "StarscourgeOpeningEon1.mp4"),
    ("Sailor", "SailorEon1Cs.mp4"),
    ("Hurricane", "HurricaneEon1Cs.mp4"),
    ("Sirius", "SiriusOpening.mp4"),
    ("Arcane: Legacy", "LarcaneEon1Cs.mp4"),
    ("Lullaby", "Lullaby_Cutscene.mp4"),
    ("Chromatic", "Chromatic_eon_1.mp4"),
    ("Aviator", "AviatorCs.mp4"),
    ("Blizzard", "BlizzardOpening.mp4"),
]


def sample_at_second(video_path: Path, second: float) -> dict:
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
        result["reason"] = "No star-shaped candidate passed the visual threshold."
        return result

    x, y, box_width, box_height = detection["bbox"]
    result["detection"] = {
        "points_estimate": int(detection["point_count"]),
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
        "solidity": round(float(detection["solidity"]), 4),
        "mask_mode": detection["mask_mode"],
    }
    return result


def inspect_aura(
    aura_name: str,
    file_name: str,
    remaining_bytes: int,
) -> tuple[dict, int]:
    file_page = f"{WIKI}/wiki/File:{file_name.replace(' ', '_')}"
    row = {
        "aura": aura_name,
        "tier": "EXALTED",
        "video_file": file_name,
        "wiki_file_page": file_page,
        "status": "not_scanned",
        "attempts": [],
        "selected_sample": None,
        "star": None,
    }

    metadata = get_file_metadata(file_name)
    if not metadata or not metadata.get("url"):
        row["status"] = "source_unavailable"
        row["reason"] = "The Wiki did not return a direct video URL."
        return row, 0

    row["source_video_url"] = metadata["url"]
    row["media_license_reported"] = metadata.get("license")
    row["media_license_url"] = metadata.get("license_url")
    row["artist"] = metadata.get("artist")
    row["credit"] = metadata.get("credit")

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
    with tempfile.TemporaryDirectory(prefix="jane-exalted-") as temp_dir:
        video_path = Path(temp_dir) / f"source{suffix}"
        payload = http_bytes(
            metadata["url"],
            timeout=75,
            limit=min(MAX_VIDEO_BYTES, remaining_bytes),
        )
        video_path.write_bytes(payload)
        downloaded_bytes = len(payload)

        row["video_bytes_analyzed"] = downloaded_bytes
        for second in SAMPLE_SECONDS:
            sample = sample_at_second(video_path, second)
            row["attempts"].append(sample)
            found = sample.get("detection")
            if found:
                row["status"] = "star_candidate_found"
                row["selected_sample"] = float(second)
                row["star"] = found
                break

    if row["star"] is None:
        row["status"] = "no_star_candidate_at_2s_or_4s"
        row["reason"] = "No star candidate passed at either requested sample time."
    return row, downloaded_bytes


def format_report(entries: list[dict], total_bytes: int) -> str:
    lines = [
        "# EXALTED opening-star sampling",
        "",
        f"Built: {datetime.now(timezone.utc).isoformat()}",
        "",
        f"Tier source: {AURA_TIER_PAGE}",
        f"Cutscene source: {CUTSCENE_PAGE}",
        "",
        "Sampling rule: inspect 2.0 seconds first; inspect 4.0 seconds only if no star candidate passes at 2.0 seconds.",
        "",
        "| Aura | Video | Sample | Points estimate | Center (x, y) normalized | Score | Status |",
        "|---|---|---:|---:|---|---:|---|",
    ]
    for entry in entries:
        star = entry.get("star") or {}
        center = star.get("center_normalized") or ["—", "—"]
        sample = entry.get("selected_sample")
        lines.append(
            "| {aura} | {video} | {sample} | {points} | ({x}, {y}) | {score} | {status} |".format(
                aura=entry["aura"],
                video=entry["video_file"],
                sample=f"{sample:.1f}s" if sample is not None else "—",
                points=star.get("points_estimate", "—"),
                x=center[0],
                y=center[1],
                score=star.get("score", "—"),
                status=entry["status"],
            )
        )
    lines.extend([
        "",
        f"Videos with a star candidate: {sum(1 for item in entries if item.get('star'))}/{len(entries)}",
        f"Temporary video bytes analyzed: {total_bytes / (1024 * 1024):.1f} MB",
        "",
        "Coordinates and star-point counts are heuristic computer-vision estimates. No video or extracted still image is stored in this report.",
        "",
    ])
    return "\n".join(lines)


def build(total_mb: int) -> dict:
    max_bytes = total_mb * 1024 * 1024
    total_bytes = 0
    entries = []

    print(f"Reading EXALTED cutscenes listed at {AURA_TIER_PAGE}")
    print(f"Sampling each source at {SAMPLE_SECONDS[0]:.1f}s; fallback {SAMPLE_SECONDS[1]:.1f}s.")
    print(f"Found {len(EXALTED_CUTSCENES)} EXALTED source videos in the Wiki cutscene list.")
    print()

    for index, (aura_name, file_name) in enumerate(EXALTED_CUTSCENES, start=1):
        print(f"[{index}/{len(EXALTED_CUTSCENES)}] {aura_name} · {file_name}")
        try:
            row, downloaded = inspect_aura(aura_name, file_name, max_bytes - total_bytes)
            total_bytes += downloaded
        except Exception as exc:
            row = {
                "aura": aura_name,
                "tier": "EXALTED",
                "video_file": file_name,
                "status": "error",
                "reason": str(exc),
                "attempts": [],
                "selected_sample": None,
                "star": None,
                "wiki_file_page": f"{WIKI}/wiki/File:{file_name.replace(' ', '_')}",
            }

        entries.append(row)
        if row.get("star"):
            star = row["star"]
            center = star["center_normalized"]
            print(
                f"  DETECTED · requested {row['selected_sample']:.1f}s · "
                f"{star['points_estimate']}-point estimate · "
                f"center=({center[0]:.4f}, {center[1]:.4f}) · "
                f"bbox={star['bbox_normalized']} · score={star['score']:.3f}"
            )
        else:
            print(f"  NO STAR · {row.get('reason', row['status'])}")
            for attempt in row.get("attempts", []):
                if attempt.get("ok"):
                    print(
                        f"    {attempt['requested_second']:.1f}s: "
                        f"{attempt.get('reason', 'no candidate')}"
                    )
        print()
        time.sleep(0.08)

    detected = sum(1 for entry in entries if entry.get("star"))
    output = {
        "schema_version": 1,
        "tier": "EXALTED",
        "source_tier_page": AURA_TIER_PAGE,
        "source_cutscene_page": CUTSCENE_PAGE,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "sampling_policy": {
            "first_choice_seconds": 2.0,
            "fallback_seconds": 4.0,
            "fallback_only_when_first_has_no_candidate": True,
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
