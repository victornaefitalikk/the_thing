#!/usr/bin/env python3
"""Extract star reference frames from Sol's RNG Wiki opening-cutscene videos.

This script is designed to run in GitHub Actions or locally:
    py tools/extract_star_references.py
    py tools/extract_star_references.py --max-videos 20

It reads the Wiki's Opening Cutscenes table, queries each file page for its
original media URL and license metadata, downloads videos temporarily, scans
the frames for centrally placed star-like shapes, then saves only a few
star crops and full-context frames. Original videos are not retained.

Files without an explicitly reusable CC-BY/CC-BY-SA license are skipped.
"""
from __future__ import annotations

import argparse
import html
import json
import math
import re
import sys
import tempfile
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / "assets" / "aura_library"
STAR_DIR = LIBRARY / "stars"
CONTEXT_DIR = LIBRARY / "star_context"
ANNOTATED_DIR = STAR_DIR / "annotated"
CATALOG_PATH = LIBRARY / "catalog.json"
STAR_INDEX_PATH = STAR_DIR / "star_index.json"

WIKI = "https://sol-rng.fandom.com"
CUTSCENE_PAGE = f"{WIKI}/wiki/Opening_Cutscenes"
API = f"{WIKI}/api.php"
USER_AGENT = "JaneAuraStarReferenceBuilder/1.0 (personal companion reference set)"

VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".webm", ".avi")
MAX_VIDEO_BYTES = 34 * 1024 * 1024
DEFAULT_TOTAL_MB = 650
SAMPLE_FPS = 7.0
MAX_SCAN_FRAMES = 240
MAX_OUTPUT_PER_VIDEO = 3
MAX_FRAME_SIDE = 900


def http_bytes(url: str, timeout: int = 40, limit: int | None = None) -> bytes:
    request = Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/json,video/*,*/*",
        },
    )
    with urlopen(request, timeout=timeout) as response:
        content_length = response.headers.get("Content-Length")
        if limit is not None and content_length:
            if int(content_length) > limit:
                raise ValueError(f"source is larger than {limit // (1024 * 1024)} MB")
        if limit is None:
            return response.read()
        data = response.read(limit + 1)
        if len(data) > limit:
            raise ValueError(f"download exceeded {limit // (1024 * 1024)} MB")
        return data


def api_json(params: dict) -> dict:
    query = urlencode({**params, "format": "json"})
    raw = http_bytes(f"{API}?{query}", timeout=40, limit=12 * 1024 * 1024)
    payload = json.loads(raw.decode("utf-8", errors="replace"))
    if "error" in payload:
        raise RuntimeError(payload["error"].get("info", "MediaWiki API error"))
    return payload


def fetch_cutscene_wikitext() -> str:
    payload = api_json({
        "action": "parse",
        "page": "Opening_Cutscenes",
        "prop": "wikitext",
    })
    parsed = payload.get("parse", {})
    wikitext = parsed.get("wikitext", {})
    if isinstance(wikitext, dict):
        text = wikitext.get("*", "")
    else:
        text = str(wikitext or "")
    if not text:
        raise RuntimeError("The Wiki returned no Opening Cutscenes wikitext.")
    return text


def clean_wikitext_name(value: str) -> str:
    value = re.sub(r"<[^>]*>", " ", value)
    value = re.sub(r"\{\{[^{}]*\}\}", " ", value)
    value = re.sub(r"\[\[([^|\]]+)\|([^\]]+)\]\]", r"\2", value)
    value = re.sub(r"\[\[([^\]]+)\]\]", r"\1", value)
    value = re.sub(r"'{2,}", "", value)
    value = value.replace("&nbsp;", " ")
    value = html.unescape(value)
    value = re.sub(r"\s+", " ", value).strip(" |!;\n\t")
    return value


def aura_name_from_video_filename(file_name: str) -> str:
    """Build a readable label from the media filename, not thumbnail markup."""
    stem = Path(file_name).stem.replace("_", " ").strip()
    stem = re.sub(
        r"(?i)[\s-]*(?:opening|cut[\s_-]*scene|cutscene|animation|"
        r"anim|eon\s*\d+|breakthrough|bt|roll(?:ing)?)(?:[\s_-].*)?$",
        "",
        stem,
    )
    stem = re.sub(r"(?i)[\s_-]+(?:opening|cutscene|animation|cs).*$", "", stem)
    stem = re.sub(r"\s+", " ", stem).strip(" -_")
    return stem or Path(file_name).stem.replace("_", " ").strip() or "Unknown aura"


def parse_cutscene_rows(wikitext: str) -> list[dict]:
    rows = re.split(r"(?m)^\s*\|-\s*", wikitext)
    result = []
    seen = set()

    file_pattern = re.compile(
        r"\[\[\s*(?:File|Image)\s*:\s*([^|\]]+?\.(?:mp4|mov|mkv|webm|avi))",
        flags=re.IGNORECASE,
    )
    url_pattern = re.compile(
        r"https?://sol-rng\.fandom\.com/wiki/File:([^|\]\s<>]+?\.(?:mp4|mov|mkv|webm|avi))",
        flags=re.IGNORECASE,
    )

    for row in rows:
        files = []
        for match in file_pattern.findall(row) + url_pattern.findall(row):
            file_name = html.unescape(match).strip()
            file_name = file_name.replace("_", " ")
            if file_name and file_name not in files:
                files.append(file_name)
        if not files:
            continue

        for file_name in files:
            # The first table cell is often just an image thumbnail with width
            # options (for example "500px|frameless"), not the aura title.
            # Derive a stable label from the video filename instead.
            aura_name = aura_name_from_video_filename(file_name)
            key = (normalize_name(aura_name), file_name.casefold())
            if key in seen:
                continue
            seen.add(key)
            result.append({
                "aura_name": aura_name,
                "file_name": file_name,
                "file_page": f"{WIKI}/wiki/File:{quote(file_name.replace(' ', '_'), safe='')}",
                "source_page": CUTSCENE_PAGE,
            })

    return result


def normalize_name(value: str) -> str:
    value = unicodedata.normalize("NFKD", value)
    value = "".join(char for char in value if not unicodedata.combining(char))
    return "".join(char.lower() for char in value if char.isalnum())


def get_file_metadata(file_name: str) -> dict | None:
    payload = api_json({
        "action": "query",
        "titles": f"File:{file_name}",
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
    })
    pages = payload.get("query", {}).get("pages", {})
    for page in pages.values():
        info_list = page.get("imageinfo", [])
        if not info_list:
            continue
        info = info_list[0]
        ext = info.get("extmetadata", {})

        def meta(key: str) -> str | None:
            value = ext.get(key)
            if isinstance(value, dict):
                return html.unescape(re.sub(r"<[^>]*>", "", value.get("value", ""))).strip()
            return None

        return {
            "url": info.get("url"),
            "size": int(info.get("size", 0) or 0),
            "mime": info.get("mime"),
            "license": meta("LicenseShortName"),
            "license_url": meta("LicenseUrl"),
            "artist": meta("Artist"),
            "credit": meta("Credit"),
            "description": meta("ImageDescription"),
        }
    return None


def reusable_license(name: str | None) -> bool:
    if not name:
        return False

    normalized = re.sub(r"[^a-z0-9]", "", name.lower())
    # Only accept licenses that permit redistribution and adaptations.
    # Explicitly reject NonCommercial and NoDerivatives variants.
    if "noncommercial" in normalized or "noderivatives" in normalized:
        return False
    if re.search(r"ccby(nc|nd)", normalized):
        return False

    explicit_cc = (
        normalized.startswith("ccbysa")
        or normalized.startswith("ccby") and not normalized.startswith("ccbync")
        or (
            "creativecommonsattribution" in normalized
            and "sharealike" in normalized
        )
        or (
            "creativecommonsattribution" in normalized
            and "sharealike" not in normalized
            and "noncommercial" not in normalized
            and "noderivatives" not in normalized
            and "nocreativederivatives" not in normalized
        )
    )
    return bool(explicit_cc)


def radial_star_points(contour: np.ndarray, center: tuple[float, float]) -> int | None:
    points = contour.reshape(-1, 2).astype(np.float32)
    dx = points[:, 0] - center[0]
    dy = points[:, 1] - center[1]
    angles = (np.arctan2(dy, dx) + math.pi) / (2 * math.pi)
    radii = np.sqrt(dx * dx + dy * dy)

    bins = 180
    profile = np.zeros(bins, dtype=np.float32)
    indices = np.clip((angles * bins).astype(int), 0, bins - 1)
    for index, radius in zip(indices, radii):
        profile[index] = max(profile[index], float(radius))

    if np.max(profile) <= 0:
        return None

    # Fill small angular gaps and smooth the radial silhouette.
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

    # Merge nearby peaks to avoid counting a single broad tip multiple times.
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


def detect_star(frame: np.ndarray) -> dict | None:
    height, width = frame.shape[:2]
    x0, x1 = int(width * 0.16), int(width * 0.84)
    y0, y1 = int(height * 0.10), int(height * 0.90)
    roi = frame[y0:y1, x0:x1]
    if roi.size == 0:
        return None

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    masks = [
        cv2.inRange(hsv, np.array([0, 0, 178]), np.array([179, 255, 255])),
        cv2.inRange(hsv, np.array([0, 48, 90]), np.array([179, 255, 255])),
        cv2.inRange(gray, 0, 58),
    ]
    kernel = np.ones((3, 3), np.uint8)
    candidates = []
    roi_area = float(roi.shape[0] * roi.shape[1])
    roi_center = (roi.shape[1] / 2.0, roi.shape[0] / 2.0)

    for mask_index, mask in enumerate(masks):
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        contours, _ = cv2.findContours(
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
            approx = cv2.approxPolyDP(
                contour, max(1.0, perimeter * 0.018), True
            )
            vertices = len(approx)
            if vertices < 7 or vertices > 28:
                continue

            hull = cv2.convexHull(contour)
            hull_area = float(cv2.contourArea(hull))
            if hull_area <= 0:
                continue
            solidity = area / hull_area
            if solidity > 0.97:
                continue

            local_center = (cx, cy)
            point_count = radial_star_points(contour, local_center)
            if point_count is None:
                point_count = round(vertices / 2)
            if point_count < 4 or point_count > 12:
                continue

            center_score = max(0.0, 1.0 - distance / 0.24)
            concavity_score = max(0.0, min(1.0, (0.98 - solidity) / 0.42))
            size_score = min(1.0, area / (roi_area * 0.035))
            vertex_score = 1.0 if vertices in (8, 12, 16, 20, 24) else 0.68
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

            candidates.append({
                "score": float(score),
                "point_count": int(point_count),
                "bbox": [int(x), int(y), int(box_w), int(box_h)],
                "padded_bbox": [int(left), int(top), int(right - left), int(bottom - top)],
                "hue": hue,
                "solidity": float(solidity),
                "mask_mode": ("bright", "saturated", "dark")[mask_index],
            })

    if not candidates:
        return None
    candidates.sort(key=lambda item: item["score"], reverse=True)
    return candidates[0]


def scan_video(video_path: Path, aura_name: str) -> list[dict]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        return []

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    if frame_count < 2 or fps <= 0:
        capture.release()
        return []

    step = max(1, int(round(fps / SAMPLE_FPS)))
    sample_indices = list(range(0, frame_count, step))
    if len(sample_indices) > MAX_SCAN_FRAMES:
        stride = len(sample_indices) / MAX_SCAN_FRAMES
        sample_indices = [
            sample_indices[int(index * stride)]
            for index in range(MAX_SCAN_FRAMES)
        ]

    hits = []
    for frame_index in sample_indices:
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

        detection = detect_star(frame)
        if detection is None or detection["score"] < 0.48:
            continue

        hits.append({
            "frame_index": frame_index,
            "timestamp_ms": int(frame_index / fps * 1000),
            "frame": frame,
            **detection,
        })

    capture.release()

    # Keep a few strong, temporally separated examples from the same clip.
    selected = []
    for hit in sorted(hits, key=lambda item: item["score"], reverse=True):
        if all(
            abs(hit["timestamp_ms"] - other["timestamp_ms"]) >= 350
            for other in selected
        ):
            selected.append(hit)
        if len(selected) >= MAX_OUTPUT_PER_VIDEO:
            break

    return selected


def safe_slug(value: str) -> str:
    return re.sub(r"[^a-z0-9-]+", "-", normalize_name(value)).strip("-") or "unknown-aura"


def load_catalog() -> dict:
    if CATALOG_PATH.exists():
        try:
            return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    return {
        "schema_version": 5,
        "source_wiki": CUTSCENE_PAGE,
        "synced_at": datetime.now(timezone.utc).isoformat(),
        "aura_count": 0,
        "image_count": 0,
        "auras": [],
    }


def find_or_create_aura(catalog: dict, name: str) -> dict:
    key = normalize_name(name)
    for aura in catalog.setdefault("auras", []):
        if normalize_name(aura.get("name", "")) == key:
            aura.setdefault("images", [])
            aura.setdefault("cutscenes", [])
            return aura

    aura = {
        "name": name,
        "slug": safe_slug(name),
        "tier": None,
        "source_page": CUTSCENE_PAGE,
        "images": [],
        "cutscenes": [],
    }
    catalog["auras"].append(aura)
    return aura


def save_hit(
    aura: dict,
    file_meta: dict,
    spec: dict,
    hit: dict,
    number: int,
) -> dict:
    """Record star coordinates and shape/color metrics, not the source video frame.

    Fandom says non-text media must be checked file-by-file; therefore the
    repository stores machine-readable detection metadata only. No video or
    extracted still image is redistributed by this extractor.
    """
    frame = hit["frame"]
    frame_height, frame_width = frame.shape[:2]
    x, y, box_w, box_h = hit["bbox"]
    normalized_bbox = [
        round(x / frame_width, 6),
        round(y / frame_height, 6),
        round(box_w / frame_width, 6),
        round(box_h / frame_height, 6),
    ]
    center = [
        round((x + box_w / 2) / frame_width, 6),
        round((y + box_h / 2) / frame_height, 6),
    ]

    return {
        "aura": aura["name"],
        "file_name": spec["file_name"],
        "frame_index": int(hit["frame_index"]),
        "timestamp_ms": int(hit["timestamp_ms"]),
        "frame_size": [int(frame_width), int(frame_height)],
        "star_points_estimate": int(hit["point_count"]),
        "star_hue_hsv": hit.get("hue"),
        "star_bbox_px": [int(x), int(y), int(box_w), int(box_h)],
        "star_bbox_normalized": normalized_bbox,
        "star_center_normalized": center,
        "detection_score": round(float(hit["score"]), 4),
        "solidity": round(float(hit["solidity"]), 4),
        "mask_mode": hit["mask_mode"],
        "source_page": spec["source_page"],
        "wiki_file_page": spec["file_page"],
        "source_video_url": file_meta["url"],
        "media_license_reported": file_meta.get("license"),
        "media_license_url": file_meta.get("license_url"),
        "artist": file_meta.get("artist"),
        "credit": file_meta.get("credit"),
        "reference_kind": "derived star-location metadata; no frame image stored",
    }


def build(max_videos: int, total_mb: int) -> dict:
    print("Reading Sol's RNG Wiki Opening Cutscenes index…")
    wikitext = fetch_cutscene_wikitext()
    specs = parse_cutscene_rows(wikitext)
    if not specs:
        raise RuntimeError("No cutscene video rows could be parsed from the Wiki index.")

    specs = specs[:max_videos]
    max_total_bytes = total_mb * 1024 * 1024
    total_bytes = 0

    detections = []
    skipped = []
    scanned_videos = 0

    for index, spec in enumerate(specs, start=1):
        print(f"[{index}/{len(specs)}] {spec['aura_name']} · {spec['file_name']}")

        try:
            file_meta = get_file_metadata(spec["file_name"])
            if not file_meta or not file_meta.get("url"):
                reason = "No direct media URL or file metadata."
                skipped.append({"file": spec["file_name"], "reason": reason})
                print(f"  Skipped: {reason}")
                continue

            size = int(file_meta.get("size", 0) or 0)
            if size > MAX_VIDEO_BYTES:
                reason = f"Video exceeds {MAX_VIDEO_BYTES // (1024 * 1024)} MB."
                skipped.append({"file": spec["file_name"], "reason": reason})
                print(f"  Skipped: {reason}")
                continue
            remaining = max_total_bytes - total_bytes
            if remaining <= 0:
                reason = "Total download budget reached."
                skipped.append({"file": spec["file_name"], "reason": reason})
                print(f"  Skipped: {reason}")
                break

            aura = {"name": spec["aura_name"]}
            with tempfile.TemporaryDirectory(prefix="jane-star-ref-") as temp_dir:
                suffix = Path(spec["file_name"]).suffix.lower() or ".mp4"
                video_path = Path(temp_dir) / f"cutscene{suffix}"
                payload = http_bytes(
                    file_meta["url"],
                    timeout=70,
                    limit=min(MAX_VIDEO_BYTES, remaining),
                )
                total_bytes += len(payload)
                video_path.write_bytes(payload)
                hits = scan_video(video_path, aura["name"])

            scanned_videos += 1
            if not hits:
                reason = "No centered star candidate passed the visual threshold."
                skipped.append({"file": spec["file_name"], "reason": reason})
                print(f"  No star candidate passed threshold (license metadata: {file_meta.get('license') or 'not stated'}).")
                continue

            video_detections = [
                save_hit(aura, file_meta, spec, hit, number)
                for number, hit in enumerate(hits, start=1)
            ]
            detections.extend(video_detections)
            print(
                f"  Found {len(hits)} candidate frame(s): "
                + ", ".join(
                    f"{item['star_points_estimate']}-point estimate @ "
                    f"{item['timestamp_ms']} ms, bbox={item['star_bbox_normalized']}"
                    for item in video_detections
                )
            )
            if not reusable_license(file_meta.get("license")):
                print("  Note: media license is not verified for image redistribution; only numeric coordinates/metadata are saved.")
            time.sleep(0.05)

        except Exception as exc:
            reason = str(exc)
            skipped.append({"file": spec["file_name"], "reason": reason})
            print(f"  Skipped: {reason}")

    STAR_DIR.mkdir(parents=True, exist_ok=True)
    index_payload = {
        "schema_version": 2,
        "source_page": CUTSCENE_PAGE,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "method": (
            "Temporary video analysis; only star bounding boxes, normalized "
            "coordinates, timestamps, estimated point counts, and color/shape "
            "metrics are stored. Source clips and still frames are not stored."
        ),
        "videos_listed": len(specs),
        "videos_scanned": scanned_videos,
        "star_candidate_count": len(detections),
        "distinct_video_count": len({item["file_name"] for item in detections}),
        "detections": detections,
        "skipped": skipped,
        "downloaded_video_bytes": total_bytes,
    }
    STAR_INDEX_PATH.write_text(
        json.dumps(index_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print()
    print(f"Star-location records saved: {len(detections)}")
    print(f"Videos with detections: {index_payload['distinct_video_count']}")
    print(f"Videos scanned: {scanned_videos}/{len(specs)}")
    print(f"Skipped videos/notes: {len(skipped)}")
    print(f"Video bytes analyzed: {total_bytes / (1024 * 1024):.1f} MB")
    print(f"Star index: {STAR_INDEX_PATH}")
    return {
        "star_references": len(detections),
        "skipped": len(skipped),
        "videos_scanned": scanned_videos,
        "auras": index_payload["distinct_video_count"],
    }


def build(max_videos: int, total_mb: int) -> dict:
    print("Reading Sol's RNG Wiki Opening Cutscenes index…")
    wikitext = fetch_cutscene_wikitext()
    specs = parse_cutscene_rows(wikitext)
    if not specs:
        raise RuntimeError("No cutscene video rows could be parsed from the Wiki index.")

    specs = specs[:max_videos]
    max_total_bytes = total_mb * 1024 * 1024
    total_bytes = 0

    catalog = load_catalog()
    detections = []
    skipped = []

    for index, spec in enumerate(specs, start=1):
        print(f"[{index}/{len(specs)}] {spec['aura_name']} · {spec['file_name']}")

        try:
            file_meta = get_file_metadata(spec["file_name"])
            if not file_meta or not file_meta.get("url"):
                skipped.append({
                    "file": spec["file_name"],
                    "reason": "No direct media URL or file metadata.",
                })
                continue

            license_name = file_meta.get("license")
            if not reusable_license(license_name):
                skipped.append({
                    "file": spec["file_name"],
                    "reason": f"Unverified or non-reusable license: {license_name or 'not stated'}",
                })
                continue

            size = file_meta.get("size", 0)
            if size > MAX_VIDEO_BYTES:
                skipped.append({
                    "file": spec["file_name"],
                    "reason": f"Video exceeds {MAX_VIDEO_BYTES // (1024 * 1024)} MB.",
                })
                continue
            if total_bytes >= max_total_bytes:
                skipped.append({
                    "file": spec["file_name"],
                    "reason": "Total download budget reached.",
                })
                break

            aura = find_or_create_aura(catalog, spec["aura_name"])
            with tempfile.TemporaryDirectory(prefix="jane-star-ref-") as temp_dir:
                suffix = Path(spec["file_name"]).suffix.lower() or ".mp4"
                video_path = Path(temp_dir) / f"cutscene{suffix}"
                payload = http_bytes(
                    file_meta["url"],
                    timeout=70,
                    limit=min(MAX_VIDEO_BYTES, max_total_bytes - total_bytes),
                )
                total_bytes += len(payload)
                video_path.write_bytes(payload)

                hits = scan_video(video_path, aura["name"])

            if not hits:
                skipped.append({
                    "file": spec["file_name"],
                    "reason": "No centered star candidate passed the visual threshold.",
                })
                continue

            aura.setdefault("cutscenes", []).append({
                "file_name": spec["file_name"],
                "wiki_file_page": spec["file_page"],
                "source_page": spec["source_page"],
                "video_url": file_meta["url"],
                "license": license_name,
                "license_url": file_meta.get("license_url"),
                "artist": file_meta.get("artist"),
                "credit": file_meta.get("credit"),
                "frames_extracted": len(hits),
            })

            for number, hit in enumerate(hits, start=1):
                detections.append(
                    save_hit(aura, file_meta, spec, hit, number)
                )
            print(
                f"  Found {len(hits)} star frame(s): "
                + ", ".join(
                    f"{item['star_points']} points @ {item['timestamp_ms']} ms"
                    for item in detections[-len(hits):]
                )
            )
            time.sleep(0.05)

        except Exception as exc:
            skipped.append({
                "file": spec["file_name"],
                "reason": str(exc),
            })
            print(f"  Skipped: {exc}")

    catalog["schema_version"] = max(int(catalog.get("schema_version", 1)), 6)
    catalog["synced_at"] = datetime.now(timezone.utc).isoformat()
    catalog["star_reference_count"] = sum(
        1 for entry in detections
    )
    catalog["star_source_page"] = CUTSCENE_PAGE
    catalog["auras"] = catalog.get("auras", [])

    image_count = sum(len(aura.get("images", [])) for aura in catalog["auras"])
    catalog["aura_count"] = len(catalog["auras"])
    catalog["image_count"] = image_count
    CATALOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CATALOG_PATH.write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    STAR_DIR.mkdir(parents=True, exist_ok=True)
    STAR_INDEX_PATH.write_text(
        json.dumps({
            "source_page": CUTSCENE_PAGE,
            "built_at": datetime.now(timezone.utc).isoformat(),
            "detections": detections,
            "skipped": skipped,
            "downloaded_video_bytes": total_bytes,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print()
    print(f"Star references saved: {len(detections)}")
    print(f"Auras represented: {len({item['aura'] for item in detections})}")
    print(f"Skipped videos/notes: {len(skipped)}")
    print(f"Video bytes downloaded: {total_bytes / (1024 * 1024):.1f} MB")
    print(f"Star index: {STAR_INDEX_PATH}")
    return {
        "star_references": len(detections),
        "skipped": len(skipped),
        "auras": len({item["aura"] for item in detections}),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-videos", type=int, default=80)
    parser.add_argument("--max-total-mb", type=int, default=DEFAULT_TOTAL_MB)
    args = parser.parse_args()

    if args.max_videos < 1 or args.max_videos > 160:
        parser.error("--max-videos must be between 1 and 160")
    if args.max_total_mb < 50 or args.max_total_mb > 1200:
        parser.error("--max-total-mb must be between 50 and 1200")

    try:
        result = build(args.max_videos, args.max_total_mb)
        if result["star_references"] == 0:
            print(
                "No star frames were extracted. Check the skipped list in "
                "assets/aura_library/stars/star_index.json."
            )
        return 0
    except Exception as exc:
        print(f"Star reference extraction failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
