#!/usr/bin/env python3
"""Import locally selected cutscene videos into Jane's image library.

Videos are read in place and are not copied into the repository. For each
recognized star, this tool stores:
- a full cutscene frame (background + star);
- a padded crop centered on the detected star.

Only the extracted reference images and their local provenance metadata remain.

ZIP archives are accepted; nested folder names are used to label generic animation.mp4 files.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

try:
    from .star_detection import detect_star
except ImportError:  # Running as a standalone script from the tools directory.
    from star_detection import detect_star


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIBRARY = ROOT / "assets" / "aura_library"
VIDEO_EXTENSIONS = {".mp4", ".webm", ".mkv", ".avi", ".mov"}
GENERIC_VIDEO_STEMS = {"animation", "video", "clip", "recording"}
MAX_ARCHIVE_VIDEO_BYTES = 256 * 1024 * 1024
MAX_ARCHIVE_IMAGE_BYTES = 32 * 1024 * 1024
ARCHIVE_REFERENCE_NAMES = {"star.png", "context.png"}
SCAN_START_SECONDS = 1.5
SCAN_END_SECONDS = 14.0
SAMPLE_INTERVAL_SECONDS = 0.20
MIN_DETECTION_SCORE = 0.48
MIN_HIT_GAP_MS = 450
MAX_REFERENCE_FRAMES = 3
MAX_FRAME_SIDE = 1280


def safe_slug(value: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")
    return normalized or "unknown-aura"


def clean_aura_name(file_stem: str) -> str:
    """Turn an unrecognized video filename into a readable fallback name."""
    value = re.sub(r"[_-]+", " ", file_stem).strip()
    value = re.sub(r"\s+", " ", value)
    return value or "Unknown Aura"


def source_video_name(video_path: Path) -> str:
    """Return a stable source label, including its folder for generic filenames."""
    if (
        video_path.stem.casefold() in GENERIC_VIDEO_STEMS
        and video_path.parent.name
    ):
        return f"{video_path.parent.name}/{video_path.name}"
    return video_path.name


def resolve_aura(video_path: Path) -> dict:
    """Use the filename, or its parent folder for generic animation names."""
    label = video_path.stem
    use_parent = (
        label.casefold() in GENERIC_VIDEO_STEMS
        and video_path.parent.name
    )
    if use_parent:
        label = video_path.parent.name
    name = clean_aura_name(label)
    if use_parent:
        name = name.title()
    return {"name": name, "slug": safe_slug(name), "tier": None, "rarity": None}


def choose_spaced_hits(
    hits: list[dict],
    limit: int = MAX_REFERENCE_FRAMES,
    min_gap_ms: int = MIN_HIT_GAP_MS,
) -> list[dict]:
    """Keep high-quality examples that do not come from adjacent video frames."""
    selected = []
    for hit in sorted(
        hits,
        key=lambda item: float(item["score"]),
        reverse=True,
    ):
        timestamp = int(hit["timestamp_ms"])
        if all(
            abs(timestamp - int(other["timestamp_ms"])) >= min_gap_ms
            for other in selected
        ):
            selected.append(hit)
        if len(selected) >= limit:
            break
    return sorted(selected, key=lambda item: int(item["timestamp_ms"]))


def scan_video(video_path: Path) -> list[dict]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError("OpenCV could not open this video.")

    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if fps <= 0 or frame_count < 2:
        capture.release()
        raise RuntimeError("The video has no readable frame rate or frame count.")

    duration = frame_count / fps
    scan_end = min(duration, SCAN_END_SECONDS)
    if scan_end <= SCAN_START_SECONDS:
        capture.release()
        raise RuntimeError("The video is too short to contain the expected reveal.")

    hits = []
    timestamp = SCAN_START_SECONDS
    while timestamp <= scan_end:
        capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
        ok, frame = capture.read()
        if ok and frame is not None and frame.size:
            detection = detect_star(frame)
            if (
                detection is not None
                and float(detection.get("score") or 0.0) >= MIN_DETECTION_SCORE
            ):
                hits.append({
                    "timestamp_ms": int(timestamp * 1000),
                    "frame": frame.copy(),
                    "score": float(detection["score"]),
                    "bbox": detection["bbox"],
                    "padded_bbox": detection["padded_bbox"],
                    "points": detection.get("point_count"),
                    "hue": detection.get("hue"),
                    "mask_mode": detection.get("mask_mode"),
                })
        timestamp += SAMPLE_INTERVAL_SECONDS

    selected = choose_spaced_hits(hits)
    if not selected:
        # Even when the contour detector cannot isolate a star (for example,
        # low-contrast or RGB effects), save representative reveal frames.
        # The reference matcher can still compare the full frame's visual
        # composition, and the screenshots are available for later inspection.
        context_seconds = [
            second for second in (2.0, 3.5, 5.0, 6.5, 8.0, 10.0, 12.0)
            if second < duration
        ]
        for second in context_seconds:
            capture.set(cv2.CAP_PROP_POS_MSEC, second * 1000.0)
            ok, frame = capture.read()
            if not ok or frame is None or frame.size == 0:
                continue
            selected.append({
                "timestamp_ms": int(second * 1000),
                "frame": frame.copy(),
                "score": 0.0,
                "bbox": None,
                "padded_bbox": None,
                "points": None,
                "hue": None,
                "center_hsv": None,
                "mask_mode": "context_only",
                "context_only": True,
            })

    capture.release()
    return selected


def ensure_catalog(library_dir: Path) -> dict:
    catalog_path = library_dir / "catalog.json"
    if catalog_path.exists():
        try:
            catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Could not read the existing aura catalog: {exc}") from exc
    else:
        catalog = {
            "schema_version": 7,
            "local_only": True,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "aura_count": 0,
            "image_count": 0,
            "auras": [],
        }

    catalog.pop("source_wiki", None)
    catalog.pop("star_source_page", None)
    catalog.pop("star_reference_count", None)
    catalog["schema_version"] = 7
    catalog["local_only"] = True
    catalog.setdefault("auras", [])
    local_auras = []
    for aura in catalog["auras"]:
        if not isinstance(aura, dict):
            continue
        images = aura.get("images", [])
        if not isinstance(images, list):
            images = []
        aura["images"] = [
            image for image in images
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
        aura.pop("cutscenes", None)
        if aura["images"]:
            local_auras.append(aura)
    catalog["auras"] = local_auras
    return catalog


def get_or_create_aura(catalog: dict, metadata: dict) -> dict:
    slug = metadata["slug"]
    for aura in catalog["auras"]:
        if (
            str(aura.get("slug") or "").casefold() == slug.casefold()
            or str(aura.get("name") or "").casefold() == metadata["name"].casefold()
        ):
            aura.setdefault("images", [])
            aura.setdefault("cutscenes", [])
            if metadata.get("tier") and not aura.get("tier"):
                aura["tier"] = metadata["tier"]
            return aura

    aura = {
        "name": metadata["name"],
        "slug": slug,
        "tier": metadata.get("tier"),
        "images": [],
        "cutscenes": [],
    }
    catalog["auras"].append(aura)
    return aura


def save_reference_images(
    library_dir: Path,
    aura: dict,
    video_path: Path,
    hits: list[dict],
) -> int:
    if not hits:
        return 0

    output_dir = library_dir / "images" / "imported_cutscenes"
    output_dir.mkdir(parents=True, exist_ok=True)

    # A stable prefix makes repeat imports replace the old records rather than
    # creating a new set of duplicate references every time.
    source_name = source_video_name(video_path)
    source_slug = safe_slug(source_name.replace("/", "-"))

    # Remove prior catalog references produced from this same source file.
    aura["images"] = [
        item for item in aura.get("images", [])
        if item.get("source_video_name") != source_name
    ]

    saved = 0
    for number, hit in enumerate(hits, start=1):
        frame = hit["frame"]
        timestamp_ms = int(hit["timestamp_ms"])
        stem = f"{source_slug}_{timestamp_ms:06d}_{number:02d}"

        height, width = frame.shape[:2]
        scale = min(1.0, MAX_FRAME_SIDE / max(width, height))
        if scale < 1.0:
            preview = cv2.resize(
                frame,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            preview = frame

        frame_relative = Path("images") / "imported_cutscenes" / f"{stem}_frame.jpg"
        frame_path = library_dir / frame_relative
        if not cv2.imwrite(
            str(frame_path),
            preview,
            [cv2.IMWRITE_JPEG_QUALITY, 94],
        ):
            raise RuntimeError(f"Could not save cutscene frame: {frame_path.name}")

        aura["images"].append({
            "file": frame_relative.as_posix(),
            "kind": "imported cutscene frame with background",
            "source_video_name": source_name,
            "timestamp_ms": timestamp_ms,
            "star_points": hit.get("points"),
            "star_hue": hit.get("hue"),
            "center_hsv": hit.get("center_hsv"),
            "mask_mode": hit.get("mask_mode"),
        })
        saved += 1

        padded_bbox = hit.get("padded_bbox")
        if padded_bbox:
            crop_x, crop_y, crop_w, crop_h = [
                int(value) for value in padded_bbox
            ]
            crop = frame[
                max(0, crop_y):min(height, crop_y + crop_h),
                max(0, crop_x):min(width, crop_x + crop_w),
            ]
        else:
            crop = None

        if crop is not None and crop.size:
            crop_relative = (
                Path("images") / "imported_cutscenes" / f"{stem}_star.jpg"
            )
            crop_path = library_dir / crop_relative
            if not cv2.imwrite(
                str(crop_path),
                crop,
                [cv2.IMWRITE_JPEG_QUALITY, 96],
            ):
                raise RuntimeError(f"Could not save star crop: {crop_path.name}")

            aura["images"].append({
                "file": crop_relative.as_posix(),
                "kind": "imported cutscene star crop",
                "source_video_name": source_name,
                "timestamp_ms": timestamp_ms,
                "star_points": hit.get("points"),
                "star_hue": hit.get("hue"),
                "center_hsv": hit.get("center_hsv"),
                "mask_mode": hit.get("mask_mode"),
            })
            saved += 1

    return saved


def atomic_write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def import_videos(video_paths: list[Path], library_dir: Path) -> dict:
    library_dir.mkdir(parents=True, exist_ok=True)
    catalog = ensure_catalog(library_dir)

    results = []
    for video_path in video_paths:
        if not video_path.is_file():
            message = f"Skipped: file not found · {video_path}"
            print(message, flush=True)
            results.append({"file": str(video_path), "error": "File not found"})
            continue
        if video_path.suffix.casefold() not in VIDEO_EXTENSIONS:
            message = f"Skipped: unsupported video format · {video_path.name}"
            print(message, flush=True)
            results.append({"file": str(video_path), "error": "Unsupported format"})
            continue

        metadata = resolve_aura(video_path)
        print(f"Reading {video_path.name} as {metadata['name']}…", flush=True)
        try:
            hits = scan_video(video_path)
            if not hits:
                print(
                    f"No decodable reveal frames found in {video_path.name}.",
                    flush=True,
                )
                results.append({
                    "file": str(video_path),
                    "aura": metadata["name"],
                    "star_frames": 0,
                    "context_frames": 0,
                    "images_saved": 0,
                })
                continue

            aura = get_or_create_aura(catalog, metadata)
            images_saved = save_reference_images(
                library_dir, aura, video_path, hits
            )
            star_frames = sum(
                1 for item in hits if not item.get("context_only")
            )
            context_frames = len(hits) - star_frames
            if context_frames:
                print(
                    f"No confident star contour in {video_path.name}; "
                    f"saved {context_frames} full-frame context screenshots "
                    "for visual matching/review.",
                    flush=True,
                )
            print(
                f"{metadata['name']}: {star_frames} detected star frames · "
                f"{context_frames} context frames · "
                f"{images_saved} reference images saved.",
                flush=True,
            )
            results.append({
                "file": str(video_path),
                "aura": metadata["name"],
                "star_frames": star_frames,
                "context_frames": context_frames,
                "images_saved": images_saved,
            })
        except Exception as exc:
            print(f"Could not import {video_path.name}: {exc}", flush=True)
            results.append({
                "file": str(video_path),
                "aura": metadata["name"],
                "error": str(exc),
            })

    catalog["updated_at"] = datetime.now(timezone.utc).isoformat()
    catalog["local_only"] = True
    catalog.pop("source_wiki", None)
    catalog.pop("star_source_page", None)
    catalog["aura_count"] = len(catalog.get("auras", []))
    catalog["image_count"] = sum(
        len(aura.get("images", [])) for aura in catalog.get("auras", [])
    )
    atomic_write_json(library_dir / "catalog.json", catalog)

    total_frames = sum(int(item.get("star_frames", 0)) for item in results)
    total_images = sum(int(item.get("images_saved", 0)) for item in results)
    errors = sum(1 for item in results if item.get("error"))
    print(
        f"Import finished · {total_frames} star frames · "
        f"{total_images} images saved · {errors} errors.",
        flush=True,
    )
    return {
        "videos": len(video_paths),
        "star_frames": total_frames,
        "images_saved": total_images,
        "errors": errors,
    }


def expand_video_sources(
    source_paths: list[Path],
    extraction_root: Path,
) -> list[Path]:
    """Expand ZIP inputs into a temporary folder while preserving aura folders."""
    extraction_root.mkdir(parents=True, exist_ok=True)
    video_paths: list[Path] = []

    for source_index, source_path in enumerate(source_paths):
        if source_path.suffix.casefold() != ".zip":
            video_paths.append(source_path)
            continue

        archive_root = extraction_root / f"archive_{source_index:02d}"
        archive_root.mkdir(parents=True, exist_ok=True)
        found = 0
        with zipfile.ZipFile(source_path, "r") as archive:
            for info in archive.infolist():
                if info.is_dir():
                    continue

                raw_name = info.filename
                member = PurePosixPath(raw_name)
                # Do not let ZIP paths escape the temporary extraction folder.
                if (
                    not raw_name
                    or "\\" in raw_name
                    or "\x00" in raw_name
                    or member.is_absolute()
                    or not member.parts
                    or ".." in member.parts
                    or member.parts[0].endswith(":")
                ):
                    continue
                if Path(member.name).suffix.casefold() not in VIDEO_EXTENSIONS:
                    continue
                if info.file_size > MAX_ARCHIVE_VIDEO_BYTES:
                    print(
                        f"Skipped oversized video in {source_path.name}: {member.name}",
                        flush=True,
                    )
                    continue

                destination = archive_root.joinpath(*member.parts)
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info, "r") as archive_file:
                    with destination.open("wb") as output_file:
                        shutil.copyfileobj(archive_file, output_file)
                video_paths.append(destination)
                found += 1

        print(
            f"{source_path.name}: found {found} supported video(s).",
            flush=True,
        )

    return video_paths



def import_archive_images(source_paths: list[Path], library_dir: Path) -> int:
    """Save labeled star/context PNGs from ZIP archives into the aura library."""
    archives = [
        path for path in source_paths
        if path.suffix.casefold() == ".zip" and path.is_file()
    ]
    if not archives:
        return 0

    library_dir.mkdir(parents=True, exist_ok=True)
    catalog = ensure_catalog(library_dir)
    output_dir = library_dir / "images" / "archive_references"
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = 0

    for archive_path in archives:
        try:
            with zipfile.ZipFile(archive_path, "r") as archive:
                for info in archive.infolist():
                    if info.is_dir() or info.file_size > MAX_ARCHIVE_IMAGE_BYTES:
                        continue
                    member = PurePosixPath(info.filename)
                    if (
                        not info.filename
                        or "\\" in info.filename
                        or "\x00" in info.filename
                        or member.is_absolute()
                        or not member.parts
                        or ".." in member.parts
                        or member.parts[0].endswith(":")
                        or member.name.casefold() not in ARCHIVE_REFERENCE_NAMES
                        or len(member.parts) < 2
                    ):
                        continue

                    aura_folder = member.parent.name
                    if not aura_folder or aura_folder.casefold() == "auras":
                        continue
                    name = clean_aura_name(aura_folder).title()
                    metadata = {
                        "name": name,
                        "slug": safe_slug(name),
                        "tier": None,
                        "rarity": None,
                    }

                    encoded = np.frombuffer(archive.read(info), dtype=np.uint8)
                    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                    if image is None or image.size == 0:
                        print(
                            f"Skipped unreadable archive image: {info.filename}",
                            flush=True,
                        )
                        continue

                    aura = get_or_create_aura(catalog, metadata)
                    archive_member = member.as_posix()
                    aura["images"] = [
                        item for item in aura.get("images", [])
                        if not (
                            item.get("source_archive_name") == archive_path.name
                            and item.get("source_archive_member") == archive_member
                        )
                    ]

                    kind = (
                        "archive star reference"
                        if member.name.casefold() == "star.png"
                        else "archive full-context reference"
                    )
                    stem = safe_slug(
                        f"{archive_path.stem}-{aura['slug']}-{member.stem}"
                    )
                    relative = (
                        Path("images") / "archive_references" / f"{stem}.png"
                    )
                    destination = library_dir / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if not cv2.imwrite(
                        str(destination),
                        image,
                        [cv2.IMWRITE_PNG_COMPRESSION, 3],
                    ):
                        print(
                            f"Could not save archive image: {info.filename}",
                            flush=True,
                        )
                        continue

                    aura["images"].append({
                        "file": relative.as_posix(),
                        "kind": kind,
                        "source_archive_name": archive_path.name,
                        "source_archive_member": archive_member,
                    })
                    saved += 1
        except (OSError, zipfile.BadZipFile) as exc:
            print(
                f"Could not read aura image archive {archive_path.name}: {exc}",
                flush=True,
            )

    catalog["updated_at"] = datetime.now(timezone.utc).isoformat()
    catalog["local_only"] = True
    catalog["aura_count"] = len(catalog.get("auras", []))
    catalog["image_count"] = sum(
        len(aura.get("images", [])) for aura in catalog.get("auras", [])
    )
    atomic_write_json(library_dir / "catalog.json", catalog)
    print(f"Archive aura references saved: {saved}.", flush=True)
    return saved


def import_sources(source_paths: list[Path], library_dir: Path) -> dict:
    """Import ZIP aura images and video cutscenes into the local library."""
    archive_images = import_archive_images(source_paths, library_dir)
    with tempfile.TemporaryDirectory(prefix="jane-aura-import-") as temporary:
        video_paths = expand_video_sources(
            source_paths,
            Path(temporary),
        )
        result = import_videos(video_paths, library_dir)
        result["archive_images_saved"] = archive_images
        print(
            "Aura ZIP import finished · "
            f"{archive_images} archive references · "
            f"{result.get('star_frames', 0)} video star frames · "
            f"{result.get('errors', 0)} video errors.",
            flush=True,
        )
        return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument(
        "--library-dir",
        type=Path,
        default=DEFAULT_LIBRARY,
    )
    args = parser.parse_args()

    try:
        result = import_sources(args.videos, args.library_dir)
    except Exception as exc:
        print(f"Cutscene import failed: {exc}", file=sys.stderr, flush=True)
        return 1

    return 0 if (result["images_saved"] + result.get("archive_images_saved", 0)) > 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
