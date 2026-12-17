#!/usr/bin/env python3
"""Sync Sol's RNG aura artwork and opening-cutscene video frames for Jane.

Run from the repository root:
    py tools/sync_aura_library.py
    py tools/sync_aura_library.py --max-auras 25
    py tools/sync_aura_library.py --skip-videos

The Rolling Simulator aura profiles index current Sol's RNG Wiki artwork and
link to their Collection, In-game, and Opening Cutscene source files.
Cutscene videos are sampled into still frames; the original video is deleted
after sampling. Per-file source and license details are kept in catalog.json.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
import unicodedata
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote, unquote, urlencode, urljoin, urlparse
from urllib.request import HTTPError, Request, urlopen

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
LIBRARY_DIR = ROOT / "assets" / "aura_library"
IMAGE_DIR = LIBRARY_DIR / "images"
CUTSCENE_DIR = LIBRARY_DIR / "cutscenes"
CATALOG_PATH = LIBRARY_DIR / "catalog.json"

ROLLING_SIMULATOR = "https://rollingsimulator.com"
AURA_INDEX_URL = f"{ROLLING_SIMULATOR}/auras/"
FANDOM_BASE = "https://sol-rng.fandom.com"
FANDOM_API = f"{FANDOM_BASE}/api.php"
IMAGE_HOSTS = {"static.wikia.nocookie.net", "wikiassets.net"}
USER_AGENT = "JaneDesktopAuraLibrary/1.2 (local reference sync)"

MAX_STATIC_IMAGES_PER_AURA = 3
MAX_VIDEO_FILES = 160
MAX_VIDEO_BYTES = 28 * 1024 * 1024
MAX_TOTAL_VIDEO_BYTES = 360 * 1024 * 1024
MAX_VIDEO_FRAMES = 7
MAX_FRAME_DIMENSION = 800
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}


def http_read(url: str, timeout: int = 35, limit: int | None = None) -> bytes:
    request = Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/json,image/*,video/*,*/*",
        },
    )
    with urlopen(request, timeout=timeout) as response:
        if limit is None:
            return response.read()
        data = response.read(limit + 1)
        if len(data) > limit:
            raise ValueError(f"response exceeded {limit} bytes")
        return data


def fetch_text(url: str) -> str:
    raw = http_read(url)
    return raw.decode("utf-8", errors="replace")


def normalize_name(value: str) -> str:
    value = unicodedata.normalize("NFKD", value)
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    return "".join(ch.lower() for ch in value if ch.isalnum())


def canonical_profile(url: str) -> str | None:
    absolute = urljoin(AURA_INDEX_URL, url)
    parsed = urlparse(absolute)
    if parsed.netloc.lower() not in {"rollingsimulator.com", "www.rollingsimulator.com"}:
        return None
    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) != 2 or parts[0].lower() != "auras":
        return None
    if parts[1].lower() in {"index", "collection", "search"}:
        return None
    return f"{ROLLING_SIMULATOR}/auras/{parts[1].strip('/')}/"


def slug_from_profile(url: str) -> str:
    return re.sub(
        r"[^a-z0-9-]+",
        "-",
        urlparse(url).path.rstrip("/").split("/")[-1].lower(),
    ).strip("-")


def _file_name_from_wiki_url(url: str) -> str | None:
    parsed = urlparse(url)
    path = unquote(parsed.path)
    match = re.search(r"/wiki/File:(.+)$", path, flags=re.IGNORECASE)
    if not match:
        match = re.search(
            r"/Special:Redirect/file/(.+)$", path, flags=re.IGNORECASE
        )
    if not match:
        return None
    return unquote(match.group(1).split("#", 1)[0]).strip()


def _is_video_file(file_name: str | None) -> bool:
    return bool(file_name and Path(file_name).suffix.lower() in VIDEO_EXTENSIONS)


def _is_image_file(file_name: str | None) -> bool:
    return bool(
        file_name
        and Path(file_name).suffix.lower()
        in {".png", ".jpg", ".jpeg", ".webp", ".gif"}
    )


def normalize_image_url(url: str, page_url: str) -> str | None:
    absolute = urljoin(page_url, url.strip())
    parsed = urlparse(absolute)
    host = parsed.netloc.lower()
    path = parsed.path.lower()
    if host not in IMAGE_HOSTS and not host.endswith(".wikiassets.net"):
        return None
    if "images/" not in path or path.endswith(".svg"):
        return None
    return absolute


def image_url_candidates(attrs: dict[str, str]) -> list[str]:
    values = []
    for key in ("data-src", "data-lazy-src", "data-original", "src"):
        if attrs.get(key):
            values.append(attrs[key])
    if attrs.get("srcset"):
        for item in attrs["srcset"].split(","):
            value = item.strip().split(" ", 1)[0]
            if value:
                values.append(value)
    return values


class AuraIndexParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.profile_names: dict[str, str] = {}
        self.anchor: dict | None = None

    def handle_starttag(self, tag: str, attrs) -> None:
        values = dict(attrs)
        if tag == "a":
            href = values.get("href")
            self.anchor = {
                "url": canonical_profile(href) if href else None,
                "text": [],
            }

    def handle_data(self, data: str) -> None:
        if self.anchor is not None and data.strip():
            self.anchor["text"].append(data.strip())

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self.anchor is not None:
            url = self.anchor.get("url")
            if url:
                self.profile_names[url] = " ".join(self.anchor["text"]).strip()
            self.anchor = None


class AuraProfileParser(HTMLParser):
    def __init__(self, page_url: str) -> None:
        super().__init__()
        self.page_url = page_url
        self.heading_parts: list[str] = []
        self.text_parts: list[str] = []
        self.images: list[dict] = []
        self.image_file_pages: list[str] = []
        self.video_file_pages: list[str] = []
        self.direct_video_urls: list[str] = []
        self._heading: str | None = None
        self._heading_data: list[str] = []
        self._section = ""
        self._anchor: dict | None = None

    def handle_starttag(self, tag: str, attrs) -> None:
        values = dict(attrs)

        if tag in ("h1", "h2", "h3", "h4"):
            self._heading = tag
            self._heading_data = []

        if tag == "a":
            href = values.get("href")
            self._anchor = {
                "url": urljoin(self.page_url, href) if href else "",
                "text": [],
                "images": [],
            }

        if tag == "img":
            for candidate in image_url_candidates(values):
                image_url = normalize_image_url(candidate, self.page_url)
                if image_url:
                    image = {
                        "url": image_url,
                        "alt": values.get("alt", "").strip()
                        or values.get("title", "").strip(),
                        "section": self._section,
                    }
                    if self._anchor is not None:
                        self._anchor["images"].append(image)
                    else:
                        self._add_image(image)
                    break

        if tag in ("video", "source"):
            src = values.get("src")
            if src:
                absolute = urljoin(self.page_url, src)
                if _is_video_file(unquote(urlparse(absolute).path)):
                    self.direct_video_urls.append(absolute)

    def handle_data(self, data: str) -> None:
        value = data.strip()
        if not value:
            return
        self.text_parts.append(value)
        if self._heading is not None:
            self._heading_data.append(value)
        if self._anchor is not None:
            self._anchor["text"].append(value)

    def handle_endtag(self, tag: str) -> None:
        if tag in ("h1", "h2", "h3", "h4") and self._heading == tag:
            heading = " ".join(self._heading_data).strip()
            if heading:
                self._section = heading
                if tag == "h1":
                    self.heading_parts.append(heading)
            self._heading = None

        if tag == "a" and self._anchor is not None:
            href = self._anchor["url"]
            text = " ".join(self._anchor["text"]).strip()
            file_name = _file_name_from_wiki_url(href)
            if file_name:
                if _is_video_file(file_name) or "video source" in text.lower():
                    if href not in self.video_file_pages:
                        self.video_file_pages.append(href)
                elif _is_image_file(file_name) or "image source" in text.lower():
                    if href not in self.image_file_pages:
                        self.image_file_pages.append(href)

            for image in self._anchor["images"]:
                self._add_image(image)
            self._anchor = None

    def _add_image(self, image: dict) -> None:
        if not any(entry["url"] == image["url"] for entry in self.images):
            self.images.append(image)

    @property
    def title(self) -> str:
        return " ".join(self.heading_parts).strip()

    @property
    def page_text(self) -> str:
        return " ".join(self.text_parts)


def tier_from_page_text(text: str) -> str | None:
    tiers = (
        "DIMENSIONAL", "TRANSCENDENT", "CHALLENGED+", "CHALLENGED",
        "GLORIOUS", "EXALTED", "MYTHIC", "LEGENDARY", "UNIQUE",
        "EPIC", "BASIC", "EVENT", "DEV EXCLUSIVE", "UNOBTAINABLE",
    )
    upper = text.upper()
    for tier in tiers:
        if re.search(rf"(?<![A-Z]){re.escape(tier)}(?![A-Z])", upper):
            return tier.title()
    return None


def fandom_file_metadata(file_page_url: str) -> dict | None:
    file_name = _file_name_from_wiki_url(file_page_url)
    if not file_name:
        return None

    params = {
        "action": "query",
        "format": "json",
        "titles": f"File:{file_name}",
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
    }
    endpoint = f"{FANDOM_API}?{urlencode(params)}"

    try:
        payload = json.loads(http_read(endpoint, timeout=30).decode("utf-8"))
        pages = payload.get("query", {}).get("pages", {})
        for page in pages.values():
            image_info = page.get("imageinfo", [])
            if not image_info:
                continue
            info = image_info[0]
            extras = info.get("extmetadata", {})

            def get_meta(key: str) -> str | None:
                raw = extras.get(key)
                if isinstance(raw, dict):
                    return raw.get("value")
                return None

            return {
                "file_name": file_name,
                "url": info.get("url"),
                "size": int(info.get("size", 0) or 0),
                "mime": info.get("mime"),
                "license": get_meta("LicenseShortName"),
                "license_url": get_meta("LicenseUrl"),
                "artist": get_meta("Artist"),
                "credit": get_meta("Credit"),
                "description": get_meta("ImageDescription"),
            }
    except HTTPError as exc:
        if exc.code == 403:
            print(
                f"  source metadata blocked (HTTP 403) for {file_name}; "
                "Fandom denied this request. The source is retained as a link, "
                "but Jane will not retry or bypass the restriction."
            )
        else:
            print(f"  source metadata unavailable ({file_name}): HTTP {exc.code}")
    except Exception as exc:
        print(f"  source metadata unavailable ({file_name}): {exc}")
    return None


def reusable_license(metadata: dict | None) -> tuple[bool, str]:
    if not metadata:
        return False, "license metadata unavailable"

    license_name = (metadata.get("license") or "").strip()
    normalized = license_name.lower().replace("-", "").replace(" ", "")
    if "ccby" in normalized:
        return True, license_name

    if license_name:
        return False, license_name

    # Fandom community pages state CC-BY-SA for community content unless
    # a file is marked otherwise. Preserve this default and its source page.
    return True, "CC BY-SA (Fandom community content default; check file page)"


def download_file(url: str, destination: Path, max_bytes: int) -> int:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=55) as response:
        length = response.headers.get("Content-Length")
        if length and int(length) > max_bytes:
            raise ValueError(f"file is larger than {max_bytes // (1024 * 1024)} MB")

        total = 0
        with destination.open("wb") as output:
            while True:
                chunk = response.read(128 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError("file exceeded download-size limit")
                output.write(chunk)
    return total


def download_static_image(
    url: str,
    destination: Path,
    file_page: str | None,
) -> dict | None:
    metadata = fandom_file_metadata(file_page) if file_page else None
    allowed, license_name = reusable_license(metadata)
    if not allowed:
        print(f"  image skipped; license is {license_name}")
        return None

    source_url = metadata.get("url") if metadata and metadata.get("url") else url
    raw = http_read(source_url, timeout=40, limit=16 * 1024 * 1024)
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return None

    height, width = image.shape[:2]
    scale = min(1.0, MAX_FRAME_DIMENSION / max(height, width))
    if scale < 1.0:
        image = cv2.resize(
            image,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )

    if not cv2.imwrite(
        str(destination), image,
        [cv2.IMWRITE_JPEG_QUALITY, 91],
    ):
        return None

    return {
        "license": license_name,
        "license_url": metadata.get("license_url") if metadata else None,
        "artist": metadata.get("artist") if metadata else None,
        "credit": metadata.get("credit") if metadata else None,
        "wiki_file_page": file_page,
        "image_url": source_url,
    }


def extract_video_frames(
    video_path: Path,
    aura_slug: str,
) -> list[dict]:
    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        video.release()
        return []

    frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(video.get(cv2.CAP_PROP_FPS) or 0.0)
    if frame_count < 2:
        video.release()
        return []

    # Spread samples across the full cutscene so the star, transition, and
    # reveal/background frames can all be represented.
    positions = np.linspace(0.08, 0.88, MAX_VIDEO_FRAMES)
    result = []

    for number, position in enumerate(positions, start=1):
        frame_index = min(frame_count - 1, max(0, int(frame_count * position)))
        video.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = video.read()
        if not ok or frame is None or frame.size == 0:
            continue

        height, width = frame.shape[:2]
        scale = min(1.0, MAX_FRAME_DIMENSION / max(height, width))
        if scale < 1.0:
            frame = cv2.resize(
                frame,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )

        file_name = f"{aura_slug}__cutscene_{number:02d}.jpg"
        destination = CUTSCENE_DIR / file_name
        if not cv2.imwrite(
            str(destination), frame,
            [cv2.IMWRITE_JPEG_QUALITY, 90],
        ):
            continue

        result.append({
            "file": f"cutscenes/{file_name}",
            "kind": "Cutscene frame",
            "timestamp_ms": int(frame_index / fps * 1000) if fps > 0 else None,
        })

    video.release()
    return result


def build_library(
    max_auras: int | None = None,
    skip_videos: bool = False,
) -> tuple[int, int, int]:
    print(f"Reading aura directory: {AURA_INDEX_URL}")
    index = AuraIndexParser()
    index.feed(fetch_text(AURA_INDEX_URL))
    profiles = sorted(index.profile_names)

    if not profiles:
        raise RuntimeError(
            "No aura profile links were found at rollingsimulator.com/auras/. "
            "The site may have changed its page structure."
        )
    if max_auras is not None:
        profiles = profiles[:max_auras]

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    CUTSCENE_DIR.mkdir(parents=True, exist_ok=True)

    entries: list[dict] = []
    total_images = 0
    total_videos = 0
    total_video_bytes = 0
    sync_warnings: list[str] = []

    for index_number, profile_url in enumerate(profiles, start=1):
        slug = slug_from_profile(profile_url)
        print(f"[Aura {index_number}/{len(profiles)}] {slug}")

        try:
            parser = AuraProfileParser(profile_url)
            parser.feed(fetch_text(profile_url))

            name = parser.title or index.profile_names.get(profile_url) or slug.title()
            entry = {
                "name": name,
                "slug": slug,
                "tier": tier_from_page_text(parser.page_text),
                "source_page": profile_url,
                "images": [],
                "cutscenes": [],
            }

            for image_number, image in enumerate(
                parser.images[:MAX_STATIC_IMAGES_PER_AURA], start=1
            ):
                file_page = (
                    parser.image_file_pages[image_number - 1]
                    if image_number - 1 < len(parser.image_file_pages)
                    else None
                )
                file_name = f"{slug}__wiki_{image_number:02d}.jpg"
                destination = IMAGE_DIR / file_name

                try:
                    info = download_static_image(
                        image["url"], destination, file_page
                    )
                except Exception as exc:
                    print(f"  image skipped: {exc}")
                    info = None

                if not info:
                    continue

                kind_hint = (
                    f"{image.get('alt', '')} {image.get('section', '')}".lower()
                )
                if "collection" in kind_hint:
                    kind = "Collection"
                elif "in-game" in kind_hint or "ingame" in kind_hint or "in game" in kind_hint:
                    kind = "In-game"
                else:
                    kind = "Wiki artwork"

                entry["images"].append({
                    "file": f"images/{file_name}",
                    "kind": kind,
                    "source_page": profile_url,
                    **info,
                })
                total_images += 1

            if not skip_videos:
                video_pages = parser.video_file_pages[:MAX_VIDEO_FILES]
                for video_page in video_pages:
                    if total_videos >= MAX_VIDEO_FILES:
                        break
                    file_meta = fandom_file_metadata(video_page)
                    if not file_meta or not file_meta.get("url"):
                        sync_warnings.append(f"{name}: video metadata unavailable")
                        continue

                    allowed, license_name = reusable_license(file_meta)
                    if not allowed:
                        sync_warnings.append(
                            f"{name}: cutscene skipped because license is {license_name}"
                        )
                        continue

                    file_size = file_meta.get("size", 0)
                    if file_size and file_size > MAX_VIDEO_BYTES:
                        sync_warnings.append(f"{name}: cutscene exceeds per-video size limit")
                        continue
                    if total_video_bytes >= MAX_TOTAL_VIDEO_BYTES:
                        sync_warnings.append("Total cutscene download budget reached")
                        break

                    ext = Path(file_meta.get("file_name", "cutscene.mp4")).suffix.lower()
                    if ext not in VIDEO_EXTENSIONS:
                        continue

                    with tempfile.TemporaryDirectory(prefix="jane-cutscene-") as temp_dir:
                        video_path = Path(temp_dir) / f"reference{ext}"
                        try:
                            byte_count = download_file(
                                file_meta["url"],
                                video_path,
                                min(
                                    MAX_VIDEO_BYTES,
                                    MAX_TOTAL_VIDEO_BYTES - total_video_bytes,
                                ),
                            )
                            total_video_bytes += byte_count
                            frames = extract_video_frames(video_path, slug)
                        except Exception as exc:
                            sync_warnings.append(f"{name}: {exc}")
                            continue

                    if not frames:
                        sync_warnings.append(f"{name}: no cutscene frames extracted")
                        continue

                    source_cutscene = {
                        "wiki_file_page": video_page,
                        "video_url": file_meta["url"],
                        "license": license_name,
                        "license_url": file_meta.get("license_url"),
                        "artist": file_meta.get("artist"),
                        "credit": file_meta.get("credit"),
                        "source_page": profile_url,
                        "frame_count": len(frames),
                    }
                    for frame in frames:
                        entry["images"].append({
                            **frame,
                            **source_cutscene,
                        })
                        total_images += 1

                    entry["cutscenes"].append(source_cutscene)
                    total_videos += 1
                    print(f"  cutscene sampled · {len(frames)} frames")
                    time.sleep(0.05)

            entries.append(entry)
        except Exception as exc:
            sync_warnings.append(f"{slug}: {exc}")
            print(f"  profile skipped: {exc}")

        time.sleep(0.04)

    if not entries:
        raise RuntimeError("The aura profile directory was found, but no profiles loaded.")

    library = {
        "schema_version": 4,
        "source_index": AURA_INDEX_URL,
        "image_source": "Sol's RNG Wiki aura profile images",
        "video_source": "Sol's RNG Wiki linked Opening Cutscene file pages",
        "attribution": (
            "Aura names, metadata, images and cutscene references are sourced "
            "from Sol's RNG Wiki via Rolling Simulator profile pages. Each "
            "asset records its profile page, Wiki file page, media URL, and "
            "available attribution/license metadata. Fandom community files "
            "use CC BY-SA unless the file page specifies otherwise."
        ),
        "synced_at": datetime.now(timezone.utc).isoformat(),
        "aura_count": len(entries),
        "image_count": total_images,
        "cutscene_count": total_videos,
        "video_bytes_downloaded": total_video_bytes,
        "warnings": sync_warnings,
        "auras": entries,
    }
    CATALOG_PATH.write_text(
        json.dumps(library, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    attribution = f"""# Jane aura reference library

Sources:
- Aura index: {AURA_INDEX_URL}
- Profile archive: {ROLLING_SIMULATOR}/auras/
- Original image and video file pages: Sol's RNG Wiki on Fandom.

The profile archive labels its Collection and In-game images and links to
separate Opening Cutscene videos. Jane samples video frames locally for star
and reveal-background comparison; the original videos are not kept.

Community content on the Fandom wiki is CC BY-SA unless a file page specifies
otherwise. Each catalog entry retains the original file page, author/credit,
license and media URL when available. Check those source pages for exceptions.

This library is intended as a local visual reference set. Preserve attribution
and the source links when using or sharing the files.
"""
    (LIBRARY_DIR / "ATTRIBUTION.md").write_text(attribution, encoding="utf-8")

    print()
    print(
        f"Saved {len(entries)} aura profiles, {total_images} reference images/"
        f"frames, and {total_videos} cutscenes "
        f"({total_video_bytes / (1024 * 1024):.1f} MB downloaded)."
    )
    if sync_warnings:
        print(f"Skipped/notes: {len(sync_warnings)}")
        for warning in sync_warnings[:20]:
            print(f"  - {warning}")
    print(f"Catalog: {CATALOG_PATH}")
    return len(entries), total_images, total_videos


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-auras", type=int, default=None)
    parser.add_argument(
        "--skip-videos",
        action="store_true",
        help="Download only static Collection/In-game artwork.",
    )
    args = parser.parse_args()

    try:
        build_library(args.max_auras, args.skip_videos)
    except Exception as exc:
        print(f"Sync failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
