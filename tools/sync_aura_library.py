#!/usr/bin/env python3
"""Build Jane's visual reference library from Sol's RNG Wiki images and cutscenes.

Run from the repository root:
    py tools/sync_aura_library.py
    py tools/sync_aura_library.py --max-auras 20
    py tools/sync_aura_library.py --skip-videos

Static aura art comes from the current Sol's RNG Wiki archive.
Cutscene samples come from the Wiki's Opening Cutscenes file references.
The original page, file page, and per-file license metadata are retained.
Only cutscene files with a Creative Commons attribution license are sampled.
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
from urllib.parse import quote, urlencode, unquote, urljoin, urlparse
from urllib.request import Request, urlopen

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
LIBRARY_DIR = ROOT / "assets" / "aura_library"
IMAGE_DIR = LIBRARY_DIR / "images"
CUTSCENE_DIR = LIBRARY_DIR / "cutscenes"
CATALOG_PATH = LIBRARY_DIR / "catalog.json"

WIKI_BASE = "https://solsrngwiki.com"
AURAS_INDEX_URL = f"{WIKI_BASE}/wiki/auras/"
IMAGE_HOST = "wikiassets.net"
FANDOM_BASE = "https://sol-rng.fandom.com"
CUTSCENES_PAGE = f"{FANDOM_BASE}/wiki/Opening_Cutscenes"
FANDOM_API = f"{FANDOM_BASE}/api.php"
USER_AGENT = "JaneDesktopAuraLibrary/1.1 (local visual reference sync)"

MAX_REFERENCES_PER_AURA = 4
MAX_CUTSCENE_FRAMES = 5
MAX_VIDEO_BYTES = 24 * 1024 * 1024
MAX_TOTAL_VIDEO_BYTES = 420 * 1024 * 1024
MAX_VIDEO_FILES = 100
MAX_FRAME_WIDTH = 760
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
EXCLUDED_SLUGS = {
    "auras", "collection", "settings", "items", "effects", "biomes",
    "npcs", "npc", "events", "special-auras", "special", "index",
    "opening-cutscenes",
}


def open_url(url: str, timeout: int = 30):
    request = Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/json,video/*,image/*,*/*",
        },
    )
    return urlopen(request, timeout=timeout)


def fetch_text(url: str) -> str:
    with open_url(url, timeout=35) as response:
        encoding = response.headers.get_content_charset() or "utf-8"
        return response.read().decode(encoding, errors="replace")


def canonical_wiki_page(url: str) -> str | None:
    absolute = urljoin(WIKI_BASE, url)
    parsed = urlparse(absolute)
    if parsed.netloc.lower() not in ("solsrngwiki.com", "www.solsrngwiki.com"):
        return None

    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) != 2 or parts[0].lower() != "wiki":
        return None
    slug = parts[1].lower()
    if slug in EXCLUDED_SLUGS or slug.startswith("category:"):
        return None
    return f"{WIKI_BASE}/wiki/{parts[1].strip('/')}/"


def slug_from_url(url: str) -> str:
    path = urlparse(url).path.rstrip("/")
    return re.sub(r"[^a-z0-9-]+", "-", path.split("/")[-1].lower()).strip("-")


def normalize_name(value: str) -> str:
    value = unicodedata.normalize("NFKD", value)
    value = "".join(char for char in value if not unicodedata.combining(char))
    return "".join(char.lower() for char in value if char.isalnum())


def normalize_image_url(url: str, page_url: str) -> str | None:
    absolute = urljoin(page_url, url.strip())
    parsed = urlparse(absolute)
    host = parsed.netloc.lower()
    path = parsed.path.lower()

    if host == IMAGE_HOST:
        if "/roblox-sol-s-rng-61629e/images/" not in path:
            return None
        if path.endswith(".svg"):
            return None
        return absolute

    if host == "static.wikia.nocookie.net" and "/sol-rng/images/" in path:
        return absolute

    return None


def image_candidates(attrs: dict[str, str]) -> list[str]:
    result = []
    for key in ("data-src", "data-lazy-src", "data-original", "src"):
        if attrs.get(key):
            result.append(attrs[key])

    srcset = attrs.get("srcset")
    if srcset:
        for candidate in srcset.split(","):
            url = candidate.strip().split(" ", 1)[0]
            if url:
                result.append(url)
    return result


class AurasIndexParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.profile_pages: dict[str, str] = {}
        self._anchor: dict | None = None

    def handle_starttag(self, tag: str, attrs) -> None:
        values = dict(attrs)
        if tag == "a":
            href = values.get("href")
            if href:
                self._anchor = {
                    "page": canonical_wiki_page(href),
                    "text": [],
                    "has_image": False,
                }
        elif tag == "img" and self._anchor is not None:
            self._anchor["has_image"] = True

    def handle_data(self, data: str) -> None:
        if self._anchor is not None and data.strip():
            self._anchor["text"].append(data.strip())

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._anchor is not None:
            page = self._anchor.get("page")
            title = " ".join(self._anchor.get("text", [])).strip()
            if page and (title or self._anchor.get("has_image")):
                self.profile_pages[page] = title
            self._anchor = None


class AuraPageParser(HTMLParser):
    def __init__(self, page_url: str) -> None:
        super().__init__()
        self.page_url = page_url
        self.heading_parts: list[str] = []
        self.text_parts: list[str] = []
        self.images: list[dict] = []
        self._heading_level: str | None = None
        self._heading_parts_current: list[str] = []
        self._last_section = ""
        self._anchor: dict | None = None

    def handle_starttag(self, tag: str, attrs) -> None:
        values = dict(attrs)
        if tag in ("h1", "h2", "h3", "h4"):
            self._heading_level = tag
            self._heading_parts_current = []

        if tag == "a":
            href = values.get("href")
            self._anchor = {
                "href": urljoin(self.page_url, href) if href else "",
                "images": [],
            }

        if tag == "img":
            for candidate in image_candidates(values):
                image_url = normalize_image_url(candidate, self.page_url)
                if image_url:
                    image = {
                        "url": image_url,
                        "alt": values.get("alt", "").strip()
                        or values.get("title", "").strip(),
                        "section": self._last_section,
                    }
                    if self._anchor is not None:
                        self._anchor["images"].append(image)
                    else:
                        self._append_image(image)
                    break

    def handle_data(self, data: str) -> None:
        text = data.strip()
        if not text:
            return
        self.text_parts.append(text)
        if self._heading_level is not None:
            self._heading_parts_current.append(text)

    def handle_endtag(self, tag: str) -> None:
        if tag in ("h1", "h2", "h3", "h4") and self._heading_level == tag:
            heading = " ".join(self._heading_parts_current).strip()
            if heading:
                self._last_section = heading
                if tag == "h1":
                    self.heading_parts.append(heading)
            self._heading_level = None

        if tag == "a" and self._anchor is not None:
            for image in self._anchor["images"]:
                self._append_image(image)
            self._anchor = None

    def _append_image(self, image: dict) -> None:
        if not any(existing["url"] == image["url"] for existing in self.images):
            self.images.append(image)

    @property
    def title(self) -> str:
        return " ".join(self.heading_parts).strip()

    @property
    def page_text(self) -> str:
        return " ".join(self.text_parts)


class CutsceneTableParser(HTMLParser):
    """Read aura/video links from the old Wiki's Opening Cutscenes tables."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[dict]] = []
        self._row: list[dict] | None = None
        self._cell: dict | None = None
        self._anchor: dict | None = None

    def handle_starttag(self, tag: str, attrs) -> None:
        values = dict(attrs)
        if tag == "tr":
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = {"text": [], "links": []}
        elif tag == "a" and self._cell is not None:
            href = values.get("href")
            if href:
                self._anchor = {"href": urljoin(CUTSCENES_PAGE, href), "text": []}
        elif tag in ("video", "source") and self._cell is not None:
            src = values.get("src")
            if src:
                self._cell["links"].append(urljoin(CUTSCENES_PAGE, src))

    def handle_data(self, data: str) -> None:
        if self._cell is not None and data.strip():
            self._cell["text"].append(data.strip())
        if self._anchor is not None and data.strip():
            self._anchor["text"].append(data.strip())

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._anchor is not None:
            if self._cell is not None:
                self._cell["links"].append(self._anchor["href"])
            self._anchor = None
        elif tag in ("td", "th") and self._cell is not None:
            self._row.append(self._cell)
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if self._cell is not None:
                self._row.append(self._cell)
                self._cell = None
            self.rows.append(self._row)
            self._row = None


def cutscene_file_from_url(url: str) -> str | None:
    parsed = urlparse(url)
    path = unquote(parsed.path)
    marker = "/wiki/File:"
    if marker in path:
        name = path.split(marker, 1)[1]
    elif "/Special:Redirect/file/" in path:
        name = path.split("/Special:Redirect/file/", 1)[1]
    else:
        suffix = Path(path).suffix.lower()
        if suffix not in VIDEO_EXTENSIONS:
            return None
        name = Path(path).name

    name = unquote(name.split("#", 1)[0]).strip("/")
    if Path(name).suffix.lower() not in VIDEO_EXTENSIONS:
        return None
    return name


def parse_cutscene_html(html: str) -> list[dict]:
    parser = CutsceneTableParser()
    parser.feed(html)
    found = []
    seen = set()

    for row in parser.rows:
        if not row:
            continue

        name = " ".join(row[0]["text"]).strip()
        if not name or name.casefold() in {"auras", "aura", "opening"}:
            continue

        links = []
        for cell in row:
            links.extend(cell["links"])

        for link in links:
            file_name = cutscene_file_from_url(link)
            if not file_name:
                continue
            key = (normalize_name(name), file_name.casefold())
            if key in seen:
                continue
            seen.add(key)
            found.append({
                "aura_name": name,
                "file_name": file_name,
                "file_page": f"{FANDOM_BASE}/wiki/File:{quote(file_name, safe='')}",
                "source_page": CUTSCENES_PAGE,
            })

    return found


def parse_cutscene_wikitext(raw: str) -> list[dict]:
    """Fallback when Fandom's rendered article HTML cannot be fetched."""
    found = []
    rows = re.split(r"(?m)^\s*\|-\s*", raw)
    for row in rows:
        video_names = re.findall(
            r"(?:File:|/wiki/File:)([^|\]\s<>]+?\.(?:mp4|mov|mkv|webm|avi))",
            row,
            flags=re.IGNORECASE,
        )
        if not video_names:
            continue

        first_cell = re.split(r"\|\||(?<!\|)\|(?!\|)", row, maxsplit=1)[0]
        name = re.sub(r"\[\[([^\]|]+)(?:\|[^\]]*)?\]\]", r"\1", first_cell)
        name = re.sub(r"<[^>]+>", " ", name).strip(" |!\\n\\t")
        name = re.sub(r"'{2,}", "", name).strip()
        if not name or name.casefold() in {"auras", "aura", "opening"}:
            continue

        for value in video_names:
            file_name = unquote(value)
            found.append({
                "aura_name": name,
                "file_name": file_name,
                "file_page": f"{FANDOM_BASE}/wiki/File:{quote(file_name, safe='')}",
                "source_page": CUTSCENES_PAGE,
            })
    return found


def fetch_cutscene_index() -> list[dict]:
    errors = []
    for url in (CUTSCENES_PAGE, CUTSCENES_PAGE + "?action=raw"):
        try:
            content = fetch_text(url)
            if "action=raw" in url:
                specs = parse_cutscene_wikitext(content)
            else:
                specs = parse_cutscene_html(content)
            if specs:
                return specs
            errors.append(f"No video rows found at {url}")
        except Exception as exc:
            errors.append(f"{url}: {exc}")
    raise RuntimeError("Could not read the Wiki cutscene index: " + " | ".join(errors))


def tier_from_page_text(text: str) -> str | None:
    tiers = (
        "CHALLENGED+", "CHALLENGED", "DIMENSIONAL", "TRANSCENDENT",
        "GLORIOUS", "EXALTED", "MYTHIC", "LEGENDARY", "UNIQUE", "EPIC",
        "BASIC", "EVENT", "CRAFTABLE", "DEV EXCLUSIVE", "UNOBTAINABLE",
    )
    upper = text.upper()
    for tier in tiers:
        if re.search(rf"(?<![A-Z]){re.escape(tier)}(?![A-Z])", upper):
            return tier.title()
    return None


def classify_image(image: dict) -> str:
    label = f"{image.get('alt', '')} {image.get('section', '')}".lower()
    if "collection" in label:
        return "Collection"
    if "in-game" in label or "ingame" in label or "in game" in label:
        return "In-game"
    return "Wiki artwork"


def download_static_image(url: str, destination: Path) -> bool:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return True

    with open_url(url, timeout=40) as response:
        raw = response.read(20 * 1024 * 1024)
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return False

    height, width = image.shape[:2]
    scale = min(1.0, MAX_FRAME_WIDTH / max(width, height))
    if scale < 1.0:
        image = cv2.resize(
            image,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )

    return bool(cv2.imwrite(
        str(destination), image,
        [cv2.IMWRITE_JPEG_QUALITY, 91],
    ))


def fandom_file_metadata(file_name: str) -> dict | None:
    params = urlencode({
        "action": "query",
        "format": "json",
        "titles": f"File:{file_name}",
        "prop": "imageinfo",
        "iiprop": "url|size|extmetadata",
    })
    url = f"{FANDOM_API}?{params}"

    try:
        with open_url(url, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8", errors="replace"))
        pages = payload.get("query", {}).get("pages", {})
        for page in pages.values():
            info_list = page.get("imageinfo", [])
            if not info_list:
                continue
            info = info_list[0]
            metadata = info.get("extmetadata", {})

            def meta_value(key: str) -> str | None:
                value = metadata.get(key, {})
                return value.get("value") if isinstance(value, dict) else None

            return {
                "url": info.get("url"),
                "size": int(info.get("size", 0) or 0),
                "license": meta_value("LicenseShortName"),
                "license_url": meta_value("LicenseUrl"),
                "artist": meta_value("Artist"),
                "credit": meta_value("Credit"),
                "description": meta_value("ImageDescription"),
            }
    except Exception as exc:
        print(f"  file metadata unavailable for {file_name}: {exc}")
    return None


def license_allows_reference(value: str | None) -> bool:
    if not value:
        return False
    normalized = value.upper().replace(" ", "").replace("-", "")
    return "CCBYSA" in normalized or "CCBY" in normalized


def download_video_limited(url: str, destination: Path, remaining_bytes: int) -> int:
    limit = min(MAX_VIDEO_BYTES, remaining_bytes)
    destination.parent.mkdir(parents=True, exist_ok=True)

    with open_url(url, timeout=50) as response:
        content_length = response.headers.get("Content-Length")
        if content_length and int(content_length) > limit:
            raise ValueError(
                f"video is {int(content_length) / (1024 * 1024):.1f} MB; limit is "
                f"{limit / (1024 * 1024):.1f} MB"
            )

        total = 0
        with destination.open("wb") as output:
            while True:
                chunk = response.read(128 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > limit:
                    raise ValueError("video exceeded the configured download budget")
                output.write(chunk)

    return total


def extract_video_frames(video_path: Path, aura_slug: str) -> list[dict]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        return []

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    if frame_count < 2:
        capture.release()
        return []

    # Sample across the opening, with extra coverage before the final reveal.
    positions = np.linspace(0.10, 0.82, MAX_CUTSCENE_FRAMES)
    saved = []

    for number, position in enumerate(positions, start=1):
        frame_index = min(frame_count - 1, max(0, int(frame_count * position)))
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok or frame is None or frame.size == 0:
            continue

        height, width = frame.shape[:2]
        scale = min(1.0, MAX_FRAME_WIDTH / max(width, height))
        if scale < 1.0:
            frame = cv2.resize(
                frame,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )

        filename = f"{aura_slug}__cutscene_{number:02d}.jpg"
        destination = CUTSCENE_DIR / filename
        if not cv2.imwrite(
            str(destination), frame,
            [cv2.IMWRITE_JPEG_QUALITY, 90],
        ):
            continue

        timestamp_ms = (
            int(frame_index / fps * 1000) if fps > 0 else None
        )
        saved.append({
            "file": f"cutscenes/{filename}",
            "kind": "Cutscene frame",
            "frame_index": frame_index,
            "timestamp_ms": timestamp_ms,
        })

    capture.release()
    return saved


def build_library(
    max_auras: int | None = None,
    skip_videos: bool = False,
) -> tuple[int, int, int]:
    print(f"Reading aura directory: {AURAS_INDEX_URL}")
    index_parser = AurasIndexParser()
    index_parser.feed(fetch_text(AURAS_INDEX_URL))

    pages = sorted(index_parser.profile_pages)
    if not pages:
        raise RuntimeError(
            "No aura profiles were found on the Wiki Auras page. "
            "The site may have changed its page structure."
        )
    if max_auras is not None:
        pages = pages[:max_auras]

    CUTSCENE_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    entries: list[dict] = []
    by_normalized_name: dict[str, dict] = {}
    image_count = 0

    for number, page_url in enumerate(pages, start=1):
        slug = slug_from_url(page_url)
        print(f"[Aura {number}/{len(pages)}] {slug}")
        try:
            parser = AuraPageParser(page_url)
            parser.feed(fetch_text(page_url))
            title = parser.title or index_parser.profile_pages.get(page_url) or slug.title()
            entry = {
                "name": title,
                "slug": slug,
                "tier": tier_from_page_text(parser.page_text),
                "source_page": page_url,
                "images": [],
                "cutscenes": [],
            }

            for image_number, image in enumerate(
                parser.images[:MAX_REFERENCES_PER_AURA], start=1
            ):
                filename = f"{slug}__wiki_{image_number:02d}.jpg"
                destination = IMAGE_DIR / filename
                try:
                    saved = download_static_image(image["url"], destination)
                except Exception as exc:
                    print(f"  artwork skipped: {exc}")
                    saved = False

                if saved:
                    entry["images"].append({
                        "file": f"images/{filename}",
                        "kind": classify_image(image),
                        "image_url": image["url"],
                        "source_page": page_url,
                        "license": "CC BY-SA 4.0",
                        "attribution": "Sol's RNG Wiki contributors",
                    })
                    image_count += 1

            entries.append(entry)
            by_normalized_name[normalize_name(title)] = entry
            by_normalized_name[normalize_name(slug.replace("-", " "))] = entry
        except Exception as exc:
            print(f"  aura profile skipped: {exc}")

        time.sleep(0.04)

    cutscene_count = 0
    video_bytes_total = 0
    video_errors: list[str] = []

    if not skip_videos:
        print(f"Reading cutscene index: {CUTSCENES_PAGE}")
        try:
            specs = fetch_cutscene_index()
        except Exception as exc:
            specs = []
            video_errors.append(str(exc))
            print(f"Cutscene index unavailable: {exc}")

        for index, spec in enumerate(specs[:MAX_VIDEO_FILES], start=1):
            aura_name = spec["aura_name"]
            aura_key = normalize_name(aura_name)
            entry = by_normalized_name.get(aura_key)
            if entry is None:
                # Keep a cutscene entry even if the new archive does not yet
                # have a page for an older/removed aura.
                slug = re.sub(r"[^a-z0-9-]+", "-", aura_key).strip("-")
                if not slug:
                    continue
                entry = {
                    "name": aura_name,
                    "slug": slug,
                    "tier": None,
                    "source_page": None,
                    "images": [],
                    "cutscenes": [],
                }
                entries.append(entry)
                by_normalized_name[aura_key] = entry

            file_name = spec["file_name"]
            metadata = fandom_file_metadata(file_name)
            if not metadata:
                video_errors.append(f"{file_name}: missing per-file license metadata")
                continue

            if not license_allows_reference(metadata.get("license")):
                video_errors.append(
                    f"{file_name}: skipped because the file license is "
                    f"{metadata.get('license') or 'not stated'}"
                )
                continue

            if metadata.get("size", 0) > MAX_VIDEO_BYTES:
                video_errors.append(f"{file_name}: exceeds per-video size limit")
                continue
            if video_bytes_total >= MAX_TOTAL_VIDEO_BYTES:
                video_errors.append("total video download budget reached")
                break

            video_url = metadata.get("url")
            if not video_url:
                video_errors.append(f"{file_name}: no downloadable media URL")
                continue

            ext = Path(file_name).suffix.lower() or ".mp4"
            with tempfile.TemporaryDirectory(prefix="jane-cutscene-") as temp_dir:
                temp_path = Path(temp_dir) / f"cutscene{ext}"
                try:
                    byte_count = download_video_limited(
                        video_url,
                        temp_path,
                        MAX_TOTAL_VIDEO_BYTES - video_bytes_total,
                    )
                    video_bytes_total += byte_count
                    frame_refs = extract_video_frames(temp_path, entry["slug"])
                except Exception as exc:
                    video_errors.append(f"{file_name}: {exc}")
                    continue

            if not frame_refs:
                video_errors.append(f"{file_name}: no frames could be extracted")
                continue

            for frame_ref in frame_refs:
                entry["images"].append({
                    **frame_ref,
                    "source_page": spec["source_page"],
                    "wiki_file_page": spec["file_page"],
                    "source_video_url": video_url,
                    "license": metadata.get("license"),
                    "license_url": metadata.get("license_url"),
                    "artist": metadata.get("artist"),
                    "credit": metadata.get("credit"),
                    "attribution": "Original uploader / Sol's RNG Wiki contributors",
                })
                image_count += 1
            entry["cutscenes"].append({
                "file_name": file_name,
                "file_page": spec["file_page"],
                "source_page": spec["source_page"],
                "video_url": video_url,
                "license": metadata.get("license"),
                "license_url": metadata.get("license_url"),
                "artist": metadata.get("artist"),
                "frame_count": len(frame_refs),
            })
            cutscene_count += 1
            print(
                f"  [{index}/{min(len(specs), MAX_VIDEO_FILES)}] "
                f"{aura_name}: extracted {len(frame_refs)} frames"
            )
            time.sleep(0.05)

    if not entries:
        raise RuntimeError("The Wiki index was found, but no aura entries were read.")

    library = {
        "schema_version": 3,
        "source_wiki": AURAS_INDEX_URL,
        "cutscene_source": CUTSCENES_PAGE,
        "license": "CC BY-SA 4.0 for the current wiki archive",
        "attribution": (
            "Aura names, metadata and artwork are adapted from the current "
            "Sol's RNG Wiki archive. Cutscene frames are derived from the "
            "Opening Cutscenes media index; each video frame records its "
            "original file page, direct media URL, artist and individual "
            "license metadata. Follow the linked file page's terms."
        ),
        "synced_at": datetime.now(timezone.utc).isoformat(),
        "aura_count": len(entries),
        "image_count": image_count,
        "cutscene_count": cutscene_count,
        "video_bytes_downloaded": video_bytes_total,
        "video_errors": video_errors,
        "auras": entries,
    }
    CATALOG_PATH.write_text(
        json.dumps(library, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    attribution = f"""# Jane aura reference library attribution

Aura artwork and profile metadata:
- Source: {AURAS_INDEX_URL}
- License stated by the archive: CC BY-SA 4.0
- Attribution: Sol's RNG Wiki contributors

Cutscene frames:
- Source index: {CUTSCENES_PAGE}
- Each cutscene entry stores its original file page, media URL, artist/credit
  and per-file license metadata.
- Files without a verifiable CC BY / CC BY-SA license are not copied into the
  local reference library.
- Check each linked file page for the exact terms and credit.

The catalog at catalog.json keeps the attribution fields for each reference.
"""
    (LIBRARY_DIR / "ATTRIBUTION.md").write_text(attribution, encoding="utf-8")

    print()
    print(
        f"Saved {len(entries)} aura entries, {image_count} images and "
        f"{cutscene_count} cutscene videos ({video_bytes_total / (1024 * 1024):.1f} MB downloaded)."
    )
    print(f"Catalog: {CATALOG_PATH}")
    if video_errors:
        print(f"Cutscene notes/skips: {len(video_errors)}")
        for message in video_errors[:12]:
            print(f"  - {message}")

    return len(entries), image_count, cutscene_count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-auras", type=int, default=None)
    parser.add_argument(
        "--skip-videos",
        action="store_true",
        help="Download static Wiki images only; do not fetch cutscene videos.",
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
