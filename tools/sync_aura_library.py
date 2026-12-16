#!/usr/bin/env python3
"""Sync aura reference images directly from the Sol's RNG Wiki.

Run from the repository root:
    py tools/sync_aura_library.py
    py tools/sync_aura_library.py --max-auras 25

The synchronizer reads the Wiki's Auras index and individual aura pages.
It preserves a source page and image URL for each local reference.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen

from PIL import Image, UnidentifiedImageError


ROOT = Path(__file__).resolve().parents[1]
LIBRARY_DIR = ROOT / "assets" / "aura_library"
IMAGE_DIR = LIBRARY_DIR / "images"
CATALOG_PATH = LIBRARY_DIR / "catalog.json"

WIKI_BASE = "https://solsrngwiki.com"
AURAS_INDEX_URL = f"{WIKI_BASE}/wiki/auras/"
IMAGE_HOST = "static.wikia.nocookie.net"
USER_AGENT = "JaneDesktopAuraLibrary/1.0 (local visual reference sync)"
WIKI_LICENSE = "CC BY-SA 4.0"
MAX_REFERENCES_PER_AURA = 4
EXCLUDED_SLUGS = {
    "auras", "collection", "settings", "items", "effects", "biomes",
    "npcs", "npc", "events", "special-auras", "special", "index",
}


def fetch_text(url: str) -> str:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=30) as response:
        encoding = response.headers.get_content_charset() or "utf-8"
        return response.read().decode(encoding, errors="replace")


def fetch_bytes(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=40) as response:
        return response.read()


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


def normalize_image_url(url: str, page_url: str) -> str | None:
    absolute = urljoin(page_url, url.strip())
    parsed = urlparse(absolute)
    if parsed.netloc.lower() != IMAGE_HOST:
        return None
    if "/sol-rng/images/" not in parsed.path.lower():
        return None
    if parsed.path.lower().endswith(".svg"):
        return None
    return absolute


def _image_candidates(attrs: dict[str, str]) -> list[str]:
    candidates = []
    for key in ("data-src", "data-lazy-src", "data-original", "src"):
        value = attrs.get(key)
        if value:
            candidates.append(value)

    srcset = attrs.get("srcset")
    if srcset:
        for candidate in srcset.split(","):
            url = candidate.strip().split(" ", 1)[0]
            if url:
                candidates.append(url)

    return candidates


class AurasIndexParser(HTMLParser):
    """Collect profile links from the Wiki's own Auras page."""

    def __init__(self) -> None:
        super().__init__()
        self.profile_pages: dict[str, str] = {}
        self._anchor: dict | None = None

    def handle_starttag(self, tag: str, attrs) -> None:
        values = dict(attrs)
        if tag == "a":
            href = values.get("href")
            if href:
                page = canonical_wiki_page(href)
                self._anchor = {"page": page, "text": [], "has_image": False}
        elif tag == "img" and self._anchor is not None:
            self._anchor["has_image"] = True

    def handle_data(self, data: str) -> None:
        if self._anchor is not None and data.strip():
            self._anchor["text"].append(data.strip())

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._anchor is not None:
            page = self._anchor.get("page")
            text = " ".join(self._anchor.get("text", [])).strip()
            if page and (text or self._anchor.get("has_image")):
                self.profile_pages[page] = text
            self._anchor = None


class AuraPageParser(HTMLParser):
    """Extract page heading, tier text, Wiki images and file-page links."""

    def __init__(self, page_url: str) -> None:
        super().__init__()
        self.page_url = page_url
        self.heading_parts: list[str] = []
        self.text_parts: list[str] = []
        self.images: list[dict] = []
        self.file_pages: list[str] = []
        self._heading_level: str | None = None
        self._heading_parts_current: list[str] = []
        self._anchor: dict | None = None
        self._last_section = ""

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
            for candidate in _image_candidates(values):
                image_url = normalize_image_url(candidate, self.page_url)
                if image_url:
                    alt = values.get("alt", "").strip()
                    title = values.get("title", "").strip()
                    image = {
                        "url": image_url,
                        "alt": alt or title,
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
            href = self._anchor["href"]
            parsed = urlparse(href)
            if parsed.netloc.lower() == "solsrngwiki.com" and "/wiki/File:" in parsed.path:
                self.file_pages.append(href)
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


def classify_reference(image: dict) -> str:
    combined = f"{image.get('alt', '')} {image.get('section', '')}".lower()
    if "collection" in combined:
        return "Collection"
    if "in-game" in combined or "ingame" in combined or "in game" in combined:
        return "In-game"
    return "Wiki reference"


def save_image(url: str, destination: Path) -> bool:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return True

    raw = fetch_bytes(url)
    try:
        with Image.open(BytesIO(raw)) as image:
            try:
                image.seek(0)
            except EOFError:
                pass
            image.convert("RGB").save(destination, format="PNG", optimize=True)
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def build_library(max_auras: int | None = None) -> tuple[int, int]:
    print(f"Reading official Wiki index: {AURAS_INDEX_URL}")
    index_parser = AurasIndexParser()
    index_parser.feed(fetch_text(AURAS_INDEX_URL))

    pages = sorted(index_parser.profile_pages)
    if not pages:
        raise RuntimeError(
            "No aura profile links were found on the Wiki Auras page. "
            "The Wiki may have changed its HTML layout."
        )

    if max_auras is not None:
        pages = pages[:max_auras]

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    entries = []
    image_count = 0

    for number, page_url in enumerate(pages, start=1):
        slug = slug_from_url(page_url)
        print(f"[{number}/{len(pages)}] {slug}")
        try:
            parser = AuraPageParser(page_url)
            parser.feed(fetch_text(page_url))
            title = parser.title or index_parser.profile_pages.get(page_url) or slug.title()
            tier = tier_from_page_text(parser.page_text)

            candidates = parser.images[:MAX_REFERENCES_PER_AURA]
            references = []
            for image_number, image in enumerate(candidates, start=1):
                filename = f"{slug}__{image_number:02d}.png"
                destination = IMAGE_DIR / filename
                try:
                    saved = save_image(image["url"], destination)
                except Exception as exc:
                    print(f"  image skipped: {exc}")
                    saved = False

                if not saved:
                    continue

                file_page = (
                    parser.file_pages[image_number - 1]
                    if image_number - 1 < len(parser.file_pages)
                    else None
                )
                references.append({
                    "file": f"images/{filename}",
                    "kind": classify_reference(image),
                    "image_url": image["url"],
                    "source_page": page_url,
                    "wiki_file_page": file_page,
                    "license": WIKI_LICENSE,
                    "attribution": "Sol's RNG Wiki contributors",
                })
                image_count += 1

            entries.append({
                "name": title,
                "slug": slug,
                "tier": tier,
                "source_page": page_url,
                "images": references,
            })
        except Exception as exc:
            print(f"  profile skipped: {exc}")

        time.sleep(0.08)

    if not entries:
        raise RuntimeError("The Wiki index was found, but no aura pages could be read.")

    LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    catalog = {
        "schema_version": 2,
        "source_wiki": AURAS_INDEX_URL,
        "source_home": f"{WIKI_BASE}/",
        "license": WIKI_LICENSE,
        "attribution": (
            "Aura names, profile metadata and reference images are adapted "
            "from the community-maintained Sol's RNG Wiki, which states that "
            "its content is available under CC BY-SA 4.0. Each entry keeps "
            "its source page and image URL. Original authors retain their rights."
        ),
        "synced_at": datetime.now(timezone.utc).isoformat(),
        "aura_count": len(entries),
        "image_count": image_count,
        "auras": entries,
    }
    CATALOG_PATH.write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    attribution = f"""# Aura reference library attribution

This local library contains aura names, profile metadata, and reference
images adapted from the community-maintained Sol's RNG Wiki.

- Source: {AURAS_INDEX_URL}
- Home: {WIKI_BASE}/
- License stated by the Wiki: {WIKI_LICENSE}
- Each entry records its source page and original image URL.
- Original authors retain their rights.

Preserve this attribution and the source URLs when using or sharing the
library. CC BY-SA 4.0 requires attribution and share-alike terms:
https://creativecommons.org/licenses/by-sa/4.0/
"""
    (LIBRARY_DIR / "ATTRIBUTION.md").write_text(
        attribution, encoding="utf-8"
    )

    print()
    print(f"Saved {len(entries)} aura entries and {image_count} images.")
    print(f"Catalog: {CATALOG_PATH}")
    return len(entries), image_count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-auras", type=int, default=None)
    args = parser.parse_args()

    try:
        build_library(args.max_auras)
    except Exception as exc:
        print(f"Sync failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
