#!/usr/bin/env python3
"""Build Jane's local aura reference library from wiki-sourced visual archives.

The directory and profile pages are from Sol's RNG Rolling Simulator. Its
profile pages identify their Collection/In-game images as Sol's RNG Wiki
assets and link each preview back to the source wiki file/page.

Run from the repository root:
    py tools/sync_aura_library.py
    py tools/sync_aura_library.py --max-auras 30
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen
from io import BytesIO

from PIL import Image, UnidentifiedImageError


ROOT = Path(__file__).resolve().parents[1]
LIBRARY_DIR = ROOT / "assets" / "aura_library"
IMAGE_DIR = LIBRARY_DIR / "images"
CATALOG_PATH = LIBRARY_DIR / "catalog.json"

DIRECTORY_URL = "https://rollingsimulator.com/auras/"
USER_AGENT = "JaneAuraReferenceSync/1.0 (local desktop companion; wiki image attribution retained)"
WIKI_LICENSE_NOTE = "Check the linked original Wiki file page; reuse terms may vary by asset."
IMAGE_HOST_SUFFIX = "static.wikia.nocookie.net"
MAX_IMAGES_PER_AURA = 2


def fetch_text(url: str) -> str:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=25) as response:
        charset = response.headers.get_content_charset() or "utf-8"
        return response.read().decode(charset, errors="replace")


def fetch_bytes(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=35) as response:
        return response.read()


def clean_slug(value: str) -> str:
    value = value.strip("/").lower()
    return re.sub(r"[^a-z0-9-]+", "-", value).strip("-")


class DirectoryParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.profile_urls: set[str] = set()
        self._anchor_href: str | None = None

    def handle_starttag(self, tag: str, attrs) -> None:
        values = dict(attrs)
        if tag == "a":
            href = values.get("href")
            if href:
                absolute = urljoin(DIRECTORY_URL, href)
                parsed = urlparse(absolute)
                parts = [part for part in parsed.path.split("/") if part]
                if (
                    parsed.netloc.endswith("rollingsimulator.com")
                    and len(parts) == 2
                    and parts[0] == "auras"
                    and clean_slug(parts[1])
                ):
                    self.profile_urls.add(absolute.split("?")[0])


class ProfileParser(HTMLParser):
    def __init__(self, page_url: str) -> None:
        super().__init__()
        self.page_url = page_url
        self.title_parts: list[str] = []
        self.page_text_parts: list[str] = []
        self.image_urls: list[str] = []
        self.wiki_urls: list[str] = []
        self.file_page_urls: list[str] = []
        self._in_h1 = False
        self._anchor: dict | None = None

    def handle_starttag(self, tag: str, attrs) -> None:
        values = dict(attrs)
        if tag == "h1":
            self._in_h1 = True
        if tag == "a":
            href = values.get("href")
            self._anchor = {
                "href": urljoin(self.page_url, href) if href else "",
                "text": [],
                "images": [],
            }
        if tag in ("img", "source"):
            for key in ("src", "data-src", "data-original", "data-lazy-src"):
                value = values.get(key)
                if value:
                    absolute = urljoin(self.page_url, value)
                    if self._anchor is not None:
                        self._anchor["images"].append(absolute)
                    else:
                        self._maybe_add_image(absolute)
                    break

    def handle_data(self, data: str) -> None:
        text = data.strip()
        if not text:
            return
        self.page_text_parts.append(text)
        if self._in_h1:
            self.title_parts.append(text)
        if self._anchor is not None:
            self._anchor["text"].append(text)

    def handle_endtag(self, tag: str) -> None:
        if tag == "h1":
            self._in_h1 = False
        if tag == "a" and self._anchor is not None:
            href = self._anchor["href"]
            host = urlparse(href).netloc.lower()
            if host.endswith(IMAGE_HOST_SUFFIX):
                self._maybe_add_image(href)
            elif host.endswith("fandom.com") and "/wiki/" in urlparse(href).path:
                self.wiki_urls.append(href)
                if "/wiki/File:" in urlparse(href).path:
                    self.file_page_urls.append(href)

            for image_url in self._anchor["images"]:
                self._maybe_add_image(image_url)
            self._anchor = None

    def _maybe_add_image(self, url: str) -> None:
        parsed = urlparse(url)
        host = parsed.netloc.lower()
        path = parsed.path.lower()
        if (
            host.endswith(IMAGE_HOST_SUFFIX)
            and "/sol-rng/images/" in path
        ):
            if url not in self.image_urls:
                self.image_urls.append(url)

    @property
    def title(self) -> str:
        return " ".join(self.title_parts).strip()

    @property
    def page_text(self) -> str:
        return " ".join(self.page_text_parts)


def image_extension(url: str) -> str:
    suffix = Path(urlparse(url).path).suffix.lower()
    if suffix not in (".png", ".jpg", ".jpeg", ".webp", ".gif"):
        return ".png"
    return suffix


def save_reference_image(url: str, destination: Path) -> bool:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return True

    raw = fetch_bytes(url)
    try:
        with Image.open(BytesIO(raw)) as image:
            # Animated wiki previews are represented by their first stable frame.
            try:
                image.seek(0)
            except EOFError:
                pass
            image.convert("RGB").save(destination, format="PNG", optimize=True)
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def extract_tier(page_text: str) -> str | None:
    tiers = (
        "Challenged+", "Dimensional", "Transcendent", "Glorious",
        "Legendary", "Mythic", "Exalted", "Unique", "Epic", "Basic",
        "Dev Exclusive", "Biome exclusive", "Event", "Unobtainable",
    )
    tier_pattern = "|".join(re.escape(tier) for tier in tiers)
    match = re.search(
        rf"Aura profile\s*/\s*({tier_pattern})(?=\s|$)",
        page_text,
        re.I,
    )
    if not match:
        return None
    tier = match.group(1).strip()
    for stop in ("Visual archive", "Version", "Description", "Image"):
        if stop.lower() in tier.lower():
            tier = tier.split(stop, 1)[0].strip()
    return tier or None


def build_library(max_auras: int | None = None) -> int:
    print("Fetching the aura directory…")
    directory_html = fetch_text(DIRECTORY_URL)
    directory_parser = DirectoryParser()
    directory_parser.feed(directory_html)
    profile_urls = sorted(
        directory_parser.profile_urls,
        key=lambda url: urlparse(url).path.casefold(),
    )

    if not profile_urls:
        raise RuntimeError(
            "No aura profiles were found in the directory page. "
            "The source may have changed its page structure."
        )

    if max_auras is not None:
        profile_urls = profile_urls[:max_auras]

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    entries: list[dict] = []
    total_images = 0

    for index, profile_url in enumerate(profile_urls, start=1):
        slug = clean_slug(urlparse(profile_url).path.split("/")[-2])
        print(f"[{index}/{len(profile_urls)}] {slug}")
        try:
            parser = ProfileParser(profile_url)
            parser.feed(fetch_text(profile_url))

            name = parser.title or slug.replace("-", " ").title()
            tier = extract_tier(parser.page_text)

            references = []
            for image_index, image_url in enumerate(
                parser.image_urls[:MAX_IMAGES_PER_AURA], start=1
            ):
                filename = f"{slug}__{image_index:02d}.png"
                destination = IMAGE_DIR / filename
                try:
                    saved = save_reference_image(image_url, destination)
                except Exception as exc:
                    print(f"  image skipped: {exc}")
                    saved = False

                if saved:
                    file_page = (
                        parser.file_page_urls[image_index - 1]
                        if image_index - 1 < len(parser.file_page_urls)
                        else None
                    )
                    references.append({
                        "file": f"images/{filename}",
                        "kind": "Collection" if image_index == 1 else "In-game",
                        "image_url": image_url,
                        "source_page": profile_url,
                        "wiki_file_page": file_page,
                        "license": None,
                        "license_note": WIKI_LICENSE_NOTE,
                        "attribution": "Sol's RNG Wiki contributors",
                    })
                    total_images += 1

            wiki_source = next(
                (
                    url for url in parser.wiki_urls
                    if "/wiki/File:" not in url
                ),
                None,
            )

            entries.append({
                "name": name,
                "slug": slug,
                "tier": tier,
                "source_page": profile_url,
                "wiki_source": wiki_source,
                "images": references,
            })
        except Exception as exc:
            print(f"  profile skipped: {exc}")

        # Keep the source comfortable; the sync is a one-time/manual action.
        time.sleep(0.08)

    manifest = {
        "schema_version": 1,
        "source_directory": DIRECTORY_URL,
        "source_wiki": "https://solsrngwiki.com/wiki/auras/",
        "license_note": WIKI_LICENSE_NOTE,
        "attribution": (
            "Aura names, metadata and reference images are adapted from "
            "Sol's RNG Wiki. Each reference retains its source image URL, "
            "profile page and, where available, original Wiki file page. "
            "Check the original file page for the applicable license."
        ),
        "synced_at": datetime.now(timezone.utc).isoformat(),
        "aura_count": len(entries),
        "image_count": total_images,
        "auras": entries,
    }
    CATALOG_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    attribution = f"""# Aura reference library attribution

This local reference library uses aura names, metadata, and visual reference
images adapted from the community-maintained Sol's RNG Wiki.

- Wiki: https://solsrngwiki.com/wiki/auras/
- Image/profile index: {DIRECTORY_URL}
- Reuse terms: check each linked original Wiki file page; they can vary by asset.
- Original authors retain their rights.
- Each catalog entry records its profile page, image URL and original Wiki file page when available.

Preserve the source links and attribution when using or sharing this local library.
"""
    (LIBRARY_DIR / "ATTRIBUTION.md").write_text(attribution, encoding="utf-8")

    print()
    print(f"Saved {len(entries)} aura entries and {total_images} images.")
    print(f"Catalog: {CATALOG_PATH}")
    if total_images == 0:
        print(
            "No images were downloaded. The site may have changed its markup; "
            "the catalog still contains any profile metadata that was readable."
        )
    return total_images


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-auras",
        type=int,
        default=None,
        help="Only sync the first N profiles (useful for a quick test).",
    )
    args = parser.parse_args()

    try:
        build_library(args.max_auras)
    except Exception as exc:
        print(f"Sync failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
