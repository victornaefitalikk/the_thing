#!/usr/bin/env python3
"""
Download every MP4 URL in all_cutscene_links.txt.

Lines beginning with # are comments (aura/file labels) and are ignored.
No third-party packages are required.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlsplit
from urllib.request import Request, urlopen


BASE_DIR = Path(__file__).resolve().parent
LINKS_FILE = BASE_DIR / "all_cutscene_links.txt"
OUTPUT_DIR = BASE_DIR / "cutscene_downloads"
DEFAULT_WORKERS = 8
CHUNK_SIZE = 1024 * 1024
MAX_ATTEMPTS = 4


def read_urls(file_path: Path) -> list[str]:
    """Read unique HTTP(S) URLs, ignoring blank lines and # comments."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Link file not found: {file_path}")

    urls: list[str] = []
    seen: set[str] = set()

    with file_path.open("r", encoding="utf-8-sig") as file:
        for line_number, raw_line in enumerate(file, start=1):
            line = raw_line.strip()

            if not line or line.startswith("#"):
                continue

            if not line.lower().startswith(("http://", "https://")):
                print(f"[WARN] Ignoring non-URL line {line_number}: {line}")
                continue

            if line not in seen:
                seen.add(line)
                urls.append(line)

    return urls


def filename_from_url(url: str) -> str:
    """Extract the original .mp4 filename from a Fandom CDN URL."""
    path_parts = [
        unquote(part)
        for part in urlsplit(url).path.split("/")
        if part
    ]
    mp4_parts = [part for part in path_parts if part.lower().endswith(".mp4")]

    if mp4_parts:
        filename = mp4_parts[-1]
    else:
        filename = path_parts[-1] if path_parts else "cutscene.mp4"

    # Remove characters that are invalid in Windows filenames.
    filename = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", filename)
    filename = filename.strip(" .") or "cutscene.mp4"

    if not filename.lower().endswith(".mp4"):
        filename += ".mp4"

    # Windows reserves these device names, even when an extension is present.
    stem = filename.rsplit(".", 1)[0].upper()
    reserved = {"CON", "PRN", "AUX", "NUL"} | {
        f"COM{i}" for i in range(1, 10)
    } | {f"LPT{i}" for i in range(1, 10)}
    if stem in reserved:
        filename = f"_{filename}"

    return filename


def build_destinations(urls: list[str]) -> list[tuple[str, Path]]:
    """Give repeated filenames a short URL hash so no download overwrites another."""
    names = [filename_from_url(url) for url in urls]
    counts = Counter(name.casefold() for name in names)
    result: list[tuple[str, Path]] = []

    for url, name in zip(urls, names):
        if counts[name.casefold()] > 1:
            suffix = hashlib.sha1(url.encode("utf-8")).hexdigest()[:8]
            stem = name[:-4] if name.lower().endswith(".mp4") else name
            name = f"{stem}_{suffix}.mp4"
        result.append((url, OUTPUT_DIR / name))

    return result


def download_one(url: str, destination: Path, force: bool) -> tuple[str, str, int, str]:
    """Download one video safely, using a temporary file until it completes."""
    if destination.is_file() and destination.stat().st_size > 0 and not force:
        return "SKIP", destination.name, destination.stat().st_size, ""

    temporary = destination.with_name(destination.name + ".part")
    request = Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                          "AppleWebKit/537.36 Chrome/120 Safari/537.36",
            "Accept": "video/mp4,video/*,*/*",
        },
    )

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            with urlopen(request, timeout=90) as response:
                with temporary.open("wb") as output:
                    shutil.copyfileobj(response, output, length=CHUNK_SIZE)

            size = temporary.stat().st_size
            if size <= 0:
                raise OSError("The server returned an empty file.")

            temporary.replace(destination)
            return "DONE", destination.name, size, ""

        except (HTTPError, URLError, TimeoutError, OSError) as error:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

            if attempt < MAX_ATTEMPTS:
                time.sleep(attempt * 1.5)
            else:
                return "FAIL", destination.name, 0, str(error)

    return "FAIL", destination.name, 0, "Unknown download error."


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download all cutscene videos listed in all_cutscene_links.txt."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Number of simultaneous downloads (default: {DEFAULT_WORKERS}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Redownload files even when they already exist.",
    )
    args = parser.parse_args()

    if args.workers < 1 or args.workers > 32:
        parser.error("--workers must be between 1 and 32.")

    try:
        urls = read_urls(LINKS_FILE)
    except (OSError, UnicodeError) as error:
        print(f"[ERROR] {error}")
        return 1

    if not urls:
        print("[ERROR] No downloadable URLs were found.")
        return 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    downloads = build_destinations(urls)

    print(f"Found {len(urls)} unique cutscene links.")
    print(f"Saving videos to: {OUTPUT_DIR}")
    print(f"Starting up to {min(args.workers, len(downloads))} downloads at once...\n")

    completed = 0
    failed = 0
    skipped = 0

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(args.workers, len(downloads))
    ) as executor:
        futures = {
            executor.submit(download_one, url, destination, args.force): destination
            for url, destination in downloads
        }

        for future in concurrent.futures.as_completed(futures):
            completed += 1
            try:
                status, filename, size, error = future.result()
            except Exception as exception:
                status, filename, size, error = (
                    "FAIL",
                    futures[future].name,
                    0,
                    str(exception),
                )

            if status == "DONE":
                print(f"[{completed}/{len(downloads)}] DOWNLOADED  {filename} ({size / 1024 / 1024:.1f} MB)")
            elif status == "SKIP":
                skipped += 1
                print(f"[{completed}/{len(downloads)}] ALREADY HAVE {filename}")
            else:
                failed += 1
                print(f"[{completed}/{len(downloads)}] FAILED      {filename}: {error}")

    downloaded = completed - skipped - failed
    print("\nFinished.")
    print(f"Downloaded: {downloaded} | Already existed: {skipped} | Failed: {failed}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
