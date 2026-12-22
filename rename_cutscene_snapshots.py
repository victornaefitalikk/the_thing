#!/usr/bin/env python3
"""Rename cutscene PNGs to their aura names using star_scan_results.jsonl.

The JSONL's "aura" and "file" fields are the only source of the mapping.
The script never guesses from video filenames and never overwrites an image.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_SNAPSHOT_DIR = (
    SCRIPT_DIR
    if SCRIPT_DIR.name.casefold() == "cutscene_snapshots"
    else SCRIPT_DIR / "cutscene_snapshots"
)
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
WINDOWS_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def safe_aura_stem(aura_name: str) -> str:
    """Make an aura label safe for Windows and other common filesystems."""
    name = re.sub(r"\s*:\s*", " - ", aura_name.strip())
    name = re.sub(r'[<>"/\\|?*\x00-\x1f]', "-", name)
    name = re.sub(r"\s+", " ", name).strip(" .")
    name = re.sub(r"-{2,}", "-", name)
    if not name:
        name = "Unknown Aura"
    if name.split(".", 1)[0].upper() in WINDOWS_RESERVED_NAMES:
        name = f"_{name}"
    return name


def read_snapshot_mappings(report_path: Path):
    """Read (aura, screenshot filename) pairs from the JSONL report."""
    mappings = []
    stats = defaultdict(int)

    if not report_path.is_file():
        raise FileNotFoundError(f"Could not find scan report: {report_path}")

    with report_path.open("r", encoding="utf-8-sig") as report:
        for line_number, line in enumerate(report, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                stats["malformed_lines"] += 1
                print(f"[SKIP] Invalid JSON on line {line_number}.")
                continue

            if not isinstance(row, dict):
                stats["invalid_rows"] += 1
                continue

            aura = row.get("aura")
            filename = row.get("file")
            if not isinstance(aura, str) or not aura.strip():
                stats["invalid_rows"] += 1
                continue
            if not isinstance(filename, str) or not filename.strip():
                stats["no_file"] += 1
                continue

            filename = filename.strip()
            # The report should contain a filename, never a path. Enforce that
            # so an unexpected JSONL value cannot rename files outside the folder.
            if (
                Path(filename).name != filename
                or "/" in filename
                or "\\" in filename
                or Path(filename).suffix.lower() not in IMAGE_SUFFIXES
            ):
                stats["invalid_rows"] += 1
                print(f"[SKIP] Unsafe or unsupported image filename on line {line_number}: {filename}")
                continue

            mappings.append((aura.strip(), filename))

    return mappings, stats


def find_existing_aura_file(folder: Path, aura_stem: str, suffix: str) -> Path | None:
    """Find an exact or collision-numbered name from an earlier run."""
    exact = folder / f"{aura_stem}{suffix}"
    if exact.is_file():
        return exact

    numbered = re.compile(
        rf"^{re.escape(aura_stem)} \(\d+\){re.escape(suffix)}$",
        re.IGNORECASE,
    )
    for candidate in folder.iterdir():
        if candidate.is_file() and numbered.match(candidate.name):
            return candidate
    return None


def rename_snapshots(
    snapshot_dir: Path,
    report_path: Path,
    *,
    dry_run: bool = False,
) -> dict[str, int]:
    """Rename images in snapshot_dir and return a summary of the work."""
    if not snapshot_dir.is_dir():
        raise FileNotFoundError(f"Snapshot folder does not exist: {snapshot_dir}")

    mappings, read_stats = read_snapshot_mappings(report_path)
    stats = defaultdict(int, read_stats)
    if not mappings:
        return dict(stats)

    # Reject an original filename if the report assigns it to different auras.
    labels_by_file: dict[str, set[str]] = defaultdict(set)
    for aura, filename in mappings:
        labels_by_file[filename.casefold()].add(aura)
    ambiguous_files = {
        filename
        for filename, labels in labels_by_file.items()
        if len(labels) > 1
    }

    occupied = {
        item.name.casefold()
        for item in snapshot_dir.iterdir()
        if item.is_file()
    }
    seen_pairs = set()

    for aura, filename in mappings:
        pair = (aura, filename)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)

        if filename.casefold() in ambiguous_files:
            stats["ambiguous"] += 1
            print(f"[SKIP] {filename} is assigned to more than one aura in the JSONL.")
            continue

        source = snapshot_dir / filename
        aura_stem = safe_aura_stem(aura)
        suffix = source.suffix.lower()
        desired = snapshot_dir / f"{aura_stem}{suffix}"

        if not source.is_file():
            existing = find_existing_aura_file(snapshot_dir, aura_stem, suffix)
            if existing is not None:
                stats["already_named"] += 1
                print(f"[OK] Already named: {existing.name}")
            else:
                stats["missing"] += 1
                print(f"[MISSING] {filename} (aura: {aura})")
            continue

        if source.name.casefold() == desired.name.casefold():
            stats["already_named"] += 1
            print(f"[OK] Already named: {source.name}")
            continue

        destination = desired
        number = 2
        while (
            destination.name.casefold() in occupied
            and destination.name.casefold() != source.name.casefold()
        ):
            destination = snapshot_dir / f"{aura_stem} ({number}){suffix}"
            number += 1

        if dry_run:
            stats["would_rename"] += 1
            print(f"[DRY RUN] {source.name} -> {destination.name}")
        else:
            source.rename(destination)
            stats["renamed"] += 1
            print(f"[RENAMED] {source.name} -> {destination.name}")

        occupied.discard(source.name.casefold())
        occupied.add(destination.name.casefold())

    return dict(stats)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Rename cutscene snapshots to aura names using star_scan_results.jsonl."
    )
    parser.add_argument(
        "--folder",
        type=Path,
        default=DEFAULT_SNAPSHOT_DIR,
        help="Folder containing PNG snapshots and star_scan_results.jsonl.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="JSONL report path (default: star_scan_results.jsonl inside --folder).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview the renames without changing any files.",
    )
    args = parser.parse_args()

    folder = args.folder.expanduser().resolve()
    report = args.report.expanduser() if args.report else folder / "star_scan_results.jsonl"
    if not report.is_absolute():
        report = folder / report

    try:
        stats = rename_snapshots(folder, report, dry_run=args.dry_run)
    except (OSError, UnicodeError, ValueError) as error:
        print(f"[ERROR] {error}")
        return 1

    print("\nSummary")
    for key in (
        "renamed", "would_rename", "already_named", "missing",
        "no_file", "invalid_rows", "malformed_lines", "ambiguous",
    ):
        if stats.get(key):
            print(f"  {key.replace('_', ' ').title()}: {stats[key]}")

    if args.dry_run:
        print("\nPreview only. Run without --dry-run to apply the renames.")
    else:
        print("\nFinished. The screenshot images were not deleted or modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
