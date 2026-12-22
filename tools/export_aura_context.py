#!/usr/bin/env python3
"""Export all known aura names and context as printable Markdown or JSON parts."""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIBRARY = ROOT / "assets" / "aura_library"
DEFAULT_OUTPUT = ROOT / "aura_context_export.md"
DEFAULT_MAX_BYTES = 24_000_000
PRINT_FIELDS = (
    "tier",
    "rarity",
    "native_biome",
    "obtained_in_native_biome",
    "biome_conditions",
    "other_conditions",
    "obtainment_method",
    "event_exclusive",
    "notes",
)


def key_for(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").casefold())


def readable(value: Any) -> str:
    if value is None or value == "":
        return "Unknown"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, list):
        if not value:
            return "Not recorded"
        parts = []
        for item in value:
            if isinstance(item, dict):
                biome = item.get("biome") or "Biome unspecified"
                conditions = item.get("conditions") or []
                rest = [
                    f"{k}: {v}" for k, v in item.items()
                    if k not in {"biome", "conditions"} and v not in (None, "", [], {})
                ]
                text = str(biome)
                if conditions:
                    text += " — " + ", ".join(str(v) for v in conditions)
                if rest:
                    text += " (" + "; ".join(rest) + ")"
                parts.append(text)
            else:
                parts.append(str(item))
        return "; ".join(parts)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def load_json(path: Path, default: dict) -> dict:
    if not path.exists():
        return default
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a JSON object.")
    return value


def collect_auras(library_dir: Path) -> list[dict]:
    names_payload = load_json(
        library_dir / "aura_names.json",
        {"auras": []},
    )
    catalog = load_json(
        library_dir / "catalog.json",
        {"auras": []},
    )
    combined: dict[str, dict] = {}

    for source, items in (
        ("names", names_payload.get("auras", [])),
        ("catalog", catalog.get("auras", [])),
    ):
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or item.get("slug") or "").strip()
            key = key_for(name)
            if not key:
                continue
            current = combined.setdefault(key, {
                "name": name,
                "slug": item.get("slug") or key,
                "aliases": [],
                "star_images": [],
            })
            if source == "names":
                for field in PRINT_FIELDS:
                    if field in item:
                        current[field] = item[field]
                current["aliases"] = list(dict.fromkeys(
                    current.get("aliases", []) + [
                        str(alias) for alias in item.get("aliases", [])
                        if str(alias).strip()
                    ]
                ))
            else:
                current["tier"] = current.get("tier") or item.get("tier")
                for image in item.get("images", []):
                    if isinstance(image, dict) and image.get("file"):
                        file_path = str(image["file"])
                        if file_path not in current["star_images"]:
                            current["star_images"].append(file_path)

    result = list(combined.values())
    result.sort(key=lambda item: str(item.get("name") or "").casefold())
    return result


def markdown_record(item: dict) -> str:
    lines = [f"## {item['name']}"]
    for field in PRINT_FIELDS:
        if field == "rarity":
            value = item.get(field)
            text = f"1 in {int(value):,}" if value not in (None, "") else "Unknown"
        else:
            text = readable(item.get(field))
        lines.append(f"- **{field.replace('_', ' ').title()}:** {text}")
    images = item.get("star_images") or []
    lines.append(
        "- **Star references:** " + (", ".join(images) if images else "No local star image recorded")
    )
    if item.get("aliases"):
        lines.append("- **Aliases:** " + ", ".join(item["aliases"]))
    return "\n".join(lines)


def render_records(records: list[dict], file_format: str, part: int) -> bytes:
    if file_format == "json":
        text = json.dumps(
            {"schema_version": 1, "part": part, "auras": records},
            ensure_ascii=False,
            indent=2,
        ) + "\n"
    elif file_format == "csv":
        buffer = io.StringIO(newline="")
        columns = ["name", "slug", *PRINT_FIELDS, "star_images", "aliases"]
        writer = csv.DictWriter(buffer, fieldnames=columns)
        writer.writeheader()
        for item in records:
            row = {}
            for column in columns:
                value = item.get(column)
                row[column] = readable(value) if isinstance(value, (list, dict, bool)) or value is None else value
            writer.writerow(row)
        text = buffer.getvalue()
    else:
        text = "# Jane Aura Context Export\n\n"
        text += "\n\n---\n\n".join(markdown_record(item) for item in records)
        text += "\n"
    return text.encode("utf-8")


def split_records(records: list[dict], file_format: str, max_bytes: int) -> list[bytes]:
    if not records:
        return [render_records([], file_format, 1)]
    chunks: list[list[dict]] = []
    current: list[dict] = []
    for item in records:
        candidate = current + [item]
        if len(render_records(candidate, file_format, len(chunks) + 1)) > max_bytes:
            if not current:
                raise ValueError(
                    f"One aura record exceeds the --max-bytes limit ({max_bytes})."
                )
            chunks.append(current)
            current = [item]
            if len(render_records(current, file_format, len(chunks) + 1)) > max_bytes:
                raise ValueError(
                    f"One aura record exceeds the --max-bytes limit ({max_bytes})."
                )
        else:
            current = candidate
    if current:
        chunks.append(current)
    return [
        render_records(chunk, file_format, index)
        for index, chunk in enumerate(chunks, start=1)
    ]


def output_path_for_part(path: Path, part: int, total: int) -> Path:
    if total == 1:
        return path
    return path.with_name(f"{path.stem}.part-{part:03d}{path.suffix}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export aura rarity and biome context as Markdown, JSON, or CSV."
    )
    parser.add_argument("--library-dir", type=Path, default=DEFAULT_LIBRARY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--format", choices=("md", "json", "csv"), default="md")
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=DEFAULT_MAX_BYTES,
        help="Maximum size per output part (default: 24 MiB, below a 25 MB cap).",
    )
    args = parser.parse_args()

    if args.max_bytes < 1024:
        parser.error("--max-bytes must be at least 1024 bytes.")
    suffix = {"md": ".md", "json": ".json", "csv": ".csv"}[args.format]
    output = args.output
    if output.suffix.casefold() != suffix:
        output = output.with_suffix(suffix)

    try:
        records = collect_auras(args.library_dir)
        parts = split_records(records, args.format, args.max_bytes)
        paths = []
        for index, content in enumerate(parts, start=1):
            path = output_path_for_part(output, index, len(parts))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            paths.append((path, len(content)))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    print(f"Exported {len(records)} aura records into {len(paths)} file(s).")
    for path, size in paths:
        print(f"{path} · {size:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
