#!/usr/bin/env python3
"""Merge user-supplied aura rarity and obtainment context in manageable batches.

Input JSON or JSONL records use one record per aura. Example:
{
  "auras": [{
    "name": "Example Aura",
    "tier": "GLORIOUS",
    "rarity": 1000000,
    "native_biome": "Windy",
    "obtained_in_native_biome": true,
    "biome_conditions": [
      {"biome": "Windy", "conditions": ["Rainy", "Night"]}
    ],
    "other_conditions": ["Example additional requirement"],
    "obtainment_method": "Natural roll",
    "event_exclusive": false,
    "notes": "Optional context"
  }]
}

Rarity is the denominator (1000000 means 1 in 1,000,000). Omitted fields
never erase existing data, so separate batches can safely be merged.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIBRARY = ROOT / "assets" / "aura_library"
DEFAULT_NAMES = "aura_names.json"
CONTEXT_FIELDS = (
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


def safe_slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")
    return slug or "unknown-aura"


def normalize_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").casefold())


def parse_rarity(value: Any) -> int:
    text = str(value).strip().casefold().replace(",", "").replace("_", "")
    text = re.sub(r"\s+", "", text)
    if text.startswith("1in"):
        text = text[3:]
    if not re.fullmatch(r"\d+", text):
        raise ValueError(f"Invalid rarity {value!r}; use a denominator such as 1000000.")
    rarity = int(text)
    if rarity <= 0:
        raise ValueError("Rarity denominator must be greater than zero.")
    return rarity


def normalize_text(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be text.")
    return value.strip()


def normalize_bool(value: Any, field: str) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        key = value.strip().casefold()
        if key in {"yes", "true", "y", "1"}:
            return True
        if key in {"no", "false", "n", "0"}:
            return False
        if key in {"unknown", "unsure", "n/a", "na", ""}:
            return None
    raise ValueError(f"{field} must be true, false, or null/unknown.")


def normalize_text_list(value: Any, field: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list of text values.")
    result = []
    for item in value:
        if not isinstance(item, str):
            raise ValueError(f"{field} entries must be text.")
        text = item.strip()
        if text and text not in result:
            result.append(text)
    return result


def normalize_biome_conditions(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        raise ValueError("biome_conditions must be a list of text or objects.")
    result = []
    for item in value:
        if isinstance(item, str):
            cleaned = item.strip()
            if cleaned and cleaned not in result:
                result.append(cleaned)
        elif isinstance(item, dict):
            biome = item.get("biome")
            conditions = item.get("conditions", [])
            if biome is not None and not isinstance(biome, str):
                raise ValueError("Each biome_conditions.biome must be text.")
            if isinstance(conditions, str):
                conditions = [conditions]
            if not isinstance(conditions, list) or not all(
                isinstance(part, str) for part in conditions
            ):
                raise ValueError("Each biome_conditions.conditions must be a list of text.")
            cleaned = {
                key: val for key, val in item.items()
                if key not in {"biome", "conditions"}
            }
            if biome and biome.strip():
                cleaned["biome"] = biome.strip()
            normalized_conditions = [part.strip() for part in conditions if part.strip()]
            if normalized_conditions:
                cleaned["conditions"] = normalized_conditions
            if cleaned not in result:
                result.append(cleaned)
        else:
            raise ValueError("biome_conditions entries must be text or objects.")
    return result


def load_batch(path: Path) -> list[dict]:
    raw = path.read_text(encoding="utf-8-sig")
    if path.suffix.casefold() == ".jsonl":
        payload = [
            json.loads(line)
            for line in raw.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        return payload
    payload = json.loads(raw)
    if isinstance(payload, dict):
        payload = payload.get("auras")
    if not isinstance(payload, list):
        raise ValueError("Input JSON must contain an 'auras' list or be a list itself.")
    return payload


def normalize_record(record: dict) -> dict:
    if not isinstance(record, dict):
        raise ValueError("Every aura entry must be a JSON object.")
    name = normalize_text(record.get("name", ""), "name")
    if not name:
        raise ValueError("Aura name cannot be empty.")
    result = {
        "name": name,
        "slug": safe_slug(str(record.get("slug") or name)),
    }
    aliases = normalize_text_list(record.get("aliases"), "aliases")
    if aliases:
        result["aliases"] = aliases

    for field in CONTEXT_FIELDS:
        if field not in record:
            continue
        value = record[field]
        if field == "rarity":
            if value is not None:
                result[field] = parse_rarity(value)
        elif field in {"tier", "native_biome", "obtainment_method", "notes"}:
            if value is not None:
                cleaned = normalize_text(value, field)
                if cleaned:
                    result[field] = cleaned
        elif field in {"obtained_in_native_biome", "event_exclusive"}:
            normalized = normalize_bool(value, field)
            if normalized is not None:
                result[field] = normalized
        elif field == "biome_conditions":
            normalized = normalize_biome_conditions(value)
            if normalized:
                result[field] = normalized
        elif field == "other_conditions":
            normalized = normalize_text_list(value, field)
            if normalized:
                result[field] = normalized
    return result


def read_json(path: Path, default: dict) -> dict:
    if not path.exists():
        return default
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path.name} must contain a JSON object.")
    return payload


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def merge_batches(batch_paths: list[Path], library_dir: Path, *, dry_run: bool = False) -> dict:
    names_path = library_dir / DEFAULT_NAMES
    payload = read_json(
        names_path,
        {
            "schema_version": 1,
            "description": "User-managed aura names, rarity, and obtainment context. Rarity is the denominator.",
            "auras": [],
        },
    )
    entries = payload.setdefault("auras", [])
    if not isinstance(entries, list):
        raise ValueError("aura_names.json has an invalid 'auras' list.")

    index: dict[str, dict] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        for key in (entry.get("name"), entry.get("slug"), *(entry.get("aliases") or [])):
            if isinstance(key, str) and key.strip():
                index[normalize_key(key)] = entry

    imported = 0
    updated = 0
    errors = []
    seen_in_batch = set()
    for batch_path in batch_paths:
        records = load_batch(batch_path)
        for number, raw_record in enumerate(records, start=1):
            try:
                record = normalize_record(raw_record)
                key = normalize_key(record["name"])
                if not key:
                    raise ValueError("Aura name has no usable letters or numbers.")
                existing = index.get(key) or index.get(normalize_key(record["slug"]))
                if existing is None:
                    existing = {
                        "name": record["name"],
                        "slug": record["slug"],
                        "aliases": [],
                        "source": "user supplied",
                    }
                    entries.append(existing)
                    imported += 1
                else:
                    updated += 1
                    existing["name"] = record["name"]
                    existing["slug"] = record["slug"]

                for field, value in record.items():
                    if field not in {"name", "slug", "aliases"}:
                        existing[field] = value
                if record.get("aliases"):
                    current = normalize_text_list(existing.get("aliases"), "existing aliases")
                    existing["aliases"] = list(dict.fromkeys(current + record["aliases"]))
                existing["source"] = "user supplied"
                existing["context_updated_at"] = datetime.now(timezone.utc).isoformat()
                for lookup_key in (
                    record["name"], record["slug"], *record.get("aliases", [])
                ):
                    index[normalize_key(lookup_key)] = existing
                seen_in_batch.add(key)
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                errors.append(f"{batch_path.name} entry {number}: {exc}")

    payload["schema_version"] = max(1, int(payload.get("schema_version", 1) or 1))
    payload["description"] = (
        "User-managed aura names, rarity, and obtainment context. "
        "Rarity is the denominator; separate batches merge without deleting omitted fields."
    )
    payload["updated_at"] = datetime.now(timezone.utc).isoformat()
    payload["auras"] = sorted(
        entries,
        key=lambda item: str(item.get("name") or "").casefold(),
    )
    if not dry_run:
        atomic_write_json(names_path, payload)

    return {
        "imported": imported,
        "updated": updated,
        "total": len(payload["auras"]),
        "errors": errors,
        "path": names_path,
        "dry_run": dry_run,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Merge aura rarity and biome context from one or more JSON/JSONL batches."
    )
    parser.add_argument("batches", nargs="+", type=Path, help="JSON or JSONL batch files.")
    parser.add_argument("--library-dir", type=Path, default=DEFAULT_LIBRARY)
    parser.add_argument("--dry-run", action="store_true", help="Validate without changing aura_names.json.")
    args = parser.parse_args()

    try:
        missing = [str(path) for path in args.batches if not path.is_file()]
        if missing:
            raise FileNotFoundError("Batch file(s) not found: " + ", ".join(missing))
        result = merge_batches(args.batches, args.library_dir, dry_run=args.dry_run)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    action = "Validated" if args.dry_run else "Merged"
    print(
        f"{action} aura metadata · {result['imported']} new · "
        f"{result['updated']} updated · {result['total']} total."
    )
    if result["errors"]:
        for error in result["errors"]:
            print(f"[WARN] {error}")
        return 2
    print(f"Metadata file: {result['path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
