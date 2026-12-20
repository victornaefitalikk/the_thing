"""Temporary, recognition-independent aura data collection records."""
from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

from tools.add_custom_aura_reference import parse_rarity_denominator
from tools.biome_detection import BIOME_NAMES


DEFAULT_COLLECTION = (
    Path(__file__).resolve().parents[1] / "assets" / "aura_data_collection"
)


def _safe_slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")
    return slug or "aura"


def _read_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read {path.name}: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
        raise RuntimeError("aura_data.json has an invalid records list.")
    return [item for item in payload["records"] if isinstance(item, dict)]


def add_record(
    star_image_path: str | Path,
    context_image_path: str | Path,
    aura_name: str,
    rarity_denominator: str | int,
    collection_dir: str | Path = DEFAULT_COLLECTION,
    *,
    native_biome: str | None = None,
    biome_exclusive: bool | None = None,
    notes: str = "",
) -> dict:
    """Store star crop + full reveal context as a temporary data-only record.

    These records are intentionally outside assets/aura_library and are never
    loaded by AuraReferenceLibrary, so collecting data cannot change matching.
    """
    name = str(aura_name or "").strip()
    if not name:
        raise ValueError("Aura name cannot be empty.")
    star_source = Path(star_image_path).expanduser()
    context_source = Path(context_image_path).expanduser()
    if not star_source.is_file():
        raise FileNotFoundError("The star image was not found.")
    if not context_source.is_file():
        raise FileNotFoundError("The full-context image was not found.")
    if star_source.resolve() == context_source.resolve():
        raise ValueError("Choose separate star and full-context images.")

    rarity = parse_rarity_denominator(str(rarity_denominator))
    biome = str(native_biome or "").strip().upper() or None
    if biome is not None and biome not in BIOME_NAMES:
        raise ValueError("Choose a valid native biome.")
    if biome is None:
        biome_exclusive = None
    elif biome_exclusive not in (True, False, None):
        biome_exclusive = None

    root = Path(collection_dir)
    images_dir = root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    slug = _safe_slug(name)
    star_relative = Path("images") / f"{slug}-star{star_source.suffix.lower()}"
    context_relative = Path("images") / f"{slug}-context{context_source.suffix.lower()}"
    star_output = root / star_relative
    context_output = root / context_relative

    # Copy to temporary names first so an interrupted write never leaves a
    # half-copied image under its final catalog path.
    star_temp = star_output.with_name(star_output.name + ".tmp")
    context_temp = context_output.with_name(context_output.name + ".tmp")
    try:
        shutil.copy2(star_source, star_temp)
        shutil.copy2(context_source, context_temp)
        star_temp.replace(star_output)
        context_temp.replace(context_output)
    finally:
        for temporary in (star_temp, context_temp):
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    catalog_path = root / "aura_data.json"
    records = _read_records(catalog_path)
    record = {
        "name": name,
        "slug": slug,
        "rarity": rarity,
        "native_biome": biome,
        "biome_exclusive": biome_exclusive,
        "star_image": star_relative.as_posix(),
        "full_context_image": context_relative.as_posix(),
        "notes": str(notes or "").strip(),
        "source": "temporary local data collection",
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    records[:] = [
        item for item in records
        if str(item.get("slug") or "").casefold() != slug.casefold()
    ]
    records.append(record)
    payload = {
        "schema_version": 1,
        "purpose": "Temporary aura data collection; not used for recognition.",
        "records": records,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    temporary_catalog = catalog_path.with_suffix(".json.tmp")
    temporary_catalog.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_catalog.replace(catalog_path)

    return {
        **record,
        "star_path": star_output,
        "context_path": context_output,
        "record_count": len(records),
    }
