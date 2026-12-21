"""Save a user-supplied aura star image into Jane's local reference library."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import cv2

from tools.biome_detection import normalize_native_biomes, normalize_time_periods


DEFAULT_LIBRARY = (
    Path(__file__).resolve().parents[1] / "assets" / "aura_library"
)


def safe_slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")
    return slug or "custom-aura"


def read_json(path: Path, fallback: dict) -> dict:
    if not path.exists():
        return fallback
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read {path.name}: {exc}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"{path.name} must contain a JSON object.")
    return payload


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def parse_rarity_denominator(value: str) -> int:
    """Accept 45000000 or the common display form '1 in 45,000,000'."""
    normalized = str(value).strip().casefold()
    normalized = normalized.replace(",", "").replace("_", "")
    normalized = re.sub(r"\s+", "", normalized)
    if normalized.startswith("1in"):
        normalized = normalized[3:]
    if not re.fullmatch(r"\d+", normalized):
        raise ValueError(
            "Enter a denominator such as 45000000 or '1 in 45,000,000'."
        )
    rarity = int(normalized)
    if rarity <= 0:
        raise ValueError("Rarity must be greater than zero.")
    return rarity


def add_reference(
    image_path: str | Path,
    aura_name: str,
    rarity_denominator: int,
    library_dir: str | Path = DEFAULT_LIBRARY,
    *,
    native_biome: str | list[str] | tuple[str, ...] | None = None,
    biome_exclusive: bool | None = None,
    native_biomes: list[str] | tuple[str, ...] | None = None,
    native_periods: list[str] | tuple[str, ...] | None = None,
) -> dict:
    """Add or replace one custom aura star reference and persist its rarity."""
    source = Path(image_path).expanduser()
    name = str(aura_name).strip()
    if not name:
        raise ValueError("Aura name cannot be empty.")
    if not source.is_file():
        raise FileNotFoundError(f"Image file was not found: {source}")
    rarity = parse_rarity_denominator(str(rarity_denominator))
    biome_value = native_biomes if native_biomes is not None else native_biome
    normalized_biomes = normalize_native_biomes(biome_value, strict=True)
    normalized_periods = normalize_time_periods(native_periods, strict=True)
    normalized_biome = (
        normalized_biomes[0] if len(normalized_biomes) == 1 else None
    )
    if not normalized_biomes:
        biome_exclusive = None
    elif biome_exclusive not in (True, False, None):
        biome_exclusive = None

    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError("Jane could not read that image. Try PNG, JPG or WEBP.")

    library = Path(library_dir)
    slug = safe_slug(name)
    relative = Path("custom") / "references" / f"{slug}.png"
    output = library / relative
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), image, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
        raise RuntimeError("Jane could not save the custom reference image.")

    catalog_path = library / "catalog.json"
    catalog = read_json(
        catalog_path,
        {
            "schema_version": 7,
            "local_only": True,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "aura_count": 0,
            "image_count": 0,
            "auras": [],
        },
    )
    auras = catalog.setdefault("auras", [])
    if not isinstance(auras, list):
        raise RuntimeError("catalog.json has an invalid 'auras' list.")

    # Remove any remnants from older externally synchronized catalogs while
    # preserving images supplied by the user or imported from local videos.
    for existing in auras:
        if not isinstance(existing, dict):
            continue
        existing_images = existing.get("images", [])
        if isinstance(existing_images, list):
            existing["images"] = [
                item for item in existing_images
                if isinstance(item, dict)
                and "wiki" not in str(item.get("kind", "")).casefold()
                and not any(
                    item.get(key)
                    for key in (
                        "source_page", "wiki_file_page", "image_url",
                        "media_url", "source_video_url",
                    )
                )
            ]
        existing.pop("cutscenes", None)
    auras[:] = [
        item for item in auras
        if isinstance(item, dict) and item.get("images")
    ]
    catalog.pop("source_wiki", None)
    catalog.pop("star_source_page", None)
    catalog.pop("star_reference_count", None)
    catalog["schema_version"] = 7
    catalog["local_only"] = True

    aura = next(
        (
            item for item in auras
            if isinstance(item, dict)
            and (
                str(item.get("slug") or "").casefold() == slug.casefold()
                or str(item.get("name") or "").casefold() == name.casefold()
            )
        ),
        None,
    )
    if aura is None:
        aura = {
            "name": name,
            "slug": slug,
            "tier": None,
            "images": [],
            "cutscenes": [],
        }
        auras.append(aura)

    aura["name"] = name
    aura["slug"] = slug
    images = aura.setdefault("images", [])
    if not isinstance(images, list):
        raise RuntimeError(f"The image list for {name} is invalid.")

    # This feature deliberately keeps one manually supplied star image per
    # aura. Replacing it updates the same path and catalog record.
    images[:] = [
        item for item in images
        if not (
            isinstance(item, dict)
            and item.get("file") == relative.as_posix()
        )
    ]
    images.append({
        "file": relative.as_posix(),
        "kind": "custom aura star crop",
        "source": "user supplied",
    })

    names_path = library / "aura_names.json"
    names_payload = read_json(
        names_path,
        {
            "schema_version": 1,
            "description": (
                "User-managed aura names and their local visual references. "
                "Rarity is the denominator."
            ),
            "auras": [],
        },
    )
    name_items = names_payload.setdefault("auras", [])
    if not isinstance(name_items, list):
        raise RuntimeError("aura_names.json has an invalid 'auras' list.")
    local_names = {
        str(item.get("name") or "").casefold()
        for item in auras
        if isinstance(item, dict) and item.get("images")
    }
    name_items[:] = [
        item for item in name_items
        if isinstance(item, dict)
        and (
            item.get("source") == "user supplied"
            or str(item.get("name") or "").casefold() in local_names
            or item.get("reference_images")
        )
    ]
    metadata = next(
        (
            item for item in name_items
            if isinstance(item, dict)
            and (
                str(item.get("slug") or "").casefold() == slug.casefold()
                or str(item.get("name") or "").casefold() == name.casefold()
            )
        ),
        None,
    )
    if metadata is None:
        metadata = {
            "name": name,
            "slug": slug,
            "aliases": [],
        }
        name_items.append(metadata)

    metadata["name"] = name
    metadata["slug"] = slug
    metadata["rarity"] = rarity
    metadata["source"] = "user supplied"
    metadata["native_biome"] = normalized_biome
    metadata["native_biomes"] = normalized_biomes
    metadata["native_periods"] = normalized_periods
    metadata["biome_exclusive"] = biome_exclusive

    catalog["aura_count"] = len(auras)
    catalog["image_count"] = sum(
        len(item.get("images", []))
        for item in auras
        if isinstance(item, dict) and isinstance(item.get("images", []), list)
    )
    catalog["updated_at"] = datetime.now(timezone.utc).isoformat()
    catalog["local_only"] = True

    atomic_write_json(catalog_path, catalog)
    atomic_write_json(names_path, names_payload)

    return {
        "name": name,
        "slug": slug,
        "rarity": rarity,
        "native_biome": normalized_biome,
        "native_biomes": normalized_biomes,
        "native_periods": normalized_periods,
        "biome_exclusive": biome_exclusive,
        "image_path": output,
        "relative_path": relative.as_posix(),
        "aura_count": catalog["aura_count"],
        "image_count": catalog["image_count"],
    }
