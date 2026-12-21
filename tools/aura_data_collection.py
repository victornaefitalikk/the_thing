"""Temporary, recognition-independent aura data collection records."""
from __future__ import annotations

import json
import re
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath

from tools.add_custom_aura_reference import parse_rarity_denominator
from tools.biome_detection import normalize_native_biomes, normalize_time_periods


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
    native_biome: str | list[str] | tuple[str, ...] | None = None,
    biome_exclusive: bool | None = None,
    notes: str = "",
    native_biomes: list[str] | tuple[str, ...] | None = None,
    native_periods: list[str] | tuple[str, ...] | None = None,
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
    biome_value = native_biomes if native_biomes is not None else native_biome
    normalized_biomes = normalize_native_biomes(biome_value, strict=True)
    normalized_periods = normalize_time_periods(native_periods, strict=True)
    biome = normalized_biomes[0] if len(normalized_biomes) == 1 else None
    if not normalized_biomes:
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
        "native_biomes": normalized_biomes,
        "native_periods": normalized_periods,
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




def _safe_collection_image_path(root: Path, relative_value: str | None) -> Path | None:
    """Resolve a catalog image path only when it stays inside the collection."""
    value = str(relative_value or "").strip()
    if not value:
        return None
    posix_path = PurePosixPath(value.replace("\\", "/"))
    windows_path = PureWindowsPath(value)
    if (
        posix_path.is_absolute()
        or windows_path.is_absolute()
        or windows_path.drive
        or not posix_path.parts
        or ".." in posix_path.parts
    ):
        return None

    resolved_root = root.resolve()
    resolved_path = (resolved_root / Path(*posix_path.parts)).resolve()
    try:
        resolved_path.relative_to(resolved_root)
    except ValueError:
        return None
    return resolved_path


def _write_collection_records(catalog_path: Path, records: list[dict]) -> None:
    """Atomically replace the collection catalog after a data change."""
    payload = {
        "schema_version": 1,
        "purpose": "Temporary aura data collection; not used for recognition.",
        "records": records,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    temporary_catalog = catalog_path.with_suffix(".json.tmp")
    try:
        temporary_catalog.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary_catalog.replace(catalog_path)
    finally:
        try:
            temporary_catalog.unlink(missing_ok=True)
        except OSError:
            pass


def list_records(collection_dir: str | Path = DEFAULT_COLLECTION) -> list[dict]:
    """Return collected aura records with safe absolute paths for their images."""
    root = Path(collection_dir).expanduser().resolve()
    records = _read_records(root / "aura_data.json")
    listed = []
    for record in records:
        item = dict(record)
        item["star_path"] = _safe_collection_image_path(
            root, item.get("star_image")
        )
        item["context_path"] = _safe_collection_image_path(
            root, item.get("full_context_image")
        )
        listed.append(item)
    return listed


def delete_record(
    collection_dir: str | Path,
    aura_slug: str,
) -> dict:
    """Delete one collected aura record and only its now-unreferenced images."""
    slug = str(aura_slug or "").strip().casefold()
    if not slug:
        raise ValueError("Choose an aura record to delete.")

    root = Path(collection_dir).expanduser().resolve()
    catalog_path = root / "aura_data.json"
    if not catalog_path.is_file():
        raise FileNotFoundError("No aura data catalog has been created yet.")
    records = _read_records(catalog_path)
    target_index = next(
        (
            index for index, item in enumerate(records)
            if str(item.get("slug") or "").strip().casefold() == slug
        ),
        None,
    )
    if target_index is None:
        raise KeyError("The selected aura data record no longer exists.")

    target = records[target_index]
    remaining = records[:target_index] + records[target_index + 1:]
    _write_collection_records(catalog_path, remaining)

    still_referenced = set()
    for item in remaining:
        for field_name in ("star_image", "full_context_image"):
            image_path = _safe_collection_image_path(root, item.get(field_name))
            if image_path is not None:
                still_referenced.add(image_path)

    deleted_images = 0
    removed_paths = set()
    for field_name in ("star_image", "full_context_image"):
        image_path = _safe_collection_image_path(root, target.get(field_name))
        if (
            image_path is None
            or image_path in still_referenced
            or image_path in removed_paths
        ):
            continue
        removed_paths.add(image_path)
        try:
            if image_path.is_file():
                image_path.unlink()
                deleted_images += 1
        except OSError:
            # The catalog change is already committed. Leave an undeletable
            # image alone rather than reporting that the record still exists.
            continue

    return {
        "name": str(target.get("name") or target.get("slug") or "Unknown aura"),
        "slug": str(target.get("slug") or ""),
        "record_count": len(remaining),
        "deleted_image_count": deleted_images,
    }


def export_collection(
    collection_dir: str | Path = DEFAULT_COLLECTION,
    archive_path: str | Path | None = None,
) -> dict:
    """Export the catalog and every image it references into a portable ZIP.

    The archive keeps the same relative layout as the live collection:
    aura_data.json at its root and referenced files under images/.
    """
    if archive_path is None:
        raise ValueError("Choose a destination ZIP file.")

    root = Path(collection_dir).expanduser().resolve()
    catalog_path = (root / "aura_data.json").resolve()
    try:
        catalog_path.relative_to(root)
    except ValueError as exc:
        raise RuntimeError("The aura catalog must be inside the collection folder.") from exc
    if not catalog_path.is_file():
        raise FileNotFoundError("No aura data catalog has been created yet.")

    records = _read_records(catalog_path)
    if not records:
        raise ValueError("There is no collected aura data to export yet.")

    destination = Path(archive_path).expanduser()
    if destination.suffix.casefold() != ".zip":
        raise ValueError("The export destination must use the .zip extension.")
    if destination.resolve() == catalog_path:
        raise ValueError("The export archive cannot replace the aura catalog.")
    destination.parent.mkdir(parents=True, exist_ok=True)

    referenced_images: dict[str, Path] = {}
    for record_index, record in enumerate(records, start=1):
        for field_name in ("star_image", "full_context_image"):
            relative_value = str(record.get(field_name) or "").strip()
            if not relative_value:
                raise RuntimeError(
                    f"Aura record {record_index} is missing its {field_name} path."
                )

            posix_path = PurePosixPath(relative_value.replace("\\", "/"))
            windows_path = PureWindowsPath(relative_value)
            if (
                posix_path.is_absolute()
                or windows_path.is_absolute()
                or windows_path.drive
                or not posix_path.parts
                or ".." in posix_path.parts
            ):
                raise RuntimeError(
                    f"Aura record {record_index} contains an unsafe image path."
                )

            image_path = (root / Path(*posix_path.parts)).resolve()
            try:
                image_path.relative_to(root)
            except ValueError as exc:
                raise RuntimeError(
                    f"Aura record {record_index} references an image outside "
                    "the collection folder."
                ) from exc
            if not image_path.is_file():
                raise FileNotFoundError(
                    f"An image referenced by aura record {record_index} "
                    f"could not be found: {relative_value}"
                )
            archive_name = PurePosixPath(*posix_path.parts).as_posix()
            referenced_images[archive_name] = image_path

    if destination.resolve() in set(referenced_images.values()):
        raise ValueError("The export archive cannot replace one of the collected images.")

    temporary_archive = destination.with_name(destination.name + ".tmp")
    try:
        with zipfile.ZipFile(
            temporary_archive,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=6,
        ) as archive:
            archive.write(catalog_path, arcname="aura_data.json")
            for archive_name, image_path in sorted(referenced_images.items()):
                archive.write(image_path, arcname=archive_name)
        temporary_archive.replace(destination)
    except Exception:
        temporary_archive.unlink(missing_ok=True)
        raise

    return {
        "archive_path": destination,
        "record_count": len(records),
        "image_count": len(referenced_images),
    }
