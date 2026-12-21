import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from tools.aura_data_collection import (
    add_record,
    delete_record,
    export_collection,
    list_records,
)


class AuraDataCollectionTests(unittest.TestCase):
    def test_saves_star_and_full_context_outside_recognition_library(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            star = root / "star.png"
            context = root / "context.png"
            star.write_bytes(b"star-image")
            context.write_bytes(b"full-context-image")
            collection = root / "collection"

            result = add_record(
                star,
                context,
                "Test Aura",
                "1 in 45,000,000",
                collection,
                native_biome="HELL",
                biome_exclusive=True,
                notes="Observed during a normal roll.",
            )

            self.assertTrue(result["star_path"].is_file())
            self.assertTrue(result["context_path"].is_file())
            self.assertEqual(result["star_path"].read_bytes(), b"star-image")
            self.assertEqual(
                result["context_path"].read_bytes(), b"full-context-image"
            )
            payload = json.loads(
                (collection / "aura_data.json").read_text(encoding="utf-8")
            )
            self.assertEqual(len(payload["records"]), 1)
            record = payload["records"][0]
            self.assertEqual(record["rarity"], 45000000)
            self.assertEqual(record["native_biome"], "HELL")
            self.assertTrue(record["biome_exclusive"])
            self.assertEqual(record["notes"], "Observed during a normal roll.")
            self.assertFalse((collection / "catalog.json").exists())

    def test_saves_multiple_native_biomes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            star = root / "star.png"
            context = root / "context.png"
            star.write_bytes(b"star-image")
            context.write_bytes(b"context-image")
            collection = root / "collection"

            result = add_record(
                star,
                context,
                "Three Biome Aura",
                45000000,
                collection,
                native_biomes=["HELL", "RAINY", "SNOWY"],
                biome_exclusive=True,
            )
            payload = json.loads(
                (collection / "aura_data.json").read_text(encoding="utf-8")
            )
            record = payload["records"][0]

        self.assertIsNone(result["native_biome"])
        self.assertEqual(result["native_biomes"], ["HELL", "RAINY", "SNOWY"])
        self.assertIsNone(record["native_biome"])
        self.assertEqual(record["native_biomes"], ["HELL", "RAINY", "SNOWY"])
        self.assertTrue(record["biome_exclusive"])

    def test_saves_day_and_night_availability(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            star = root / "star.png"
            context = root / "context.png"
            star.write_bytes(b"star")
            context.write_bytes(b"context")
            result = add_record(
                star,
                context,
                "Day Night Aura",
                1000,
                root / "collection",
                native_biomes=["HELL", "RAINY", "SNOWY"],
                native_periods=["DAY", "NIGHT"],
                biome_exclusive=True,
            )
            payload = json.loads(
                (root / "collection" / "aura_data.json").read_text(encoding="utf-8")
            )
        self.assertEqual(payload["records"][0]["native_periods"], ["DAY", "NIGHT"])
        self.assertEqual(result["native_biomes"], ["HELL", "RAINY", "SNOWY"])

    def test_readding_same_aura_updates_record_instead_of_duplicating(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            star = root / "star.png"
            context = root / "context.png"
            star.write_bytes(b"star")
            context.write_bytes(b"context")
            collection = root / "collection"

            add_record(star, context, "Repeat Aura", 1000, collection)
            result = add_record(star, context, "Repeat Aura", 2000, collection)

            payload = json.loads(
                (collection / "aura_data.json").read_text(encoding="utf-8")
            )
            self.assertEqual(len(payload["records"]), 1)
            self.assertEqual(payload["records"][0]["rarity"], 2000)
            self.assertEqual(result["record_count"], 1)

    def test_rejects_same_file_for_star_and_context(self):
        with tempfile.TemporaryDirectory() as temporary:
            image = Path(temporary) / "same.png"
            image.write_bytes(b"image")
            with self.assertRaises(ValueError):
                add_record(image, image, "Same Image", 1000, Path(temporary) / "data")

    def test_lists_collected_auras_with_their_metadata_and_image_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            star = root / "star.png"
            context = root / "context.png"
            star.write_bytes(b"star")
            context.write_bytes(b"context")
            collection = root / "collection"
            add_record(
                star,
                context,
                "Listed Aura",
                45000000,
                collection,
                native_biomes=["HELL", "RAINY"],
                native_periods=["NIGHT"],
                biome_exclusive=True,
                notes="Collected during a test.",
            )

            records = list_records(collection)

            self.assertEqual(len(records), 1)
            record = records[0]
            self.assertEqual(record["name"], "Listed Aura")
            self.assertEqual(record["rarity"], 45000000)
            self.assertEqual(record["native_biomes"], ["HELL", "RAINY"])
            self.assertEqual(record["native_periods"], ["NIGHT"])
            self.assertTrue(record["biome_exclusive"])
            self.assertEqual(record["notes"], "Collected during a test.")
            self.assertTrue(record["star_path"].is_file())
            self.assertTrue(record["context_path"].is_file())

    def test_deletes_selected_record_and_its_unreferenced_images(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            star = root / "star.png"
            context = root / "context.png"
            star.write_bytes(b"star")
            context.write_bytes(b"context")
            collection = root / "collection"
            saved = add_record(star, context, "Delete Me", 1000, collection)

            result = delete_record(collection, saved["slug"])

            self.assertEqual(result["name"], "Delete Me")
            self.assertEqual(result["record_count"], 0)
            self.assertEqual(result["deleted_image_count"], 2)
            self.assertFalse(saved["star_path"].exists())
            self.assertFalse(saved["context_path"].exists())
            self.assertEqual(list_records(collection), [])

    def test_delete_keeps_images_still_referenced_by_another_record(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            star = root / "star.png"
            context = root / "context.png"
            star.write_bytes(b"star")
            context.write_bytes(b"context")
            collection = root / "collection"
            first = add_record(star, context, "First Aura", 1000, collection)
            second = add_record(star, context, "Second Aura", 2000, collection)

            catalog_path = collection / "aura_data.json"
            payload = json.loads(catalog_path.read_text(encoding="utf-8"))
            payload["records"][1]["star_image"] = payload["records"][0]["star_image"]
            catalog_path.write_text(json.dumps(payload), encoding="utf-8")

            result = delete_record(collection, first["slug"])
            remaining = list_records(collection)

            self.assertEqual(result["record_count"], 1)
            self.assertTrue(remaining[0]["star_path"].is_file())
            self.assertEqual(remaining[0]["slug"], second["slug"])

    def test_delete_rejects_unknown_record_without_changing_catalog(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            collection = root / "collection"
            collection.mkdir()
            catalog_path = collection / "aura_data.json"
            catalog_path.write_text(
                json.dumps({"schema_version": 1, "records": []}),
                encoding="utf-8",
            )
            before = catalog_path.read_text(encoding="utf-8")
            with self.assertRaises(KeyError):
                delete_record(collection, "does-not-exist")
            self.assertEqual(catalog_path.read_text(encoding="utf-8"), before)

    def test_exports_catalog_and_referenced_images_as_portable_zip(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            star = root / "star.png"
            context = root / "context.png"
            star.write_bytes(b"star-image")
            context.write_bytes(b"context-image")
            collection = root / "collection"
            add_record(
                star,
                context,
                "Export Test Aura",
                123456,
                collection,
                native_biome="HELL",
                biome_exclusive=True,
                notes="Export test",
            )

            archive_path = root / "export.zip"
            result = export_collection(collection, archive_path)

            self.assertEqual(result["record_count"], 1)
            self.assertEqual(result["image_count"], 2)
            self.assertEqual(result["archive_path"], archive_path)
            with zipfile.ZipFile(archive_path, "r") as archive:
                self.assertEqual(
                    set(archive.namelist()),
                    {
                        "aura_data.json",
                        "images/export-test-aura-star.png",
                        "images/export-test-aura-context.png",
                    },
                )
                payload = json.loads(
                    archive.read("aura_data.json").decode("utf-8")
                )
                record = payload["records"][0]
                self.assertEqual(record["star_image"], "images/export-test-aura-star.png")
                self.assertEqual(
                    record["full_context_image"],
                    "images/export-test-aura-context.png",
                )
                self.assertEqual(
                    archive.read(record["star_image"]),
                    b"star-image",
                )
                self.assertEqual(
                    archive.read(record["full_context_image"]),
                    b"context-image",
                )

    def test_export_rejects_missing_or_unsafe_referenced_images(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            collection = root / "collection"
            collection.mkdir()
            (collection / "images").mkdir()
            catalog = {
                "schema_version": 1,
                "records": [{
                    "name": "Unsafe Aura",
                    "star_image": "../outside.png",
                    "full_context_image": "images/context.png",
                }],
            }
            (collection / "aura_data.json").write_text(
                json.dumps(catalog),
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError):
                export_collection(collection, root / "unsafe.zip")
            self.assertFalse((root / "unsafe.zip").exists())

    def test_export_rejects_an_empty_collection(self):
        with tempfile.TemporaryDirectory() as temporary:
            collection = Path(temporary) / "collection"
            collection.mkdir()
            (collection / "aura_data.json").write_text(
                json.dumps({"schema_version": 1, "records": []}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                export_collection(collection, Path(temporary) / "empty.zip")


if __name__ == "__main__":
    unittest.main()
