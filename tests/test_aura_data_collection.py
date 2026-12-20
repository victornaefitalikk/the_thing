import json
import tempfile
import unittest
from pathlib import Path

from tools.aura_data_collection import add_record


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


if __name__ == "__main__":
    unittest.main()
