"""Tests for chunk-friendly aura context import and printable export."""

import json
import tempfile
import unittest
from pathlib import Path

from tools.import_aura_context import merge_batches, parse_rarity
from tools.export_aura_context import collect_auras, split_records


class AuraContextTests(unittest.TestCase):
    def test_rarity_parser_accepts_denominator_display(self):
        self.assertEqual(parse_rarity("1 in 45,000,000"), 45000000)
        self.assertEqual(parse_rarity(1000000), 1000000)

    def test_batches_merge_without_erasing_omitted_fields(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            library = root / "aura_library"
            first = root / "part1.json"
            second = root / "part2.json"
            first.write_text(json.dumps({
                "auras": [{
                    "name": "Example Aura",
                    "tier": "GLORIOUS",
                    "rarity": "1 in 2,500,000",
                    "native_biome": "Windy",
                    "obtained_in_native_biome": True,
                    "biome_conditions": [
                        {"biome": "Windy", "conditions": ["Rainy", "Night"]}
                    ],
                }]
            }), encoding="utf-8")
            second.write_text(json.dumps({
                "auras": [{
                    "name": "Example Aura",
                    "other_conditions": ["Special requirement"],
                    "notes": "Verified in a second batch.",
                }]
            }), encoding="utf-8")

            result = merge_batches([first, second], library)
            self.assertEqual(result["imported"], 1)
            self.assertEqual(result["updated"], 1)
            payload = json.loads(
                (library / "aura_names.json").read_text(encoding="utf-8")
            )
            aura = payload["auras"][0]
            self.assertEqual(aura["rarity"], 2500000)
            self.assertEqual(aura["native_biome"], "Windy")
            self.assertIs(aura["obtained_in_native_biome"], True)
            self.assertEqual(aura["other_conditions"], ["Special requirement"])

    def test_false_native_biome_flag_is_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            batch = root / "batch.json"
            batch.write_text(json.dumps({
                "auras": [{
                    "name": "Aura B",
                    "obtained_in_native_biome": False,
                    "event_exclusive": False,
                }]
            }), encoding="utf-8")
            result = merge_batches([batch], root / "library")
            payload = json.loads(result["path"].read_text(encoding="utf-8"))
            aura = payload["auras"][0]
            self.assertIs(aura["obtained_in_native_biome"], False)
            self.assertIs(aura["event_exclusive"], False)

    def test_explicit_null_and_empty_list_clear_old_context(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            library = root / "library"
            first = root / "first.json"
            correction = root / "correction.json"
            first.write_text(json.dumps({
                "auras": [{
                    "name": "Aura C",
                    "native_biome": "Rainy",
                    "obtained_in_native_biome": True,
                    "biome_conditions": ["Rainy", "Night"],
                }]
            }), encoding="utf-8")
            correction.write_text(json.dumps({
                "auras": [{
                    "name": "Aura C",
                    "native_biome": None,
                    "obtained_in_native_biome": None,
                    "biome_conditions": [],
                }]
            }), encoding="utf-8")

            result = merge_batches([first, correction], library)
            payload = json.loads(result["path"].read_text(encoding="utf-8"))
            aura = payload["auras"][0]
            self.assertIsNone(aura["native_biome"])
            self.assertIsNone(aura["obtained_in_native_biome"])
            self.assertEqual(aura["biome_conditions"], [])

    def test_export_combines_metadata_and_local_star_references(self):
        with tempfile.TemporaryDirectory() as temporary:
            library = Path(temporary)
            (library / "aura_names.json").write_text(json.dumps({
                "auras": [{
                    "name": "Example Aura",
                    "slug": "example-aura",
                    "rarity": 5000000,
                    "native_biome": "Hell",
                    "obtained_in_native_biome": True,
                }]
            }), encoding="utf-8")
            (library / "catalog.json").write_text(json.dumps({
                "auras": [{
                    "name": "Example Aura",
                    "slug": "example-aura",
                    "images": [{"file": "images/example-star.png", "kind": "custom aura star crop"}],
                }]
            }), encoding="utf-8")

            records = collect_auras(library)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["rarity"], 5000000)
            self.assertEqual(records[0]["native_biome"], "Hell")
            self.assertEqual(records[0]["star_images"], ["images/example-star.png"])

    def test_export_splits_records_to_respect_size_limit(self):
        records = [
            {
                "name": f"Aura {index}",
                "rarity": 1000000 + index,
                "notes": "context " * 100,
                "star_images": [],
            }
            for index in range(8)
        ]
        parts = split_records(records, "json", 1800)
        self.assertGreater(len(parts), 1)
        self.assertTrue(all(len(part) <= 1800 for part in parts))
        combined = []
        for part in parts:
            payload = json.loads(part.decode("utf-8"))
            combined.extend(payload["auras"])
        self.assertEqual(len(combined), len(records))


if __name__ == "__main__":
    unittest.main()
