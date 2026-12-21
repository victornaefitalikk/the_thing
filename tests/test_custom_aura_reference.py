import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from aura_recognition import (
    AuraReferenceLibrary,
    _center_color_samples,
    _center_color_samples_from_hsv,
)
from tools.add_custom_aura_reference import (
    add_reference,
    parse_rarity_denominator,
)


class CustomAuraReferenceTests(unittest.TestCase):
    def test_center_patch_hsv_optimization_preserves_original_samples(self):
        rng = np.random.default_rng(2026)
        for height, width in ((360, 640), (560, 560), (721, 1280)):
            frame = rng.integers(
                0, 256, size=(height, width, 3), dtype=np.uint8
            )
            fractions = (0.025, 0.04, 0.06)
            original = _center_color_samples_from_hsv(
                cv2.cvtColor(frame, cv2.COLOR_RGB2HSV),
                fractions=fractions,
                center=(0.5, 0.5),
            )
            optimized = _center_color_samples(
                frame,
                fractions=fractions,
                center=(0.5, 0.5),
            )
            self.assertEqual(optimized, original)

    def test_parse_plain_rarity_denominator(self):
        self.assertEqual(parse_rarity_denominator("45000000"), 45000000)

    def test_parse_display_rarity(self):
        self.assertEqual(
            parse_rarity_denominator("1 in 45,000,000"),
            45000000,
        )

    def test_invalid_rarity_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_rarity_denominator("very rare")

    def test_add_reference_saves_image_name_and_rarity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "star.png"
            image = np.zeros((120, 120, 3), dtype=np.uint8)
            cv2.circle(image, (60, 60), 35, (230, 100, 190), -1)
            self.assertTrue(cv2.imwrite(str(source), image))

            library = root / "library"
            result = add_reference(
                source,
                "My Custom Aura",
                "1 in 45,000,000",
                library,
            )
            catalog = json.loads(
                (library / "catalog.json").read_text(encoding="utf-8")
            )
            names = json.loads(
                (library / "aura_names.json").read_text(encoding="utf-8")
            )

            saved_image = library / result["relative_path"]
            self.assertTrue(saved_image.is_file())
            self.assertEqual(catalog["auras"][0]["name"], "My Custom Aura")
            self.assertEqual(
                catalog["auras"][0]["images"][0]["kind"],
                "custom aura star crop",
            )
            self.assertEqual(names["auras"][0]["rarity"], 45000000)

    def test_custom_reference_saves_native_biome_and_exclusivity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "star.png"
            image = np.zeros((120, 120, 3), dtype=np.uint8)
            cv2.circle(image, (60, 60), 35, (230, 100, 190), -1)
            self.assertTrue(cv2.imwrite(str(source), image))
            library_dir = root / "library"

            result = add_reference(
                source,
                "Biome Aura",
                1234567,
                library_dir,
                native_biome="HELL",
                biome_exclusive=True,
            )
            names = json.loads(
                (library_dir / "aura_names.json").read_text(encoding="utf-8")
            )

        self.assertEqual(result["native_biome"], "HELL")
        self.assertTrue(result["biome_exclusive"])
        self.assertEqual(names["auras"][0]["native_biome"], "HELL")
        self.assertTrue(names["auras"][0]["biome_exclusive"])

    def test_recognizer_exposes_native_biome_and_exclusivity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "star.png"
            image = np.zeros((120, 120, 3), dtype=np.uint8)
            cv2.circle(image, (60, 60), 35, (230, 100, 190), -1)
            self.assertTrue(cv2.imwrite(str(source), image))
            library_dir = root / "library"
            add_reference(
                source,
                "Biome Metadata Aura",
                1234567,
                library_dir,
                native_biome="HELL",
                biome_exclusive=True,
            )
            library = AuraReferenceLibrary(library_dir)

        self.assertTrue(library.ready)
        self.assertEqual(library.auras[0]["native_biome"], "HELL")
        self.assertEqual(library.auras[0]["native_biomes"], ["HELL"])
        self.assertTrue(library.auras[0]["biome_exclusive"])

    def test_custom_reference_saves_and_loads_multiple_native_biomes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "star.png"
            image = np.zeros((120, 120, 3), dtype=np.uint8)
            cv2.circle(image, (60, 60), 35, (230, 100, 190), -1)
            self.assertTrue(cv2.imwrite(str(source), image))
            library_dir = root / "library"

            result = add_reference(
                source,
                "Three Biome Aura",
                1234567,
                library_dir,
                native_biomes=["HELL", "RAINY", "SNOWY"],
                biome_exclusive=True,
            )
            names = json.loads(
                (library_dir / "aura_names.json").read_text(encoding="utf-8")
            )
            library = AuraReferenceLibrary(library_dir)

        self.assertIsNone(result["native_biome"])
        self.assertEqual(result["native_biomes"], ["HELL", "RAINY", "SNOWY"])
        self.assertEqual(
            names["auras"][0]["native_biomes"], ["HELL", "RAINY", "SNOWY"]
        )
        self.assertTrue(library.ready)
        self.assertIsNone(library.auras[0]["native_biome"])
        self.assertEqual(
            library.auras[0]["native_biomes"], ["HELL", "RAINY", "SNOWY"]
        )

    def test_custom_reference_saves_day_and_night_periods(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "star.png"
            image = np.zeros((80, 80, 3), dtype=np.uint8)
            cv2.circle(image, (40, 40), 20, (255, 255, 255), -1)
            self.assertTrue(cv2.imwrite(str(source), image))
            result = add_reference(
                source,
                "Day Night Custom Aura",
                1000,
                root / "library",
                native_biomes=["HELL", "RAINY", "SNOWY"],
                native_periods=["DAY", "NIGHT"],
                biome_exclusive=True,
            )
            names = json.loads(
                (root / "library" / "aura_names.json").read_text(encoding="utf-8")
            )
            library = AuraReferenceLibrary(root / "library")
        self.assertEqual(result["native_periods"], ["DAY", "NIGHT"])
        self.assertEqual(names["auras"][0]["native_periods"], ["DAY", "NIGHT"])
        self.assertEqual(library.auras[0]["native_periods"], ["DAY", "NIGHT"])

    def test_custom_reference_can_leave_exclusivity_unknown(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "star.png"
            image = np.zeros((80, 80, 3), dtype=np.uint8)
            cv2.circle(image, (40, 40), 20, (255, 255, 255), -1)
            self.assertTrue(cv2.imwrite(str(source), image))

            result = add_reference(
                source,
                "Unknown Exclusivity Aura",
                1000,
                root / "library",
                native_biome="HELL",
                biome_exclusive=None,
            )
            names = json.loads(
                (root / "library" / "aura_names.json").read_text(encoding="utf-8")
            )
            library = AuraReferenceLibrary(root / "library")

        self.assertIsNone(result["biome_exclusive"])
        self.assertIsNone(names["auras"][0]["biome_exclusive"])
        self.assertIsNone(library.auras[0]["biome_exclusive"])

    def test_invalid_native_biome_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "star.png"
            image = np.zeros((80, 80, 3), dtype=np.uint8)
            cv2.circle(image, (40, 40), 20, (255, 255, 255), -1)
            self.assertTrue(cv2.imwrite(str(source), image))

            with self.assertRaises(ValueError):
                add_reference(
                    source,
                    "Invalid Biome Aura",
                    1000,
                    root / "library",
                    native_biome="NOT A BIOME",
                    biome_exclusive=True,
                )

    def test_saved_custom_reference_loads_into_recognizer(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "star.png"
            image = np.zeros((120, 120, 3), dtype=np.uint8)
            cv2.circle(image, (60, 60), 35, (230, 100, 190), -1)
            self.assertTrue(cv2.imwrite(str(source), image))

            library_dir = root / "library"
            add_reference(
                source,
                "Recognizer Test Aura",
                1234567,
                library_dir,
            )
            library = AuraReferenceLibrary(library_dir)

        self.assertTrue(library.ready)
        self.assertEqual(library.reference_count, 1)
        self.assertEqual(library.auras[0]["name"], "Recognizer Test Aura")
        self.assertEqual(library.auras[0]["rarity"], 1234567)

    def test_center_star_color_matches_the_correct_aura(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            library_dir = root / "library"

            for name, color in (
                ("Magenta Aura", (230, 35, 210)),
                ("Blue Aura", (30, 70, 235)),
            ):
                source = root / f"{name.replace(' ', '_')}.png"
                image = np.zeros((120, 120, 3), dtype=np.uint8)
                # cv2.imwrite expects BGR; frame samples are RGB.
                cv2.rectangle(
                    image, (38, 38), (82, 82),
                    (color[2], color[1], color[0]), -1
                )
                self.assertTrue(cv2.imwrite(str(source), image))
                add_reference(source, name, 1000000, library_dir)

            library = AuraReferenceLibrary(library_dir)
            frames = []
            for _ in range(4):
                frame = np.zeros((450, 800, 3), dtype=np.uint8)
                cv2.rectangle(
                    frame, (360, 185), (440, 265), (230, 35, 210), -1
                )
                frames.append(frame)

            result = library.recognize(frames)

        self.assertIsNotNone(result)
        self.assertEqual(result["name"], "Magenta Aura")
        self.assertEqual(result["recognition_basis"], "center_star_color")
        self.assertEqual(result["match_position"], [50, 50])
        self.assertGreaterEqual(result["visual_score"], 0.86)

    def test_color_similarity_with_an_off_center_dot_does_not_force_aura_name(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            library_dir = root / "library"
            source = root / "Magenta_Aura.png"
            reference = np.zeros((120, 120, 3), dtype=np.uint8)
            cv2.circle(reference, (60, 60), 35, (210, 35, 230), -1)
            self.assertTrue(cv2.imwrite(str(source), reference))
            add_reference(source, "Magenta Aura", 1000000, library_dir)
            library = AuraReferenceLibrary(library_dir)

            frames = []
            for _ in range(5):
                frame = np.zeros((450, 800, 3), dtype=np.uint8)
                # Center at roughly 62% width and 44% height.
                cv2.circle(frame, (496, 198), 34, (230, 35, 210), -1)
                frames.append(frame)

            result = library.recognize(frames)

        # A colored circle at a central position is not sufficient to
        # identify an aura; require the star's geometry and reference context.
        self.assertIsNone(result)

    def test_full_visual_reference_can_identify_a_repeated_star_reveal(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            library_dir = root / "library"
            source = root / "Runic_Reference.png"

            reference = np.full((450, 800, 3), 18, dtype=np.uint8)
            points = []
            for index in range(16):
                angle = -np.pi / 2 + index * np.pi / 8
                radius = 112 if index % 2 == 0 else 34
                points.append([
                    round(400 + radius * np.cos(angle)),
                    round(225 + radius * np.sin(angle)),
                ])
            cv2.fillPoly(
                reference,
                [np.asarray(points, dtype=np.int32)],
                (220, 70, 190),
            )
            self.assertTrue(cv2.imwrite(str(source), reference))
            add_reference(source, "Runic Reference", 1000000, library_dir)
            library = AuraReferenceLibrary(library_dir)

            frame_rgb = cv2.cvtColor(reference, cv2.COLOR_BGR2RGB)
            frames = [frame_rgb.copy() for _ in range(6)]
            result = library.recognize(frames)

        self.assertIsNotNone(result)
        self.assertEqual(result["name"], "Runic Reference")
        self.assertEqual(result["recognition_basis"], "center_star_color")
        self.assertGreaterEqual(result["votes"], 3)
        self.assertGreaterEqual(result["stability"], 0.60)

    def test_unmatched_center_color_does_not_force_the_closest_aura(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            library_dir = root / "library"
            for name, color in (
                ("Magenta Aura", (230, 35, 210)),
                ("Blue Aura", (30, 70, 235)),
            ):
                source = root / f"{name.replace(' ', '_')}.png"
                reference = np.zeros((120, 120, 3), dtype=np.uint8)
                cv2.circle(reference, (60, 60), 36, (color[2], color[1], color[0]), -1)
                self.assertTrue(cv2.imwrite(str(source), reference))
                add_reference(source, name, 1000000, library_dir)
            library = AuraReferenceLibrary(library_dir)
            frames = []
            for _ in range(6):
                frame = np.zeros((450, 800, 3), dtype=np.uint8)
                cv2.circle(frame, (400, 225), 35, (20, 230, 80), -1)
                frames.append(frame)
            result = library.recognize(frames)
        self.assertIsNone(result)

    def test_recognizer_ignores_externally_sourced_images(self):
        with tempfile.TemporaryDirectory() as temporary:
            library_dir = Path(temporary)
            image = np.zeros((120, 120, 3), dtype=np.uint8)
            cv2.circle(image, (60, 60), 35, (230, 100, 190), -1)
            local_path = library_dir / "local.png"
            wiki_path = library_dir / "remote.png"
            self.assertTrue(cv2.imwrite(str(local_path), image))
            self.assertTrue(cv2.imwrite(str(wiki_path), image))
            catalog = {
                "auras": [
                    {
                        "name": "Old Remote Aura",
                        "slug": "old-remote-aura",
                        "images": [{
                            "file": "remote.png",
                            "kind": "Wiki artwork",
                            "source_page": "https://example.invalid/wiki",
                        }],
                    },
                    {
                        "name": "My Local Aura",
                        "slug": "my-local-aura",
                        "images": [{
                            "file": "local.png",
                            "kind": "custom aura star crop",
                            "source": "user supplied",
                        }],
                    },
                ]
            }
            (library_dir / "catalog.json").write_text(
                json.dumps(catalog), encoding="utf-8"
            )
            library = AuraReferenceLibrary(library_dir)

        self.assertTrue(library.ready)
        self.assertEqual(
            [item["name"] for item in library.auras],
            ["My Local Aura"],
        )

    def test_readding_aura_updates_one_reference(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "star.png"
            image = np.zeros((80, 80, 3), dtype=np.uint8)
            cv2.circle(image, (40, 40), 20, (255, 255, 255), -1)
            self.assertTrue(cv2.imwrite(str(source), image))

            library = root / "library"
            add_reference(source, "Custom Aura", 1000, library)
            add_reference(source, "Custom Aura", 2000, library)

            catalog = json.loads(
                (library / "catalog.json").read_text(encoding="utf-8")
            )
            names = json.loads(
                (library / "aura_names.json").read_text(encoding="utf-8")
            )
            self.assertEqual(len(catalog["auras"]), 1)
            self.assertEqual(len(catalog["auras"][0]["images"]), 1)
            self.assertEqual(names["auras"][0]["rarity"], 2000)


if __name__ == "__main__":
    unittest.main()
