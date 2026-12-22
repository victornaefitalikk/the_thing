import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from tools.cutscene_reference_detection import (
    CutsceneReferenceDetector,
    REFERENCE_KIND,
)


class CutsceneReferenceDetectionTests(unittest.TestCase):
    def _make_reference(self) -> np.ndarray:
        rng = np.random.default_rng(20261222)
        image = rng.integers(0, 255, (360, 640, 3), dtype=np.uint8)
        cv2.rectangle(image, (90, 60), (550, 300), (30, 180, 230), 5)
        cv2.circle(image, (320, 180), 76, (240, 30, 160), 9)
        cv2.putText(
            image, "HELLBORN", (165, 195),
            cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 255, 255), 3,
        )
        return image

    def _write_library(self, root: Path, image: np.ndarray) -> Path:
        library = root / "library"
        library.mkdir()
        image_path = library / "Hellborn.png"
        self.assertTrue(cv2.imwrite(str(image_path), image))
        catalog = {
            "schema_version": 7,
            "local_only": True,
            "aura_count": 1,
            "image_count": 1,
            "auras": [{
                "name": "Hellborn",
                "slug": "hellborn",
                "tier": "CHALLENGED+",
                "images": [{"file": "Hellborn.png", "kind": REFERENCE_KIND}],
            }],
        }
        (library / "catalog.json").write_text(
            json.dumps(catalog), encoding="utf-8"
        )
        return library

    def test_exact_reference_is_recognized_without_star_detection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reference_bgr = self._make_reference()
            library = self._write_library(root, reference_bgr)
            reference_rgb = cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2RGB)
            detector = CutsceneReferenceDetector(library)
            result = detector.detect([reference_rgb] * 4)

        self.assertTrue(result["detected"], result)
        self.assertEqual(result["name"], "Hellborn")
        self.assertEqual(result["recognition_basis"], "cutscene_full_frame_orb")
        self.assertGreaterEqual(result["inliers"], 9)

    def test_unrelated_frame_is_not_forced_to_aura_name(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reference_bgr = self._make_reference()
            library = self._write_library(root, reference_bgr)
            rng = np.random.default_rng(11)
            unrelated_rgb = rng.integers(0, 255, (360, 640, 3), dtype=np.uint8)
            detector = CutsceneReferenceDetector(library)
            result = detector.detect([unrelated_rgb] * 4)

        self.assertFalse(result["detected"], result)
        self.assertIsNone(result.get("name"))

    def test_missing_catalog_reports_not_ready(self):
        with tempfile.TemporaryDirectory() as temporary:
            detector = CutsceneReferenceDetector(Path(temporary) / "missing")
            result = detector.detect([])
        self.assertFalse(result["detected"])
        self.assertIn("catalog", result["reason"].lower())


if __name__ == "__main__":
    unittest.main()
