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


    def _synthetic_detector(self, names, score_for_frame_and_name):
        detector = object.__new__(CutsceneReferenceDetector)
        detector.references = [
            {
                "name": name,
                "tier": "10M",
                "file": f"{name.replace(' ', '_')}.png",
                "histograms": [1.0],
            }
            for name in names
        ]
        detector._prepare_image = lambda frame, source_is_rgb: {
            "histograms": [1.0],
            "descriptors": object(),
            "frame_id": int(frame[0, 0, 0]),
        }
        detector._histogram_similarity = lambda _first, _second: 1.0

        def compare(query, reference, _histogram_score):
            score = score_for_frame_and_name(
                query["frame_id"], reference["name"]
            )
            if score >= 0.60:
                return {
                    "score": score,
                    "good_matches": 24,
                    "inliers": 20,
                    "inlier_ratio": 0.83,
                }
            return {
                "score": score,
                "good_matches": 4,
                "inliers": 2,
                "inlier_ratio": 0.50,
            }

        detector._compare = compare
        return detector

    def test_one_strong_frame_cannot_name_an_aura(self):
        detector = self._synthetic_detector(
            ["Target Aura", "Decoy Aura"],
            lambda frame, name: (
                0.95 if frame == 0 and name == "Target Aura"
                else 0.20 if name == "Decoy Aura"
                else 0.05
            ),
        )
        frames = [
            np.full((48, 48, 3), index, dtype=np.uint8)
            for index in range(4)
        ]

        result = detector.detect(frames)

        self.assertFalse(result["detected"], result)
        self.assertIsNone(result["name"])
        self.assertEqual(result["votes"], 1)
        self.assertGreaterEqual(result["required_votes"], 3)

    def test_close_sequence_scores_do_not_force_a_name(self):
        detector = self._synthetic_detector(
            ["Candidate A", "Candidate B"],
            lambda _frame, name: (
                0.92 if name == "Candidate A" else 0.89
            ),
        )
        frames = [
            np.full((48, 48, 3), index, dtype=np.uint8)
            for index in range(4)
        ]

        result = detector.detect(frames)

        self.assertFalse(result["detected"], result)
        self.assertIsNone(result["name"])
        self.assertEqual(result["votes"], 4)
        self.assertLess(result["margin"], 0.06)

    def test_orb_checks_references_beyond_the_old_56_candidate_limit(self):
        detector = object.__new__(CutsceneReferenceDetector)
        detector.references = [
            {
                "name": f"Decoy {index}" if index < 59 else "Target Aura",
                "tier": "10M",
                "file": f"reference_{index}.png",
                "histograms": [0.95 if index < 59 else 0.10],
                "index": index,
            }
            for index in range(60)
        ]
        query = {"histograms": [1.0], "descriptors": object()}
        detector._prepare_image = lambda _frame, source_is_rgb: query
        detector._histogram_similarity = (
            lambda _first, second: float(second[0])
        )
        comparisons = []

        def compare(_query, reference, _histogram_score):
            comparisons.append(reference["index"])
            score = 0.92 if reference["name"] == "Target Aura" else 0.31
            return {
                "score": score,
                "good_matches": 24,
                "inliers": 20,
                "inlier_ratio": 0.83,
            }

        detector._compare = compare
        frames = [
            np.full((48, 48, 3), 90, dtype=np.uint8)
            for _ in range(4)
        ]

        result = detector.detect(frames)

        self.assertEqual(len(comparisons), 60 * 4)
        self.assertTrue(result["detected"], result)
        self.assertEqual(result["name"], "Target Aura")
        self.assertEqual(result["references_loaded"], 60)
        self.assertEqual(result["references_checked"], 60 * 4)


if __name__ == "__main__":
    unittest.main()
