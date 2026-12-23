import json
import cv2
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tools.import_cutscene_videos import (
    scan_video,
    save_reference_images,
    choose_spaced_hits,
    clean_aura_name,
    expand_video_sources,
    import_archive_images,
    resolve_aura,
    source_video_name,
)


class CutsceneImportTests(unittest.TestCase):
    def test_clean_filename_fallback(self):
        self.assertEqual(
            clean_aura_name("My_Custom-Cutscene"),
            "My Custom Cutscene",
        )

    def test_local_video_filename_is_the_only_aura_label_source(self):
        metadata = resolve_aura(Path("Overseer.mp4"))
        self.assertEqual(metadata["name"], "Overseer")
        self.assertEqual(metadata["tier"], None)
        self.assertEqual(metadata["rarity"], None)

    def test_generic_animation_uses_parent_folder_for_aura_and_source_name(self):
        video = Path("Auras/Arcane_Dark/animation.mp4")
        metadata = resolve_aura(video)
        self.assertEqual(metadata["name"], "Arcane Dark")
        self.assertEqual(source_video_name(video), "Arcane_Dark/animation.mp4")

    def test_zip_archive_extracts_nested_videos_and_ignores_other_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive_path = root / "Auras.zip"
            extraction_root = root / "extracted"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr(
                    "Auras/Arcane_Dark/animation.mp4",
                    b"dark video bytes",
                )
                archive.writestr(
                    "Auras/Plasma/animation.mp4",
                    b"plasma video bytes",
                )
                archive.writestr("Auras/Plasma/context.png", b"not a video")
                archive.writestr("../escaped.mp4", b"unsafe path")

            videos = expand_video_sources([archive_path], extraction_root)

            self.assertEqual(len(videos), 2)
            self.assertEqual(
                {video.parent.name for video in videos},
                {"Arcane_Dark", "Plasma"},
            )
            self.assertFalse((root / "escaped.mp4").exists())
            self.assertEqual(
                {video.read_bytes() for video in videos},
                {b"dark video bytes", b"plasma video bytes"},
            )

    def test_zip_archive_imports_star_and_context_pngs_into_labeled_aura(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive_path = root / "Auras.zip"
            library = root / "library"
            star = np.zeros((48, 48, 3), dtype=np.uint8)
            star[12:36, 12:36] = (30, 90, 230)
            context = np.full((64, 96, 3), 18, dtype=np.uint8)
            star_png = cv2.imencode(".png", star)[1].tobytes()
            context_png = cv2.imencode(".png", context)[1].tobytes()

            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("Auras/Arcane_Dark/star.png", star_png)
                archive.writestr("Auras/Arcane_Dark/context.png", context_png)
                archive.writestr("Auras/desktop.ini", b"ignored")

            saved = import_archive_images([archive_path], library)
            catalog = json.loads(
                (library / "catalog.json").read_text(encoding="utf-8")
            )
            aura = next(
                item for item in catalog["auras"]
                if item["name"] == "Arcane Dark"
            )
            stored_files = [
                library / item["file"] for item in aura["images"]
            ]
            self.assertEqual(saved, 2)
            self.assertEqual(len(stored_files), 2)
            self.assertTrue(all(path.is_file() for path in stored_files))

    def test_reimporting_same_archive_does_not_duplicate_image_records(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive_path = root / "Auras.zip"
            library = root / "library"
            frame = np.full((32, 32, 3), 120, dtype=np.uint8)
            png = cv2.imencode(".png", frame)[1].tobytes()
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("Auras/Plasma/star.png", png)

            import_archive_images([archive_path], library)
            import_archive_images([archive_path], library)
            catalog = json.loads(
                (library / "catalog.json").read_text(encoding="utf-8")
            )
            plasma = next(
                item for item in catalog["auras"]
                if item["name"] == "Plasma"
            )

        self.assertEqual(len(plasma["images"]), 1)

    def test_video_without_star_contour_still_yields_context_frames(self):
        class FakeCapture:
            def __init__(self, _path):
                self.frame = np.zeros((90, 160, 3), dtype=np.uint8)

            def isOpened(self):
                return True

            def get(self, prop):
                if prop == 5:  # cv2.CAP_PROP_FPS
                    return 10.0
                if prop == 7:  # cv2.CAP_PROP_FRAME_COUNT
                    return 150.0
                return 0.0

            def set(self, _prop, _value):
                return True

            def read(self):
                return True, self.frame.copy()

            def release(self):
                return None

        with patch(
            "tools.import_cutscene_videos.cv2.VideoCapture",
            FakeCapture,
        ):
            hits = scan_video(Path("no-star.mp4"))

        self.assertGreaterEqual(len(hits), 3)
        self.assertTrue(all(item["context_only"] for item in hits))
        self.assertTrue(all(item["padded_bbox"] is None for item in hits))

    def test_context_frame_is_saved_without_a_star_crop(self):
        with tempfile.TemporaryDirectory() as temporary:
            library = Path(temporary)
            aura = {"name": "Test Aura", "slug": "test-aura", "images": []}
            frame = np.full((90, 160, 3), 90, dtype=np.uint8)
            hits = [{
                "timestamp_ms": 2000,
                "frame": frame,
                "score": 0.0,
                "padded_bbox": None,
                "points": None,
                "hue": None,
                "mask_mode": "context_only",
                "context_only": True,
            }]
            saved = save_reference_images(
                library,
                aura,
                Path("Test-Aura.mp4"),
                hits,
            )
            image_path = library / aura["images"][0]["file"]
            image_exists = image_path.is_file()
            image_count = len(aura["images"])

        self.assertEqual(saved, 1)
        self.assertTrue(image_exists)
        self.assertEqual(image_count, 1)

    def test_choose_spaced_hits_keeps_best_non_adjacent_frames(self):
        hits = [
            {"timestamp_ms": 1000, "score": 0.70},
            {"timestamp_ms": 1200, "score": 0.98},
            {"timestamp_ms": 1800, "score": 0.85},
            {"timestamp_ms": 2600, "score": 0.91},
        ]
        selected = choose_spaced_hits(hits, limit=3, min_gap_ms=450)
        self.assertEqual(
            [item["timestamp_ms"] for item in selected],
            [1200, 1800, 2600],
        )


if __name__ == "__main__":
    unittest.main()
