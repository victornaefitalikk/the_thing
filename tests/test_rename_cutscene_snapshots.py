"""Tests for aura-name renaming of captured cutscene snapshots."""

import json
import tempfile
import unittest
from pathlib import Path

from rename_cutscene_snapshots import rename_snapshots, safe_aura_stem


class RenameCutsceneSnapshotsTests(unittest.TestCase):
    def make_report(self, folder: Path, rows: list[dict]) -> Path:
        report = folder / "star_scan_results.jsonl"
        report.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        return report

    def test_uses_aura_field_instead_of_video_filename(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / "AmethystCutscene.png").write_bytes(b"image")
            report = self.make_report(folder, [{
                "aura": "Amethyst",
                "file": "AmethystCutscene.png",
                "status": "FRAME_CAPTURED_NO_DETECTION",
            }])

            stats = rename_snapshots(folder, report)

            self.assertTrue((folder / "Amethyst.png").is_file())
            self.assertFalse((folder / "AmethystCutscene.png").exists())
            self.assertEqual(stats["renamed"], 1)

    def test_colon_in_aura_name_becomes_filesystem_safe_separator(self):
        self.assertEqual(safe_aura_stem("Aquatic : Flame"), "Aquatic - Flame")

    def test_dry_run_does_not_change_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / "AnimaCutscene.png").write_bytes(b"image")
            report = self.make_report(folder, [{
                "aura": "Anima",
                "file": "AnimaCutscene.png",
            }])

            stats = rename_snapshots(folder, report, dry_run=True)

            self.assertTrue((folder / "AnimaCutscene.png").is_file())
            self.assertFalse((folder / "Anima.png").exists())
            self.assertEqual(stats["would_rename"], 1)

    def test_existing_destination_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / "video.png").write_bytes(b"source")
            (folder / "Apostolos.png").write_bytes(b"existing")
            report = self.make_report(folder, [{
                "aura": "Apostolos",
                "file": "video.png",
            }])

            stats = rename_snapshots(folder, report)

            self.assertEqual((folder / "Apostolos.png").read_bytes(), b"existing")
            self.assertEqual((folder / "Apostolos (2).png").read_bytes(), b"source")
            self.assertEqual(stats["renamed"], 1)

    def test_running_twice_is_safe(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / "AnubisCutscene.png").write_bytes(b"image")
            report = self.make_report(folder, [{
                "aura": "Anubis",
                "file": "AnubisCutscene.png",
            }])

            first = rename_snapshots(folder, report)
            second = rename_snapshots(folder, report)

            self.assertEqual(first["renamed"], 1)
            self.assertEqual(second["already_named"], 1)
            self.assertTrue((folder / "Anubis.png").is_file())

    def test_missing_snapshot_is_reported_and_not_created(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            report = self.make_report(folder, [{
                "aura": "Archmage",
                "file": "ArchmageCutscene.png",
            }])

            stats = rename_snapshots(folder, report)

            self.assertEqual(stats["missing"], 1)
            self.assertFalse((folder / "Archmage.png").exists())

    def test_path_in_report_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            outside = folder.parent / "should_not_be_renamed.png"
            report = self.make_report(folder, [{
                "aura": "Test",
                "file": "../should_not_be_renamed.png",
            }])

            stats = rename_snapshots(folder, report)

            self.assertEqual(stats["invalid_rows"], 1)
            self.assertFalse(outside.exists())


if __name__ == "__main__":
    unittest.main()
