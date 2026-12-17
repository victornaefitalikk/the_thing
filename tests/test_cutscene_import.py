import json
import tempfile
import unittest
from pathlib import Path

from tools.import_cutscene_videos import (
    choose_spaced_hits,
    clean_aura_name,
    load_known_video_metadata,
    resolve_aura,
)


class CutsceneImportTests(unittest.TestCase):
    def test_clean_filename_fallback(self):
        self.assertEqual(
            clean_aura_name("My_Custom-Cutscene"),
            "My Custom Cutscene",
        )

    def test_known_exalted_video_maps_to_aura_name(self):
        with tempfile.TemporaryDirectory() as temporary:
            library = Path(temporary)
            stars = library / "stars"
            stars.mkdir()
            (stars / "exalted_star_data.json").write_text(
                json.dumps({
                    "entries": [{
                        "aura": "Overseer",
                        "tier": "EXALTED",
                        "video_file": "OverseerEon1Cs.mp4",
                        "rarity": {"denominator": 45000000},
                    }]
                }),
                encoding="utf-8",
            )
            lookup = load_known_video_metadata(library)
            metadata = resolve_aura(
                Path("OverseerEon1Cs.mp4"),
                lookup,
            )

        self.assertEqual(metadata["name"], "Overseer")
        self.assertEqual(metadata["tier"], "EXALTED")
        self.assertEqual(metadata["rarity"], 45000000)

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
