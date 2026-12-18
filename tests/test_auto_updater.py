from __future__ import annotations

import unittest

from tools.auto_updater import (
    _estimate_transfer_bytes,
    _is_expected_remote,
    _is_generated_local_path,
    _is_local_library_path,
    format_data_size,
)


class AutoUpdaterTests(unittest.TestCase):
    def test_accepts_supported_github_origin_formats(self):
        urls = (
            "https://github.com/victornaefitalikk/the_thing.git",
            "https://github.com/victornaefitalikk/the_thing",
            "git@github.com:victornaefitalikk/the_thing.git",
            "ssh://git@github.com/victornaefitalikk/the_thing.git",
        )
        for url in urls:
            with self.subTest(url=url):
                self.assertTrue(_is_expected_remote(url))

    def test_rejects_other_remotes(self):
        self.assertFalse(
            _is_expected_remote("https://github.com/someone/another-repo.git")
        )

    def test_ignores_python_cache_but_not_user_files(self):
        self.assertTrue(_is_generated_local_path("tools/__pycache__/module.pyc"))
        self.assertTrue(_is_generated_local_path(".venv/Lib/site-packages/module.py"))
        self.assertFalse(_is_generated_local_path("custom_video.mp4"))

    def test_local_aura_library_is_the_only_preserved_path(self):
        self.assertTrue(_is_local_library_path("assets/aura_library/catalog.json"))
        self.assertTrue(_is_local_library_path("assets\\aura_library\\custom\\ref.png"))
        self.assertFalse(_is_local_library_path("assets/anchor_icon.png"))

    def test_estimates_text_and_binary_changes_and_skips_deletions(self):
        changed = [
            {"filename": "main.py", "status": "modified", "patch": "+++\n---\n"},
            {"filename": "assets/new-image.png", "status": "added", "patch": None},
            {"filename": "old.txt", "status": "removed", "patch": None},
        ]
        tree = [
            {"path": "assets/new-image.png", "type": "blob", "size": 4096},
        ]
        expected = len("+++\n---\n".encode("utf-8")) + 4096 + 24 * 1024
        self.assertEqual(_estimate_transfer_bytes(changed, tree), expected)

    def test_missing_binary_size_returns_unknown(self):
        changed = [{"filename": "unknown.bin", "status": "modified", "patch": None}]
        self.assertIsNone(_estimate_transfer_bytes(changed, []))

    def test_format_size_uses_megabytes(self):
        self.assertEqual(format_data_size(1024 * 1024), "1.00 MB")
        self.assertEqual(format_data_size(None), "Unavailable")


if __name__ == "__main__":
    unittest.main()
