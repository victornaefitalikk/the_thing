"""Tests for Roblox Player log server detection."""
import tempfile
import unittest
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from tools.roblox_server import (
    RobloxServerLogWatcher,
    build_current_server_join_url,
)


JOB_ONE = "12345678-1234-5678-9abc-1234567890ab"
JOB_TWO = "abcdefab-cdef-4567-89ab-cdef01234567"


def join_line(job_id, place_id):
    return (
        "2026-12-20T21:00:00.000Z,0.000,1,6 "
        f"[FLog::Output] ! Joining game '{job_id}' place {place_id} at 127.0.0.1\n"
    )


def joined_line():
    return (
        "2026-12-20T21:00:01.000Z,1.000,1,6 "
        "[FLog::Network] Replicator created: serverId: 127.0.0.1|53640\n"
    )


class RobloxServerLogWatcherTests(unittest.TestCase):
    def test_waits_for_network_confirmation_before_reporting_server(self):
        with tempfile.TemporaryDirectory() as temporary:
            logs = Path(temporary)
            log = logs / "0.700.0_Player_123_last.log"
            log.write_text(join_line(JOB_ONE, 12345), encoding="utf-8")
            watcher = RobloxServerLogWatcher([logs])

            self.assertIsNone(watcher.poll(is_running=True))

            with log.open("a", encoding="utf-8") as stream:
                stream.write(joined_line())
            server = watcher.poll(is_running=True)

            self.assertEqual(
                server,
                {"place_id": 12345, "job_id": JOB_ONE},
            )
            self.assertNotIn("127.0.0.1", str(server))

    def test_disconnect_and_teleport_clear_stale_server(self):
        with tempfile.TemporaryDirectory() as temporary:
            logs = Path(temporary)
            log = logs / "0.700.0_Player_123_last.log"
            log.write_text(
                join_line(JOB_ONE, 12345) + joined_line(),
                encoding="utf-8",
            )
            watcher = RobloxServerLogWatcher([logs])
            self.assertEqual(
                watcher.poll(is_running=True),
                {"place_id": 12345, "job_id": JOB_ONE},
            )

            with log.open("a", encoding="utf-8") as stream:
                stream.write(
                    "[FLog::Network] Time to disconnect replication data: 1.2\n"
                )
            self.assertIsNone(watcher.poll(is_running=True))

            with log.open("a", encoding="utf-8") as stream:
                stream.write(join_line(JOB_TWO, 67890) + joined_line())
            self.assertEqual(
                watcher.poll(is_running=True),
                {"place_id": 67890, "job_id": JOB_TWO},
            )

            with log.open("a", encoding="utf-8") as stream:
                stream.write(
                    "[FLog::UgcExperienceController] "
                    "UgcExperienceController: doTeleport: joinScriptUrl\n"
                )
            self.assertIsNone(watcher.poll(is_running=True))

    def test_partial_join_line_is_processed_after_newline_arrives(self):
        with tempfile.TemporaryDirectory() as temporary:
            logs = Path(temporary)
            log = logs / "Player_test.log"
            partial = join_line(JOB_ONE, 12345).rstrip("\n")
            log.write_text(partial, encoding="utf-8")
            watcher = RobloxServerLogWatcher([logs])
            self.assertIsNone(watcher.poll(is_running=True))

            with log.open("a", encoding="utf-8") as stream:
                stream.write("\n" + joined_line())
            self.assertEqual(
                watcher.poll(is_running=True),
                {"place_id": 12345, "job_id": JOB_ONE},
            )

    def test_leaving_experience_clears_current_server(self):
        with tempfile.TemporaryDirectory() as temporary:
            logs = Path(temporary)
            log = logs / "Player_test.log"
            log.write_text(
                join_line(JOB_ONE, 12345) + joined_line(),
                encoding="utf-8",
            )
            watcher = RobloxServerLogWatcher([logs])
            self.assertIsNotNone(watcher.poll(is_running=True))

            with log.open("a", encoding="utf-8") as stream:
                stream.write(
                    "[FLog::SingleSurfaceApp] "
                    "leaveUGCGameInternal\\n"
                )
            self.assertIsNone(watcher.poll(is_running=True))

    def test_closing_roblox_clears_current_server(self):
        with tempfile.TemporaryDirectory() as temporary:
            logs = Path(temporary)
            log = logs / "Player_test.log"
            log.write_text(
                join_line(JOB_ONE, 12345) + joined_line(),
                encoding="utf-8",
            )
            watcher = RobloxServerLogWatcher([logs])
            self.assertIsNotNone(watcher.poll(is_running=True))
            self.assertIsNone(watcher.poll(is_running=False))
            self.assertIsNone(watcher.current_server)

    def test_builds_only_a_valid_place_and_job_instance_link(self):
        url = build_current_server_join_url({
            "place_id": 12345,
            "job_id": JOB_ONE,
        })
        parsed = urlsplit(url)
        query = parse_qs(parsed.query)
        self.assertEqual(parsed.scheme, "https")
        self.assertEqual(parsed.netloc, "www.roblox.com")
        self.assertEqual(parsed.path, "/games/start")
        self.assertEqual(query["placeId"], ["12345"])
        self.assertEqual(query["gameInstanceId"], [JOB_ONE])
        self.assertEqual(build_current_server_join_url(None), "")
        self.assertEqual(
            build_current_server_join_url({
                "place_id": "not-an-id",
                "job_id": JOB_ONE,
            }),
            "",
        )


if __name__ == "__main__":
    unittest.main()
