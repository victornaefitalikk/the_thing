"""Detect the active Roblox Player server from local client logs.

Only the PlaceId and JobId needed to build a server-specific link are retained.
The log's network addresses, join tickets, cookies and other content are ignored.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from urllib.parse import urlencode


_JOIN_LINE = re.compile(
    r"! Joining game '"
    r"(?P<job_id>[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12})'"
    r" place (?P<place_id>[0-9]+) at \S+"
)
_JOIN_CONFIRMED = "[FLog::Network] Replicator created:"
_DISCONNECTED = "[FLog::Network] Time to disconnect replication data:"
_LEAVING_GAME = "[FLog::SingleSurfaceApp] leaveUGCGameInternal"
_TELEPORTING = (
    "[FLog::UgcExperienceController] "
    "UgcExperienceController: doTeleport: joinScriptUrl"
)
_MAX_INITIAL_READ_BYTES = 2 * 1024 * 1024


def _default_log_directories() -> tuple[Path, ...]:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if not local_app_data:
        return ()

    root = Path(local_app_data)
    return (
        root / "Roblox" / "logs",
        root / "Packages" / "ROBLOXCorporation.ROBLOX_55nm5eh3cm0pr"
        / "LocalState" / "logs",
    )


def build_current_server_join_url(server: dict | None) -> str:
    """Build Roblox's legacy best-effort instance link from PlaceId + JobId."""
    if not isinstance(server, dict):
        return ""

    place_id = str(server.get("place_id") or "").strip()
    job_id = str(server.get("job_id") or "").strip()
    if not place_id.isdigit() or int(place_id) <= 0:
        return ""
    if not re.fullmatch(
        r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
        r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
        job_id,
    ):
        return ""

    query = urlencode({
        "placeId": str(int(place_id)),
        "gameInstanceId": job_id,
    })
    return "https://www.roblox.com/games/start?" + query


class RobloxServerLogWatcher:
    """Incrementally tail the newest Roblox Player log while its window is open."""

    def __init__(self, log_dirs=None):
        self.log_dirs = tuple(
            Path(path) for path in (
                log_dirs if log_dirs is not None else _default_log_directories()
            )
        )
        self._log_path: Path | None = None
        self._offset = 0
        self._partial_line = ""
        self._pending_server: dict | None = None
        self._current_server: dict | None = None

    @property
    def current_server(self) -> dict | None:
        return dict(self._current_server) if self._current_server else None

    def reset(self) -> None:
        self._log_path = None
        self._offset = 0
        self._partial_line = ""
        self._pending_server = None
        self._current_server = None

    def _find_latest_player_log(self) -> Path | None:
        candidates = []
        for directory in self.log_dirs:
            try:
                entries = directory.iterdir()
            except OSError:
                continue
            for path in entries:
                if "player" not in path.name.casefold():
                    continue
                if path.suffix.casefold() != ".log":
                    continue
                try:
                    stat = path.stat()
                except OSError:
                    continue
                if not path.is_file():
                    continue
                candidates.append((stat.st_mtime_ns, stat.st_ctime_ns, path))
        if not candidates:
            return None
        return max(candidates, key=lambda item: (item[0], item[1]))[2]

    def poll(self, *, is_running: bool) -> dict | None:
        """Read newly appended log data and return the confirmed current server."""
        if not is_running:
            self.reset()
            return None

        log_path = self._find_latest_player_log()
        if log_path is None:
            self.reset()
            return None

        try:
            size = log_path.stat().st_size
        except OSError:
            return self.current_server

        new_file = log_path != self._log_path or size < self._offset
        if new_file:
            self._log_path = log_path
            self._offset = max(0, size - _MAX_INITIAL_READ_BYTES)
            self._partial_line = ""
            self._pending_server = None
            self._current_server = None

        try:
            with log_path.open("rb") as stream:
                stream.seek(self._offset)
                if new_file and self._offset:
                    # The tail can begin mid-line; discard only that fragment.
                    stream.readline()
                data = stream.read()
                self._offset = stream.tell()
        except OSError:
            return self.current_server

        if not data:
            return self.current_server

        text = self._partial_line + data.decode("utf-8", errors="replace")
        lines = text.splitlines(keepends=True)
        self._partial_line = ""
        if lines and not lines[-1].endswith(("\n", "\r")):
            self._partial_line = lines.pop()

        for line in lines:
            self._consume_line(line)

        return self.current_server

    def _consume_line(self, line: str) -> None:
        if "! Joining game " in line:
            match = _JOIN_LINE.search(line)
            if match:
                place_id = int(match.group("place_id"))
                if place_id > 0:
                    self._pending_server = {
                        "place_id": place_id,
                        "job_id": match.group("job_id").lower(),
                    }
                    # Never keep sharing the previous server through a teleport.
                    self._current_server = None
            return

        if _DISCONNECTED in line:
            self._pending_server = None
            self._current_server = None
            return

        if _TELEPORTING in line:
            self._pending_server = None
            self._current_server = None
            return

        if _LEAVING_GAME in line:
            if self._current_server is None:
                self._pending_server = None
            return

        if _JOIN_CONFIRMED in line and self._pending_server is not None:
            self._current_server = dict(self._pending_server)
            self._pending_server = None
