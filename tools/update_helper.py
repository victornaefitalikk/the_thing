"""Wait for Jane to exit, install a staged GitHub update, and relaunch it."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.auto_updater import install_update


def wait_for_process(process_id: int) -> None:
    if os.name == "nt":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        kernel32.WaitForSingleObject.restype = ctypes.c_ulong
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle.restype = ctypes.c_int

        handle = kernel32.OpenProcess(0x00100000, False, int(process_id))
        if handle:
            try:
                kernel32.WaitForSingleObject(handle, 0xFFFFFFFF)
            finally:
                kernel32.CloseHandle(handle)
            return

    while True:
        try:
            os.kill(process_id, 0)
        except OSError:
            return
        time.sleep(0.4)


def show_message(message: str, title: str = "Jane updater") -> None:
    if os.name == "nt":
        ctypes.windll.user32.MessageBoxW(None, message, title, 0x10)
    else:
        print(f"{title}: {message}", file=sys.stderr)


def relaunch(arguments: list[str]) -> None:
    command = [sys.executable, str(ROOT / "main.py"), *arguments]
    flags = 0
    if os.name == "nt":
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        flags |= getattr(subprocess, "DETACHED_PROCESS", 0)
    subprocess.Popen(
        command,
        cwd=str(ROOT),
        close_fds=True,
        creationflags=flags,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent-pid", type=int, required=True)
    parser.add_argument("--target-sha", required=True)
    parser.add_argument("--restart-args", default="[]")
    args = parser.parse_args()

    try:
        restart_args = json.loads(args.restart_args)
        if not isinstance(restart_args, list) or not all(
            isinstance(item, str) for item in restart_args
        ):
            restart_args = []
    except (TypeError, ValueError):
        restart_args = []

    wait_for_process(args.parent_pid)
    try:
        message = install_update(ROOT, args.target_sha)
    except Exception as exc:
        show_message(
            f"Jane could not finish the update. Your local aura library was kept.\n\n{exc}",
            "Jane update failed",
        )
        try:
            relaunch(restart_args)
        except OSError as launch_error:
            show_message(f"Jane could not restart automatically: {launch_error}")
        return 1

    try:
        relaunch(restart_args)
    except OSError as exc:
        show_message(
            f"{message}\n\nJane was updated, but could not reopen automatically: {exc}",
            "Jane updated",
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
