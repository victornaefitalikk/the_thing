"""Git-based updater for Jane's source-checkout installation.

The updater checks GitHub without downloading repository objects, estimates the
changed-file transfer size through the authenticated GitHub API, and applies
updates only after the running app has exited.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit


REPOSITORY_OWNER = "victornaefitalikk"
REPOSITORY_NAME = "the_thing"
UPDATE_BRANCH = "main"
REPOSITORY_SLUG = f"{REPOSITORY_OWNER}/{REPOSITORY_NAME}"
GITHUB_API = "https://api.github.com"


class UpdateError(RuntimeError):
    """An update cannot safely be checked or installed."""


def _run_git(
    repo_path: str | Path,
    *arguments: str,
    timeout: int = 30,
    check: bool = True,
) -> subprocess.CompletedProcess:
    try:
        result = subprocess.run(
            ["git", *arguments],
            cwd=str(repo_path),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise UpdateError(
            "Git was not found. Install Git for Windows, then reopen Jane."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise UpdateError("GitHub did not respond before the update check timed out.") from exc

    if check and result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise UpdateError(detail or f"Git command failed: {' '.join(arguments)}")
    return result


def _is_expected_remote(remote_url: str) -> bool:
    value = remote_url.strip()
    value = re.sub(r"\.git$", "", value, flags=re.IGNORECASE)
    patterns = (
        rf"^https?://(?:[^/@]+@)?github\.com/{re.escape(REPOSITORY_SLUG)}$",
        rf"^ssh://git@github\.com/{re.escape(REPOSITORY_SLUG)}$",
        rf"^git@github\.com:{re.escape(REPOSITORY_SLUG)}$",
    )
    return any(re.match(pattern, value, flags=re.IGNORECASE) for pattern in patterns)


def _is_local_library_path(path: str) -> bool:
    normalized = path.replace("\\", "/").strip().strip('"')
    return normalized == "assets/aura_library" or normalized.startswith(
        "assets/aura_library/"
    )


def _is_generated_local_path(path: str) -> bool:
    normalized = path.replace(chr(92), "/").strip().strip("'")
    parts = normalized.split("/")
    return (
        "__pycache__" in parts
        or ".pytest_cache" in parts
        or ".venv" in parts
        or "venv" in parts
        or ".jane_update" in parts
        or normalized.endswith((".pyc", ".pyo", ".log"))
    )


def _ensure_safe_checkout(repo_path: Path) -> tuple[str, str]:
    root_result = _run_git(repo_path, "rev-parse", "--show-toplevel")
    root = Path(root_result.stdout.strip()).resolve()
    if root != repo_path.resolve():
        raise UpdateError("Jane must be run from the root of its Git checkout.")

    branch = _run_git(repo_path, "branch", "--show-current").stdout.strip()
    if branch != UPDATE_BRANCH:
        raise UpdateError(
            f"Automatic updates require the '{UPDATE_BRANCH}' branch. "
            f"Jane is currently on '{branch or 'a detached commit'}'."
        )

    remote = _run_git(repo_path, "remote", "get-url", "origin").stdout.strip()
    if not _is_expected_remote(remote):
        raise UpdateError(
            "The Git origin is not the expected Jane repository. "
            "No files were changed."
        )

    status = _run_git(
        repo_path, "status", "--porcelain", "--untracked-files=all"
    ).stdout
    edited_files = []
    for line in status.splitlines():
        if len(line) < 4:
            continue
        changed_path = line[3:].split(" -> ")[-1]
        if (
            not _is_local_library_path(changed_path)
            and not _is_generated_local_path(changed_path)
        ):
            edited_files.append(changed_path)

    if edited_files:
        examples = ", ".join(edited_files[:3])
        raise UpdateError(
            "Jane found locally edited project files and will not overwrite them. "
            f"Commit or back up these changes first: {examples}"
        )

    local_sha = _run_git(repo_path, "rev-parse", "HEAD").stdout.strip()
    if not re.fullmatch(r"[0-9a-f]{40}", local_sha):
        raise UpdateError("Jane could not read the current Git version.")
    return local_sha, remote


def _get_existing_github_token(repo_path: Path) -> str | None:
    """Read an already-authenticated GitHub token without opening a login flow."""
    gh = shutil.which("gh")
    if gh:
        try:
            result = subprocess.run(
                [gh, "auth", "token", "--hostname", "github.com"],
                cwd=str(repo_path),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
                check=False,
            )
            token = result.stdout.strip()
            if result.returncode == 0 and token:
                return token
        except (OSError, subprocess.TimeoutExpired):
            pass

    helper = _run_git(
        repo_path, "config", "--get", "credential.helper", check=False
    )
    if helper.returncode != 0 or not helper.stdout.strip():
        return None

    environment = os.environ.copy()
    environment["GIT_TERMINAL_PROMPT"] = "0"
    environment["GCM_INTERACTIVE"] = "Never"
    environment["GCM_GUI_PROMPT"] = "0"
    credential_input = (
        "protocol=https\n"
        "host=github.com\n"
        f"path={REPOSITORY_SLUG}.git\n\n"
    )
    try:
        result = subprocess.run(
            ["git", "credential", "fill"],
            cwd=str(repo_path),
            input=credential_input,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
            env=environment,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None

    credentials = {}
    for line in result.stdout.splitlines():
        key, separator, value = line.partition("=")
        if separator:
            credentials[key.strip()] = value.strip()
    return credentials.get("password") or credentials.get("oauth_token")


def _github_json(endpoint: str, token: str) -> dict:
    request = urllib.request.Request(
        f"{GITHUB_API}{endpoint}",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "Jane-Desktop-Updater",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=12) as response:
            import json
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403, 404):
            raise UpdateError(
                "Jane could not read the private GitHub update information. "
                "Check that Git is signed in to the account with repository access."
            ) from exc
        raise UpdateError(f"GitHub update information returned HTTP {exc.code}.") from exc
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        raise UpdateError(f"Could not read update information from GitHub: {exc}") from exc
    if not isinstance(payload, dict):
        raise UpdateError("GitHub returned an unexpected update response.")
    return payload


def _estimate_transfer_bytes(changed_files: list[dict], tree_entries: list[dict]) -> int | None:
    """Estimate Git's incoming data from patches and full sizes for binary files."""
    sizes = {
        item.get("path"): int(item.get("size", 0))
        for item in tree_entries
        if item.get("type") == "blob" and isinstance(item.get("path"), str)
    }
    total = 0
    for changed in changed_files:
        status = changed.get("status")
        if status == "removed":
            continue
        path = changed.get("filename")
        if not isinstance(path, str):
            return None

        patch = changed.get("patch")
        if isinstance(patch, str):
            changed_size = len(patch.encode("utf-8"))
            if status == "added":
                changed_size = max(changed_size, sizes.get(path, 0))
        else:
            changed_size = sizes.get(path, 0)
            if changed_size <= 0:
                return None
        total += changed_size

    # Include a small allowance for Git protocol and object metadata.
    return total + 24 * 1024


def format_data_size(size_bytes: int | None) -> str:
    if size_bytes is None:
        return "Unavailable"
    return f"{max(0, size_bytes) / (1024 * 1024):.2f} MB"


def check_for_update(repo_path: str | Path) -> dict:
    """Check main on GitHub without fetching or downloading repository files."""
    root = Path(repo_path).resolve()
    local_sha, _remote = _ensure_safe_checkout(root)

    remote_result = _run_git(
        root, "ls-remote", "origin", f"refs/heads/{UPDATE_BRANCH}", timeout=20
    )
    remote_line = next(
        (line for line in remote_result.stdout.splitlines() if line.strip()), ""
    )
    remote_sha = remote_line.split()[0] if remote_line else ""
    if not re.fullmatch(r"[0-9a-f]{40}", remote_sha):
        raise UpdateError("GitHub did not return the latest Jane version.")

    if remote_sha == local_sha:
        return {
            "available": False,
            "local_sha": local_sha,
            "remote_sha": remote_sha,
            "estimated_bytes": 0,
            "commit_messages": [],
        }

    token = _get_existing_github_token(root)
    if not token:
        return {
            "available": True,
            "local_sha": local_sha,
            "remote_sha": remote_sha,
            "estimated_bytes": None,
            "commit_messages": [],
        }

    try:
        compare = _github_json(
            f"/repos/{REPOSITORY_SLUG}/compare/{local_sha}...{remote_sha}", token
        )
    except UpdateError:
        # Git may be authenticated over SSH, or the stored API token may have
        # narrower permissions. Keep update detection working; only the size
        # preview becomes unavailable.
        return {
            "available": True,
            "local_sha": local_sha,
            "remote_sha": remote_sha,
            "estimated_bytes": None,
            "commit_messages": [],
        }

    if compare.get("status") != "ahead" or int(compare.get("ahead_by", 0)) <= 0:
        raise UpdateError(
            "The local Jane checkout and GitHub have diverged. "
            "Automatic updating was stopped to avoid overwriting work."
        )

    changed_files = compare.get("files")
    if not isinstance(changed_files, list) or len(changed_files) >= 300:
        estimate = None
    else:
        try:
            tree = _github_json(
                f"/repos/{REPOSITORY_SLUG}/git/trees/{remote_sha}?recursive=1", token
            )
            if tree.get("truncated"):
                estimate = None
            else:
                estimate = _estimate_transfer_bytes(
                    changed_files, tree.get("tree", [])
                )
        except UpdateError:
            estimate = None

    commit_messages = []
    for commit in compare.get("commits", [])[:4]:
        message = commit.get("commit", {}).get("message", "")
        if message:
            commit_messages.append(message.splitlines()[0][:110])

    return {
        "available": True,
        "local_sha": local_sha,
        "remote_sha": remote_sha,
        "estimated_bytes": estimate,
        "commit_messages": commit_messages,
        "ahead_by": int(compare.get("ahead_by", 0)),
    }


def install_update(repo_path: str | Path, expected_sha: str) -> str:
    """Fast-forward to the reviewed commit while preserving the local aura library."""
    root = Path(repo_path).resolve()
    _local_sha, _remote = _ensure_safe_checkout(root)
    if not re.fullmatch(r"[0-9a-f]{40}", expected_sha):
        raise UpdateError("The update version is invalid.")

    library_path = root / "assets" / "aura_library"
    backup_root = Path(
        tempfile.mkdtemp(prefix=".jane-update-", dir=str(root.parent))
    )
    backup_library = backup_root / "aura_library"
    library_moved = False

    try:
        if library_path.exists():
            shutil.move(str(library_path), str(backup_library))
            library_moved = True

        _run_git(root, "fetch", "--no-tags", "origin", UPDATE_BRANCH, timeout=180)
        fetched_sha = _run_git(root, "rev-parse", "FETCH_HEAD").stdout.strip()
        if fetched_sha != expected_sha:
            raise UpdateError(
                "GitHub changed again while Jane was preparing the update. "
                "Nothing was installed; check for updates again."
            )

        ancestry = _run_git(
            root, "merge-base", "--is-ancestor", "HEAD", "FETCH_HEAD",
            check=False,
        )
        if ancestry.returncode != 0:
            raise UpdateError(
                "This update is not a safe fast-forward. No project files were replaced."
            )

        # The library directory is safely backed up outside the checkout, so a
        # hard reset is safe here and cannot be blocked by the temporarily moved
        # tracked library files. An ancestry check above restricts it to a fast-forward.
        _run_git(root, "reset", "--hard", "FETCH_HEAD", timeout=120)

        if library_moved:
            if library_path.exists():
                shutil.rmtree(library_path)
            library_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(backup_library), str(library_path))
            library_moved = False

        shutil.rmtree(backup_root, ignore_errors=True)
        return f"Updated Jane to {expected_sha[:7]}. Your local aura library was preserved."
    except Exception:
        if library_moved and backup_library.exists():
            if library_path.exists():
                shutil.rmtree(library_path, ignore_errors=True)
            library_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(backup_library), str(library_path))
            library_moved = False
        shutil.rmtree(backup_root, ignore_errors=True)
        raise
