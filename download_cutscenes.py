#!/usr/bin/env python3
"""
Download cutscene MP4s directly through LibreWolf or another browser.

Aura labels beginning with # in all_cutscene_links.txt are ignored.
The browser opens each MP4 CDN URL directly, waits for any visible Cloudflare
verification to finish, then saves the video from that same browser tab.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlsplit


BASE_DIR = Path(__file__).resolve().parent
LINKS_FILE = BASE_DIR / "all_cutscene_links.txt"
OUTPUT_DIR = BASE_DIR / "cutscene_downloads"


def read_urls(file_path: Path) -> list[str]:
    """Read unique HTTP(S) URLs, skipping blank lines and # comments."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Link file not found: {file_path}")

    urls: list[str] = []
    seen: set[str] = set()

    with file_path.open("r", encoding="utf-8-sig") as file:
        for line_number, raw_line in enumerate(file, start=1):
            line = raw_line.strip()

            if not line or line.startswith("#"):
                continue

            if not line.lower().startswith(("http://", "https://")):
                print(f"[WARN] Ignoring non-URL line {line_number}: {line}")
                continue

            if line not in seen:
                seen.add(line)
                urls.append(line)

    return urls


def filename_from_url(url: str) -> str:
    """Extract a safe MP4 filename from a Fandom CDN URL."""
    path_parts = [
        unquote(part)
        for part in urlsplit(url).path.split("/")
        if part
    ]
    mp4_parts = [part for part in path_parts if part.lower().endswith(".mp4")]
    filename = mp4_parts[-1] if mp4_parts else "cutscene.mp4"

    filename = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", filename)
    filename = filename.strip(" .") or "cutscene.mp4"
    if not filename.lower().endswith(".mp4"):
        filename += ".mp4"

    stem = filename.rsplit(".", 1)[0].upper()
    reserved = {"CON", "PRN", "AUX", "NUL"} | {
        f"COM{i}" for i in range(1, 10)
    } | {f"LPT{i}" for i in range(1, 10)}
    if stem in reserved:
        filename = f"_{filename}"

    return filename


def build_destinations(urls: list[str]) -> list[tuple[str, Path]]:
    """Avoid overwriting different URLs that happen to share a filename."""
    names = [filename_from_url(url) for url in urls]
    counts = Counter(name.casefold() for name in names)
    result: list[tuple[str, Path]] = []

    for url, name in zip(urls, names):
        if counts[name.casefold()] > 1:
            suffix = hashlib.sha1(url.encode("utf-8")).hexdigest()[:8]
            name = f"{name[:-4]}_{suffix}.mp4"
        result.append((url, OUTPUT_DIR / name))

    return result


def find_librewolf_binary() -> Path | None:
    """Find a standard Windows LibreWolf installation."""
    found = shutil.which("librewolf") or shutil.which("librewolf.exe")
    if found:
        return Path(found)

    candidates = [
        Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")) / "LibreWolf" / "librewolf.exe",
        Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")) / "LibreWolf" / "librewolf.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "LibreWolf" / "librewolf.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "LibreWolf" / "librewolf.exe",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def create_browser(browser_name: str, download_dir: Path):
    """Start LibreWolf first when available, with automatic downloads enabled."""
    try:
        from selenium import webdriver
    except ImportError as error:
        raise RuntimeError(
            "Selenium is not installed. Run: py -m pip install -r requirements-download.txt"
        ) from error

    choices = ["librewolf", "firefox", "chrome", "edge"] if browser_name == "auto" else [browser_name]
    errors: list[str] = []

    for choice in choices:
        try:
            if choice in ("librewolf", "firefox"):
                options = webdriver.FirefoxOptions()
                if choice == "librewolf":
                    binary = find_librewolf_binary()
                    if binary is None:
                        raise FileNotFoundError(
                            "LibreWolf was not found in a standard Windows install location."
                        )
                    options.binary_location = str(binary)

                options.set_preference("browser.download.folderList", 2)
                options.set_preference("browser.download.dir", str(download_dir))
                options.set_preference("browser.download.useDownloadDir", True)
                options.set_preference("browser.download.manager.showWhenStarting", False)
                options.set_preference("browser.download.alwaysOpenPanel", False)
                options.set_preference("browser.helperApps.alwaysAsk.force", False)
                options.set_preference(
                    "browser.helperApps.neverAsk.saveToDisk",
                    "video/mp4,application/mp4,application/octet-stream,binary/octet-stream",
                )
                options.set_preference("media.autoplay.default", 0)
                options.page_load_strategy = "eager"
                driver = webdriver.Firefox(options=options)

            elif choice == "chrome":
                options = webdriver.ChromeOptions()
                options.page_load_strategy = "eager"
                options.add_experimental_option(
                    "prefs",
                    {
                        "download.default_directory": str(download_dir),
                        "download.prompt_for_download": False,
                        "download.directory_upgrade": True,
                        "safebrowsing.enabled": True,
                    },
                )
                options.add_argument("--disable-popup-blocking")
                driver = webdriver.Chrome(options=options)

            elif choice == "edge":
                options = webdriver.EdgeOptions()
                options.page_load_strategy = "eager"
                options.add_experimental_option(
                    "prefs",
                    {
                        "download.default_directory": str(download_dir),
                        "download.prompt_for_download": False,
                        "download.directory_upgrade": True,
                        "safebrowsing.enabled": True,
                    },
                )
                options.add_argument("--disable-popup-blocking")
                driver = webdriver.Edge(options=options)

            else:
                raise ValueError(f"Unsupported browser: {choice}")

            driver.set_page_load_timeout(90)
            return driver, choice

        except Exception as error:
            errors.append(f"{choice}: {error}")

    details = "\n".join(f"  - {item}" for item in errors)
    raise RuntimeError(
        "Could not start a supported browser. Install LibreWolf, Firefox, Chrome, or Edge.\n"
        f"{details}"
    )


def wait_for_cloudflare(driver, timeout: int) -> None:
    """Wait for the direct MP4 tab to clear Cloudflare and expose its video."""
    check_page = r"""
        const title = (document.title || "").toLowerCase();
        const body = (document.body?.innerText || "").toLowerCase().slice(0, 6000);
        const selector = [
            "#challenge-form",
            "#cf-challenge-running",
            "#cf-challenge-stage",
            ".cf-browser-verification",
            "iframe[src*='challenges.cloudflare.com']",
            "input[name='cf-turnstile-response']"
        ].join(",");
        const phrases = [
            "just a moment",
            "checking your browser",
            "verify you are human",
            "performing security verification",
            "please wait while we verify",
            "checking if the site connection is secure"
        ];
        const challenge = Boolean(document.querySelector(selector)) ||
            phrases.some((phrase) => title.includes(phrase) || body.includes(phrase));
        const video = document.querySelector("video");
        return {
            ready: document.readyState,
            challenge,
            title: document.title || "(video tab)",
            contentType: document.contentType || "",
            hasVideo: Boolean(video),
            url: location.href
        };
    """

    deadline = time.monotonic() + timeout
    stable_checks = 0
    last_message = None
    print(
        f"Waiting up to {timeout} seconds for this MP4 page to load. "
        "Complete any Cloudflare verification shown in LibreWolf."
    )

    while time.monotonic() < deadline:
        try:
            status = driver.execute_script(check_page)
        except Exception as error:
            status = {
                "ready": "loading",
                "challenge": True,
                "title": f"Browser is still loading: {error}",
                "contentType": "",
                "hasVideo": False,
                "url": ""
            }

        is_video = (
            isinstance(status, dict)
            and (
                status.get("hasVideo")
                or str(status.get("contentType", "")).lower().startswith("video/")
            )
        )
        ready = (
            isinstance(status, dict)
            and status.get("ready") in ("interactive", "complete")
            and not status.get("challenge")
            and is_video
        )

        if ready:
            stable_checks += 1
            if stable_checks >= 2:
                print(f"MP4 opened: {status.get('url')}")
                return
        else:
            stable_checks = 0
            if isinstance(status, dict):
                if status.get("challenge"):
                    message = "Cloudflare verification is still displayed."
                elif not is_video:
                    message = (
                        f"Waiting for video player/page ({status.get('title')}). "
                        "Complete any verification shown in the browser."
                    )
                else:
                    message = "Waiting for the video page to finish loading."
            else:
                message = "Waiting for video page..."
            if message != last_message:
                print(message)
                last_message = message

        time.sleep(2)

    raise TimeoutError(
        "The direct MP4 page did not become ready in time. "
        "The browser will stay open so you can inspect the page or complete verification."
    )


def wait_for_download(destination: Path, timeout: int) -> int:
    """Wait until the browser has finished writing a non-empty download."""
    deadline = time.monotonic() + timeout
    last_size = -1
    stable_checks = 0

    while time.monotonic() < deadline:
        partials = (
            list(OUTPUT_DIR.glob(destination.name + "*.part"))
            + list(OUTPUT_DIR.glob(destination.name + "*.crdownload"))
            + list(OUTPUT_DIR.glob(destination.name + "*.tmp"))
        )

        if destination.is_file() and not partials:
            try:
                current_size = destination.stat().st_size
            except OSError:
                current_size = 0

            if current_size > 0 and current_size == last_size:
                stable_checks += 1
                if stable_checks >= 3:
                    return current_size
            else:
                stable_checks = 0
                last_size = current_size

        time.sleep(1)

    raise TimeoutError(f"Timed out waiting for {destination.name}")


def browser_download(
    driver,
    url: str,
    destination: Path,
    timeout: int,
    cloudflare_timeout: int,
) -> int:
    """
    Open the actual MP4 URL in the browser, then save it from that same
    browser-origin tab. This avoids the unrelated Wiki homepage and CORS issue.
    """
    try:
        driver.get(url)
    except Exception as error:
        # Eager navigation can report a timeout even after the browser reached
        # the video page. Continue only if it reached the requested CDN host.
        try:
            current_url = driver.current_url
        except Exception:
            raise RuntimeError(f"Browser could not open the MP4 URL: {error}") from error
        expected = urlsplit(url)
        actual = urlsplit(current_url)
        if actual.netloc.lower() != expected.netloc.lower():
            raise RuntimeError(
                f"Browser navigated to {current_url}, not the requested CDN URL."
            ) from error

    wait_for_cloudflare(driver, cloudflare_timeout)

    script = r"""
        const filename = arguments[0];
        const finish = arguments[arguments.length - 1];
        const video = document.querySelector("video");
        const source = (video && video.currentSrc) || location.href;

        fetch(source, {
            method: "GET",
            credentials: "same-origin",
            cache: "no-store"
        }).then(async (response) => {
            if (!response.ok) {
                throw new Error("HTTP " + response.status + " " + response.statusText);
            }

            const blob = await response.blob();
            if (!blob.size) {
                throw new Error("The browser returned an empty video.");
            }

            const type = (blob.type || "").toLowerCase();
            if (type.includes("text/html") || type.includes("application/json")) {
                throw new Error("The response was an HTML/JSON error page, not an MP4.");
            }

            const objectUrl = URL.createObjectURL(blob);
            const link = document.createElement("a");
            link.href = objectUrl;
            link.download = filename;
            link.style.display = "none";
            document.body.appendChild(link);
            link.click();
            link.remove();

            setTimeout(() => URL.revokeObjectURL(objectUrl), 120000);
            finish({ok: true, size: blob.size, contentType: blob.type || "unknown"});
        }).catch((error) => {
            finish({ok: false, error: String(error)});
        });
    """

    driver.set_script_timeout(timeout)
    result = driver.execute_async_script(script, destination.name)
    if not isinstance(result, dict) or not result.get("ok"):
        message = (
            result.get("error", "Unknown browser save error")
            if isinstance(result, dict)
            else str(result)
        )
        raise RuntimeError(message)

    reported_size = int(result.get("size", 0))
    actual_size = wait_for_download(destination, timeout)

    with destination.open("rb") as saved_file:
        header = saved_file.read(16)
    if len(header) < 8 or b"ftyp" not in header[:12]:
        destination.unlink(missing_ok=True)
        raise RuntimeError("The saved response did not have an MP4 file signature.")

    if reported_size and actual_size != reported_size:
        raise RuntimeError(
            f"File size mismatch for {destination.name}: "
            f"browser received {reported_size} bytes, saved {actual_size} bytes."
        )

    return actual_size


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download cutscenes through LibreWolf, Firefox, Chrome, or Edge."
    )
    parser.add_argument(
        "--browser",
        choices=("auto", "librewolf", "firefox", "chrome", "edge"),
        default="auto",
        help="Browser to open (default: try LibreWolf, then Firefox, Chrome, and Edge).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="Maximum seconds to wait for each video (default: 300).",
    )
    parser.add_argument(
        "--cloudflare-timeout",
        type=int,
        default=300,
        help="Maximum seconds to wait for a direct MP4 page/Cloudflare verification (default: 300).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Download again even when the file already exists.",
    )
    parser.add_argument(
        "--keep-open",
        action="store_true",
        help="Keep the browser open after successful downloads until you press Enter.",
    )
    args = parser.parse_args()

    if args.timeout < 30 or args.timeout > 3600:
        parser.error("--timeout must be between 30 and 3600 seconds.")
    if args.cloudflare_timeout < 30 or args.cloudflare_timeout > 1800:
        parser.error("--cloudflare-timeout must be between 30 and 1800 seconds.")

    try:
        urls = read_urls(LINKS_FILE)
    except (OSError, UnicodeError) as error:
        print(f"[ERROR] {error}")
        return 1

    if not urls:
        print("[ERROR] No downloadable URLs were found.")
        return 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    downloads = build_destinations(urls)

    pending: list[tuple[str, Path]] = []
    already_have = 0
    for url, destination in downloads:
        if destination.is_file() and destination.stat().st_size > 0 and not args.force:
            already_have += 1
        else:
            if args.force and destination.exists():
                try:
                    destination.unlink()
                except OSError as error:
                    print(f"[WARN] Could not remove old {destination.name}: {error}")
                    already_have += 1
                    continue
            pending.append((url, destination))

    print(f"Found {len(urls)} unique cutscene links.")
    print(f"Already downloaded: {already_have}")
    print(f"Remaining: {len(pending)}")
    print(f"Saving to: {OUTPUT_DIR}")

    if not pending:
        print("Everything is already downloaded.")
        return 0

    driver = None
    downloaded = 0
    failed = 0
    waiting_for_cloudflare = False

    try:
        print("\nOpening your browser...")
        driver, selected_browser = create_browser(args.browser, OUTPUT_DIR)
        print(f"Browser opened: {selected_browser}")
        print("Starting direct MP4 downloads in the browser...\n")

        for index, (url, destination) in enumerate(pending, start=1):
            waiting_for_cloudflare = True
            try:
                size = browser_download(
                    driver,
                    url,
                    destination,
                    args.timeout,
                    args.cloudflare_timeout,
                )
                waiting_for_cloudflare = False
                downloaded += 1
                print(
                    f"[{index}/{len(pending)}] DOWNLOADED  "
                    f"{destination.name} ({size / 1024 / 1024:.1f} MB)"
                )
            except Exception as error:
                waiting_for_cloudflare = False
                failed += 1
                print(f"[{index}/{len(pending)}] FAILED      {destination.name}: {error}")

    except Exception as error:
        print(f"[ERROR] {error}")
        return 1

    finally:
        if driver is not None:
            # If any request failed, leave the browser visible so the user can
            # inspect the page/error instead of having it disappear immediately.
            if args.keep_open or failed or waiting_for_cloudflare:
                print("\nThe browser is being kept open so you can inspect it.")
                print("Press Enter here when you are ready to close it...")
                try:
                    input()
                except EOFError:
                    print("No interactive terminal detected; closing the browser.")
            else:
                print("\nAll downloads were confirmed. Closing the browser in 5 seconds...")
                time.sleep(5)

            try:
                driver.quit()
            except Exception:
                pass

    print("\nFinished.")
    print(
        f"Downloaded: {downloaded} | Already existed: {already_have} | "
        f"Failed: {failed}"
    )
    if failed:
        print(
            "Some videos were blocked or could not be saved. "
            "The error beside each file shows what the browser reported."
        )

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
