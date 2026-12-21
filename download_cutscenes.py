#!/usr/bin/env python3
"""
Capture a PNG snapshot at a chosen timestamp from every cutscene URL.

Aura labels beginning with # in all_cutscene_links.txt are ignored.
The script opens each MP4 URL directly in LibreWolf (or another browser),
seeks to 5 seconds by default, and saves a screenshot of the visible video frame.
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
OUTPUT_DIR = BASE_DIR / "cutscene_snapshots"


def read_urls(file_path: Path) -> list[str]:
    """Read unique HTTP(S) URLs, ignoring blank lines and # comments."""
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
    """Extract a safe basename from a Fandom CDN URL."""
    parts = [unquote(part) for part in urlsplit(url).path.split("/") if part]
    mp4_parts = [part for part in parts if part.lower().endswith(".mp4")]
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
    """Create unique PNG destinations, preserving distinct URLs."""
    source_names = [filename_from_url(url) for url in urls]
    counts = Counter(name.casefold() for name in source_names)
    results: list[tuple[str, Path]] = []

    for url, source_name in zip(urls, source_names):
        stem = Path(source_name).stem
        if counts[source_name.casefold()] > 1:
            suffix = hashlib.sha1(url.encode("utf-8")).hexdigest()[:8]
            stem = f"{stem}_{suffix}"
        results.append((url, OUTPUT_DIR / f"{stem}.png"))

    return results


def find_librewolf_binary() -> Path | None:
    """Find a standard Windows LibreWolf installation."""
    found = shutil.which("librewolf") or shutil.which("librewolf.exe")
    if found:
        return Path(found)

    candidates = [
        Path(os.environ.get("PROGRAMFILES", r"C:\Program Files"))
        / "LibreWolf" / "librewolf.exe",
        Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"))
        / "LibreWolf" / "librewolf.exe",
        Path(os.environ.get("LOCALAPPDATA", ""))
        / "Programs" / "LibreWolf" / "librewolf.exe",
        Path(os.environ.get("LOCALAPPDATA", ""))
        / "LibreWolf" / "librewolf.exe",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def create_browser(browser_name: str):
    """Start a visible, controlled browser session."""
    try:
        from selenium import webdriver
    except ImportError as error:
        raise RuntimeError(
            "Selenium is not installed. Run: py -m pip install -r requirements-download.txt"
        ) from error

    choices = (
        ["librewolf", "firefox", "chrome", "edge"]
        if browser_name == "auto"
        else [browser_name]
    )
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

                options.set_preference("media.autoplay.default", 0)
                options.set_preference("browser.download.folderList", 2)
                options.set_preference("browser.download.useDownloadDir", True)
                options.page_load_strategy = "eager"
                driver = webdriver.Firefox(options=options)

            elif choice == "chrome":
                options = webdriver.ChromeOptions()
                options.page_load_strategy = "eager"
                driver = webdriver.Chrome(options=options)

            elif choice == "edge":
                options = webdriver.EdgeOptions()
                options.page_load_strategy = "eager"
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


def open_video_and_seek(driver, url: str, timestamp: float, timeout: int) -> dict:
    """
    Open a direct MP4 URL and wait for its video frame at the requested time.
    The wait loop gives any visible Cloudflare page time to finish normally.
    """
    try:
        driver.get(url)
    except Exception as error:
        # Eager navigation can surface a timeout although the page has loaded.
        try:
            current_url = driver.current_url
        except Exception:
            raise RuntimeError(f"Browser could not open the video URL: {error}") from error
        if urlsplit(current_url).netloc.lower() != urlsplit(url).netloc.lower():
            raise RuntimeError(
                f"Browser ended up at {current_url}, not the requested video URL."
            ) from error

    deadline = time.monotonic() + timeout
    last_status = None
    seek_script = r"""
        const targetTime = arguments[0];
        const finish = arguments[arguments.length - 1];
        const video = document.querySelector("video");

        if (!video) {
            finish({
                ok: false,
                waiting: true,
                reason: "No video element yet",
                title: document.title || "(loading)",
                contentType: document.contentType || ""
            });
            return;
        }

        const waitEvent = (element, eventName, ms) => new Promise((resolve, reject) => {
            const timer = setTimeout(() => {
                cleanup();
                reject(new Error("Timed out waiting for " + eventName));
            }, ms);
            const cleanup = () => {
                clearTimeout(timer);
                element.removeEventListener(eventName, onEvent);
            };
            const onEvent = () => {
                cleanup();
                resolve();
            };
            element.addEventListener(eventName, onEvent, {once: true});
        });

        (async () => {
            try {
                if (video.readyState < 1) {
                    await waitEvent(video, "loadedmetadata", 20000);
                }

                const duration = Number.isFinite(video.duration) ? video.duration : 0;
                if (duration > 0 && duration < targetTime) {
                    throw new Error(
                        "Video is only " + duration.toFixed(2) +
                        " seconds long; it does not reach " + targetTime + " seconds."
                    );
                }

                video.pause();
                video.controls = false;
                video.removeAttribute("controls");

                const target = targetTime;
                if (Math.abs(video.currentTime - target) > 0.04) {
                    const seeked = waitEvent(video, "seeked", 20000);
                    video.currentTime = target;
                    await seeked;
                }

                if (video.readyState < 2) {
                    await waitEvent(video, "loadeddata", 15000);
                }

                await new Promise(resolve => requestAnimationFrame(
                    () => requestAnimationFrame(resolve)
                ));
                video.pause();

                finish({
                    ok: true,
                    currentTime: video.currentTime,
                    duration: duration,
                    width: video.videoWidth,
                    height: video.videoHeight
                });
            } catch (error) {
                finish({
                    ok: false,
                    waiting: false,
                    reason: String(error),
                    title: document.title || "(video)"
                });
            }
        })();
    """

    while time.monotonic() < deadline:
        try:
            result = driver.execute_async_script(seek_script, timestamp)
        except Exception as error:
            result = {
                "ok": False,
                "waiting": True,
                "reason": str(error),
                "title": "Video page is still loading",
            }

        if isinstance(result, dict) and result.get("ok"):
            return result

        reason = (
            result.get("reason", "Waiting for video")
            if isinstance(result, dict)
            else str(result)
        )
        if reason != last_status:
            print(f"  Waiting for video: {reason}")
            last_status = reason

        if isinstance(result, dict) and not result.get("waiting", False):
            raise RuntimeError(reason)

        time.sleep(2)

    raise TimeoutError(
        "Video/Cloudflare page did not become ready before the timeout. "
        "The browser will remain open for inspection."
    )


def capture_video_element(driver, destination: Path) -> tuple[int, int]:
    """Screenshot just the rendered video element, without browser chrome."""
    video = driver.find_element("css selector", "video")
    driver.execute_script(
        """
        arguments[0].pause();
        arguments[0].controls = false;
        arguments[0].removeAttribute("controls");
        arguments[0].style.objectFit = "contain";
        """,
        video,
    )

    # WebDriver takes a screenshot of the element's rendered pixels. This does
    # not read the cross-origin video through canvas, so CORS canvas restrictions
    # do not prevent the snapshot.
    png_data = video.screenshot_as_png
    if not png_data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise RuntimeError("Browser did not return a valid PNG screenshot.")

    destination.write_bytes(png_data)

    try:
        dimensions = driver.execute_script(
            "return [arguments[0].videoWidth, arguments[0].videoHeight];",
            video,
        )
        return int(dimensions[0]), int(dimensions[1])
    except Exception:
        return 0, 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Capture a PNG screenshot from each cutscene video."
    )
    parser.add_argument(
        "--browser",
        choices=("auto", "librewolf", "firefox", "chrome", "edge"),
        default="auto",
        help="Browser to open (default: try LibreWolf first).",
    )
    parser.add_argument(
        "--timestamp",
        type=float,
        default=5.0,
        help="Video timestamp to capture in seconds (default: 5.0).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="Maximum seconds to wait for each video/Cloudflare check (default: 300).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace snapshots that already exist.",
    )
    parser.add_argument(
        "--keep-open",
        action="store_true",
        help="Keep the browser open after successful snapshots until Enter is pressed.",
    )
    args = parser.parse_args()

    if args.timestamp < 0 or args.timestamp > 3600:
        parser.error("--timestamp must be between 0 and 3600 seconds.")
    if args.timeout < 30 or args.timeout > 3600:
        parser.error("--timeout must be between 30 and 3600 seconds.")

    try:
        urls = read_urls(LINKS_FILE)
    except (OSError, UnicodeError) as error:
        print(f"[ERROR] {error}")
        return 1

    if not urls:
        print("[ERROR] No video URLs were found.")
        return 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    snapshots = build_destinations(urls)

    pending: list[tuple[str, Path]] = []
    already_have = 0
    for url, destination in snapshots:
        if destination.is_file() and destination.stat().st_size > 0 and not args.force:
            already_have += 1
        else:
            pending.append((url, destination))

    print(f"Found {len(urls)} unique cutscene links.")
    print(f"Snapshot time: {args.timestamp:.2f} seconds")
    print(f"Already captured: {already_have}")
    print(f"Remaining: {len(pending)}")
    print(f"Saving PNG snapshots to: {OUTPUT_DIR}")

    if not pending:
        print("All snapshots already exist.")
        return 0

    driver = None
    captured = 0
    failed = 0
    keep_browser_open = False

    try:
        print("\nOpening browser...")
        driver, selected_browser = create_browser(args.browser)
        print(f"Browser opened: {selected_browser}")
        print("Opening each MP4 directly and capturing its 5-second frame...\n")

        for index, (url, destination) in enumerate(pending, start=1):
            try:
                info = open_video_and_seek(driver, url, args.timestamp, args.timeout)
                width, height = capture_video_element(driver, destination)
                captured += 1
                print(
                    f"[{index}/{len(pending)}] SNAPSHOT  {destination.name} "
                    f"at {info['currentTime']:.2f}s ({width}x{height})"
                )
            except Exception as error:
                failed += 1
                keep_browser_open = True
                print(f"[{index}/{len(pending)}] FAILED    {destination.name}: {error}")
                # Leave the failed URL on screen for diagnosis, but continue
                # through the remaining entries.
                continue

    except Exception as error:
        keep_browser_open = True
        print(f"[ERROR] {error}")
        return 1

    finally:
        if driver is not None:
            if args.keep_open or keep_browser_open:
                print("\nBrowser left open for inspection. Press Enter here to close it...")
                try:
                    input()
                except EOFError:
                    print("No interactive terminal detected; closing browser.")
            else:
                print("\nSnapshots complete. Closing browser in 5 seconds...")
                time.sleep(5)

            try:
                driver.quit()
            except Exception:
                pass

    print("\nFinished.")
    print(f"Captured: {captured} | Already existed: {already_have} | Failed: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
