#!/usr/bin/env python3
"""
Scan cutscene videos for the Sol's RNG star and save only star-containing frames.

The aura labels beginning with # in all_cutscene_links.txt are ignored.
The script opens each MP4 directly in LibreWolf (or another browser), samples
the full video timeline, runs Jane's existing star-shape detector, and saves
the highest-scoring frame only when a star is detected.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlsplit

import cv2
import numpy as np

try:
    from tools.star_detection import detect_star
except ImportError as error:
    raise RuntimeError(
        "Could not import tools.star_detection. Run this script from the "
        "root of the the_thing repository and make sure tools/star_detection.py exists."
    ) from error


BASE_DIR = Path(__file__).resolve().parent
LINKS_FILE = BASE_DIR / "all_cutscene_links.txt"
OUTPUT_DIR = BASE_DIR / "cutscene_snapshots"
REPORT_FILE = OUTPUT_DIR / "star_scan_results.jsonl"

DEFAULT_START_SECONDS = 0.0
DEFAULT_SAMPLE_INTERVAL = 0.50
DEFAULT_MIN_SCORE = 0.48
DETECTION_MAX_SIDE = 960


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
    """Create unique PNG names so different URLs never overwrite one another."""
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


def load_completed_report() -> dict[str, dict]:
    """Read previous results so no-star videos are not repeatedly rescanned."""
    completed: dict[str, dict] = {}
    if not REPORT_FILE.is_file():
        return completed

    try:
        with REPORT_FILE.open("r", encoding="utf-8") as file:
            for line in file:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(item, dict) and item.get("file"):
                    completed[str(item["file"])] = item
    except OSError as error:
        print(f"[WARN] Could not read previous scan report: {error}")
    return completed


def append_report(item: dict) -> None:
    """Append and flush one result, preserving progress if the run is interrupted."""
    with REPORT_FILE.open("a", encoding="utf-8") as file:
        file.write(json.dumps(item, ensure_ascii=False) + "\n")
        file.flush()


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
    """Start a visible controlled browser session, preferring LibreWolf."""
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


def wait_for_video(driver, url: str, timeout: int) -> tuple[object, float]:
    """Wait for the direct MP4 page and its HTML video element to be ready."""
    try:
        driver.get(url)
    except Exception as error:
        try:
            current_url = driver.current_url
        except Exception:
            raise RuntimeError(f"Browser could not open the video URL: {error}") from error
        if urlsplit(current_url).netloc.lower() != urlsplit(url).netloc.lower():
            raise RuntimeError(
                f"Browser navigated to {current_url}, not the requested video URL."
            ) from error

    check_script = r"""
        const title = (document.title || "").toLowerCase();
        const body = (document.body?.innerText || "").toLowerCase().slice(0, 5000);
        const challengePhrases = [
            "just a moment",
            "checking your browser",
            "verify you are human",
            "performing security verification",
            "please wait while we verify"
        ];
        const challenge = challengePhrases.some((phrase) =>
            title.includes(phrase) || body.includes(phrase)
        );
        const video = document.querySelector("video");
        return {
            ready: document.readyState,
            challenge,
            hasVideo: Boolean(video),
            duration: video && Number.isFinite(video.duration) ? video.duration : 0,
            readyState: video ? video.readyState : 0,
            title: document.title || "(loading video)"
        };
    """

    deadline = time.monotonic() + timeout
    last_message = None
    while time.monotonic() < deadline:
        try:
            state = driver.execute_script(check_script)
        except Exception as error:
            state = {"challenge": True, "hasVideo": False, "title": str(error)}

        if (
            isinstance(state, dict)
            and state.get("hasVideo")
            and float(state.get("duration") or 0) > 0
            and int(state.get("readyState") or 0) >= 1
        ):
            video = driver.find_element("css selector", "video")
            return video, float(state["duration"])

        if isinstance(state, dict):
            if state.get("challenge"):
                message = "Cloudflare verification is still in progress; complete it in the browser."
            elif not state.get("hasVideo"):
                message = f"Waiting for the MP4 player ({state.get('title', 'loading')})."
            else:
                message = "Waiting for video metadata to load."
        else:
            message = "Waiting for video page..."
        if message != last_message:
            print(f"  {message}")
            last_message = message
        time.sleep(2)

    raise TimeoutError(
        f"Video did not become ready within {timeout} seconds. "
        "The browser will remain open so you can inspect it."
    )


def seek_video(driver, video, timestamp: float, timeout: int = 20) -> float:
    """Seek a cached native video element to a timestamp and wait for the frame."""
    script = r"""
        const video = arguments[0];
        const targetTime = arguments[1];
        const finish = arguments[arguments.length - 1];
        if (!video) {
            finish({ok: false, error: "Video element disappeared."});
            return;
        }

        const waitFor = (eventName, milliseconds) => new Promise((resolve, reject) => {
            let done = false;
            const cleanup = () => {
                clearTimeout(timer);
                video.removeEventListener(eventName, onEvent);
            };
            const onEvent = () => {
                if (done) return;
                done = true;
                cleanup();
                resolve();
            };
            const timer = setTimeout(() => {
                if (done) return;
                done = true;
                cleanup();
                reject(new Error("Timed out waiting for " + eventName));
            }, milliseconds);
            video.addEventListener(eventName, onEvent, {once: true});
        });

        (async () => {
            try {
                video.pause();
                const upperBound = Math.max(0, video.duration - 0.08);
                const target = Math.min(Math.max(0, targetTime), upperBound);

                if (Math.abs(video.currentTime - target) > 0.035) {
                    const seeked = waitFor("seeked", 12000);
                    video.currentTime = target;
                    await seeked;
                }

                if (video.readyState < 2) {
                    await waitFor("loadeddata", 12000);
                }

                await new Promise(resolve => requestAnimationFrame(
                    () => requestAnimationFrame(resolve)
                ));
                video.pause();
                finish({ok: true, time: video.currentTime});
            } catch (error) {
                finish({ok: false, error: String(error)});
            }
        })();
    """

    driver.set_script_timeout(timeout + 5)
    result = driver.execute_async_script(script, video, float(timestamp))
    if not isinstance(result, dict) or not result.get("ok"):
        error = result.get("error", "Could not seek video") if isinstance(result, dict) else str(result)
        raise RuntimeError(error)
    return float(result.get("time", timestamp))


def screenshot_and_detect(video) -> tuple[bytes, dict | None, tuple[int, int]]:
    """Capture the video at full quality but detect on a smaller copy."""
    png_data = video.screenshot_as_png
    encoded = np.frombuffer(png_data, dtype=np.uint8)
    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        raise RuntimeError("Could not decode the browser's video screenshot.")

    height, width = frame.shape[:2]
    max_side = max(width, height)
    if max_side > DETECTION_MAX_SIDE:
        scale = DETECTION_MAX_SIDE / float(max_side)
        detection_frame = cv2.resize(
            frame,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        detection_frame = frame

    detection = detect_star(detection_frame)
    return png_data, detection, (width, height)


def scan_video_for_star(
    driver,
    url: str,
    timeout: int,
    start_seconds: float,
    sample_interval: float,
    minimum_score: float,
) -> dict:
    """Scan the full video timeline and retain its strongest star-positive frame."""
    video, duration = wait_for_video(driver, url, timeout)

    if duration <= 0:
        raise RuntimeError("The video reports an invalid duration.")

    start = min(start_seconds, max(0.0, duration - 0.08))
    end = max(0.0, duration - 0.08)
    timestamps = []
    timestamp = start
    while timestamp <= end + 1e-6:
        timestamps.append(timestamp)
        timestamp += sample_interval
    if not timestamps or end - timestamps[-1] > sample_interval * 0.40:
        timestamps.append(end)

    best = None
    total_hits = 0

    for sample_index, sample_time in enumerate(timestamps, start=1):
        actual_time = seek_video(driver, video, sample_time)
        png_data, detection, dimensions = screenshot_and_detect(video)

        score = float(detection.get("score") or 0.0) if detection else 0.0
        if detection is not None and score >= minimum_score:
            total_hits += 1
            candidate = {
                "png": png_data,
                "timestamp": actual_time,
                "score": score,
                "point_count": detection.get("point_count"),
                "mask_mode": detection.get("mask_mode"),
                "dimensions": dimensions,
            }
            if best is None or score > float(best["score"]):
                best = candidate

        if sample_index % 10 == 0 or sample_index == len(timestamps):
            print(
                f"  Scanned {sample_index}/{len(timestamps)} frames "
                f"({actual_time:.2f}s / {duration:.2f}s)"
            )

    if best is None:
        return {
            "status": "NO_STAR",
            "duration_seconds": round(duration, 3),
            "sample_count": len(timestamps),
            "hit_count": 0,
            "reason": "No centered star-shaped contour met the detector threshold.",
        }

    return {
        "status": "STAR_FOUND",
        "duration_seconds": round(duration, 3),
        "sample_count": len(timestamps),
        "hit_count": total_hits,
        "timestamp_seconds": round(float(best["timestamp"]), 3),
        "score": round(float(best["score"]), 4),
        "star_points": best["point_count"],
        "mask_mode": best["mask_mode"],
        "dimensions": best["dimensions"],
        "png": best["png"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Scan every cutscene for a star and save a PNG only when one is found."
    )
    parser.add_argument(
        "--browser",
        choices=("auto", "librewolf", "firefox", "chrome", "edge"),
        default="auto",
        help="Browser to open (default: try LibreWolf first).",
    )
    parser.add_argument(
        "--start",
        type=float,
        default=DEFAULT_START_SECONDS,
        help="Start scanning at this time in seconds (default: 1.5).",
    )
    parser.add_argument(
        "--sample-interval",
        type=float,
        default=DEFAULT_SAMPLE_INTERVAL,
        help="Seconds between sampled frames (default: 0.50). Use a smaller value for finer scans.",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=DEFAULT_MIN_SCORE,
        help="Minimum star detector score from 0 to 1 (default: 0.48).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="Maximum seconds to wait for each video's page to load (default: 300).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rescan all videos and replace existing snapshots/results.",
    )
    parser.add_argument(
        "--keep-open",
        action="store_true",
        help="Keep the browser open after scanning until Enter is pressed.",
    )
    args = parser.parse_args()

    if args.start < 0:
        parser.error("--start cannot be negative.")
    if args.sample_interval < 0.05 or args.sample_interval > 5.0:
        parser.error("--sample-interval must be between 0.05 and 5 seconds.")
    if args.min_score < 0.0 or args.min_score > 1.0:
        parser.error("--min-score must be between 0 and 1.")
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
    jobs = build_destinations(urls)
    previous = {} if args.force else load_completed_report()
    scan_settings = {
        "start": float(args.start),
        "sample_interval": float(args.sample_interval),
        "min_score": float(args.min_score),
    }

    pending: list[tuple[str, Path]] = []
    skipped_star = 0
    skipped_no_star = 0

    for url, destination in jobs:
        old_result = previous.get(destination.name)
        same_settings = (
            isinstance(old_result, dict)
            and old_result.get("settings") == scan_settings
        )
        if same_settings and old_result.get("status") == "NO_STAR":
            skipped_no_star += 1
            continue
        if (
            same_settings
            and old_result.get("status") == "STAR_FOUND"
            and destination.is_file()
            and destination.stat().st_size > 0
        ):
            skipped_star += 1
            continue
        pending.append((url, destination))

    if args.force and REPORT_FILE.exists():
        REPORT_FILE.unlink()

    print(f"Found {len(urls)} unique cutscene links.")
    print(f"Already captured: {skipped_star}")
    print(f"Previously marked no-star: {skipped_no_star}")
    print(f"To scan: {len(pending)}")
    print(f"Scanning the full timeline from {args.start:.2f}s")
    print(
        f"Sampling every {args.sample_interval:.2f}s; "
        f"detection resized to max {DETECTION_MAX_SIDE}px; "
        f"star threshold: {args.min_score:.2f}"
    )
    print(f"PNG output: {OUTPUT_DIR}")
    print(f"Report: {REPORT_FILE}")

    if not pending:
        print("Everything has already been scanned.")
        return 0

    driver = None
    captured = 0
    no_star = 0
    failed = 0
    keep_browser_open = False

    try:
        print("\nOpening browser...")
        driver, selected_browser = create_browser(args.browser)
        print(f"Browser opened: {selected_browser}\n")

        for index, (url, destination) in enumerate(pending, start=1):
            print(f"[{index}/{len(pending)}] {destination.stem}")
            if args.force and destination.exists():
                try:
                    destination.unlink()
                except OSError as error:
                    failed += 1
                    keep_browser_open = True
                    print(f"  ERROR: could not replace old snapshot: {error}")
                    continue
            try:
                result = scan_video_for_star(
                    driver,
                    url,
                    args.timeout,
                    args.start,
                    args.sample_interval,
                    args.min_score,
                )

                report_item = {
                    "file": destination.name,
                    "url": url,
                    "settings": scan_settings,
                    **{key: value for key, value in result.items() if key != "png"},
                }

                if result["status"] == "STAR_FOUND":
                    png_data = result.pop("png")
                    destination.write_bytes(png_data)
                    captured += 1
                    print(
                        f"  STAR FOUND at {result['timestamp_seconds']:.2f}s "
                        f"(score {result['score']:.3f}; "
                        f"{result['hit_count']} positive samples)"
                    )
                else:
                    no_star += 1
                    print("  NO STAR DETECTED — no image saved")

                append_report(report_item)

            except Exception as error:
                failed += 1
                keep_browser_open = True
                append_report({
                    "file": destination.name,
                    "url": url,
                    "status": "ERROR",
                    "reason": str(error),
                })
                print(f"  ERROR: {error}")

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
                print("\nScan complete. Closing browser in 5 seconds...")
                time.sleep(5)

            try:
                driver.quit()
            except Exception:
                pass

    print("\nFinished.")
    print(
        f"Snapshots saved: {captured} | No star: {no_star} | "
        f"Previously captured: {skipped_star} | Previously no-star: {skipped_no_star} | "
        f"Errors: {failed}"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
