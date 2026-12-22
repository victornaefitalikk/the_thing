# Jane — Sol's RNG Companion

Jane is a Windows desktop companion built with Python, PySide6, NumPy, OpenCV and DXcam.

## Run on Windows 11

1. Install Python 3.11 or newer.
2. Open a terminal in this folder.
3. Install dependencies:

```powershell
py -m pip install -r requirements.txt
```

4. Launch Jane:

```powershell
py main.py
```

## Capture cutscene reveal snapshots

The cutscene script uses Jane's existing star detector (`tools/star_detection.py`). Most videos are checked at exactly 5.0 seconds. A small set of known unusual cutscenes is scanned from 1 through 35 seconds so delayed reveals are not missed:

- `Overture : History` receives a blue-to-green color-sequence check on the same detector-confirmed star. The reference examples show a blue opening phase (center hue 111) and green finishing phase (center hue 60).
- `Matrix : Overdrive` reuses Jane's Matrix color-transition detector: it anchors on the opening Matrix-colored star, then confirms a sustained red phase at the same center and comparable saturation.
- `Prologue` receives the extended scan and keeps the ordinary star-shape check, even if its reveal does not resemble the standard star.
- `Unknown` receives the extended scan. If the detector does not recognize the eye-shaped reveal, the frame at 25 seconds is still saved as a **special reveal**, not mislabeled as a star detection.
- `Oblivion`, `Ascendant`, and `Matrix : Reality` are marked as known no-star cutscenes. They are not forced through star detection.
- Star snapshots are saved as PNG files in `cutscene_snapshots`. No-star aura names are written to `cutscene_snapshots/auras_without_star.txt`.
- `star_scan_results.jsonl` records the status, sampled timestamps, and detector score when one is available.

Install the optional dependencies once:

```powershell
py -m pip install -r requirements-download.txt
```

Run from the repository root:

```powershell
py download_cutscenes.py --browser librewolf
```

The script opens each direct video URL in a separate LibreWolf automation window, waits for the video (and any normal browser verification) to load, then seeks to the timestamp(s) selected for that aura. It ignores aura labels beginning with `#` in `all_cutscene_links.txt`. The scan is a fresh pass each time, so old result files are replaced and stale snapshots for no-star videos are removed.

To make the detector more permissive:

```powershell
py download_cutscenes.py --browser librewolf --min-score 0.42
```

A lower score can catch faint or unusual stars, but may also count non-star shapes as stars. Selenium starts a separate controlled LibreWolf session; it does not attach to an already-open LibreWolf window or reuse its existing profile.



## Build a cutscene list for currently obtainable high-tier auras

The list builder reads the current aura index used by Jane's wiki integration and includes only the **MYTHIC, EXALTED, GLORIOUS, CHALLENGED and CHALLENGED+** sections. It then matches those aura names against the existing `all_cutscene_links.txt` source list.

Run it from the repository root:

```powershell
py tools/build_current_cutscene_links.py
```

It creates:

- `current_cutscene_links.txt`: the filtered list used by the scanner.
- `current_cutscene_link_report.json`: matches, missing auras, and other available cutscene versions.
- `cutscene_link_overrides.json`: an editable file for aura names that need a manual filename match or should be skipped.

When more than one cutscene filename matches an aura, the builder initially selects the latest CDN revision timestamp and records the alternatives in the report. A recent upload timestamp is only a useful version hint, not a guarantee that the animation is the one currently shown in-game. Review those alternatives and use the overrides file to select a different filename when needed. The original `all_cutscene_links.txt` is never modified.

After reviewing the report and overrides, run the scanner against the filtered list:

```powershell
py download_cutscenes.py --links current_cutscene_links.txt --browser librewolf
```

The builder uses Python's standard library and does not require additional packages. It needs an internet connection to read the current aura index.

## Capture screenshots of aura wiki pages from the cutscene report

The screenshot tool reads `current_cutscene_link_report.json` directly. It uses the report's **article page URLs**, not its MP4 cutscene URLs, so you do not need a separate TXT link list.

It includes unique aura pages from the report's `selected`, `missing`, and `multiple_versions` sections. Pages under `skipped` are also included by default; use `--exclude-skipped` to omit them. Duplicate article URLs are captured only once.

For older report formats, if an entry has no valid wiki `article_url`, the tool builds the article page path from the aura's `normalized`/slug field. It never opens the direct MP4 `url` as a wiki page. Any count mismatch between the report's stated aura total and the rows it actually contains is reported rather than guessed.

Install the existing optional browser dependencies if needed:

```powershell
py -m pip install -r requirements-download.txt
```

Run from the repository root:

```powershell
py tools/capture_aura_wiki_pages.py
```

LibreWolf opens visibly. If a human-verification page appears, complete it in the browser; the script resumes automatically after the challenge clears. The script scrolls through each article and saves overlapping, readable viewport screenshots as compressed JPEGs under `aura_page_screenshots`. Long pages become multiple numbered images. It also writes `capture_manifest.json` with the page URL, aura name, tier, image paths, and capture status.

Optional arguments:

```powershell
py tools/capture_aura_wiki_pages.py --report current_cutscene_link_report.json --browser librewolf
py tools/capture_aura_wiki_pages.py --exclude-skipped
py tools/capture_aura_wiki_pages.py --max-segments 100 --delay 0.7
```

Send the saved screenshots in smaller groups. This tool only captures the wiki pages clearly; Jane's existing wiki metadata handling remains responsible for the descriptions and links.

## Aura rarity and biome context batches

Jane keeps user-supplied aura facts in `assets/aura_library/aura_names.json`, separately from the local star-image files in `catalog.json`. This means new metadata batches do **not** replace or rewrite your star images.

Prepare one JSON file per batch. You can keep each batch small and merge them later:

```json
{
  "auras": [
    {
      "name": "Example Aura",
      "tier": "GLORIOUS",
      "rarity": 1000000,
      "native_biome": "Windy",
      "obtained_in_native_biome": true,
      "biome_conditions": [
        {
          "biome": "Windy",
          "conditions": ["Rainy", "Night"]
        }
      ],
      "other_conditions": [],
      "obtainment_method": "Natural roll",
      "event_exclusive": false,
      "notes": ""
    }
  ]
}
```

Rarity is stored as its denominator: `1000000` means `1 in 1,000,000`. The native-biome flag accepts true, false, or null/unknown. Biome conditions can be plain text or objects containing a biome and its conditions. Omitted fields in a later batch never erase facts already imported; an explicit `null` or empty list clears that particular field.

Validate a batch before changing the local metadata:

```powershell
py tools/import_aura_context.py aura_context_part_001.json --dry-run
```

Then merge one or several parts:

```powershell
py tools/import_aura_context.py aura_context_part_001.json aura_context_part_002.json
```

Export a printable Markdown list, or JSON/CSV for later processing:

```powershell
py tools/export_aura_context.py --format md
py tools/export_aura_context.py --format json --output aura_context_export.json
```

Exports are automatically divided into numbered parts when they reach 24,000,000 bytes, staying below a 25 MB file cap. The export combines metadata with the local star-reference file paths; it does not duplicate the image files.

## Current features

- Dark desktop interface with Overview, Auras, Inventory and Settings sections
- Roblox game-window detection by window title
- Start/stop visual monitoring from the dashboard
- F7 starts monitoring; F8 stops it
- Park Roblox outside the virtual desktop while keeping it a normal window, then restore its saved position
- Detect the supplied Roll-button reference image
- Watch for the normal Roll button, then wait for the HUD and full game screen to transition
- Capture reveal frames only after that UI-transition gate fires
- Compare the reveal against locally stored aura references using center-color matching
- Add recognized auras to the current session, increasing duplicates as x2, x3, and so on
- Show total rolls and unique auras in the Auras session page; counts reset when Jane closes
- Optional Windows notifications for Roll-button and possible aura matches
- Optional Discord webhook notifications for confirmed auras, with tier/rarity, the clearest centered star capture, and optional Sol's RNG Wiki preview/description

## Build your local aura library

Open Jane → Settings → **Add aura reference**. Choose a PNG, JPG, JPEG, WEBP or BMP image of the aura's star, enter its name, then enter the base rarity denominator (for example, `45000000` for **1 in 45,000,000**). Jane saves the image under:

```text
assets/aura_library/custom/references/
```

It also records the aura name and rarity in the local catalog. Adding the same aura again replaces its previous manually supplied star image instead of creating a duplicate. Before updating Jane, back up the complete `assets/aura_library` folder from your current install. After extracting the new ZIP, restore that old folder into the new Jane folder; the ZIP contains an empty starter catalog and would otherwise overwrite your personal aura names and rarity metadata.

You can also use **Import local videos** to select MP4, WebM, MKV, AVI or MOV clips already saved on your computer. Jane reads the files in place and stores up to three star samples per clip when it can isolate the silhouette. It saves star crops and full-frame reveal screenshots under:

```text
assets/aura_library/catalog.json
assets/aura_library/images/imported_cutscenes/
```

The local video filename becomes the aura label (for example, `Overseer.mp4` becomes `Overseer`). The original video files are not copied, uploaded or modified. If the detector cannot isolate a star, Jane can still save representative full-frame context screenshots for later review.

## Aura reveal recognition

Jane no longer scans the center of the game during normal gameplay. It first learns the normal screen while the Roll button is visible. After the Roll button disappears for consecutive captures, Jane compares the new frame with that normal-UI frame. It starts reveal sampling only when both the full screen and the outer HUD area have changed substantially, helping distinguish a reveal transition from a momentary missing button.

Only after this transition does Jane compare captured frames with the local aura database. A match must meet the local color-similarity and frame-agreement thresholds before it is counted. The similarity percentage is not a calibrated probability, and live Roblox captures are still needed to validate the transition thresholds for each display/UI scale.

The **Auras** page is a session log. Each recognized aura appears once, and subsequent copies increase its count (x2, x3, etc.). The summary shows total aura rolls and unique auras found. Counts are kept for the current Jane run and reset when Jane closes; use **Clear session** to reset them manually.

## Discord aura notifications

Open **Settings → Discord aura notifications**, paste a Discord webhook URL, choose whether to send aura notifications, then press **Save webhook** and **Send test message**. The URL field is masked, and Jane encrypts the saved webhook with Windows DPAPI for the current Windows account. Do not post the webhook URL in chat or share it with anyone; anyone who has it can post to that Discord channel.

When Jane confirms an aura, the webhook embed includes its name, tier and rarity when available, the best centered star frame selected from the captured reveal, and optional article imagery/description from the [Sol's RNG Wiki](https://solsrngwiki.com/wiki/auras/). Wiki access is optional: if the site is unavailable or an aura page is missing, Jane still sends the recognition and any captured star image. Wiki metadata is retrieved only for a confirmed aura; reference images used by Jane's local recognition library remain local.

## Local-only library

Jane does not sync aura references or download externally maintained recognition data. The recognition engine reads only images and metadata inside `assets/aura_library`.

## Roblox window and capture notes

- Keep Roblox in normal windowed mode before parking it. Jane saves its size and location, moves it beyond all connected monitors without activating it, and restores it from the dashboard.
- If Jane closes normally, it restores a parked Roblox window automatically.
- Jane uses DXGI Desktop Duplication through DXcam for fast capture when Roblox is visible on the primary monitor, and falls back to Windows GDI/PrintWindow when the game is minimized, parked, covered or outside that monitor. Some GPU-rendered windows may stop producing fresh frames when parked off-screen or minimized; Jane reports capture failures rather than treating a frozen frame as current.
- F7 and F8 are registered as global hotkeys while Jane is running.
- Jane performs visual recognition only. It does not click the Roll button, send game inputs, inspect Roblox memory, or modify the game.

## Automatic GitHub updates

Jane can check the `main` branch of this repository when it starts. When a newer commit is available, Jane shows the estimated download size and the recent commit messages before you choose **Update & restart**. The updater then closes Jane, fetches the update, applies it as a fast-forward, and reopens the app.

In **Settings → Jane updates**, you can disable automatic update checks or press **Check for updates now** to check manually. The size is an estimate based on the changed files; Git's compression can make the actual transfer smaller or slightly different.

Automatic updating is for the Git checkout used to run `py main.py`. Git must be installed and signed in to the same GitHub account that can access this private repository. The updater refuses to overwrite locally edited project code and temporarily moves `assets/aura_library` out of the way so custom aura references, imported cutscenes, and local metadata survive the update.
