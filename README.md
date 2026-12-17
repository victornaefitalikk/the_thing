# Jane — Sol's RNG Companion

Jane is a Windows desktop companion built with Python, PySide6, NumPy and OpenCV.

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

## Current features

- Dark desktop interface with Overview, Auras, Inventory and Settings sections
- Roblox game-window detection by window title
- Start/stop visual monitoring from the dashboard
- F7 starts monitoring; F8 stops it
- Park Roblox outside the virtual desktop while keeping it a normal window, then restore its saved position
- Detect the supplied Roll-button reference image
- Capture a short color-frame sequence after the Roll button disappears
- Compare reveal frames against Wiki aura artwork and sampled opening-cutscene frames
- Verify candidates across multiple frames using color, image features, star geometry and background appearance
- Optional Windows notifications for Roll-button and possible aura matches

## Build the aura reference library

Open Jane → Settings → **Sync aura references from Wiki**.

The synchronizer reads aura profile pages from the Sol's RNG Rolling Simulator archive. Those pages show separate Collection and In-game artwork and link to their Opening Cutscene video sources.

Jane downloads available aura reference images and, where the original file page has reusable license metadata, the linked cutscene videos. It extracts a small number of still frames from each cutscene and deletes the temporary video file. The resulting local catalog is stored in:

```text
assets/aura_library/catalog.json
assets/aura_library/images/
assets/aura_library/cutscenes/
assets/aura_library/ATTRIBUTION.md
```

The synchronizer has per-video and total download limits. A video without usable source metadata, a supported license, or a decodable format is skipped and reported in the catalog warnings. The original Wiki file page and available author/license details are retained with each asset.

### Extract star frames from cutscene videos

The Wiki's Opening Cutscenes index has a separate video for many aura reveals. Static Collection art cannot show these stars, so Jane has a second extractor that scans the videos themselves.

Open the [Build aura star references workflow](https://github.com/victornaefitalikk/the_thing/actions/workflows/build-star-references.yml) in GitHub, select **Run workflow**, and keep the defaults to scan up to 80 videos with a 650 MB download budget. When it finishes successfully, the workflow commits the extracted references into the repository.

The workflow writes:

```text
assets/aura_library/stars/star_index.json
```

For each cutscene, it samples frames, searches near the centre, and records up to three candidate detections with the frame timestamp, pixel and normalized bounding boxes, estimated point count, hue, shape score, and source file page. The original clips and extracted still images are not committed: Fandom treats non-text media separately, so an image/video license must be verified on the individual file page before redistributing frames. The coordinates are heuristic detections, not guaranteed ground truth.

You can also run it locally from the repository folder:

```powershell
py tools/extract_star_references.py
```


For a small test:

```powershell
py tools/sync_aura_library.py --max-auras 25
```

The recognizer only loads local reference files. Sync once while online; normal monitoring does not need to contact the Wiki.

## Rare-roll alerts and curated aura names

Jane has two separate outcomes:

- **Generic rare-roll alert:** if the same 4-point or 8-point reveal star is found in multiple captured frames, Jane says **Rare roll detected** without guessing an aura name.
- **Exact aura identification:** Jane only displays **Aura identified: [name]** when a named reference produces a much stronger score, a clear margin over the next candidate, and consistent votes across frames. A weaker match stays labelled as possible/unconfirmed.

The current Wiki describes 4-point stars for UNIQUE/LEGENDARY-style openings and 8-point stars for MYTHIC/EXALTED-style openings. GLORIOUS and custom openings can use additional or different effects, so star detection is a useful signal, not proof of a particular rarity or aura. The generic alert is a first-pass visual heuristic and needs real Roblox captures for calibration.

To add named references, edit:

```text
assets/aura_library/aura_names.json
assets/aura_library/custom/references/
```

Each aura entry supports `name`, `slug`, `tier`, `rarity` (the denominator, such as `100000` for 1 in 100,000), `aliases`, and `reference_images`. Add full reveal frames under `custom/references/` and list their paths relative to `assets/aura_library/`. Names alone do not make a visual match: Jane needs reference images too.

## Aura reveal recognition

Jane treats the Roll button as the trigger. Once it has been seen and then disappears, Jane captures roughly two seconds of fresh color frames. It compares the sequence against the local reference library instead of trusting one screenshot.

The comparison uses:
- Aura artwork and dominant color distribution
- Local image features from the reference images
- Star point geometry when a comparable star is visible in a cutscene frame
- Star hue and the reveal background's brightness/saturation
- Agreement between the best candidate across several frames

The star geometry is supporting evidence, not a rarity-tier shortcut: some auras have custom stars or no star at all. Static Collection art does not contain the cutscene star, which is why sampled video frames are included separately.

A weak or inconsistent match is reported as **not identified**. Confidence percentages are similarity/agreement scores for debugging, not calibrated probabilities. Real reveal captures are still needed to tune thresholds and screen-region alignment.

## Roblox window and capture notes

- Keep Roblox in normal windowed mode before parking it. Jane saves its size and location, moves it beyond all connected monitors without activating it, and restores it from the dashboard.
- If Jane closes normally, it restores a parked Roblox window automatically.
- Some GPU-rendered windows may stop producing fresh frames when parked off-screen or minimized. Jane reports capture failures rather than treating a frozen frame as current.
- F7 and F8 are registered as global hotkeys while Jane is running.
- Jane performs visual recognition only. It does not click the Roll button, send game inputs, inspect Roblox memory, or modify the game.

## Sources and attribution

- Aura directory and profile archive: https://rollingsimulator.com/auras/
- Current Sol's RNG Wiki: https://solsrngwiki.com/wiki/auras/
- The profile archive links each Collection/In-game preview and Opening Cutscene back to its source on the Sol's RNG Wiki.
- The local library writes per-asset source pages, media URLs, credits and available license metadata to `catalog.json`. See `assets/aura_library/ATTRIBUTION.md` after syncing.
