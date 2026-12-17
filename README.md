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
- Continuously scan captured Roblox frames for reveal-star silhouettes, independently of the Roll-button match
- Capture the full reveal window after the Roll button disappears
- Import local cutscene videos and extract star crops plus full-frame background screenshots
- Compare reveal frames against Wiki aura artwork and sampled opening-cutscene frames
- Verify candidates across multiple frames using color, image features, star geometry and background appearance
- Optional Windows notifications for Roll-button and possible aura matches

## Build the aura reference library

Open Jane → Settings → **Sync aura references from Wiki** to retrieve the artwork that the Wiki makes available. Some Fandom media requests may be rejected with HTTP 403; Jane reports those files as unavailable instead of trying to bypass the restriction.

For a direct personal reference, use **Add aura reference**. Choose a PNG, JPG, JPEG, WEBP or BMP image of the aura's star, enter its name, then enter the base rarity denominator (for example, `45000000` for **1 in 45,000,000**). Jane saves the image in `assets/aura_library/custom/references/`, adds it to the recognition catalog, and stores the rarity. Adding the same aura again replaces its previous manually supplied star image instead of creating a duplicate.

For cutscene videos saved on your computer, use **Import cutscene videos** in the same Settings panel. Select one or more MP4, WebM, MKV, AVI or MOV files. Jane reads them in place and saves up to three high-scoring star samples per clip when it can isolate the silhouette:
- Full-frame screenshots containing the star and its animated background.
- Padded star crops for closer visual comparison.

When the contour detector cannot isolate a star, Jane still saves representative full-frame screenshots from the reveal window as context references. These can help visual matching and can be inspected later; they are not proof that a star was detected.

The original video files are not copied into Jane or uploaded. The extracted images and their local source filename/timestamp are stored in:

```text
assets/aura_library/catalog.json
assets/aura_library/images/imported_cutscenes/
```

Jane recognizes known EXALTED video filenames from its local cutscene index. For other clips, use the aura name as the video filename (for example, `Overseer.mp4`) so it can be labeled correctly.

### EXALTED opening-star data

Jane's prebuilt EXALTED dataset contains 22 cutscenes. Its extraction pass samples several points in the reveal: the early window around **2–4 seconds**, a fallback window around **5–7 seconds**, and selected later points when needed. It records candidate star geometry and source metadata, but does not commit source videos or still frames.

```text
assets/aura_library/stars/exalted_star_data.json
assets/aura_library/stars/EXALTED_STAR_REPORT.md
```

The JSON records sampled timestamps, star-point estimates, hue, bounding boxes, center coordinates, and source file details. A detection is a computer-vision candidate, not confirmed ground truth; compare it with real Roblox captures before using it as an exact aura identifier.

The EXALTED names and their corresponding video filenames are also listed in `assets/aura_library/aura_names.json`. Add reveal screenshots under `assets/aura_library/custom/references/` when building exact aura references.

## Aura reveal recognition

Jane treats the Roll button as the trigger. Jane scans recent live Roblox frames independently of the Roll-button template, then captures the full reveal window after the Roll button disappears. It compares the sequence against the local reference library instead of trusting one screenshot.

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
