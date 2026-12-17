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
- Continuously scan captured Roblox frames for reveal-star silhouettes independently of the Roll-button match
- Capture the full reveal window after the Roll button disappears
- Compare reveal frames only against star images stored in Jane's local library
- Check both the star's point geometry (including the 8-point pattern) and its center color
- Require agreement across multiple frames before displaying an exact aura name
- Optional Windows notifications for Roll-button and possible aura matches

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

Jane watches the Roblox window, detects the reveal, and captures multiple frames. For each candidate star it measures:

- **Point geometry:** estimates the number of tips and checks whether the silhouette matches the local reference.
- **Center color:** samples the central area of the star and compares its HSV color with the local reference.
- **Image details:** compares color distribution and local visual features from the reference images.
- **Frame agreement:** checks whether the same local aura remains the strongest match across the reveal.

Point geometry and center color are both used when available. Either can still provide evidence when the other is unclear. A repeated 8-point shape or a stable center-color pattern can trigger a generic rare-roll alert, but Jane only displays an aura name when the local image comparison is strong enough.

A weak or inconsistent match is reported as **not identified**. Confidence percentages are similarity/agreement scores for debugging, not calibrated probabilities. Real reveal captures are still needed to tune thresholds and screen-region alignment.

## Local-only library

Jane does not sync aura images, query the Sol's RNG Wiki, download remote references or use externally maintained aura-name metadata. The recognition engine reads only images and metadata inside `assets/aura_library`.

## Roblox window and capture notes

- Keep Roblox in normal windowed mode before parking it. Jane saves its size and location, moves it beyond all connected monitors without activating it, and restores it from the dashboard.
- If Jane closes normally, it restores a parked Roblox window automatically.
- Some GPU-rendered windows may stop producing fresh frames when parked off-screen or minimized. Jane reports capture failures rather than treating a frozen frame as current.
- F7 and F8 are registered as global hotkeys while Jane is running.
- Jane performs visual recognition only. It does not click the Roll button, send game inputs, inspect Roblox memory, or modify the game.
