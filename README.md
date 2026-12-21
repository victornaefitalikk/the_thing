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

## Download cutscenes

The cutscene downloader uses a real browser session instead of Python's direct HTTP requests, which can be rejected by the Fandom CDN.

Install its optional dependency once:

```powershell
py -m pip install -r requirements-download.txt
```

Then run:

```powershell
py download_cutscenes.py
```

The downloader tries to open LibreWolf first (then Firefox, Chrome, or Edge). It opens each MP4 CDN URL directly instead of loading the Wiki homepage, waits up to five minutes for the video page or any visible Cloudflare verification, and then saves the video from that same browser tab. Complete any human verification shown in LibreWolf; the download will not start until the actual MP4 page is ready. Use `--browser librewolf` to require LibreWolf or `--cloudflare-timeout 600` to wait up to ten minutes. Lines beginning with `#` are treated as comments, so the aura labels are ignored. Videos are saved in `cutscene_downloads`; existing non-empty files are skipped. If a page cannot load or a download fails, the browser is left open for inspection. Selenium starts a separate controlled LibreWolf session; it does not attach to an already-open LibreWolf window or reuse its current profile.

Choose a browser explicitly with `--browser librewolf`, `--browser firefox`, `--browser chrome`, or `--browser edge`. Add `--force` to download files again. Selenium Manager may need internet access the first time it starts the browser to obtain the matching browser driver.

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
