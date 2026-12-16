# Jane — Sol's RNG Companion

Jane is a Windows desktop companion built with Python and PySide6.

## Run on Windows 11

1. Install Python 3.11 or newer.
2. Open a terminal in this folder.
3. Install the dependencies:

```powershell
py -m pip install -r requirements.txt
```

4. Launch Jane:

```powershell
py main.py
```

## Current features

- Dark desktop interface with sidebar navigation
- Overview dashboard and settings page
- Roblox game-window detection by window title
- Start and stop visual monitoring from the dashboard
- Park Roblox outside the virtual desktop while keeping it a normal window, then restore its saved position
- Global hotkeys: F7 starts monitoring and F8 stops it
- Visual matching for the supplied Roll-button reference image
- Optional Windows notification when the Roll button appears
- First-run setup recommendation before the first unconfigured start

## Visual monitor scope

The current monitor captures the Roblox window in the background and compares its pixels with the supplied Roll-button reference image. It confirms a match across consecutive scans before notifying. It does not click the Roll button, send game inputs, inspect Roblox memory, or modify the game. The dashboard can park a normal, non-minimized, non-maximized Roblox window fully outside the virtual desktop and restore its saved position, bringing it to the foreground when possible. The parked window remains visible to Windows, but GPU-rendered games may still stop producing fresh frames when off-screen.

The first time you start without saving a configuration, Jane recommends reviewing Settings. You can save the notification preference there.

## Notes

- Keep Roblox in a normal, non-minimized, non-maximized window before parking it. Jane saves its size and location, moves it beyond all connected monitors without activating it, and restores it from the dashboard. If Jane closes normally, it restores Roblox automatically. Some GPU-rendered windows may still stop producing fresh frames when off-screen; the preview labels the last image stale instead of pretending it is live.
- F7 and F8 are registered as global hotkeys while Jane is running.
- The temporary live screenshot preview has been removed; window capture remains active internally for visual detection. If screen capture or template matching is unavailable, Jane reports that in the dashboard instead of clicking or interacting with Roblox.
