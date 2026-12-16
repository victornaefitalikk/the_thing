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
- Global hotkeys: F7 starts monitoring and F8 stops it
- Visual matching for the supplied Roll-button reference image
- Live Roblox preview in the dashboard, with a minimized-window PrintWindow fallback where supported
- Optional Windows notification when the Roll button appears
- First-run setup recommendation before the first unconfigured start

## Visual monitor scope

The current monitor captures the visible Roblox window and compares its pixels with the supplied Roll-button reference image. It confirms a match across consecutive scans before notifying. It does not click the Roll button, send game inputs, inspect Roblox memory, or modify the game.

The first time you start without saving a configuration, Jane recommends reviewing Settings. You can save the notification preference there.

## Notes

- Keep Roblox visible for the most reliable capture. When minimized, Jane tries the Windows PrintWindow fallback without restoring the game; some GPU-rendered windows may still return no fresh frame. In that case the preview keeps the last image and clearly labels it stale.
- F7 and F8 are registered as global hotkeys while Jane is running.
- If the screen capture or template match is unavailable, Jane reports that in the dashboard instead of clicking or interacting with Roblox.
