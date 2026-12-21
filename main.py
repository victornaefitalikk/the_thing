import base64
import ctypes
import json
import math
import os
import subprocess
import random
import sys
import time
import zipfile
from datetime import datetime
from collections import deque
from functools import lru_cache
from ctypes import wintypes
import threading

import cv2
cv2.setNumThreads(1)
import numpy as np

try:
    import dxcam
except Exception:
    # DXcam is Windows-only; GDI capture remains available when it is missing.
    dxcam = None
from pathlib import Path

from PySide6.QtCore import (
    QEvent,
    QEasingCurve,
    QPointF,
    QRectF,
    QPropertyAnimation,
    QUrl,
    Qt,
    QSize,
    QTimer,
    QSettings,
    QObject,
    QRunnable,
    QThreadPool,
    QProcess,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QColor, QDesktopServices, QFont, QGuiApplication, QIcon, QImage, QPixmap, QLinearGradient,
    QPainter, QPainterPath, QPen, QPolygonF, QRadialGradient, QRegion,
    QSurfaceFormat,
)
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QPlainTextEdit,
    QDialog,
    QMessageBox,
    QScrollArea,
    QInputDialog,
    QPushButton,
    QStackedWidget,
    QStyle,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from aura_recognition import (
    AuraReferenceLibrary,
    should_flag_unknown_aura,
)
from tools.aura_data_collection import (
    add_record as save_aura_data_record,
    delete_record as delete_collected_aura_record,
    export_collection as export_aura_data_collection,
    list_records as list_collected_aura_records,
)
from tools.session_detection import (
    detect_center_star_color,
    detect_reveal_transition,
    detect_cutscene_obscuration,
    should_refresh_star_scan_baseline,
    detect_virtual_fatal_error_center_color,
)
from tools.chromatic_detection import (
    MINIMUM_STAR_TEMPLATE_SCORE,
    detect_chromatic_center_color,
    inspect_star_frame,
)
from tools.auto_updater import check_for_update, format_data_size
from tools.monitor_capture import LatestFrameCaptureWorker
from tools.roblox_server import (
    RobloxServerLogWatcher,
    build_current_server_join_url,
)
from tools.discord_webhook import (
    normalize_discord_webhook_url,
    normalize_private_server_url,
    protect_webhook_secret,
    unprotect_webhook_secret,
    send_test_notification,
    send_aura_notification,
    send_biome_notification,
    fetch_wiki_aura_details,
)
from tools.biome_detection import (
    BIOME_NAMES,
    RARE_BIOMES,
    EVENT_BIOMES,
    BiomeStabilizer,
    TimePeriodStabilizer,
    classify_breakthrough,
    normalize_native_biomes,
    normalize_time_periods,
    detect_biome_from_frame,
    is_biome_ocr_engine_error,
)

BIOME_MENTION_REGULAR_NAMES = tuple(
    name for name in BIOME_NAMES
    if name != "NORMAL" and name not in EVENT_BIOMES and name not in RARE_BIOMES
)
BIOME_MENTION_RARE_NAMES = tuple(
    name for name in BIOME_NAMES
    if name in RARE_BIOMES and name not in EVENT_BIOMES
)


class WorkerSignals(QObject):
    finished = Signal(object)
    failed = Signal(str)


class FunctionWorker(QRunnable):
    def __init__(self, function):
        super().__init__()
        self.function = function
        self.signals = WorkerSignals()

    @Slot()
    def run(self):
        # QRunnable instances can outlive the work they execute while Qt
        # finishes delivering queued signals. Release the callable immediately
        # and keep its captured frame/window references only for this run.
        function = self.function
        self.function = None
        result = None
        try:
            result = function()
            self.signals.finished.emit(result)
        except Exception as exc:
            self.signals.failed.emit(str(exc))
        finally:
            function = None
            result = None
            self.function = None


class ClickableFrame(QFrame):
    clicked = Signal()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)

BASE_DIR = Path(__file__).resolve().parent
ICON_DIR = BASE_DIR / "assets" / "icons"
HERO_IMAGE = BASE_DIR / "assets" / "hero-orb.svg"
APP_ICON_PATH = BASE_DIR / "anchor_icon.png"


def load_app_icon() -> QIcon:
    """Load the anchor icon used by Jane’s window, app, and system tray."""
    return QIcon(str(APP_ICON_PATH)) if APP_ICON_PATH.is_file() else QIcon()


def recognize_chromatic_or_library(
    frames,
    library=None,
    virtual_diagnostics=None,
    frame_times=None,
    white_reference=None,
    final_check=False,
):
    """Check for a white opening sample followed by a delayed blue/green change."""
    virtual_fatal = detect_virtual_fatal_error_center_color(
        frames,
        frame_times=frame_times,
        final_check=final_check,
    )
    virtual_debug = {
        key: value for key, value in virtual_fatal.items()
        if key not in ("name",)
    }

    # VFE only arms when the opening white sample forms a radial star inside
    # the fixed center ROI. A delayed blue/green phase is still required.
    if not final_check and (
        virtual_fatal.get("candidate") or virtual_fatal.get("detected")
    ):
        return {
            "name": None,
            "_virtual_fatal_error_candidate": True,
            "_virtual_fatal_error_diagnostics": virtual_debug,
            "_virtual_fatal_error_reference": None,
        }

    if (
        final_check
        and virtual_fatal.get("white_start")
        and virtual_fatal.get("detected")
    ):
        # The center ROI has already validated the white star's radial tips.
        # Confirm only after the delayed blue/green phase; do not run a second
        # full-frame template matcher.
        result = {
            "name": "Virtual: Fatal Error",
            "tier": None,
            "rarity": None,
            "recognition_basis": "center_radial_white_to_blue_green",
            "confidence": virtual_fatal.get("confidence", 0.98),
            "visual_score": virtual_fatal.get("visual_score", 0.98),
            "stability": virtual_fatal.get("stability", 1.0),
            "votes": virtual_fatal.get("votes", 0),
            "samples": virtual_fatal.get("samples", len(frames)),
            "virtual_sequence": virtual_debug,
            "_virtual_fatal_error_diagnostics": virtual_debug,
            "_virtual_fatal_error_star_diagnostics": {
                "detected": True,
                "white_start": True,
                "reason": (
                    "Opening white sample has 4–12 radial tips in the fixed "
                    "center ROI; delayed center color confirmed blue/green."
                ),
            },
        }
        if library is not None and library.ready:
            metadata = next(
                (
                    aura for aura in library.auras
                    if str(aura.get("name", "")).casefold()
                    in ("virtual: fatal error", "virtual fatal error")
                ),
                None,
            )
            if metadata is not None:
                result["tier"] = metadata.get("tier")
                result["rarity"] = metadata.get("rarity")
        return result
    elif final_check and virtual_fatal.get("white_start"):
        virtual_debug = {
            **virtual_debug,
            "reason": (
                "radial white opening star found, but no blue/green phase "
                "was confirmed 5.5–8.5 seconds after that white sample"
            ),
        }
    elif final_check:
        virtual_debug = {
            **virtual_debug,
            "reason": (
                "no radial white opening star at the center; VFE sequence not armed"
            ),
        }

    chromatic = detect_chromatic_center_color(
        frames,
        frame_times=frame_times,
        include_diagnostics=True,
    )
    if chromatic.get("detected"):
        if library is not None and library.ready:
            metadata = next(
                (
                    aura for aura in library.auras
                    if str(aura.get("name", "")).casefold() == "chromatic"
                ),
                None,
            )
            if metadata is not None:
                chromatic["tier"] = metadata.get("tier")
                chromatic["rarity"] = metadata.get("rarity")
        return chromatic

    # A partial multi-color sweep must not be mislabeled as a static local aura.
    # The later verification pass gets the full captured sequence before the
    # result is either confirmed as Chromatic or allowed to fall through.
    if chromatic.get("chromatic_candidate"):
        return {
            "name": None,
            "_chromatic_diagnostics": chromatic,
        }

    if library is None or not library.ready:
        return {
            "name": None,
            "_chromatic_diagnostics": (
                chromatic if chromatic.get("center_color_samples") else None
            ),
            "_virtual_fatal_error_diagnostics": virtual_debug,
            "_unknown_aura_reference_miss": should_flag_unknown_aura(frames, None),
        }

    result = library.recognize(frames)
    if result is not None:
        if chromatic.get("center_color_samples"):
            result["_chromatic_diagnostics"] = chromatic
        result["_virtual_fatal_error_diagnostics"] = virtual_debug
        return result

    return {
        "name": None,
        "_chromatic_diagnostics": (
            chromatic if chromatic.get("center_color_samples") else None
        ),
        "_virtual_fatal_error_diagnostics": virtual_debug,
        "_unknown_aura_reference_miss": should_flag_unknown_aura(frames, result),
    }



@lru_cache(maxsize=1)
def _get_win32_apis():
    """Load Windows DLL wrappers once instead of rebuilding them per frame."""
    if sys.platform != "win32":
        return None, None
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)

    user32.GetWindowRect.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(wintypes.RECT)
    ]
    user32.GetWindowRect.restype = ctypes.c_int
    user32.GetDC.argtypes = [ctypes.c_void_p]
    user32.GetDC.restype = ctypes.c_void_p
    user32.ReleaseDC.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    user32.ReleaseDC.restype = ctypes.c_int
    user32.PrintWindow.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, wintypes.UINT
    ]
    user32.PrintWindow.restype = ctypes.c_int

    gdi32.CreateCompatibleDC.argtypes = [ctypes.c_void_p]
    gdi32.CreateCompatibleDC.restype = ctypes.c_void_p
    gdi32.CreateCompatibleBitmap.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int
    ]
    gdi32.CreateCompatibleBitmap.restype = ctypes.c_void_p
    gdi32.SelectObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    gdi32.SelectObject.restype = ctypes.c_void_p
    gdi32.BitBlt.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, wintypes.DWORD,
    ]
    gdi32.BitBlt.restype = ctypes.c_int
    gdi32.GetDIBits.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, wintypes.UINT, wintypes.UINT,
        ctypes.c_void_p, ctypes.POINTER(_BitmapInfo), wintypes.UINT
    ]
    gdi32.GetDIBits.restype = ctypes.c_int
    gdi32.DeleteObject.argtypes = [ctypes.c_void_p]
    gdi32.DeleteObject.restype = ctypes.c_int
    gdi32.DeleteDC.argtypes = [ctypes.c_void_p]
    gdi32.DeleteDC.restype = ctypes.c_int
    return user32, gdi32


class _BitmapInfoHeader(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class _BitmapInfo(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", _BitmapInfoHeader),
        ("bmiColors", wintypes.DWORD * 3),
    ]


def _resize_bgra_max_dimension(frame, max_dimension):
    if (
        max_dimension is None
        or max_dimension <= 0
        or frame is None
        or frame.size == 0
    ):
        return frame
    height, width = frame.shape[:2]
    longest_side = max(width, height)
    if longest_side <= max_dimension:
        return frame
    scale = float(max_dimension) / float(longest_side)
    return cv2.resize(
        frame,
        (
            max(1, round(width * scale)),
            max(1, round(height * scale)),
        ),
        interpolation=cv2.INTER_AREA,
    )


def _prepare_captured_bgra(
    bgra,
    include_color=True,
    include_gray=True,
    max_dimension=None,
    color_max_dimension=None,
    gray_max_dimension=None,
    return_bgra=False,
):
    """Prepare independent color/gray outputs from one BGRA capture."""
    if bgra is None or not isinstance(bgra, np.ndarray) or bgra.size == 0:
        return None, None

    if max_dimension is not None:
        if color_max_dimension is None:
            color_max_dimension = max_dimension
        if gray_max_dimension is None:
            gray_max_dimension = max_dimension

    if color_max_dimension is None:
        color_max_dimension = gray_max_dimension
    if gray_max_dimension is None and include_gray:
        gray_max_dimension = color_max_dimension

    color_bgra = _resize_bgra_max_dimension(
        bgra, color_max_dimension
    )
    gray = None
    if include_gray:
        gray_bgra = (
            color_bgra
            if gray_max_dimension == color_max_dimension
            else _resize_bgra_max_dimension(bgra, gray_max_dimension)
        )
        gray = cv2.cvtColor(gray_bgra, cv2.COLOR_BGRA2GRAY)
        if gray.size == 0 or float(np.std(gray)) < 1.2:
            return None, None

    if return_bgra:
        color = np.ascontiguousarray(color_bgra).copy()
    elif include_color:
        color = cv2.cvtColor(color_bgra, cv2.COLOR_BGRA2RGB)
    else:
        color = None
    return gray, color


def _star_scan_record_rgb(record):
    """Return a stable RGB image from a retained RGB or BGRA pre-roll record."""
    if not isinstance(record, dict):
        return None
    rgb = record.get("color")
    if isinstance(rgb, np.ndarray) and rgb.size:
        return rgb
    bgra = record.get("bgra")
    if isinstance(bgra, np.ndarray) and bgra.size:
        return cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGB)
    return None


_CAPTURE_THREAD_STATE = threading.local()

# One live DXGI stream is shared by capture requests. Reading the newest
# buffered frame avoids replaying an older one-shot acquisition.
_DXCAM_STATE_LOCK = threading.RLock()
_DXCAM_CAMERA = None
_DXCAM_REGION = None
_DXCAM_LAST_FRAME_TIMESTAMP = None


def _stop_dxcam_stream(release=False):
    """Stop the shared DXGI stream, optionally releasing its camera."""
    global _DXCAM_CAMERA, _DXCAM_REGION, _DXCAM_LAST_FRAME_TIMESTAMP

    with _DXCAM_STATE_LOCK:
        camera = _DXCAM_CAMERA
        if camera is None:
            return

        try:
            if getattr(camera, "is_capturing", False):
                camera.stop()
        except Exception:
            pass

        if release:
            try:
                camera.release()
            except Exception:
                pass
            _DXCAM_CAMERA = None
            _DXCAM_REGION = None
            _DXCAM_LAST_FRAME_TIMESTAMP = None


def release_capture_thread_resources():
    """Release GDI and DXGI objects owned by the dedicated capture thread."""
    session = getattr(_CAPTURE_THREAD_STATE, "gdi_session", None)
    if session is not None:
        try:
            session.close()
        except Exception:
            pass
        finally:
            try:
                delattr(_CAPTURE_THREAD_STATE, "gdi_session")
            except AttributeError:
                pass

    _stop_dxcam_stream(release=True)


def release_dxcam_camera_worker_task():
    """Backward-compatible helper for releasing the shared DXcam stream."""
    release_capture_thread_resources()


class _WindowsGdiCaptureSession:
    """Reusable GDI resources owned by one capture thread."""

    def __init__(self):
        self.user32, self.gdi32 = _get_win32_apis()
        self.screen_dc = self.user32.GetDC(None)
        self.memory_dc = None
        self.bitmap = None
        self.default_object = None
        self.width = 0
        self.height = 0
        self.pixel_buffer = None
        self.pixel_buffer_size = 0

        if self.screen_dc:
            self.memory_dc = self.gdi32.CreateCompatibleDC(self.screen_dc)
        if not self.screen_dc or not self.memory_dc:
            self.close()
            raise OSError("Could not create a reusable Windows capture context.")

    def _ensure_surface(self, width, height):
        if (
            self.bitmap is not None
            and self.width == width
            and self.height == height
            and self.pixel_buffer is not None
        ):
            return True

        new_bitmap = self.gdi32.CreateCompatibleBitmap(
            self.screen_dc, width, height
        )
        if not new_bitmap:
            return False

        previously_selected = self.gdi32.SelectObject(
            self.memory_dc, new_bitmap
        )
        if not previously_selected:
            self.gdi32.DeleteObject(new_bitmap)
            return False

        if self.bitmap is None:
            self.default_object = previously_selected
        else:
            # The old bitmap has been deselected and can now be released.
            self.gdi32.DeleteObject(self.bitmap)

        self.bitmap = new_bitmap
        self.width = width
        self.height = height
        self.pixel_buffer_size = width * height * 4
        self.pixel_buffer = (
            ctypes.c_ubyte * self.pixel_buffer_size
        )()
        return True

    def capture(
        self,
        hwnd,
        rect,
        include_color=True,
        include_gray=True,
        max_dimension=None,
        capture_desktop=False,
        color_max_dimension=None,
        gray_max_dimension=None,
        return_bgra=False,
    ):
        width = rect.right - rect.left
        height = rect.bottom - rect.top
        if (
            width < 2 or height < 2
            or width > 6000 or height > 6000
            or not self._ensure_surface(width, height)
        ):
            return None, None

        if capture_desktop:
            rendered = self.gdi32.BitBlt(
                self.memory_dc,
                0,
                0,
                width,
                height,
                self.screen_dc,
                rect.left,
                rect.top,
                0x40CC0020,
            )
        else:
            rendered = self.user32.PrintWindow(
                hwnd, self.memory_dc, 0x00000002
            )
            if not rendered:
                rendered = self.user32.PrintWindow(
                    hwnd, self.memory_dc, 0
                )

        if not rendered:
            return None, None

        info = _BitmapInfo()
        info.bmiHeader.biSize = ctypes.sizeof(_BitmapInfoHeader)
        info.bmiHeader.biWidth = width
        info.bmiHeader.biHeight = -height
        info.bmiHeader.biPlanes = 1
        info.bmiHeader.biBitCount = 32
        info.bmiHeader.biCompression = 0
        info.bmiHeader.biSizeImage = self.pixel_buffer_size

        # GetDIBits requires the bitmap to be deselected. Always reselect it
        # afterwards so the same GDI surface can be reused on the next frame.
        selected_object = self.gdi32.SelectObject(
            self.memory_dc, self.default_object
        )
        if not selected_object:
            return None, None

        try:
            copied_lines = self.gdi32.GetDIBits(
                self.memory_dc,
                self.bitmap,
                0,
                height,
                ctypes.cast(self.pixel_buffer, ctypes.c_void_p),
                ctypes.byref(info),
                0,
            )
        finally:
            self.gdi32.SelectObject(self.memory_dc, self.bitmap)

        if copied_lines <= 0:
            return None, None

        bgra = np.ctypeslib.as_array(self.pixel_buffer).reshape(
            height, width, 4
        )
        return _prepare_captured_bgra(
            bgra,
            include_color=include_color,
            include_gray=include_gray,
            max_dimension=max_dimension,
            color_max_dimension=color_max_dimension,
            gray_max_dimension=gray_max_dimension,
            return_bgra=return_bgra,
        )

    def close(self):
        try:
            if self.memory_dc and self.bitmap and self.default_object:
                self.gdi32.SelectObject(
                    self.memory_dc, self.default_object
                )
            if self.bitmap and self.gdi32:
                self.gdi32.DeleteObject(self.bitmap)
            if self.memory_dc and self.gdi32:
                self.gdi32.DeleteDC(self.memory_dc)
            if self.screen_dc and self.user32:
                self.user32.ReleaseDC(None, self.screen_dc)
        except (AttributeError, OSError, TypeError, ValueError):
            pass
        finally:
            self.bitmap = None
            self.memory_dc = None
            self.screen_dc = None
            self.pixel_buffer = None

    def __del__(self):
        self.close()


def icon(name: str) -> QIcon:
    """Load an SVG icon from the app's assets folder."""
    path = ICON_DIR / name
    return QIcon(str(path)) if path.exists() else QIcon()


def find_roblox_window():
    """Return (window_handle, title) for a visible Roblox game window."""
    if sys.platform != "win32":
        return None, None

    try:
        from ctypes import wintypes

        user32, _gdi32 = _get_win32_apis()
        user32.IsWindowVisible.argtypes = [wintypes.HWND]
        user32.IsWindowVisible.restype = wintypes.BOOL
        user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
        user32.GetWindowTextLengthW.restype = ctypes.c_int
        user32.GetWindowTextW.argtypes = [
            wintypes.HWND, wintypes.LPWSTR, ctypes.c_int
        ]
        user32.GetWindowTextW.restype = ctypes.c_int

        matches = []
        enum_windows_proc = ctypes.WINFUNCTYPE(
            wintypes.BOOL, wintypes.HWND, wintypes.LPARAM
        )

        def visit_window(hwnd, _lparam):
            if not user32.IsWindowVisible(hwnd):
                return True

            title_length = user32.GetWindowTextLengthW(hwnd)
            if title_length <= 0:
                return True

            title_buffer = ctypes.create_unicode_buffer(title_length + 1)
            user32.GetWindowTextW(hwnd, title_buffer, len(title_buffer))
            title = title_buffer.value.strip()
            lowered = title.casefold()

            if "roblox" in lowered and "studio" not in lowered:
                handle = getattr(hwnd, "value", hwnd)
                matches.append((int(handle), title))

            return True

        callback = enum_windows_proc(visit_window)
        user32.EnumWindows(callback, 0)
        return matches[0] if matches else (None, None)
    except (AttributeError, OSError, TypeError, ValueError):
        return None, None


def get_window_rect(window_handle):
    if sys.platform != "win32" or not window_handle:
        return None
    try:
        from ctypes import wintypes

        user32, _gdi32 = _get_win32_apis()
        user32.GetWindowRect.argtypes = [
            wintypes.HWND, ctypes.POINTER(wintypes.RECT)
        ]
        user32.GetWindowRect.restype = wintypes.BOOL
        rect = wintypes.RECT()
        if not user32.GetWindowRect(
            wintypes.HWND(int(window_handle)), ctypes.byref(rect)
        ):
            return None
        return (rect.left, rect.top, rect.right, rect.bottom)
    except (AttributeError, OSError, TypeError, ValueError):
        return None


def window_is_valid(window_handle):
    if sys.platform != "win32" or not window_handle:
        return False
    try:
        user32, _gdi32 = _get_win32_apis()
        user32.IsWindow.argtypes = [ctypes.c_void_p]
        user32.IsWindow.restype = ctypes.c_int
        return bool(user32.IsWindow(ctypes.c_void_p(int(window_handle))))
    except (AttributeError, OSError, TypeError, ValueError):
        return False


def window_is_offscreen(window_handle):
    rect = get_window_rect(window_handle)
    if rect is None:
        return False
    left, top, right, bottom = rect

    if sys.platform != "win32":
        return False

    try:
        user32, _gdi32 = _get_win32_apis()
        user32.GetSystemMetrics.argtypes = [ctypes.c_int]
        user32.GetSystemMetrics.restype = ctypes.c_int
        virtual_left = user32.GetSystemMetrics(76)   # SM_XVIRTUALSCREEN
        virtual_top = user32.GetSystemMetrics(77)    # SM_YVIRTUALSCREEN
        virtual_width = user32.GetSystemMetrics(78)  # SM_CXVIRTUALSCREEN
        virtual_height = user32.GetSystemMetrics(79) # SM_CYVIRTUALSCREEN
        virtual_right = virtual_left + virtual_width
        virtual_bottom = virtual_top + virtual_height

        return (
            right <= virtual_left
            or left >= virtual_right
            or bottom <= virtual_top
            or top >= virtual_bottom
        )
    except (AttributeError, OSError, TypeError, ValueError):
        return False


def move_window_no_activate(window_handle, x, y, width, height):
    if sys.platform != "win32" or not window_handle:
        return False
    try:
        from ctypes import wintypes

        user32, _gdi32 = _get_win32_apis()
        user32.SetWindowPos.argtypes = [
            wintypes.HWND, wintypes.HWND,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            wintypes.UINT,
        ]
        user32.SetWindowPos.restype = wintypes.BOOL

        # NOZORDER | NOACTIVATE; synchronous so the next capture sees
        # the new bounds. The Roblox window must already be visible.
        flags = 0x0004 | 0x0010

        return bool(user32.SetWindowPos(
            wintypes.HWND(int(window_handle)),
            None,
            int(x), int(y), int(width), int(height),
            flags,
        ))
    except (AttributeError, OSError, TypeError, ValueError):
        return False


def window_is_maximized(window_handle):
    if sys.platform != "win32" or not window_handle:
        return False
    try:
        user32, _gdi32 = _get_win32_apis()
        user32.IsZoomed.argtypes = [ctypes.c_void_p]
        user32.IsZoomed.restype = ctypes.c_int
        return bool(user32.IsZoomed(ctypes.c_void_p(int(window_handle))))
    except (AttributeError, OSError, TypeError, ValueError):
        return False


def window_is_minimized(window_handle):
    if sys.platform != "win32" or not window_handle:
        return False
    try:
        user32, _gdi32 = _get_win32_apis()
        user32.IsIconic.argtypes = [ctypes.c_void_p]
        user32.IsIconic.restype = ctypes.c_int
        return bool(user32.IsIconic(ctypes.c_void_p(int(window_handle))))
    except (AttributeError, OSError, TypeError, ValueError):
        return False


def _frame_from_qimage(image, include_color=True):
    """Convert a captured Qt image to grayscale, with optional RGB pixels."""
    if image is None or image.isNull():
        return None, None

    gray_image = image.convertToFormat(QImage.Format.Format_Grayscale8)
    gray_bits = gray_image.constBits()
    if hasattr(gray_bits, "setsize"):
        gray_bits.setsize(gray_image.sizeInBytes())
    gray_rows = np.frombuffer(gray_bits, dtype=np.uint8).reshape(
        gray_image.height(), gray_image.bytesPerLine()
    )
    gray = gray_rows[:, :gray_image.width()].copy()
    if gray.size == 0 or float(np.std(gray)) < 1.2:
        return None, None
    if not include_color:
        return gray, None

    rgb_image = image.convertToFormat(QImage.Format.Format_RGB888)
    rgb_bits = rgb_image.constBits()
    if hasattr(rgb_bits, "setsize"):
        rgb_bits.setsize(rgb_image.sizeInBytes())
    rgb_rows = np.frombuffer(rgb_bits, dtype=np.uint8).reshape(
        rgb_image.height(), rgb_image.bytesPerLine()
    )
    rgb = rgb_rows[:, :rgb_image.width() * 3].reshape(
        rgb_image.height(), rgb_image.width(), 3
    ).copy()
    return gray, rgb
def _capture_with_printwindow(
    window_handle,
    include_color=True,
    include_gray=True,
    max_dimension=None,
    capture_desktop=False,
    color_max_dimension=None,
    gray_max_dimension=None,
    return_bgra=False,
):
    """Capture with thread-local GDI resources reused from the prior frame."""
    if sys.platform != "win32" or not window_handle:
        return None, None

    user32, _gdi32 = _get_win32_apis()
    hwnd = ctypes.c_void_p(int(window_handle))
    rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None, None

    session = getattr(_CAPTURE_THREAD_STATE, "gdi_session", None)
    if session is None:
        try:
            session = _WindowsGdiCaptureSession()
        except (OSError, AttributeError, TypeError):
            return None, None
        _CAPTURE_THREAD_STATE.gdi_session = session

    return session.capture(
        hwnd,
        rect,
        include_color=include_color,
        include_gray=include_gray,
        max_dimension=max_dimension,
        capture_desktop=capture_desktop,
        color_max_dimension=color_max_dimension,
        gray_max_dimension=gray_max_dimension,
        return_bgra=return_bgra,
    )


def _capture_with_dxcam(
    rect,
    include_color=True,
    include_gray=True,
    color_max_dimension=960,
    gray_max_dimension=560,
    return_bgra=False,
):
    """Capture the newest visible primary-monitor frame through a live DXGI stream."""
    if sys.platform != "win32" or dxcam is None:
        return None, None

    left, top, right, bottom = (
        int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)
    )
    width = right - left
    height = bottom - top
    if width < 2 or height < 2:
        return None, None

    user32, _gdi32 = _get_win32_apis()
    user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    user32.GetSystemMetrics.restype = ctypes.c_int
    screen_width = user32.GetSystemMetrics(0)
    screen_height = user32.GetSystemMetrics(1)

    # DXcam's default output is the primary monitor. Secondary-monitor or
    # partly off-screen windows continue through the existing GDI fallback.
    if (
        left < 0 or top < 0
        or right > screen_width or bottom > screen_height
    ):
        return None, None

    now = time.monotonic()
    retry_after = float(
        getattr(_CAPTURE_THREAD_STATE, "dxcam_retry_after", 0.0)
    )
    if now < retry_after:
        return None, None

    global _DXCAM_CAMERA, _DXCAM_REGION, _DXCAM_LAST_FRAME_TIMESTAMP
    requested_region = (left, top, right, bottom)
    _CAPTURE_THREAD_STATE.dxcam_no_new_frame = False
    _CAPTURE_THREAD_STATE.dxcam_frame_timestamp = None

    try:
        with _DXCAM_STATE_LOCK:
            camera = _DXCAM_CAMERA
            if camera is None:
                camera = dxcam.create(
                    output_idx=None,
                    output_color="BGRA",
                    max_buffer_len=4,
                    backend="dxgi",
                )
                if camera is None:
                    raise RuntimeError("DXcam could not create a camera.")
                _DXCAM_CAMERA = camera
                _DXCAM_REGION = None
                _DXCAM_LAST_FRAME_TIMESTAMP = None

            # A window move/resize changes the Desktop Duplication region.
            if (
                getattr(camera, "is_capturing", False)
                and _DXCAM_REGION != requested_region
            ):
                camera.stop()
                _DXCAM_LAST_FRAME_TIMESTAMP = None

            if not getattr(camera, "is_capturing", False):
                camera.start(
                    region=requested_region,
                    target_fps=30,
                    video_mode=False,
                )
                _DXCAM_REGION = requested_region
                _DXCAM_LAST_FRAME_TIMESTAMP = None

            # While streaming, grab(copy=True) peeks the newest ring-buffer
            # frame (LIFO), never an older queued frame.
            frame = camera.grab(copy=True)
            frame_timestamp = camera.latest_frame_time

            if frame is None or frame_timestamp is None:
                _CAPTURE_THREAD_STATE.dxcam_no_new_frame = True
                return None, None

            frame_timestamp = float(frame_timestamp)
            if (
                _DXCAM_LAST_FRAME_TIMESTAMP is not None
                and frame_timestamp <= _DXCAM_LAST_FRAME_TIMESTAMP
            ):
                # The desktop has not presented a newer frame.
                _CAPTURE_THREAD_STATE.dxcam_no_new_frame = True
                return None, None

            received_at = time.monotonic()
            # DXGI LastPresentTime is based on the Windows performance counter.
            # Reject a delayed frame rather than mislabel it as current.
            frame_age = received_at - frame_timestamp
            if 0.0 <= frame_age <= 60.0 and frame_age > 0.35:
                _CAPTURE_THREAD_STATE.dxcam_no_new_frame = True
                _CAPTURE_THREAD_STATE.dxcam_stale_frame_ms = frame_age * 1000.0
                return None, None

            _DXCAM_LAST_FRAME_TIMESTAMP = frame_timestamp
            _CAPTURE_THREAD_STATE.dxcam_frame_timestamp = (
                frame_timestamp
                if abs(received_at - frame_timestamp) <= 60.0
                else received_at
            )
    except Exception:
        _stop_dxcam_stream(release=True)
        _CAPTURE_THREAD_STATE.dxcam_retry_after = now + 5.0
        return None, None
    if (
        not isinstance(frame, np.ndarray)
        or frame.size == 0
        or frame.ndim != 3
        or frame.shape[2] < 4
    ):
        return None, None

    # grab(copy=True) returned an owned snapshot of the newest buffered frame.
    frame = frame[:height, :width, :4]
    if frame.shape[0] != height or frame.shape[1] != width:
        return None, None

    return _prepare_captured_bgra(
        frame,
        include_color=include_color,
        include_gray=include_gray,
        color_max_dimension=color_max_dimension,
        gray_max_dimension=gray_max_dimension,
        return_bgra=return_bgra,
    )


def capture_window_frame_background(
    window_handle,
    include_gray=True,
    max_dimension=560,
    color_max_dimension=None,
    gray_max_dimension=None,
    return_bgra=False,
):
    """Capture a Roblox frame in the background with separate color/gray sizes."""
    if not window_handle or not window_is_valid(window_handle):
        return None, None, "Window not found", False, 1.0

    minimized = window_is_minimized(window_handle)
    offscreen = window_is_offscreen(window_handle)
    rect_tuple = get_window_rect(window_handle)
    if rect_tuple is None:
        return None, None, "Window bounds unavailable", minimized, 1.0

    left, top, right, bottom = rect_tuple
    width = max(1, right - left)
    height = max(1, bottom - top)

    if color_max_dimension is None:
        color_max_dimension = max_dimension
    if gray_max_dimension is None and include_gray:
        gray_max_dimension = max_dimension

    scale_dimension = (
        gray_max_dimension if include_gray and gray_max_dimension
        else color_max_dimension
    )
    display_scale = (
        min(1.0, float(scale_dimension) / max(width, height))
        if scale_dimension and scale_dimension > 0
        else 1.0
    )

    user32, _gdi32 = _get_win32_apis()
    user32.GetForegroundWindow.restype = ctypes.c_void_p
    foreground = user32.GetForegroundWindow()
    is_foreground = foreground == ctypes.c_void_p(int(window_handle)).value

    if not minimized and not offscreen and is_foreground:
        gray, color = _capture_with_dxcam(
            wintypes.RECT(left, top, right, bottom),
            include_color=True,
            include_gray=include_gray,
            color_max_dimension=color_max_dimension,
            gray_max_dimension=gray_max_dimension,
            return_bgra=return_bgra,
        )
        if color is not None:
            return (
                gray, color, "DXGI Desktop Duplication · latest frame",
                minimized, display_scale,
            )
        if getattr(_CAPTURE_THREAD_STATE, "dxcam_no_new_frame", False):
            stale_ms = float(
                getattr(_CAPTURE_THREAD_STATE, "dxcam_stale_frame_ms", 0.0)
            )
            source = (
                f"DXGI stale frame skipped · {stale_ms:.0f} ms"
                if stale_ms > 0.0 else "DXGI waiting for a new frame"
            )
            return None, None, source, minimized, display_scale
    else:
        # Do not leave the 60 FPS stream running while Roblox is hidden,
        # minimized, or parked off-screen.
        _stop_dxcam_stream(release=False)

    if minimized or offscreen:
        capture_modes = (False,)
    elif is_foreground:
        capture_modes = (True, False)
    else:
        capture_modes = (False, True)

    for capture_desktop in capture_modes:
        gray, color = _capture_with_printwindow(
            window_handle,
            include_color=True,
            include_gray=include_gray,
            capture_desktop=capture_desktop,
            color_max_dimension=color_max_dimension,
            gray_max_dimension=gray_max_dimension,
            return_bgra=return_bgra,
        )
        if color is not None:
            if minimized:
                source = "PrintWindow · minimized"
            elif offscreen:
                source = "PrintWindow · parked off-screen"
            else:
                source = (
                    "Desktop BitBlt" if capture_desktop else "PrintWindow"
                )
            return gray, color, source, minimized, display_scale

    return (
        None, None,
        "Window capture returned no usable frame",
        minimized, display_scale,
    )


def capture_frame_worker_task(
    window_handle,
    include_gray=True,
    capture_mode=None,
):
    """Capture the correct quality profile without blocking the Qt UI thread."""
    if capture_mode is None:
        capture_mode = "star_scan" if include_gray else "aura_reveal"

    if capture_mode == "star_scan":
        color_max_dimension = 960
        gray_max_dimension = 560
        return_bgra = True
    elif capture_mode == "aura_reveal":
        color_max_dimension = 960
        gray_max_dimension = None
        return_bgra = False
    else:
        color_max_dimension = 560
        gray_max_dimension = None
        return_bgra = False

    started_at = time.monotonic()
    _CAPTURE_THREAD_STATE.dxcam_frame_timestamp = None
    _CAPTURE_THREAD_STATE.dxcam_stale_frame_ms = 0.0
    gray, color, source, minimized, display_scale = (
        capture_window_frame_background(
            window_handle,
            include_gray=include_gray,
            color_max_dimension=color_max_dimension,
            gray_max_dimension=gray_max_dimension,
            return_bgra=return_bgra,
        )
    )
    capture_finished_at = time.monotonic()
    dxcam_timestamp = getattr(
        _CAPTURE_THREAD_STATE, "dxcam_frame_timestamp", None
    )
    captured_at = (
        float(dxcam_timestamp)
        if isinstance(dxcam_timestamp, (int, float))
        else capture_finished_at
    )
    return {
        "gray": gray,
        "color": color,
        "color_format": "BGRA" if return_bgra else "RGB",
        "source": source,
        "minimized": minimized,
        "display_scale": display_scale,
        "captured_at": captured_at,
        "capture_ms": (capture_finished_at - started_at) * 1000.0,
    }



def capture_window_frame(window_handle, include_color=True):
    """Capture grayscale for the Roll button and RGB for aura recognition."""
    if not window_handle:
        return None, None, "Window not found", False

    minimized = window_is_minimized(window_handle)
    offscreen = window_is_offscreen(window_handle)

    if offscreen and not minimized:
        gray, color = _capture_with_printwindow(window_handle, include_color=include_color)
        if gray is not None:
            return gray, color, "PrintWindow · parked off-screen", False
        return (
            None, None,
            "Roblox is parked off-screen, but Windows returned no fresh frame.",
            False,
        )

    if minimized:
        gray, color = _capture_with_printwindow(window_handle, include_color=include_color)
        if gray is not None:
            return gray, color, "PrintWindow · minimized", True
        return (
            None, None,
            "Roblox is minimized, but Windows returned no fresh frame.",
            True,
        )

    try:
        for screen in QGuiApplication.screens():
            pixmap = screen.grabWindow(int(window_handle))
            if not pixmap.isNull():
                gray, color = _frame_from_qimage(pixmap.toImage(), include_color=include_color)
                if gray is not None:
                    return gray, color, "Window capture", False
    except (RuntimeError, ValueError, TypeError):
        pass

    gray, color = _capture_with_printwindow(window_handle, include_color=include_color)
    if gray is not None:
        return gray, color, "PrintWindow", False

    return None, None, "Window capture returned no usable frame.", False


def load_roll_button_template():
    """Decode the bundled reference image for local screenshot matching."""
    template_path = BASE_DIR / "assets" / "roll_button_template.jpg.b64"
    if not template_path.exists():
        return None

    try:
        encoded = template_path.read_text(encoding="ascii").strip()
        image_bytes = base64.b64decode(encoded, validate=True)
        return cv2.imdecode(
            np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_GRAYSCALE
        )
    except (OSError, ValueError, cv2.error):
        return None


_ROLL_TEMPLATE_SCALES = (
    0.75, 0.90, 1.05, 1.20, 1.40, 1.60, 1.80, 2.00, 2.20, 2.40,
)
_ROLL_TEMPLATE_VARIANT_CACHE = {}


def _get_roll_template_variants(template, display_scale=1.0):
    """Reuse resized Roll templates between scans; pixel sizes match old logic."""
    if template is None or not isinstance(template, np.ndarray) or template.size == 0:
        return ()

    scale = max(0.01, min(1.0, float(display_scale)))
    cache_key = (id(template), scale)
    cached = _ROLL_TEMPLATE_VARIANT_CACHE.get(cache_key)
    if cached is not None and cached[0] is template:
        return cached[1]

    base = template
    if scale < 1.0:
        base = cv2.resize(
            template,
            (
                max(1, round(template.shape[1] * scale)),
                max(1, round(template.shape[0] * scale)),
            ),
            interpolation=cv2.INTER_AREA,
        )

    template_h, template_w = base.shape[:2]
    variants = []
    for match_scale in _ROLL_TEMPLATE_SCALES:
        width = max(1, round(template_w * match_scale))
        height = max(1, round(template_h * match_scale))
        interpolation = (
            cv2.INTER_AREA if match_scale < 1.0 else cv2.INTER_CUBIC
        )
        scaled = cv2.resize(
            base,
            (width, height),
            interpolation=interpolation,
        )
        variants.append((scaled, width, height))

    # Only a handful of window sizes are used in practice. Bound the cache so
    # changing monitor/window resolution cannot accumulate old variants.
    _ROLL_TEMPLATE_VARIANT_CACHE[cache_key] = (template, tuple(variants))
    while len(_ROLL_TEMPLATE_VARIANT_CACHE) > 6:
        oldest_key = next(iter(_ROLL_TEMPLATE_VARIANT_CACHE))
        if oldest_key == cache_key and len(_ROLL_TEMPLATE_VARIANT_CACHE) == 1:
            break
        _ROLL_TEMPLATE_VARIANT_CACHE.pop(oldest_key, None)
    return _ROLL_TEMPLATE_VARIANT_CACHE[cache_key][1]


def find_roll_button_match(screen_image, template, display_scale=1.0):
    """Find the Roll UI using cached scales without changing match thresholds."""
    if (
        screen_image is None
        or not isinstance(screen_image, np.ndarray)
        or screen_image.size == 0
        or template is None
    ):
        return False, 0.0

    frame_h, frame_w = screen_image.shape[:2]
    best_score = 0.0
    for scaled, width, height in _get_roll_template_variants(
        template, display_scale
    ):
        if width > frame_w or height > frame_h:
            continue
        result = cv2.matchTemplate(
            screen_image, scaled, cv2.TM_CCOEFF_NORMED
        )
        _minimum, maximum, _min_location, _max_location = cv2.minMaxLoc(result)
        best_score = max(best_score, float(maximum))
        # Once a scale produces a near-perfect match, evaluating larger
        # scales cannot materially improve the detection decision.
        if best_score >= 0.93:
            break

    return best_score >= 0.76, best_score


class Card(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Card")


class StatusPulseIndicator(QWidget):
    """Status dot that emits a short expanding ring when its state changes."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(28, 24)
        self._online = False
        self._wave_frame = 24
        self._wave_timer = QTimer(self)
        self._wave_timer.setInterval(16)
        self._wave_timer.timeout.connect(self._advance_wave)

    def set_online(self, online, animate=False):
        changed = self._online != bool(online)
        self._online = bool(online)
        if changed and animate:
            self._wave_frame = 0
            self._wave_timer.start()
        self.update()

    def _advance_wave(self):
        self._wave_frame += 1
        if self._wave_frame >= 24:
            self._wave_frame = 24
            self._wave_timer.stop()
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        center = QPointF(self.width() / 2, self.height() / 2)
        color = QColor("#61d6a5" if self._online else "#d6a45f")

        # A faint halo keeps the status dot visible without drawing attention.
        halo = QColor(color)
        halo.setAlpha(34)
        painter.setPen(Qt.NoPen)
        painter.setBrush(halo)
        painter.drawEllipse(center, 8.0, 8.0)

        # Two light rings create a tiny shockwave when Roblox opens or closes.
        if self._wave_frame < 24:
            progress = self._wave_frame / 24.0
            wave = QColor(color)
            wave.setAlpha(round(175 * (1.0 - progress)))
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(wave, max(0.8, 1.8 * (1.0 - progress))))
            painter.drawEllipse(center, 4.5 + progress * 8.0,
                                4.5 + progress * 8.0)

            if self._wave_frame >= 6:
                trail_progress = (self._wave_frame - 6) / 24.0
                if trail_progress < 1.0:
                    trail = QColor(color)
                    trail.setAlpha(round(105 * (1.0 - trail_progress)))
                    painter.setPen(
                        QPen(trail, max(0.7, 1.4 * (1.0 - trail_progress)))
                    )
                    radius = 4.5 + trail_progress * 8.0
                    painter.drawEllipse(center, radius, radius)

        painter.setPen(Qt.NoPen)
        painter.setBrush(color)
        painter.drawEllipse(center, 4.2, 4.2)
        painter.end()


class MotionButton(QPushButton):
    """Lightweight button with animated icon scaling on hover and press."""

    def __init__(self, label="", parent=None):
        super().__init__(label, parent)
        self.setCursor(Qt.PointingHandCursor)
        self._base_icon_size = QSize(18, 18)
        self._motion_group = None

    def set_motion_icon_size(self, size):
        self._base_icon_size = QSize(size, size)
        self.setIconSize(self._base_icon_size)

    def _animate_feedback(self, icon_scale, blur, alpha, duration, curve):
        # Keep the small icon response, but avoid a QGraphicsEffect on every
        # navigation button. Animated blur forces extra off-screen rendering.
        if self.icon().isNull():
            return

        if self._motion_group is not None:
            self._motion_group.stop()

        target_size = QSize(
            max(10, round(self._base_icon_size.width() * icon_scale)),
            max(10, round(self._base_icon_size.height() * icon_scale)),
        )
        animation = QPropertyAnimation(self, b"iconSize", self)
        animation.setDuration(duration)
        animation.setStartValue(self.iconSize())
        animation.setEndValue(target_size)
        animation.setEasingCurve(curve)
        self._motion_group = animation
        animation.start()

    def enterEvent(self, event):
        self._animate_feedback(1.14, 15, 90, 170, QEasingCurve.OutCubic)
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._animate_feedback(1.0, 0, 0, 160, QEasingCurve.OutCubic)
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        self._animate_feedback(0.88, 18, 135, 90, QEasingCurve.OutCubic)
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if self.underMouse():
            self._animate_feedback(1.20, 19, 135, 145, QEasingCurve.OutBack)
            QTimer.singleShot(130, self._settle_hover)
        else:
            self._animate_feedback(1.0, 0, 0, 150, QEasingCurve.OutCubic)

    def _settle_hover(self):
        if self.underMouse() and not self.isDown():
            self._animate_feedback(1.14, 15, 90, 140, QEasingCurve.OutCubic)


class NavButton(MotionButton):
    def __init__(self, label, icon_name, active=False):
        super().__init__(label)
        self.setObjectName("NavButton")
        self.setCheckable(True)
        self.setChecked(active)
        self.setIcon(icon(icon_name))
        self.set_motion_icon_size(18)


def _smoothstep(value):
    value = max(0.0, min(1.0, float(value)))
    return value * value * (3.0 - 2.0 * value)


def _ambient_levels_for_mode(mode):
    """Return smoothly blended daylight and afternoon warmth levels."""
    if mode == "day":
        return 1.0, 0.0
    if mode == "afternoon":
        return 0.94, 1.0
    if mode == "night":
        return 0.0, 0.0

    local_time = datetime.now().astimezone()
    minute = (
        local_time.hour * 60
        + local_time.minute
        + local_time.second / 60.0
    )

    # A gradual dawn avoids an abrupt switch from night into daylight.
    if 360.0 <= minute < 420.0:
        return _smoothstep((minute - 360.0) / 60.0), 0.0

    # Full daytime runs until the afternoon color starts to build.
    if 420.0 <= minute < 840.0:
        return 1.0, 0.0

    # 14:00–18:30: retain most daylight while a cool blue depth tint
    # gradually darkens the water. The final 30 minutes blend into night.
    if 840.0 <= minute < 1110.0:
        progress = (minute - 840.0) / 270.0
        daylight = 1.0 - 0.10 * _smoothstep(progress)
        warmth = (
            0.32 * progress
            + 0.60 * math.sin(math.pi * progress)
        )
        return daylight, warmth

    if 1110.0 <= minute < 1140.0:
        progress = (minute - 1110.0) / 30.0
        daylight = 0.90 * (1.0 - _smoothstep(progress))
        warmth = 0.32 * (1.0 - _smoothstep(progress))
        return daylight, warmth

    return 0.0, 0.0


def _mix_color(first, second, amount):
    amount = max(0.0, min(1.0, float(amount)))
    return QColor(
        round(first.red() + (second.red() - first.red()) * amount),
        round(first.green() + (second.green() - first.green()) * amount),
        round(first.blue() + (second.blue() - first.blue()) * amount),
        round(first.alpha() + (second.alpha() - first.alpha()) * amount),
    )


class AmbientBackground(QOpenGLWidget):
    """Animated underwater ambience with local day/night lighting and bubbles."""

    ambienceTargetChanged = Signal()

    def __init__(self, parent=None, time_mode="real_time"):
        super().__init__(parent)
        # Keep the animated ocean on an OpenGL framebuffer. Preserved frames
        # let moving sprites invalidate only their previous and next bounds.
        surface_format = QSurfaceFormat()
        surface_format.setRenderableType(QSurfaceFormat.OpenGL)
        surface_format.setVersion(2, 0)
        surface_format.setProfile(QSurfaceFormat.NoProfile)
        surface_format.setSamples(0)
        surface_format.setDepthBufferSize(0)
        surface_format.setStencilBufferSize(0)
        self.setFormat(surface_format)
        self.setUpdateBehavior(QOpenGLWidget.UpdateBehavior.PartialUpdate)
        self._gpu_context_ready = False
        self._gpu_context_version = "initializing"
        self.setAttribute(Qt.WA_OpaquePaintEvent, True)
        self._time_mode = (
            time_mode if time_mode in ("real_time", "day", "afternoon", "night")
            else "real_time"
        )
        self._daylight_level, self._afternoon_level = (
            _ambient_levels_for_mode(self._time_mode)
        )
        self._target_daylight_level = self._daylight_level
        self._target_afternoon_level = self._afternoon_level
        self._transition_start_levels = (
            self._daylight_level,
            self._afternoon_level,
        )
        self._transition_started_at = None
        self._transition_duration = 1.0
        self._daytime = self._daylight_level > 0.05
        self._clock_timer = QTimer(self)
        self._clock_timer.setInterval(60_000)
        self._clock_timer.timeout.connect(self._refresh_time_of_day)
        self._clock_timer.start()

        self._animation_elapsed = 0.0
        self._last_animation_tick = time.monotonic()
        self._recent_update_ms = deque(maxlen=60)
        self._recent_paint_ms = deque(maxlen=60)
        self._bubble_particles = []
        self._bubble_spawn_remaining = random.uniform(0.45, 1.1)
        self.setMouseTracking(True)

        # Load one sharp Abyssal shard. Three copies are assembled around
        # one transparent center block when the background is painted.
        self._abyssal_source = self._load_blurred_pixmap(
            BASE_DIR / "abyssal_sharp_thing.png",
            sigma=8.0,
        )
        self._abyssal_scaled_pixmap = QPixmap()
        self._abyssal_shard_pixmap = QPixmap()
        self._abyssal_hub_side = 0.0
        self._abyssal_shard_center_offset = 0.0
        self._abyssal_scaled_size = (0, 0)
        self._abyssal_afterimages = []
        self._ambient_base_cache = {}
        self._sunlight_layer_cache = {}
        self._abyssal_afterimage_spawn_elapsed = 0.0

        # A small school of fish swims through the scene at night. A few
        # individuals are curious and react to clicks or pointer movement.
        self._fish_source = QPixmap(str(BASE_DIR / "fish.png"))
        self._fish_particles = []
        self._fish_spawn_remaining = (
            random.uniform(0.35, 0.7)
            if self._daylight_level <= 0.05
            else random.uniform(5.0, 10.0)
        )
        self._pointer_position = QPointF(-10000.0, -10000.0)

        self._depth_streaks = [
            {
                "x": random.uniform(0.04, 0.96),
                "phase": random.random(),
                "speed": random.uniform(24.0, 48.0),
                "length": random.uniform(12.0, 29.0),
                "lean": random.uniform(-3.0, 3.0),
            }
            for _ in range(8)
        ]
        self._bubble_source = QPixmap(str(BASE_DIR / "bubbleas.png"))
        self._bubble_scaled_cache = {}
        if not self._bubble_source.isNull():
            tinted_bubbles = QPixmap(self._bubble_source.size())
            tinted_bubbles.fill(Qt.transparent)
            tint_painter = QPainter(tinted_bubbles)
            tint_painter.drawPixmap(0, 0, self._bubble_source)
            tint_painter.setCompositionMode(
                QPainter.CompositionMode.CompositionMode_SourceAtop
            )
            # A soft ocean-cyan tint, while preserving the original glossy highlights.
            tint_painter.fillRect(
                tinted_bubbles.rect(),
                QColor(74, 181, 215, 118),
            )
            tint_painter.end()
            self._bubble_source = tinted_bubbles

        # Keep underwater movement smooth at 30 FPS. The rest of the Qt
        # interface keeps its independent native animation timing.
        self._animation_timer = QTimer(self)
        self._animation_timer.setInterval(33)
        self._animation_timer.timeout.connect(self._advance_ambience)

    def initializeGL(self):
        """Record whether Qt successfully created the OpenGL context."""
        context = self.context()
        self._gpu_context_ready = bool(context and context.isValid())
        if self._gpu_context_ready:
            fmt = context.format()
            self._gpu_context_version = (
                f"{fmt.majorVersion()}.{fmt.minorVersion()}"
            )
        else:
            self._gpu_context_version = "unavailable"

    @staticmethod
    def _load_blurred_pixmap(path, sigma=10.0):
        """Load a softly blurred RGBA image without flattening its transparency."""
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            return QPixmap(str(path))

        try:
            blurred = cv2.GaussianBlur(
                image,
                (0, 0),
                sigmaX=float(sigma),
                sigmaY=float(sigma),
            )
            if blurred.ndim == 3 and blurred.shape[2] == 4:
                rgba = cv2.cvtColor(blurred, cv2.COLOR_BGRA2RGBA)
            elif blurred.ndim == 3 and blurred.shape[2] == 3:
                rgba = cv2.cvtColor(blurred, cv2.COLOR_BGR2RGBA)
            else:
                return QPixmap(str(path))

            height, width = rgba.shape[:2]

            # Transparent margins can make the visible Abyssal artwork rotate
            # around an apparently off-center point. Trim to the visible alpha
            # bounds (with a little breathing room) so the pixmap's center is
            # also the center of the actual artwork.
            if rgba.shape[2] == 4:
                visible = cv2.findNonZero(
                    (rgba[:, :, 3] > 8).astype(np.uint8)
                )
                if visible is not None:
                    x, y, bound_width, bound_height = cv2.boundingRect(visible)
                    pad = max(2, round(max(bound_width, bound_height) * 0.025))
                    left = max(0, x - pad)
                    top = max(0, y - pad)
                    right = min(width, x + bound_width + pad)
                    bottom = min(height, y + bound_height + pad)
                    rgba = rgba[top:bottom, left:right]
                    height, width = rgba.shape[:2]

            # Cropping with NumPy can produce a non-contiguous view.
            # Qt requires a contiguous pixel buffer.
            rgba = np.ascontiguousarray(rgba)
            height, width = rgba.shape[:2]
            qimage = QImage(
                rgba.data,
                width,
                height,
                int(rgba.strides[0]),
                QImage.Format.Format_RGBA8888,
            ).copy()
            return QPixmap.fromImage(qimage)
        except (cv2.error, ValueError, TypeError):
            return QPixmap(str(path))

    def _spawn_fish(self):
        night = self._daylight_level <= 0.05
        maximum_fish = 16 if night else (
            6 if self._afternoon_level > 0.12 else 1
        )
        if (
            self._fish_source.isNull()
            or len(self._fish_particles) >= maximum_fish
            or self.width() < 2
        ):
            return

        depth = random.random()
        fish_width = int(54 + depth * 110)
        fish_height = max(
            1,
            round(
                fish_width
                * self._fish_source.height()
                / max(1, self._fish_source.width())
            ),
        )
        fish_pixmap = self._fish_source.scaled(
            fish_width,
            fish_height,
            Qt.IgnoreAspectRatio,
            Qt.SmoothTransformation,
        )
        if fish_pixmap.isNull():
            return

        direction = random.choice((-1, 1))
        # The first few nighttime fish should already be visible when the
        # lights go down; later arrivals swim in from the window edges.
        if night and len(self._fish_particles) < 6:
            fish_x = random.uniform(
                self.width() * 0.10,
                self.width() * 0.90,
            )
        else:
            fish_x = (
                -fish_width if direction > 0
                else self.width() + fish_width
            )

        fish = {
            "x": fish_x,
            "base_y": random.uniform(0.12, 0.88) * max(1, self.height()),
            "y": 0.0,
            "width": fish_width,
            "height": fish_height,
            "pixmap": fish_pixmap,
            "direction": direction,
            "speed": random.uniform(14.0, 21.0) + depth * 8.0,
            "amplitude": random.uniform(2.5, 8.0),
            "phase": random.uniform(0.0, math.tau),
            "age": 0.0,
            "night_opacity": 0.20 + depth * 0.34,
            "day_opacity": (
                random.uniform(0.085, 0.15)
                if self._afternoon_level > 0.12
                else random.uniform(0.025, 0.065)
            ),
            "interactive": random.random() < 0.18,
            "pause_remaining": 0.0,
            "draw_angle": 0.0,
            "ripple_age": -1.0,
        }
        fish["y"] = fish["base_y"]
        self._fish_particles.append(fish)

    def _fish_bounds(self, fish):
        padding = 46.0 if fish["ripple_age"] >= 0.0 else 12.0
        return QRectF(
            fish["x"] - fish["width"] / 2.0 - padding,
            fish["y"] - fish["height"] / 2.0 - padding,
            fish["width"] + padding * 2.0,
            fish["height"] + padding * 2.0,
        )

    def _bubble_bounds(self, bubble):
        size = float(bubble["size"])
        x = bubble["base_x"] + math.sin(
            bubble["age"] * bubble["wobble"] + bubble["phase"]
        ) * bubble["drift"]
        return QRectF(
            x - size / 2.0 - 4.0,
            bubble["y"] - size / 2.0 - 4.0,
            size + 8.0,
            size + 8.0,
        )

    def _include_dirty_rect(self, region, rect, padding=8):
        if rect is None:
            return region
        dirty = rect.toAlignedRect().adjusted(
            -padding, -padding, padding, padding
        ).intersected(self.rect())
        if dirty.isEmpty():
            return region
        return region.united(QRegion(dirty))

    def _update_animation_schedule(self):
        """Increase the frame rate only while the scene needs it."""
        if (
            self._transition_started_at is not None
            or self._daylight_level <= 0.05
        ):
            interval = 33
        elif self._fish_particles:
            interval = 40
        else:
            interval = 50
        if self._animation_timer.interval() != interval:
            self._animation_timer.setInterval(interval)

    def showEvent(self, event):
        super().showEvent(event)
        self._last_animation_tick = time.monotonic()
        if not self._clock_timer.isActive():
            self._clock_timer.start()
        if self._daylight_level <= 0.05 and not self._fish_particles:
            for _ in range(6):
                self._spawn_fish()
        elif self._afternoon_level > 0.12 and not self._fish_particles:
            for _ in range(3):
                self._spawn_fish()
        self._update_animation_schedule()
        if not self._animation_timer.isActive():
            self._animation_timer.start()

    def hideEvent(self, event):
        self._animation_timer.stop()
        self._clock_timer.stop()
        super().hideEvent(event)

    def set_time_mode(self, mode):
        if mode not in ("real_time", "day", "afternoon", "night"):
            return False
        self._time_mode = mode
        self._refresh_time_of_day()
        return True

    def _refresh_time_of_day(self):
        daylight, warmth = _ambient_levels_for_mode(self._time_mode)
        changed = (
            abs(daylight - self._target_daylight_level) > 0.0005
            or abs(warmth - self._target_afternoon_level) > 0.0005
        )
        if not changed:
            return

        self._transition_start_levels = (
            self._daylight_level,
            self._afternoon_level,
        )
        self._target_daylight_level = daylight
        self._target_afternoon_level = warmth
        self._transition_started_at = time.monotonic()
        self.ambienceTargetChanged.emit()
        self._update_animation_schedule()
        self.update()

    def _spawn_bubble(self):
        if self._bubble_source.isNull() or len(self._bubble_particles) >= 10:
            return

        size = random.randint(14, 31)
        bubble_pixmap = self._bubble_scaled_cache.get(size)
        if bubble_pixmap is None:
            bubble_pixmap = self._bubble_source.scaled(
                size,
                size,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation,
            )
            if bubble_pixmap.isNull():
                return
            self._bubble_scaled_cache[size] = bubble_pixmap

        self._bubble_particles.append({
            "base_x": random.uniform(0.04, 0.96) * max(1, self.width()),
            "y": float(self.height() + size),
            "size": size,
            "pixmap": bubble_pixmap,
            "speed": random.uniform(14.0, 24.0),
            "drift": random.uniform(4.0, 11.0),
            "wobble": random.uniform(0.32, 0.58),
            "phase": random.uniform(0.0, math.tau),
            "age": 0.0,
            "opacity": random.uniform(0.28, 0.46),
        })

    def _advance_ambience(self):
        update_started = time.perf_counter()
        now = time.monotonic()
        delta = max(0.0, min(0.08, now - self._last_animation_tick))
        self._last_animation_tick = now
        self._animation_elapsed += delta

        dirty_region = QRegion()
        full_repaint = self._transition_started_at is not None

        if self._transition_started_at is not None:
            progress = min(
                1.0,
                (now - self._transition_started_at)
                / max(0.01, self._transition_duration),
            )
            eased = _smoothstep(progress)
            start_daylight, start_warmth = self._transition_start_levels
            was_daytime = self._daytime
            was_afternoon = self._afternoon_level > 0.12
            self._daylight_level = (
                start_daylight
                + (self._target_daylight_level - start_daylight) * eased
            )
            self._afternoon_level = (
                start_warmth
                + (self._target_afternoon_level - start_warmth) * eased
            )
            self._daytime = self._daylight_level > 0.05
            if self._daytime:
                if not was_daytime:
                    self._abyssal_afterimages.clear()
                if (
                    self._afternoon_level > 0.12
                    and not was_afternoon
                ):
                    self._fish_spawn_remaining = random.uniform(1.0, 2.0)
                    for _ in range(3):
                        self._spawn_fish()
            elif was_daytime:
                self._fish_spawn_remaining = random.uniform(0.25, 0.55)
                for _ in range(6):
                    self._spawn_fish()

            if progress >= 1.0:
                self._daylight_level = self._target_daylight_level
                self._afternoon_level = self._target_afternoon_level
                self._transition_started_at = None

        night_amount = 1.0 - self._daylight_level
        if self._daylight_level <= 0.05 and not self._abyssal_source.isNull():
            # Rotating Abyssal artwork covers most of the screen, so true night
            # is the one ambience mode that still needs full-frame updates.
            full_repaint = True
            self._abyssal_afterimage_spawn_elapsed += delta
            if self._abyssal_afterimage_spawn_elapsed >= 0.20:
                self._abyssal_afterimage_spawn_elapsed %= 0.20
                breathing = 1.0 + 0.014 * math.sin(
                    self._animation_elapsed * 0.17
                )
                self._abyssal_afterimages.append({
                    "pixmap": self._abyssal_scaled_pixmap,
                    "center_x": self.width() / 2.0,
                    "center_y": self.height() / 2.0,
                    "rotation": self._animation_elapsed * 5.0,
                    "scale": breathing,
                    "age": 0.0,
                    "duration": 1.50,
                    "opacity": 0.048 * night_amount,
                })
            for afterimage in self._abyssal_afterimages:
                afterimage["age"] += delta
            self._abyssal_afterimages = [
                afterimage
                for afterimage in self._abyssal_afterimages
                if afterimage["age"] < afterimage["duration"]
            ]
        else:
            self._abyssal_afterimages.clear()
            self._abyssal_afterimage_spawn_elapsed = 0.0

        # The background and sunlight are static cached layers. Daytime only
        # invalidates the slim strip containing the animated surface glints.
        if self._daylight_level > 0.02:
            glint_height = max(24, round(self.height() * 0.055))
            dirty_region = self._include_dirty_rect(
                dirty_region,
                QRectF(0.0, 0.0, float(self.width()), float(glint_height)),
                padding=2,
            )

        # Afternoon-only depth streaks use small dirty rectangles, so their
        # movement never forces a full-window repaint.
        if self._afternoon_level > 0.02 and self.height() > 0:
            old_elapsed = max(0.0, self._animation_elapsed - delta)
            travel_height = float(self.height())
            for streak in self._depth_streaks:
                x = streak["x"] * self.width()
                length = streak["length"]
                for elapsed in (old_elapsed, self._animation_elapsed):
                    travel = (
                        elapsed * streak["speed"]
                        + streak["phase"] * travel_height
                    ) % (travel_height + length)
                    y = travel_height - travel
                    dirty_region = self._include_dirty_rect(
                        dirty_region,
                        QRectF(x - 4.0, y - length - 3.0, 12.0, length + 8.0),
                        padding=2,
                    )

        self._bubble_spawn_remaining -= delta
        if self._bubble_spawn_remaining <= 0.0:
            self._spawn_bubble()
            self._bubble_spawn_remaining = random.uniform(1.15, 2.35)

        night_amount = 1.0 - self._daylight_level
        maximum_fish = 16 if night_amount > 0.95 else (
            6 if self._afternoon_level > 0.12 else 1
        )
        if len(self._fish_particles) < maximum_fish:
            self._fish_spawn_remaining -= delta
            if self._fish_spawn_remaining <= 0.0:
                self._spawn_fish()
                if night_amount > 0.95:
                    self._fish_spawn_remaining = random.uniform(0.65, 1.2)
                elif self._afternoon_level > 0.12:
                    self._fish_spawn_remaining = random.uniform(5.0, 9.0)
                else:
                    self._fish_spawn_remaining = random.uniform(48.0, 68.0)
        else:
            self._fish_spawn_remaining = max(
                0.35, self._fish_spawn_remaining
            )

        pointer = self._pointer_position
        for fish in list(self._fish_particles):
            old_bounds = self._fish_bounds(fish)
            fish["age"] += delta
            hovered = (
                fish["interactive"]
                and self._fish_bounds(fish).contains(pointer)
            )
            if hovered:
                fish["pause_remaining"] = max(
                    fish["pause_remaining"], 0.14
                )
                target_angle = max(
                    -7.0,
                    min(7.0, (pointer.y() - fish["y"]) * 0.025),
                )
            else:
                target_angle = 0.0

            fish["draw_angle"] += (
                target_angle - fish["draw_angle"]
            ) * min(1.0, delta * 2.4)
            if fish["pause_remaining"] > 0.0:
                fish["pause_remaining"] = max(
                    0.0, fish["pause_remaining"] - delta
                )
            else:
                fish["x"] += fish["direction"] * fish["speed"] * delta

            fish["y"] = (
                fish["base_y"]
                + math.sin(fish["age"] * 0.32 + fish["phase"])
                * fish["amplitude"]
            )
            if fish["ripple_age"] >= 0.0:
                fish["ripple_age"] += delta
                if fish["ripple_age"] > 1.25:
                    fish["ripple_age"] = -1.0

            margin = fish["width"] + 12
            removed = (
                fish["direction"] > 0
                and fish["x"] > self.width() + margin
            ) or (
                fish["direction"] < 0
                and fish["x"] < -margin
            )
            dirty_region = self._include_dirty_rect(
                dirty_region, old_bounds, padding=4
            )
            if removed:
                self._fish_particles.remove(fish)
            else:
                dirty_region = self._include_dirty_rect(
                    dirty_region, self._fish_bounds(fish), padding=4
                )

        alive = []
        for bubble in self._bubble_particles:
            old_bounds = self._bubble_bounds(bubble)
            bubble["age"] += delta
            bubble["y"] -= bubble["speed"] * delta
            new_bounds = self._bubble_bounds(bubble)
            dirty_region = self._include_dirty_rect(
                dirty_region, old_bounds, padding=3
            )
            if bubble["y"] + bubble["size"] >= -4:
                alive.append(bubble)
                dirty_region = self._include_dirty_rect(
                    dirty_region, new_bounds, padding=3
                )
        self._bubble_particles = alive

        self._update_animation_schedule()
        if full_repaint:
            self.update()
        elif not dirty_region.isEmpty():
            self.update(dirty_region)

        self._recent_update_ms.append(
            (time.perf_counter() - update_started) * 1000.0
        )

    def mouseMoveEvent(self, event):
        self._pointer_position = event.position()
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event):
        position = event.position()
        for fish in reversed(self._fish_particles):
            if (
                fish["interactive"]
                and self._fish_bounds(fish).contains(position)
            ):
                # Curious fish pause, angle toward the cursor and ripple.
                fish["pause_remaining"] = 3.0
                fish["draw_angle"] = max(
                    -8.0,
                    min(8.0, (position.y() - fish["y"]) * 0.03),
                )
                fish["ripple_age"] = 0.0
                dirty = self._fish_bounds(fish).toAlignedRect().intersected(
                    self.rect()
                )
                if not dirty.isEmpty():
                    self.update(dirty)
                event.accept()
                return
        super().mousePressEvent(event)

    def _draw_cached_ambient_base(
        self,
        painter,
        width,
        height,
        daylight,
        warmth,
    ):
        """Draw a quantized, cached background; never rebuild it per frame."""
        device_ratio = max(0.5, float(self.devicePixelRatioF()))
        daylight_bucket = round(max(0.0, min(1.0, daylight)) * 10)
        warmth_bucket = round(max(0.0, min(1.0, warmth)) * 10)
        daylight = daylight_bucket / 10.0
        warmth = warmth_bucket / 10.0
        cache_key = (
            width,
            height,
            round(device_ratio, 3),
            daylight_bucket,
            warmth_bucket,
        )
        cache = self._ambient_base_cache.get(cache_key)
        if cache is None:
            cache = QPixmap(
                max(1, round(width * device_ratio)),
                max(1, round(height * device_ratio)),
            )
            cache.setDevicePixelRatio(device_ratio)
            cache.fill(Qt.transparent)
            base_painter = QPainter(cache)
            bounds = QRectF(0.0, 0.0, float(width), float(height))

            if daylight > 0.02:
                base_color = _mix_color(
                    QColor("#020d18"),
                    QColor("#082536"),
                    daylight,
                )
                base_color = _mix_color(
                    base_color,
                    QColor("#0b304d"),
                    warmth * 0.36,
                )
                base_painter.fillRect(bounds, base_color)

                glow = QRadialGradient(
                    QPointF(width * 0.76, height * 0.13),
                    max(width, height) * 0.88,
                )
                glow.setColorAt(
                    0.0,
                    QColor(62, 177, 205, round(35 + 23 * daylight)),
                )
                glow.setColorAt(
                    0.46,
                    QColor(29, 125, 162, round(18 + 16 * daylight)),
                )
                glow.setColorAt(1.0, QColor(29, 145, 190, 0))
                base_painter.fillRect(bounds, glow)

                lower = QRadialGradient(
                    QPointF(width * 0.22, height * 0.91),
                    max(width, height) * 0.76,
                )
                lower.setColorAt(
                    0.0,
                    QColor(22, 120, 151, round(25 + 14 * daylight)),
                )
                lower.setColorAt(1.0, QColor(19, 137, 174, 0))
                base_painter.fillRect(bounds, lower)

                if warmth > 0.01:
                    depth_glow = warmth * (1.0 - 0.72 * warmth)
                    blue_depth_glow = QRadialGradient(
                        QPointF(width * 0.78, height * 0.12),
                        max(width, height) * 1.02,
                    )
                    blue_depth_glow.setColorAt(
                        0.0, QColor(8, 52, 83, round(38 * depth_glow))
                    )
                    blue_depth_glow.setColorAt(
                        0.65, QColor(4, 30, 54, round(26 * depth_glow))
                    )
                    blue_depth_glow.setColorAt(1.0, QColor(2, 18, 36, 0))
                    base_painter.fillRect(bounds, blue_depth_glow)

                    deep_water_shade = QRadialGradient(
                        QPointF(width * 0.48, height * 0.63),
                        max(width, height) * 0.82,
                    )
                    deep_water_shade.setColorAt(
                        0.0, QColor(3, 24, 44, round(22 * depth_glow))
                    )
                    deep_water_shade.setColorAt(
                        0.58, QColor(2, 17, 34, round(14 * depth_glow))
                    )
                    deep_water_shade.setColorAt(
                        1.0, QColor(1, 10, 27, 0)
                    )
                    base_painter.fillRect(bounds, deep_water_shade)

                # Keep a trace of surface light above while lower water cools
                # and darkens progressively as afternoon moves toward night.
                if warmth > 0.01:
                    depth_gradient = QLinearGradient(
                        QPointF(0.0, 0.0), QPointF(0.0, float(height))
                    )
                    depth_gradient.setColorAt(
                        0.0, QColor(2, 20, 39, round(24 * warmth))
                    )
                    depth_gradient.setColorAt(
                        0.48, QColor(2, 17, 36, round(66 * warmth))
                    )
                    depth_gradient.setColorAt(
                        1.0, QColor(1, 10, 27, round(112 * warmth))
                    )
                    base_painter.fillRect(bounds, depth_gradient)
            else:
                base_painter.fillRect(bounds, QColor("#020d18"))
                glow = QRadialGradient(
                    QPointF(width * 0.82, height * 0.12),
                    max(width, height) * 0.78,
                )
                glow.setColorAt(0.0, QColor(13, 104, 157, 35))
                glow.setColorAt(0.52, QColor(5, 56, 96, 18))
                glow.setColorAt(1.0, QColor(5, 56, 96, 0))
                base_painter.fillRect(bounds, glow)

                lower = QRadialGradient(
                    QPointF(width * 0.18, height * 0.90),
                    max(width, height) * 0.68,
                )
                lower.setColorAt(0.0, QColor(0, 55, 102, 25))
                lower.setColorAt(1.0, QColor(0, 55, 102, 0))
                base_painter.fillRect(bounds, lower)

            base_painter.end()
            self._ambient_base_cache[cache_key] = cache
            while len(self._ambient_base_cache) > 12:
                self._ambient_base_cache.pop(next(iter(self._ambient_base_cache)))

        painter.drawPixmap(QPointF(0.0, 0.0), cache)

    def _draw_cached_sunlight_layer(
        self,
        painter,
        width,
        height,
        daylight,
        warmth,
    ):
        """Bake all expensive sun beams/pools into a reusable transparent layer."""
        if daylight <= 0.02:
            return

        device_ratio = max(0.5, float(self.devicePixelRatioF()))
        daylight_bucket = round(max(0.0, min(1.0, daylight)) * 5)
        warmth_bucket = round(max(0.0, min(1.0, warmth)) * 5)
        daylight_level = daylight_bucket / 5.0
        warmth_level = warmth_bucket / 5.0
        surface_light_fade = 1.0 - 0.78 * warmth_level
        cache_key = (
            width,
            height,
            round(device_ratio, 3),
            daylight_bucket,
            warmth_bucket,
        )
        layer = self._sunlight_layer_cache.get(cache_key)
        if layer is None:
            layer = QPixmap(
                max(1, round(width * device_ratio)),
                max(1, round(height * device_ratio)),
            )
            layer.setDevicePixelRatio(device_ratio)
            layer.fill(Qt.transparent)
            layer_painter = QPainter(layer)

            rays = (
                (0.18, 0.36, 0.83, 0.0045, 0.052, 46, 0.0),
                (0.52, 0.61, 0.96, 0.0055, 0.066, 54, 1.15),
                (0.84, 0.86, 0.78, 0.0040, 0.050, 42, 2.1),
            )
            # The expensive gradients are rasterized once for each palette
            # bucket. A gentle whole-layer pulse preserves visible movement.
            for (
                top_x,
                bottom_x,
                bottom_y,
                top_width,
                bottom_width,
                alpha,
                _phase,
            ) in rays:
                top_center = width * top_x
                bottom_center = width * bottom_x
                top_y = max(25.0, height * 0.038) * 0.56
                top_half = width * top_width * 0.98
                bottom_half = width * bottom_width * 0.98
                end_y = height * bottom_y
                bottom_point = QPointF(bottom_center, end_y)
                beam_polygon = QPolygonF([
                    QPointF(top_center - top_half, top_y),
                    QPointF(top_center + top_half, top_y),
                    QPointF(bottom_center + bottom_half, end_y),
                    QPointF(bottom_center - bottom_half, end_y),
                ])

                beam_gradient = QLinearGradient(
                    QPointF(top_center, top_y),
                    bottom_point,
                )
                beam_alpha = int(alpha * daylight_level * 0.94 * surface_light_fade)
                beam_top = _mix_color(
                    QColor(178, 244, 250),
                    QColor(255, 202, 149),
                    warmth_level,
                )
                beam_middle = _mix_color(
                    QColor(109, 215, 239),
                    QColor(66, 142, 185),
                    warmth_level,
                )
                beam_top.setAlpha(beam_alpha)
                beam_middle.setAlpha(beam_alpha // 2)
                beam_gradient.setColorAt(0.0, beam_top)
                beam_gradient.setColorAt(0.48, beam_middle)
                beam_gradient.setColorAt(1.0, QColor(114, 224, 245, 4))
                layer_painter.setPen(Qt.NoPen)
                layer_painter.setBrush(beam_gradient)
                layer_painter.drawPolygon(beam_polygon)

                pool_radius = max(54.0, width * 0.085) * 0.98
                pool = QRadialGradient(bottom_point, pool_radius)
                pool_core = _mix_color(
                    QColor(194, 249, 255),
                    QColor(255, 204, 158),
                    warmth_level,
                )
                pool_mid = _mix_color(
                    QColor(116, 226, 246),
                    QColor(58, 128, 173),
                    warmth_level,
                )
                pool_edge = _mix_color(
                    QColor(58, 177, 211),
                    QColor(190, 111, 70),
                    warmth_level,
                )
                pool_core.setAlpha(
                    round((58 + 14 * warmth_level) * daylight_level * surface_light_fade)
                )
                pool_mid.setAlpha(
                    round((34 + 9 * warmth_level) * daylight_level * surface_light_fade)
                )
                pool_edge.setAlpha(
                    round((12 + 6 * warmth_level) * daylight_level * surface_light_fade)
                )
                pool.setColorAt(0.0, pool_core)
                pool.setColorAt(0.28, pool_mid)
                pool.setColorAt(0.68, pool_edge)
                pool.setColorAt(1.0, QColor(58, 177, 211, 0))
                layer_painter.fillRect(
                    QRectF(
                        bottom_center - pool_radius,
                        end_y - pool_radius * 0.5,
                        pool_radius * 2.0,
                        pool_radius,
                    ),
                    pool,
                )

            layer_painter.end()
            self._sunlight_layer_cache[cache_key] = layer
            while len(self._sunlight_layer_cache) > 10:
                self._sunlight_layer_cache.pop(
                    next(iter(self._sunlight_layer_cache))
                )

        # No per-frame pulse/sway: this expensive layer stays static until
        # the palette or viewport size changes.
        painter.drawPixmap(QPointF(0.0, 0.0), layer)

    def paintEvent(self, event):
        paint_started = time.perf_counter()
        painter = QPainter(self)
        paint_region = event.region()
        painter.setClipRegion(paint_region)
        painter.setRenderHint(QPainter.Antialiasing, False)
        bounds = self.rect()
        width, height = bounds.width(), bounds.height()

        daylight = self._daylight_level
        warmth = self._afternoon_level
        night_amount = 1.0 - daylight
        self._draw_cached_ambient_base(
            painter,
            width,
            height,
            daylight,
            warmth,
        )
        if daylight > 0.02:
            painter.setRenderHint(QPainter.Antialiasing, True)
            # Small, low-profile surface glints stay close to the top edge.
            surface_depth = max(25.0, height * 0.038)

            def surface_wave(x, phase_offset=0.0):
                progress = x / max(1.0, float(width))
                return (
                    surface_depth * 0.56
                    + math.sin(progress * math.tau * 1.65
                               + self._animation_elapsed * 0.84
                               + phase_offset) * surface_depth * 0.15
                    + math.sin(progress * math.tau * 3.1
                               - self._animation_elapsed * 0.52
                               + phase_offset * 0.7) * surface_depth * 0.055
                )

            # Show only a handful of tiny glints at the very top.
            # There is no filled water band and no continuous line across the UI.
            daylight = self._daylight_level
            warmth = self._afternoon_level
            line_color = _mix_color(
                QColor(163, 239, 247, 92),
                QColor(75, 151, 191, 76),
                warmth,
            )
            surface_visibility = daylight * (1.0 - 0.90 * warmth)
            line_color.setAlpha(
                round(line_color.alpha() * surface_visibility)
            )
            glints = (
                (0.11, 0.018, 0.15),
                (0.37, 0.014, 1.05),
                (0.66, 0.020, 2.15),
                (0.89, 0.015, 0.75),
            )
            for index, (position, length_ratio, phase) in enumerate(glints):
                sway = math.sin(
                    self._animation_elapsed * 0.46 + phase
                ) * max(2.0, width * 0.004)
                center_x = width * position + sway
                half_length = max(5.0, width * length_ratio * 0.5)
                start_x = max(0.0, center_x - half_length)
                end_x = min(float(width), center_x + half_length)
                fragment = QPainterPath()
                fragment.moveTo(start_x, surface_wave(start_x, phase))
                fragment.quadTo(
                    center_x,
                    surface_wave(center_x, phase) - 1.5,
                    end_x,
                    surface_wave(end_x, phase),
                )
                painter.setBrush(Qt.NoBrush)
                painter.setPen(QPen(line_color, 1.05, Qt.SolidLine, Qt.RoundCap))
                painter.drawPath(fragment)

            # A couple of even shorter, very faint secondary glimmers.
            reflection_color = _mix_color(
                QColor(184, 246, 250, 32),
                QColor(255, 206, 159, 24),
                warmth,
            )
            reflection_color.setAlpha(
                round(reflection_color.alpha() * surface_visibility)
            )
            for index, position in enumerate((0.23, 0.77)):
                drift = math.sin(
                    self._animation_elapsed * 0.34 + index * 1.7
                ) * 3.0
                x = width * position + drift
                tiny = QPainterPath()
                tiny_length = max(3.0, width * 0.005)
                tiny.moveTo(x, surface_wave(x, 0.72) - 1.8)
                tiny.lineTo(
                    x + tiny_length,
                    surface_wave(x + tiny_length, 0.72) - 1.8,
                )
                painter.setPen(QPen(
                    reflection_color, 0.7, Qt.SolidLine, Qt.RoundCap
                ))
                painter.drawPath(tiny)

            # Sunbeams and caustic pools are rendered once into a cached
            # transparent layer. Each animation frame only blits that image.
            self._draw_cached_sunlight_layer(
                painter,
                width,
                height,
                daylight,
                warmth,
            )

            # Fine, translucent streaks drift upward through the water.
            # They fade in with depth and stay confined to small dirty regions.
            if warmth > 0.02 and height > 0:
                painter.setRenderHint(QPainter.Antialiasing, True)
                streak_alpha = round(12 + 24 * warmth)
                for streak in self._depth_streaks:
                    travel = (
                        self._animation_elapsed * streak["speed"]
                        + streak["phase"] * height
                    ) % (height + streak["length"])
                    y = height - travel
                    x = streak["x"] * width
                    streak_bounds = QRectF(
                        x - 4.0, y - streak["length"] - 3.0,
                        12.0, streak["length"] + 8.0,
                    )
                    if not paint_region.intersects(streak_bounds.toAlignedRect()):
                        continue
                    alpha = round(
                        streak_alpha * (0.72 + 0.28 * math.sin(
                            self._animation_elapsed * 0.55
                            + streak["phase"] * math.tau
                        ))
                    )
                    painter.setPen(QPen(
                        QColor(139, 207, 230, alpha),
                        1.0, Qt.SolidLine, Qt.RoundCap,
                    ))
                    drift = math.sin(
                        self._animation_elapsed * 0.24
                        + streak["phase"] * math.tau
                    ) * 2.0
                    painter.drawLine(
                        QPointF(x + drift, y),
                        QPointF(x + drift + streak["lean"], y - streak["length"]),
                    )
                painter.setRenderHint(QPainter.Antialiasing, False)

            painter.setRenderHint(QPainter.Antialiasing, False)
        # The Abyssal is a true night effect. Afternoon has a 94% daylight
        # level, so a simple threshold avoids drawing almost-invisible shards
        # and maintaining their afterimage trail during the warm theme.
        if self._daylight_level <= 0.05:
            # The Abyssal is a three-shard assembly with one shared,
            # invisible center block. The block defines the pivot; all three
            # shards are pre-positioned around it before the whole assembly
            # rotates, so no individual image can orbit around its own center.
            if not self._abyssal_source.isNull():
                target_width = max(1, int(width * 0.94))
                target_height = max(1, int(height * 1.08))
                target_size = (target_width, target_height)
                if target_size != self._abyssal_scaled_size:
                    # Cache the scaled shard geometry on resize. Leave a
                    # visible gap between the shard tips and the invisible hub.
                    radius_limit = min(target_width, target_height) / 2.0
                    shard_height = max(
                        1,
                        int(min(
                            target_height * 0.46,
                            target_width * 0.82,
                            radius_limit * 0.90,
                        )),
                    )
                    self._abyssal_shard_pixmap = self._abyssal_source.scaled(
                        max(1, int(shard_height * 0.48)),
                        shard_height,
                        Qt.KeepAspectRatio,
                        Qt.SmoothTransformation,
                    )

                    shard = self._abyssal_shard_pixmap
                    self._abyssal_hub_side = max(
                        16.0,
                        min(shard.width() * 0.72, target_width * 0.24),
                    )
                    # The hub is an invisible square. This outward offset
                    # leaves a small gap even along the two diagonal shards.
                    self._abyssal_shard_center_offset = (
                        shard.height() / 2.0
                        + self._abyssal_hub_side * 0.30
                    )
                    shard = self._abyssal_shard_pixmap
                    if not shard.isNull():
                        # This composite is static at a given window size.
                        # Build it once instead of allocating and repainting
                        # a full-window pixmap on every animation tick.
                        assembly = QPixmap(target_width, target_height)
                        assembly.fill(Qt.transparent)
                        assembly_painter = QPainter(assembly)
                        assembly_painter.setRenderHint(
                            QPainter.SmoothPixmapTransform, True
                        )
                        assembly_painter.translate(
                            target_width / 2.0,
                            target_height / 2.0,
                        )
                        for angle in (0.0, 120.0, 240.0):
                            assembly_painter.save()
                            assembly_painter.rotate(angle)
                            assembly_painter.translate(
                                0.0,
                                -self._abyssal_shard_center_offset,
                            )
                            assembly_painter.drawPixmap(
                                QPointF(
                                    -shard.width() / 2.0,
                                    -shard.height() / 2.0,
                                ),
                                shard,
                            )
                            assembly_painter.restore()
                        assembly_painter.end()
                        self._abyssal_scaled_pixmap = assembly
                    self._abyssal_scaled_size = target_size

                abyss = self._abyssal_scaled_pixmap
                if not abyss.isNull():
                    # Fading copies preserve the exact transform from the
                    # moment they were created. They sit behind the live image
                    # and are discarded as soon as their fade reaches zero.
                    for afterimage in self._abyssal_afterimages:
                        ghost = afterimage["pixmap"]
                        if ghost.isNull():
                            continue
                        fade = max(
                            0.0,
                            1.0 - afterimage["age"] / afterimage["duration"],
                        )
                        painter.save()
                        painter.setOpacity(
                            afterimage["opacity"] * fade
                        )
                        painter.translate(
                            afterimage["center_x"],
                            afterimage["center_y"],
                        )
                        painter.rotate(afterimage["rotation"])
                        painter.scale(
                            afterimage["scale"],
                            afterimage["scale"],
                        )
                        painter.drawPixmap(
                            QPointF(-ghost.width() / 2.0,
                                    -ghost.height() / 2.0),
                            ghost,
                        )
                        painter.restore()

                    breathing = 1.0 + 0.014 * math.sin(
                        self._animation_elapsed * 0.17
                    )
                    abyss_opacity = night_amount * (
                        0.155 + 0.018 * (
                            0.5 + 0.5 * math.sin(self._animation_elapsed * 0.13)
                        )
                    )
                    painter.save()
                    painter.setOpacity(abyss_opacity)
                    painter.translate(width / 2.0, height / 2.0)
                    painter.rotate(self._animation_elapsed * 5.0)
                    painter.scale(breathing, breathing)

                    # Draw the live shards directly. Their tiny individual
                    # bob/sway remains animated without rebuilding a
                    # transparent full-window QPixmap every frame.
                    shard = self._abyssal_shard_pixmap
                    if not shard.isNull():
                        phases = (0.0, math.tau / 3.0, 2.0 * math.tau / 3.0)
                        for angle, phase in zip(
                            (0.0, 120.0, 240.0), phases
                        ):
                            bob = math.sin(
                                self._animation_elapsed * 1.25 + phase
                            ) * 2.8
                            sway = math.cos(
                                self._animation_elapsed * 1.05 + phase
                            ) * 1.1
                            painter.save()
                            painter.rotate(angle)
                            painter.translate(
                                sway,
                                -self._abyssal_shard_center_offset + bob,
                            )
                            painter.drawPixmap(
                                QPointF(
                                    -shard.width() / 2.0,
                                    -shard.height() / 2.0,
                                ),
                                shard,
                            )
                            painter.restore()
                    painter.restore()


        # Fish remain a separate, subtle night/twilight layer. They fade by
        # their own day_opacity and do not require the Abyssal renderer.
        if night_amount > 0.02:
            # A small school of fish drifts through the dark water.
            daylight_mix = max(0.0, min(1.0, self._daylight_level))
            painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
            for fish in self._fish_particles:
                if not paint_region.intersects(
                    self._fish_bounds(fish).toAlignedRect()
                ):
                    continue
                fish_opacity = (
                    fish["night_opacity"] * (1.0 - daylight_mix)
                    + fish["day_opacity"] * daylight_mix
                )
                painter.save()
                painter.setOpacity(fish_opacity)
                painter.translate(fish["x"], fish["y"])
                painter.rotate(fish["draw_angle"])
                if fish["direction"] > 0:
                    painter.scale(-1.0, 1.0)

                fish_pixmap = fish["pixmap"]
                painter.drawPixmap(
                    QPointF(
                        -fish_pixmap.width() / 2.0,
                        -fish_pixmap.height() / 2.0,
                    ),
                    fish_pixmap,
                )

                if fish["ripple_age"] >= 0.0:
                    painter.setRenderHint(QPainter.Antialiasing, True)
                    progress = min(1.0, fish["ripple_age"] / 1.25)
                    ripple_color = QColor(119, 218, 237)
                    ripple_color.setAlpha(round(100 * (1.0 - progress)))
                    painter.setBrush(Qt.NoBrush)
                    painter.setPen(QPen(ripple_color, 1.4))
                    radius = 17.0 + 24.0 * progress
                    painter.drawEllipse(
                        QPointF(0.0, 0.0), radius, radius * 0.42
                    )
                    painter.setRenderHint(QPainter.Antialiasing, False)
                painter.restore()

        # Bubble pixmaps are pre-scaled to their exact draw size; filtering
        # them again adds work without improving their appearance.
        painter.setRenderHint(QPainter.SmoothPixmapTransform, False)
        # The repository's glossy bubble texture rises slowly through the water.
        for bubble in self._bubble_particles:
            if not paint_region.intersects(
                self._bubble_bounds(bubble).toAlignedRect()
            ):
                continue
            size = bubble["size"]
            x = bubble["base_x"] + math.sin(
                bubble["age"] * bubble["wobble"] + bubble["phase"]
            ) * bubble["drift"]
            y = bubble["y"]
            fade_in = min(1.0, bubble["age"] / 0.65)
            fade_out = min(
                1.0,
                max(0.0, (y + size) / max(1.0, height * 0.22)),
            )
            night_visibility = 1.0 - night_amount * 0.38
            painter.setOpacity(
                bubble["opacity"] * fade_in * fade_out * night_visibility
            )
            painter.drawPixmap(
                QPointF(x - size / 2.0, y - size / 2.0),
                bubble["pixmap"],
            )
        painter.end()
        self._recent_paint_ms.append(
            (time.perf_counter() - paint_started) * 1000.0
        )


class GradientPanel(QFrame):
    """Hero panel that follows the local day/night ocean palette."""

    def __init__(self, parent=None, time_mode="real_time"):
        super().__init__(parent)
        self.setObjectName("Hero")
        self.setAttribute(Qt.WA_StyledBackground, False)
        self._time_mode = (
            time_mode if time_mode in ("real_time", "day", "afternoon", "night")
            else "real_time"
        )
        self._daylight_level, self._afternoon_level = (
            _ambient_levels_for_mode(self._time_mode)
        )
        self._target_daylight_level = self._daylight_level
        self._target_afternoon_level = self._afternoon_level
        self._transition_start_levels = (
            self._daylight_level,
            self._afternoon_level,
        )
        self._transition_started_at = None
        self._transition_duration = 1.0
        self._transition_timer = QTimer(self)
        self._transition_timer.setInterval(16)
        self._transition_timer.timeout.connect(self._advance_transition)
        self._clock_timer = QTimer(self)
        self._clock_timer.setInterval(60_000)
        self._clock_timer.timeout.connect(self._refresh_time_of_day)
        self._clock_timer.start()

    def set_time_mode(self, mode):
        if mode not in ("real_time", "day", "afternoon", "night"):
            return False
        self._time_mode = mode
        self._refresh_time_of_day()
        return True

    def _refresh_time_of_day(self):
        daylight, warmth = _ambient_levels_for_mode(self._time_mode)
        changed = (
            abs(daylight - self._target_daylight_level) > 0.0005
            or abs(warmth - self._target_afternoon_level) > 0.0005
        )
        if not changed:
            return
        self._transition_start_levels = (
            self._daylight_level,
            self._afternoon_level,
        )
        self._target_daylight_level = daylight
        self._target_afternoon_level = warmth
        self._transition_started_at = time.monotonic()
        if not self._transition_timer.isActive():
            self._transition_timer.start()

    def _advance_transition(self):
        if self._transition_started_at is None:
            self._transition_timer.stop()
            return
        progress = min(
            1.0,
            (time.monotonic() - self._transition_started_at)
            / max(0.01, self._transition_duration),
        )
        eased = _smoothstep(progress)
        start_daylight, start_warmth = self._transition_start_levels
        self._daylight_level = (
            start_daylight
            + (self._target_daylight_level - start_daylight) * eased
        )
        self._afternoon_level = (
            start_warmth
            + (self._target_afternoon_level - start_warmth) * eased
        )
        self.update()
        if progress >= 1.0:
            self._daylight_level = self._target_daylight_level
            self._afternoon_level = self._target_afternoon_level
            self._transition_started_at = None
            self._transition_timer.stop()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = self.rect().adjusted(0, 0, -1, -1)
        gradient = QLinearGradient(QPointF(rect.topLeft()), QPointF(rect.bottomRight()))
        daylight = self._daylight_level
        warmth = self._afternoon_level
        night_top = QColor("#0a2b40")
        night_middle = QColor("#071f33")
        night_bottom = QColor("#041525")
        day_top = QColor(14, 57, 75, 205)
        day_middle = QColor(9, 43, 62, 198)
        day_bottom = QColor(6, 31, 48, 188)
        top_color = _mix_color(night_top, day_top, daylight)
        middle_color = _mix_color(night_middle, day_middle, daylight)
        bottom_color = _mix_color(night_bottom, day_bottom, daylight)
        afternoon_depth_tint = QColor("#062c4a")
        top_color = _mix_color(
            top_color, afternoon_depth_tint, warmth * 0.22
        )
        middle_color = _mix_color(
            middle_color, afternoon_depth_tint, warmth * 0.32
        )
        bottom_color = _mix_color(
            bottom_color, afternoon_depth_tint, warmth * 0.42
        )
        gradient.setColorAt(0.0, top_color)
        gradient.setColorAt(0.52, middle_color)
        gradient.setColorAt(1.0, bottom_color)
        border = _mix_color(
            QColor("#0b1b2a"),
            QColor(40, 114, 142, 175),
            daylight,
        )
        painter.setBrush(gradient)
        painter.setPen(QPen(border, 1))
        painter.drawRoundedRect(rect, 16, 16)
        painter.end()

class BiomeOCRPreviewDialog(QDialog):
    """Live view of the frame, crop, and processed images used by biome OCR."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Jane · Biome OCR Preview")
        self.setMinimumSize(1040, 620)
        self.resize(1180, 720)
        self.setModal(False)

        self._source_pixmaps = {}
        self._image_labels = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        self.status_label = QLabel("Waiting for the first biome OCR capture…")
        self.status_label.setObjectName("CardTitle")
        layout.addWidget(self.status_label)

        self.details_label = QLabel(
            "Start monitoring to see the exact Roblox frame and OCR input."
        )
        self.details_label.setWordWrap(True)
        layout.addWidget(self.details_label)

        images_layout = QHBoxLayout()
        images_layout.setSpacing(12)

        frame_column = QVBoxLayout()
        frame_title = QLabel("GAME CAPTURE · GREEN BOX = SAMPLED REGION")
        frame_title.setObjectName("Muted")
        frame_column.addWidget(frame_title)
        self.frame_view = QLabel("No captured frame yet")
        self.frame_view.setAlignment(Qt.AlignCenter)
        self.frame_view.setMinimumSize(480, 300)
        self.frame_view.setStyleSheet(
            "background: #10131b; border: 1px solid #343b4d; border-radius: 8px;"
        )
        frame_column.addWidget(self.frame_view, 1)
        images_layout.addLayout(frame_column, 3)

        ocr_column = QVBoxLayout()
        ocr_title = QLabel("ENLARGED IMAGE SENT TO OCR")
        ocr_title.setObjectName("Muted")
        ocr_column.addWidget(ocr_title)
        self.ocr_view = QLabel("No OCR crop yet")
        self.ocr_view.setAlignment(Qt.AlignCenter)
        self.ocr_view.setMinimumSize(400, 190)
        self.ocr_view.setStyleSheet(
            "background: #10131b; border: 1px solid #343b4d; border-radius: 8px;"
        )
        ocr_column.addWidget(self.ocr_view, 1)

        retry_title = QLabel("HIGH-CONTRAST RETRY IMAGE")
        retry_title.setObjectName("Muted")
        ocr_column.addWidget(retry_title)
        self.binary_view = QLabel("No retry image yet")
        self.binary_view.setAlignment(Qt.AlignCenter)
        self.binary_view.setMinimumSize(400, 150)
        self.binary_view.setStyleSheet(
            "background: #10131b; border: 1px solid #343b4d; border-radius: 8px;"
        )
        ocr_column.addWidget(self.binary_view, 1)
        images_layout.addLayout(ocr_column, 2)

        layout.addLayout(images_layout, 1)

        self._image_labels = [
            self.frame_view,
            self.ocr_view,
            self.binary_view,
        ]

    @staticmethod
    def _make_pixmap(image, *, bgr=False):
        if not isinstance(image, np.ndarray) or image.size == 0:
            return None
        if image.ndim == 2:
            rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.ndim == 3 and image.shape[2] >= 3:
            source = np.ascontiguousarray(image[:, :, :3])
            rgb = (
                cv2.cvtColor(source, cv2.COLOR_BGR2RGB)
                if bgr else source
            )
        else:
            return None
        rgb = np.ascontiguousarray(rgb)
        height, width = rgb.shape[:2]
        qimage = QImage(
            rgb.data,
            width,
            height,
            int(rgb.strides[0]),
            QImage.Format_RGB888,
        ).copy()
        return QPixmap.fromImage(qimage)

    def _set_image(self, label, image, *, bgr=False, empty_text):
        pixmap = self._make_pixmap(image, bgr=bgr)
        if pixmap is None:
            self._source_pixmaps.pop(label, None)
            label.clear()
            label.setText(empty_text)
            return
        self._source_pixmaps[label] = pixmap
        self._refresh_image(label)

    def _refresh_image(self, label):
        pixmap = self._source_pixmaps.get(label)
        if pixmap is None or label.width() < 2 or label.height() < 2:
            return
        label.setPixmap(
            pixmap.scaled(
                label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def update_result(self, result):
        result = result if isinstance(result, dict) else {}
        biome = result.get("biome") or "NOT RECOGNIZED"
        raw_text = " ".join(str(result.get("raw_text") or "").split())
        confidence = float(result.get("confidence") or 0.0)
        reason = str(result.get("reason") or "No diagnostic information.")
        frame_size = result.get("frame_size") or []
        roi_size = result.get("roi_size") or []
        frame_text = (
            f"{frame_size[0]}×{frame_size[1]}"
            if len(frame_size) >= 2 else "unknown"
        )
        roi_text = (
            f"{roi_size[0]}×{roi_size[1]}"
            if len(roi_size) >= 2 else "unknown"
        )

        self.status_label.setText(
            f"BIOME RESULT · {biome} · OCR confidence {confidence:.3f}"
        )
        self.details_label.setText(
            f"Raw OCR text: {raw_text or '(nothing was read)'}\n"
            f"Reason: {reason}\n"
            f"Capture: {frame_text} · enlarged OCR crop: {roi_text}"
        )
        self._set_image(
            self.frame_view,
            result.get("frame_preview"),
            empty_text="No captured frame available",
        )
        self._set_image(
            self.ocr_view,
            result.get("ocr_preview"),
            bgr=True,
            empty_text="No OCR crop available",
        )
        self._set_image(
            self.binary_view,
            result.get("binary_preview"),
            bgr=True,
            empty_text="No retry image available",
        )
        for label in self._image_labels:
            self._refresh_image(label)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        for label in self._image_labels:
            self._refresh_image(label)

    def closeEvent(self, event):
        # The preview is optional; discard its three source pixmaps as soon as
        # it closes rather than holding another copy of recent game frames.
        self._source_pixmaps.clear()
        for label in self._image_labels:
            label.clear()
        super().closeEvent(event)


class JaneWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Jane")
        self.setWindowIcon(load_app_icon())
        self.resize(1180, 760)
        self.setMinimumSize(900, 620)

        self.pages = QStackedWidget()
        self.nav_buttons = []
        self.hero_panel = None
        self.user_settings = QSettings("Jane", "JaneDesktop")
        self._discord_webhook_url = ""
        self._discord_secret_load_error = False
        stored_discord_secret = self.user_settings.value(
            "discord/webhook_secret", "", type=str
        )
        if stored_discord_secret:
            try:
                self._discord_webhook_url = unprotect_webhook_secret(
                    stored_discord_secret
                )
            except (OSError, RuntimeError, ValueError):
                self._discord_secret_load_error = True
        self._auto_updates_enabled = self.user_settings.value(
            "updates/automatic", True, type=bool
        )
        self._update_check_worker = None
        self._pending_update_info = None
        self._manual_update_check = False
        self._appearance_mode = self.user_settings.value(
            "appearance/time_mode", "real_time", type=str
        )
        if self._appearance_mode not in ("real_time", "day", "afternoon", "night"):
            self._appearance_mode = "real_time"
        self.ambient_background = None
        self.appearance_mode_buttons = {}
        self.appearance_mode_note = None
        self._roblox_parked = self.user_settings.value(
            "roblox/parked", False, type=bool
        )
        self._parked_roblox_handle = self.user_settings.value(
            "roblox/handle", 0, type=int
        )
        self._parked_restore_rect = tuple(
            self.user_settings.value(key, 0, type=int)
            for key in (
                "roblox/restore_left",
                "roblox/restore_top",
                "roblox/restore_width",
                "roblox/restore_height",
            )
        )
        self._parked_was_maximized = self.user_settings.value(
            "roblox/was_maximized", False, type=bool
        )
        self.roll_template = load_roll_button_template()
        self.monitoring_active = False
        self.roblox_window_handle = None
        self._roblox_server_watcher = RobloxServerLogWatcher()
        self._current_roblox_server = None
        self._roll_button_visible = False
        self._roll_match_hits = 0
        self._roll_match_misses = 0
        self._roll_button_was_seen = False
        # Star-cutscene matching is the primary reveal trigger; Roll is optional.
        self._star_cutscene_streak = 0
        self._star_cutscene_misses = 0
        self._star_cutscene_latched = False
        self._star_detection_status = "Star scanner: not started."
        self._star_search_phase_started_at = None
        self._last_star_cutscene_box = None
        self._last_roll_ui_frame = None
        # Rolling reference to the latest stable, star-free gameplay frame.
        # It is held across screen transitions so a star that appears after
        # the initial fade is still compared with the pre-transition screen.
        self._star_scan_baseline_frame = None
        self._star_scan_baseline_frozen_at = None
        self._last_transition_metrics = {}
        # Keep a short, high-frequency pre-roll so brief opening stars are
        # still available when the slower template detector finishes a scan.
        self._star_scan_frame_buffer = deque(maxlen=80)
        self._star_scan_capture_sequence = 0
        self._last_star_scan_processed_sequence = 0
        self._aura_reveal_frames = []
        self._aura_reveal_frame_times = []
        # Keep a small, local-only image trail for the Detection Debugger.
        self._detection_debug_frames = []
        self._detection_debug_sequence = 0
        self._detection_debug_status = "Waiting for the next reveal capture."
        self._detection_debug_vfe = {}
        self._detection_debug_chromatic = {}
        self._detection_debug_result = {}
        self._detection_debug_analysis_frames = []
        self._detection_debug_analysis_by_frame = {}
        self._aura_reveal_attempts = 0
        self._aura_reveal_started_at = 0.0
        self._aura_reveal_pending = False
        self._star_search_phase_started_at = None
        self._last_star_cutscene_box = None
        self._virtual_fatal_error_pending = False
        self._virtual_fatal_error_buffering = False
        self._virtual_fatal_error_buffer_deadline = 0.0
        self._virtual_fatal_error_initial_frames = []
        self._virtual_fatal_error_frames = []
        self._virtual_fatal_error_frame_times = []
        self._virtual_fatal_error_reference = None
        self._virtual_fatal_error_deadline = 0.0
        self._virtual_fatal_error_attempts = 0
        self._chromatic_verification_pending = False
        self._chromatic_virtual_diagnostics = None
        self._matrix_overdrive_pending = False
        self._matrix_overdrive_result = None
        self._matrix_overdrive_frames = []
        self._matrix_overdrive_frame_times = []
        self._matrix_overdrive_attempts = 0
        self._matrix_overdrive_deadline = 0.0
        self._aura_session_counts = {}
        self._aura_session_total = 0
        self._aura_reveal_biome = None
        self._aura_reveal_time_period = None
        self._biome_tracker = BiomeStabilizer(confirmations=2)
        self._time_period_tracker = TimePeriodStabilizer(confirmations=2)
        self._pending_starfall_alert = False
        self._pending_starfall_first_observation = False
        self._starfall_alert_timer = QTimer(self)
        self._starfall_alert_timer.setSingleShot(True)
        self._starfall_alert_timer.setInterval(15_000)
        self._starfall_alert_timer.timeout.connect(
            self._send_delayed_starfall_alert
        )
        self._biome_detection_in_flight = False
        self._biome_detection_worker = None
        self._last_biome_detection_submitted = 0.0
        self._last_biome_read_at = None
        self._last_time_period_read_at = None
        self._biome_ocr_error_shown = False
        self._last_biome_ocr_result = None
        self._biome_ocr_preview_dialog = None
        self._aura_detail_workers = {}
        self._aura_detail_dialogs = {}
        self._aura_library_loading = False
        self.aura_library = None
        self._aura_library_worker = None
        self._aura_recognition_worker = None
        self._roll_scan_worker = None
        self._roll_last_match_signature = None
        self._roll_last_match_scale = None
        self._roll_last_match_result = (False, 0.0)
        self._scan_generation = 0
        # Limit background work so recognition cannot occupy every CPU core.
        self.thread_pool = QThreadPool(self)
        self.thread_pool.setMaxThreadCount(2)
        self.thread_pool.setExpiryTimeout(1000)
        self._discord_notification_workers = set()
        # OCR is isolated from frame capture and recognition. Only one request
        # can be active, and the pool keeps its single thread alive for reuse.
        self.biome_thread_pool = QThreadPool(self)
        self.biome_thread_pool.setMaxThreadCount(1)
        self.biome_thread_pool.setExpiryTimeout(-1)
        # One long-lived thread owns GDI/DXGI resources. Its request and result
        # mailboxes are each limited to one item; no frame signals are queued.
        self._monitor_capture_worker = None
        self._frame_capture_in_flight = False
        self._capture_dropped_ticks = 0
        self._capture_last_duration_ms = 0.0
        self._capture_last_source = "not started"
        self._capture_recent_durations_ms = deque(maxlen=30)
        self._performance_cpu_percent = 0.0
        self._performance_last_wall = time.monotonic()
        self._performance_last_process = time.process_time()
        self._app_minimized = False
        self._minimized_monitoring_was_active = False
        self._suspended_ui_timers = []
        self._deferred_update_check = False
        self._aura_recognition_generation = self._scan_generation
        self.cutscene_import_process = None
        self._cutscene_import_summary = ""
        self._custom_aura_summary = ""
        self._registered_hotkeys = []
        self._hotkey_user32 = None
        self._hotkey_message_type = None
        self._intro_buttons = []
        self._intro_animations = []
        self._window_fade_animation = None

        root = AmbientBackground(time_mode=self._appearance_mode)
        self.ambient_background = root
        root.ambienceTargetChanged.connect(self._refresh_ambience_styles)
        root_layout = QHBoxLayout(root)
        root_layout.setContentsMargins(14, 14, 14, 14)
        root_layout.setSpacing(14)

        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(218)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(16, 20, 16, 16)
        side.setSpacing(10)

        brand_row = QHBoxLayout()
        mark = QLabel("J")
        mark.setObjectName("BrandMark")
        mark.setAlignment(Qt.AlignCenter)
        mark.setFixedSize(38, 38)

        brand_text = QVBoxLayout()
        brand_text.setSpacing(0)
        brand = QLabel("jane")
        brand.setObjectName("Brand")
        subtitle = QLabel("SOL'S RNG COMPANION")
        subtitle.setObjectName("Eyebrow")
        brand_text.addWidget(brand)
        brand_text.addWidget(subtitle)

        brand_row.addWidget(mark)
        brand_row.addLayout(brand_text)
        brand_row.addStretch()
        side.addLayout(brand_row)
        side.addSpacing(26)

        section = QLabel("MENU")
        section.setObjectName("SectionLabel")
        side.addWidget(section)

        nav_items = [
            ("Overview", "overview.svg", 0),
            ("Auras", "auras.svg", 1),
            ("Inventory", "inventory.svg", 2),
            ("Settings", "settings.svg", 3),
            ("Diagnostics", "overview.svg", 4),
        ]
        for label, icon_name, index in nav_items:
            button = self.register_intro_button(
                NavButton(label, icon_name, index == 0)
            )
            button.clicked.connect(
                lambda checked=False, i=index: self.navigate(i)
            )
            side.addWidget(button)
            self.nav_buttons.append(button)

        side.addStretch()

        connection = Card()
        connection_layout = QVBoxLayout(connection)
        connection_layout.setContentsMargins(12, 12, 12, 12)
        connection_layout.setSpacing(6)

        connection_title = QLabel("ROBLOX STATUS")
        connection_title.setObjectName("Eyebrow")
        self.session_status = QLabel("Not detected")
        self.session_status.setObjectName("StatusOffline")
        self.roblox_indicator = StatusPulseIndicator()
        status_row = QHBoxLayout()
        status_row.setContentsMargins(0, 0, 0, 0)
        status_row.setSpacing(4)
        status_row.addWidget(self.session_status)
        status_row.addWidget(self.roblox_indicator)
        status_row.addStretch()

        self.session_note = QLabel("Open the Roblox game to detect it.")
        self.session_note.setObjectName("SmallMuted")
        self.session_note.setWordWrap(True)

        connection_layout.addWidget(connection_title)
        connection_layout.addLayout(status_row)
        connection_layout.addWidget(self.session_note)
        side.addWidget(connection)

        footer = QLabel("JANE  /  DESKTOP")
        footer.setObjectName("Footer")
        side.addWidget(footer)

        content = QVBoxLayout()
        content.setContentsMargins(8, 4, 4, 4)
        content.setSpacing(14)

        topbar = QHBoxLayout()
        page_heading = QVBoxLayout()
        page_heading.setSpacing(3)

        self.page_title = QLabel("Overview")
        self.page_title.setObjectName("PageTitle")
        self.page_subtitle = QLabel("Session, auras and inventory.")
        self.page_subtitle.setObjectName("Muted")

        page_heading.addWidget(self.page_title)
        page_heading.addWidget(self.page_subtitle)
        topbar.addLayout(page_heading)
        topbar.addStretch()

        content.addLayout(topbar)

        self.pages.addWidget(self.build_overview())
        self.pages.addWidget(self.build_auras_page())
        self.pages.addWidget(
            self.build_placeholder(
                "Inventory",
                "Your items, potions and gear will appear here.",
            )
        )
        self.pages.addWidget(self.build_settings())
        self.pages.addWidget(self.build_detection_debugger_page())
        content.addWidget(self.pages, 1)

        root_layout.addWidget(sidebar)
        content_widget = QWidget()
        content_widget.setLayout(content)
        root_layout.addWidget(content_widget, 1)

        self.setCentralWidget(root)
        self.apply_style()
        self._base_ambience_stylesheet = self.styleSheet()
        self._applied_ambience_stylesheet = None
        self._last_ambience_style_levels = None
        self._refresh_ambience_styles()
        # Theme styles are applied only when the target palette changes.
        # Reapplying the full stylesheet during every animation frame forces
        # Qt to repolish the entire widget tree and causes avoidable CPU spikes.

        # Keep the text fully visible; only the controls expand into place.
        self._prepare_intro_animation()

        # Window-title detection runs while Jane is open.
        self.roblox_timer = QTimer(self)
        self.roblox_timer.setInterval(1500)
        self.roblox_timer.timeout.connect(self.refresh_roblox_status)
        self.roblox_timer.start()

        self.roll_detection_timer = QTimer(self)
        # Poll the 50ms pre-roll often enough to catch the short opening star
        # without doing expensive template matching on every captured frame.
        self.roll_detection_timer.setInterval(150)
        self.roll_detection_timer.timeout.connect(self.scan_for_roll_button)

        self.star_scan_capture_timer = QTimer(self)
        # Capture at approximately 30 FPS: responsive enough for the opening
        # star without putting the UI thread under a constant 40 FPS workload.
        self.star_scan_capture_timer.setInterval(33)
        self.star_scan_capture_timer.timeout.connect(self.capture_star_scan_frame)

        self.capture_result_timer = QTimer(self)
        self.capture_result_timer.setInterval(20)
        self.capture_result_timer.timeout.connect(
            self._poll_background_capture_result
        )

        self._aura_capture_default_interval_ms = 210
        self._virtual_fatal_error_capture_interval_ms = 33
        self.aura_capture_timer = QTimer(self)
        self.aura_capture_timer.setInterval(
            self._aura_capture_default_interval_ms
        )
        self.aura_capture_timer.timeout.connect(self.capture_aura_reveal_frame)

        self._setup_tray_notifications()
        self.register_global_hotkeys()
        self.refresh_roblox_status()
        self.load_aura_library_async()
        self.performance_timer = QTimer(self)
        self.performance_timer.setInterval(1000)
        self.performance_timer.timeout.connect(
            self.update_performance_metrics
        )
        self.performance_timer.start()

        self.update_check_timer = QTimer(self)
        self.update_check_timer.setInterval(30 * 60 * 1000)
        self.update_check_timer.timeout.connect(self.check_for_updates)
        if self._auto_updates_enabled:
            self.update_check_timer.start()
            QTimer.singleShot(6500, self.check_for_updates)

    def update_performance_metrics(self):
        """Sample process CPU once per second for the Diagnostics page."""
        now_wall = time.monotonic()
        now_process = time.process_time()
        wall_delta = max(0.001, now_wall - self._performance_last_wall)
        process_delta = max(0.0, now_process - self._performance_last_process)
        self._performance_last_wall = now_wall
        self._performance_last_process = now_process

        logical_cpus = max(1, os.cpu_count() or 1)
        self._performance_cpu_percent = (
            process_delta / wall_delta * 100.0 / logical_cpus
        )

        label = getattr(self, "debugger_performance_label", None)
        if label is None:
            return

        if self._capture_recent_durations_ms:
            average_capture = sum(
                self._capture_recent_durations_ms
            ) / len(self._capture_recent_durations_ms)
            capture_text = (
                f"{average_capture:.1f} ms avg · "
                f"{self._capture_last_source}"
            )
        else:
            capture_text = "no active captures"

        ambient = self.ambient_background
        update_ms = (
            sum(ambient._recent_update_ms) / len(ambient._recent_update_ms)
            if ambient is not None and ambient._recent_update_ms else 0.0
        )
        paint_values = (
            sorted(ambient._recent_paint_ms)
            if ambient is not None else []
        )
        paint_avg = (
            sum(paint_values) / len(paint_values) if paint_values else 0.0
        )
        paint_p95 = (
            paint_values[min(len(paint_values) - 1,
                             int(len(paint_values) * 0.95))]
            if paint_values else 0.0
        )

        renderer = (
            f"OpenGL {self.ambient_background._gpu_context_version}"
            if self.ambient_background._gpu_context_ready
            else "OpenGL starting"
        )
        label.setText(
            f"Jane CPU: {self._performance_cpu_percent:.1f}%  ·  "
            f"Renderer: {renderer}  ·  "
            f"Ocean update: {update_ms:.2f} ms  ·  "
            f"Paint: {paint_avg:.2f} ms avg / {paint_p95:.2f} ms p95  ·  "
            f"Capture: {capture_text}  ·  "
            f"Skipped ticks: {self._capture_dropped_ticks}"
        )

    def register_intro_button(self, button):
        """Hide a control initially so it can expand smoothly during startup."""
        self._intro_buttons.append(button)
        button.setMaximumHeight(0)
        return button

    def _prepare_intro_animation(self):
        self.setWindowOpacity(0.0)

    def start_intro_animation(self):
        """Fade in place, then gently expand the interactive controls."""
        self.setWindowOpacity(0.0)

        # No geometry tween: the window stays anchored, avoiding the drifting
        # sensation caused by resizing and moving the whole application.
        self._window_fade_animation = QPropertyAnimation(
            self, b"windowOpacity", self
        )
        self._window_fade_animation.setDuration(520)
        self._window_fade_animation.setStartValue(0.0)
        self._window_fade_animation.setEndValue(1.0)
        self._window_fade_animation.setEasingCurve(QEasingCurve.OutCubic)
        self._window_fade_animation.start()

        # Reveal controls with a calm, non-overshooting expansion.
        for index, button in enumerate(self._intro_buttons):
            target_height = max(40, button.sizeHint().height())
            animation = QPropertyAnimation(button, b"maximumHeight", self)
            animation.setDuration(460)
            animation.setStartValue(0)
            animation.setEndValue(target_height)
            animation.setEasingCurve(QEasingCurve.OutCubic)
            self._intro_animations.append(animation)
            QTimer.singleShot(150 + index * 85, animation.start)

    def navigate(self, index):
        self.pages.setCurrentIndex(index)
        if index == 4 and hasattr(self, "debugger_timeline"):
            self._refresh_detection_debug_timeline()
        titles = [
            ("Overview", "Session, auras and inventory."),
            ("Auras", "Your tracked auras."),
            ("Inventory", "Items, potions and gear."),
            ("Settings", "Jane preferences."),
            ("Detection debugger", "Captured Roblox frames, star tracking and recognition measurements."),
        ]
        self.page_title.setText(titles[index][0])
        self.page_subtitle.setText(titles[index][1])

        for i, button in enumerate(self.nav_buttons):
            button.setChecked(i == index)

    def update_park_restore_button(self, window_handle=None):
        if self._roblox_parked:
            self.park_restore_button.setText("Bring Roblox back")
            self.park_restore_button.setEnabled(
                window_is_valid(self._parked_roblox_handle)
            )
        else:
            self.park_restore_button.setText("Park Roblox off-screen")
            self.park_restore_button.setEnabled(bool(window_handle))

    def toggle_roblox_parking(self):
        if self._roblox_parked:
            self.restore_roblox_window()
        else:
            self.park_roblox_window()

    def park_roblox_window(self):
        if sys.platform != "win32":
            QMessageBox.warning(
                self, "Windows required",
                "Off-screen window parking is only available on Windows."
            )
            return

        window_handle, _title = find_roblox_window()
        if not window_handle:
            QMessageBox.information(
                self, "Roblox not found",
                "Open the Roblox game window before parking it."
            )
            self.refresh_roblox_status()
            return

        if window_is_offscreen(window_handle):
            QMessageBox.information(
                self, "Already off-screen",
                "This Roblox window is already outside the visible desktop."
            )
            return

        # Only park a normal, windowed window. This avoids changing Roblox's
        # minimized/maximized state or accidentally activating it.
        if window_is_minimized(window_handle) or window_is_maximized(window_handle):
            QMessageBox.information(
                self,
                "Use windowed mode first",
                "Restore Roblox to a normal, non-maximized window before "
                "parking it. Jane will preserve that exact window size and position.",
            )
            return

        rect = get_window_rect(window_handle)
        if rect is None:
            QMessageBox.warning(
                self, "Could not read Roblox position",
                "Windows did not return the Roblox window bounds."
            )
            return

        left, top, right, bottom = rect
        width = right - left
        height = bottom - top
        if width < 160 or height < 120:
            QMessageBox.warning(
                self, "Invalid Roblox window size",
                "Jane could not read a usable Roblox window size."
            )
            return

        # Use the virtual desktop origin so the window is fully beyond every
        # connected monitor, including monitors positioned left of primary.
        user32, _gdi32 = _get_win32_apis()
        user32.GetSystemMetrics.argtypes = [ctypes.c_int]
        user32.GetSystemMetrics.restype = ctypes.c_int
        virtual_left = user32.GetSystemMetrics(76)
        virtual_top = user32.GetSystemMetrics(77)
        park_x = virtual_left - width - 240
        park_y = virtual_top - height - 240

        if not move_window_no_activate(
            window_handle, park_x, park_y, width, height
        ):
            error_code = ctypes.get_last_error()
            QMessageBox.warning(
                self, "Could not park Roblox",
                f"Windows could not move the Roblox window (error {error_code})."
            )
            return

        self._roblox_parked = True
        self._parked_roblox_handle = int(window_handle)
        self._parked_restore_rect = (left, top, width, height)
        self._parked_was_maximized = False

        saved = {
            "roblox/parked": True,
            "roblox/handle": int(window_handle),
            "roblox/restore_left": left,
            "roblox/restore_top": top,
            "roblox/restore_width": width,
            "roblox/restore_height": height,
            "roblox/was_maximized": False,
        }
        for key, value in saved.items():
            self.user_settings.setValue(key, value)
        self.user_settings.sync()

        self.update_park_restore_button(window_handle)
        self.set_monitor_status(
            "Roblox parked off-screen · still running as a window"
        )

    def restore_roblox_window(self, show_feedback=True):
        if not self._roblox_parked:
            return

        handle = self._parked_roblox_handle
        if not window_is_valid(handle):
            self.clear_parked_window_state()
            if show_feedback:
                QMessageBox.information(
                    self, "Roblox window not found",
                    "The parked Roblox window is no longer available."
                )
            self.update_park_restore_button(self.roblox_window_handle)
            return

        left, top, width, height = self._parked_restore_rect
        if width < 160 or height < 120:
            self.clear_parked_window_state()
            if show_feedback:
                QMessageBox.warning(
                    self, "Saved position unavailable",
                    "Jane could not restore the saved Roblox window bounds."
                )
            self.update_park_restore_button(self.roblox_window_handle)
            return

        if not move_window_no_activate(handle, left, top, width, height):
            error_code = ctypes.get_last_error()
            if show_feedback:
                QMessageBox.warning(
                    self, "Could not restore Roblox",
                    f"Windows could not restore the Roblox window (error {error_code})."
                )
            return

        # The dashboard button is a direct user action. Ask Windows to bring
        # the restored Roblox window to the foreground as well as on-screen.
        try:
            user32, _gdi32 = _get_win32_apis()
            user32.SetForegroundWindow.argtypes = [ctypes.c_void_p]
            user32.SetForegroundWindow.restype = ctypes.c_int
            user32.SetForegroundWindow(ctypes.c_void_p(int(handle)))
        except (AttributeError, OSError, TypeError, ValueError):
            pass

        self.clear_parked_window_state()
        self.refresh_roblox_status()
        self.set_monitor_status("Roblox restored to its previous position")

    def clear_parked_window_state(self):
        self._roblox_parked = False
        self._parked_roblox_handle = 0
        self._parked_restore_rect = (0, 0, 0, 0)
        self._parked_was_maximized = False
        for key in (
            "roblox/parked",
            "roblox/handle",
            "roblox/restore_left",
            "roblox/restore_top",
            "roblox/restore_width",
            "roblox/restore_height",
            "roblox/was_maximized",
        ):
            self.user_settings.remove(key)
        self.user_settings.sync()

    def set_monitor_status(self, message):
        self.monitor_status_label.setText(message)

    def set_star_detection_status(self, message):
        """Keep the latest star-cutscene event visible independently of aura results."""
        self._star_detection_status = str(message)
        for label_name in (
            "star_detection_status_label",
            "debugger_star_status_label",
        ):
            label = getattr(self, label_name, None)
            if label is not None:
                label.setText(self._star_detection_status)

    def inspect_star_now(self):
        """Capture one Roblox frame and show what the star matcher sees."""
        window_handle, _title = find_roblox_window()
        if not window_handle:
            QMessageBox.information(
                self, "Roblox not found",
                "Open the Roblox game before inspecting the star.",
            )
            return

        _gray, color, capture_source, _minimized = capture_window_frame(
            window_handle, include_color=True
        )
        if color is None:
            QMessageBox.warning(
                self, "Capture failed",
                f"Jane could not capture the Roblox window.\\n{capture_source}",
            )
            return

        height, width = color.shape[:2]
        scale = min(1.0, 960.0 / max(width, height))
        if scale < 1.0:
            color = cv2.resize(
                color, (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )

        result = inspect_star_frame(color)
        dialog = QDialog(self)
        dialog.setWindowTitle("Jane · Star inspector")
        dialog.resize(820, 690)
        layout = QVBoxLayout(dialog)

        heading = QLabel("Star inspection")
        heading.setObjectName("CardTitle")
        layout.addWidget(heading)

        details = QLabel(
            f"Result: {result['reason']}\n"
            f"Template correlation: {result['template_score']:.1%} "
            f"(acceptance threshold: {MINIMUM_STAR_TEMPLATE_SCORE:.0%})\n"
            f"Template: {result.get('template_name', 'unknown')}\n"
            f"Position / size: {result['box'] or 'not found'}\n"
            f"Sample RGB: {result['rgb'] or 'unavailable'}\n"
            f"Hue: {result['hue'] if result['hue'] is not None else '—'}  ·  "
            f"Saturation: {result['saturation'] if result['saturation'] is not None else '—'}"
        )
        details.setWordWrap(True)
        details.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(details)

        preview = QLabel()
        preview.setAlignment(Qt.AlignCenter)
        preview.setMinimumSize(720, 390)
        preview.setStyleSheet(
            "background:#081b29;border:1px solid #24516a;border-radius:8px;"
        )
        shown = result.get("annotated") if result.get("annotated") is not None else color
        image = QImage(
            shown.data, shown.shape[1], shown.shape[0], shown.strides[0],
            QImage.Format_RGB888,
        ).copy()
        preview.setPixmap(QPixmap.fromImage(image).scaled(
            780, 430, Qt.KeepAspectRatio, Qt.SmoothTransformation
        ))
        layout.addWidget(preview, 1)

        crop = result.get("crop")
        if crop is not None and crop.size:
            crop_label = QLabel("Matched star crop")
            crop_label.setObjectName("Muted")
            layout.addWidget(crop_label)
            crop_preview = QLabel()
            crop_preview.setAlignment(Qt.AlignCenter)
            crop_image = QImage(
                crop.data, crop.shape[1], crop.shape[0], crop.strides[0],
                QImage.Format_RGB888,
            ).copy()
            crop_preview.setPixmap(QPixmap.fromImage(crop_image).scaled(
                240, 180, Qt.KeepAspectRatio, Qt.SmoothTransformation
            ))
            layout.addWidget(crop_preview)

        close_button = QPushButton("Close")
        close_button.setObjectName("SecondaryButton")
        close_button.clicked.connect(dialog.accept)
        layout.addWidget(close_button, 0, Qt.AlignRight)
        dialog.exec()

    def update_start_button(self):
        if self.monitoring_active:
            self.start_button.setText("Stop monitoring")
            self.start_button.setObjectName("StopButton")
            self.start_button.setIcon(icon("settings.svg"))
        else:
            self.start_button.setText("Start detection")
            self.start_button.setObjectName("PrimaryButton")
            self.start_button.setIcon(icon("overview.svg"))

        self.start_button.style().unpolish(self.start_button)
        self.start_button.style().polish(self.start_button)
        self.start_button.update()

    def toggle_monitoring(self):
        if self.monitoring_active:
            self.stop_monitoring()
        else:
            self.request_start_monitoring()

    def request_start_monitoring(self):
        if self.monitoring_active:
            return

        configured = self.user_settings.value(
            "macro/configured", False, type=bool
        )
        if not configured:
            dialog = QMessageBox(self)
            dialog.setWindowTitle("Before you start")
            dialog.setIcon(QMessageBox.Icon.Information)
            dialog.setText("Jane hasn't been configured yet.")
            dialog.setInformativeText(
                "Start builds a stable gameplay reference and watches for a "
                "reveal transition with a colored star at the exact center of "
                "the Roblox window. Roll-button detection is optional. Jane "
                "does not press buttons or automate gameplay."
            )
            configure_button = dialog.addButton(
                "Configure first", QMessageBox.ButtonRole.ActionRole
            )
            start_anyway_button = dialog.addButton(
                "Start anyway", QMessageBox.ButtonRole.AcceptRole
            )
            dialog.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
            dialog.exec()

            clicked = dialog.clickedButton()
            if clicked is configure_button:
                self.navigate(3)
                return
            if clicked is not start_anyway_button:
                return

        self.start_monitoring()

    def start_monitoring(self):
        if sys.platform != "win32":
            QMessageBox.warning(
                self, "Windows required",
                "Roblox window capture is currently supported on Windows.",
            )
            return
        self._scan_generation += 1
        self._cancel_pending_starfall_alert()
        self.monitoring_active = True
        self._biome_tracker = BiomeStabilizer(confirmations=2)
        self._time_period_tracker = TimePeriodStabilizer(confirmations=2)
        self._biome_ocr_error_shown = False
        self._last_biome_detection_submitted = 0.0
        self._last_biome_read_at = None
        self._last_time_period_read_at = None
        self._aura_reveal_time_period = None
        self._last_biome_ocr_result = None
        # Do not enqueue a second OCR task if a previous session is still
        # finishing its one outstanding request.
        self._biome_detection_in_flight = (
            self._biome_detection_worker is not None
        )
        if hasattr(self, "current_biome_label"):
            self.current_biome_label.setText("BIOME · Waiting for Roblox…")
        self._aura_reveal_biome = None
        self._roll_button_visible = False
        self._roll_button_was_seen = False
        self._roll_match_hits = 0
        self._roll_match_misses = 0
        self._star_cutscene_streak = 0
        self._star_cutscene_misses = 0
        self._star_cutscene_latched = False
        self._star_search_phase_started_at = None
        self._last_star_cutscene_box = None
        self._last_roll_ui_frame = None
        self._star_scan_baseline_frame = None
        self._star_scan_baseline_frozen_at = None
        self._roll_last_match_signature = None
        self._roll_last_match_scale = None
        self._roll_last_match_result = (False, 0.0)
        self._last_transition_metrics = {}
        self._aura_reveal_pending = False
        self._virtual_fatal_error_pending = False
        self._virtual_fatal_error_buffering = False
        self._virtual_fatal_error_buffer_deadline = 0.0
        self._virtual_fatal_error_initial_frames = []
        self._virtual_fatal_error_frames = []
        self._virtual_fatal_error_reference = None
        self._virtual_fatal_error_attempts = 0
        self._chromatic_verification_pending = False
        self._chromatic_virtual_diagnostics = None
        self._matrix_overdrive_pending = False
        self._matrix_overdrive_result = None
        self._matrix_overdrive_frames = []
        self._matrix_overdrive_attempts = 0
        self._aura_reveal_frames = []
        self._star_scan_frame_buffer.clear()
        self._star_scan_capture_sequence = 0
        self._last_star_scan_processed_sequence = 0
        self.aura_capture_timer.stop()
        self.update_start_button()
        self.set_star_detection_status(
            "STAR SCAN ACTIVE · building a stable gameplay baseline, then watching the center."
        )
        self.set_monitor_status("Looking for the Roblox window…")
        self.capture_result_timer.start()
        self.star_scan_capture_timer.start()
        self.capture_star_scan_frame()
        self.roll_detection_timer.start()
        self.scan_for_roll_button()

    def stop_monitoring(self):
        self._scan_generation += 1
        self._cancel_pending_starfall_alert()
        self.roll_detection_timer.stop()
        self.star_scan_capture_timer.stop()
        self._star_scan_frame_buffer.clear()
        # The capture thread releases its own GDI/DXGI resources once any
        # completed result has been taken by the GUI thread.
        if self._monitor_capture_worker is not None:
            self._monitor_capture_worker.request_cleanup()
        if self._frame_capture_in_flight:
            self.capture_result_timer.start()
        else:
            self.capture_result_timer.stop()
        self.aura_capture_timer.stop()
        self.aura_capture_timer.setInterval(
            self._aura_capture_default_interval_ms
        )
        self._aura_reveal_pending = False
        self._virtual_fatal_error_pending = False
        self._virtual_fatal_error_initial_frames = []
        self._virtual_fatal_error_frames = []
        self._virtual_fatal_error_reference = None
        self._virtual_fatal_error_attempts = 0
        self._chromatic_verification_pending = False
        self._chromatic_virtual_diagnostics = None
        self._matrix_overdrive_pending = False
        self._matrix_overdrive_result = None
        self._matrix_overdrive_frames = []
        self._matrix_overdrive_attempts = 0
        self._aura_reveal_frames = []
        self.monitoring_active = False
        self._roll_button_visible = False
        self._roll_button_was_seen = False
        self._roll_match_hits = 0
        self._roll_match_misses = 0
        self._star_cutscene_streak = 0
        self._star_cutscene_misses = 0
        self._star_cutscene_latched = False
        self._last_roll_ui_frame = None
        self._star_scan_baseline_frame = None
        self._star_scan_baseline_frozen_at = None
        self._roll_last_match_signature = None
        self._roll_last_match_scale = None
        self._roll_last_match_result = (False, 0.0)
        self._last_transition_metrics = {}
        self.update_start_button()
        self.set_monitor_status("Detection stopped")
        if self._pending_update_info is not None:
            QTimer.singleShot(350, self._show_update_available_dialog)

    def _setup_tray_notifications(self):
        self.tray_icon = None
        if QSystemTrayIcon.isSystemTrayAvailable():
            self.tray_icon = QSystemTrayIcon(load_app_icon(), self)
            self.tray_icon.setToolTip("Jane")
            self.tray_icon.show()

    def notify_roll_button_detected(self):
        notifications_enabled = self.user_settings.value(
            "macro/notify_roll", True, type=bool
        )
        if notifications_enabled and self.tray_icon is not None:
            self.tray_icon.showMessage(
                "Roll button detected",
                "The Roll button is now visible in Roblox.",
                QSystemTrayIcon.MessageIcon.Warning,
                5500,
            )

    def _request_background_capture(self, mode, window_handle=None):
        """Submit one request to the persistent capture thread."""
        if self._frame_capture_in_flight:
            self._capture_dropped_ticks += 1
            return

        if window_handle is None:
            window_handle = self.roblox_window_handle
            if not window_handle or not window_is_valid(window_handle):
                window_handle, _title = find_roblox_window()
                self.roblox_window_handle = window_handle
        elif not window_handle:
            window_handle, _title = find_roblox_window()
            self.roblox_window_handle = window_handle

        generation = self._scan_generation
        if not window_handle:
            payload = {
                "gray": None,
                "color": None,
                "source": "Window not found",
                "minimized": False,
                "display_scale": 1.0,
                "captured_at": time.monotonic(),
                "capture_ms": 0.0,
            }
            self._consume_background_capture(mode, payload)
            return

        worker = self._monitor_capture_worker
        if worker is None:
            worker = LatestFrameCaptureWorker(
                capture_frame_worker_task,
                release_capture_thread_resources,
            )
            self._monitor_capture_worker = worker

        if not worker.is_alive():
            worker.start()

        if not worker.submit(mode, window_handle, generation):
            self._capture_dropped_ticks += 1
            return

        self._frame_capture_in_flight = True
        if not self.capture_result_timer.isActive():
            self.capture_result_timer.start()

    def _poll_background_capture_result(self):
        """Take the worker's single result without queuing image-bearing signals."""
        worker = self._monitor_capture_worker
        if worker is None:
            if not self.monitoring_active and not self._frame_capture_in_flight:
                self.capture_result_timer.stop()
            return

        result = worker.take_result()
        if result is None:
            if not self.monitoring_active and not self._frame_capture_in_flight:
                self.capture_result_timer.stop()
            return

        mode = result.get("mode")
        generation = result.get("generation", -1)
        error = result.get("error")
        if error:
            self._on_background_capture_failed(mode, generation, error)
        else:
            self._on_background_capture_finished(
                mode, generation, result.get("payload")
            )

        # The GUI callback now owns any accepted arrays. Do not retain the
        # worker envelope after dispatching it.
        result = None
        if not self.monitoring_active and not self._frame_capture_in_flight:
            self.capture_result_timer.stop()

    def _on_background_capture_finished(self, mode, generation, result):
        self._frame_capture_in_flight = False
        if generation != self._scan_generation:
            return

        payload = result if isinstance(result, dict) else {}
        self._capture_last_source = str(
            payload.get("source") or "unknown capture"
        )
        self._capture_last_duration_ms = float(
            payload.get("capture_ms") or 0.0
        )
        self._capture_recent_durations_ms.append(
            self._capture_last_duration_ms
        )
        self._consume_background_capture(mode, payload)

    def _on_background_capture_failed(self, mode, generation, message):
        self._frame_capture_in_flight = False
        if generation != self._scan_generation:
            return

        self._consume_background_capture(
            mode,
            {
                "gray": None,
                "color": None,
                "source": "Capture worker failed: " + str(message),
                "minimized": False,
                "display_scale": 1.0,
                "captured_at": time.monotonic(),
                "capture_ms": 0.0,
            },
        )

    def _consume_background_capture(self, mode, payload):
        """Apply a completed frame on the GUI thread, preserving timestamps."""
        gray = payload.get("gray")
        color = payload.get("color")
        source = str(payload.get("source") or "Unknown capture source")
        captured_at = float(payload.get("captured_at") or time.monotonic())

        if mode == "star_scan":
            color_format = str(payload.get("color_format") or "RGB").upper()
            bgra = color if color_format == "BGRA" else None
            rgb_color = None if bgra is not None else color
            if (
                not self.monitoring_active
                or self._aura_reveal_pending
                or self._virtual_fatal_error_pending
                or self._virtual_fatal_error_buffering
                or self._matrix_overdrive_pending
                or self._aura_recognition_worker is not None
                or gray is None
                or (rgb_color is None and bgra is None)
            ):
                return

            self._star_scan_capture_sequence += 1
            self._star_scan_frame_buffer.append({
                "sequence": self._star_scan_capture_sequence,
                "captured_at": captured_at,
                "gray": gray,
                "color": rgb_color,
                "bgra": bgra,
                "display_scale": float(
                    payload.get("display_scale") or 1.0
                ),
            })
            self._maybe_queue_biome_detection(
                self._star_scan_frame_buffer[-1]
            )
            return

        if mode == "aura_reveal":
            if not self._aura_reveal_pending:
                return
            self._aura_reveal_attempts += 1
            if color is not None:
                frame_index = len(self._aura_reveal_frames)
                elapsed_seconds = max(
                    0.0, captured_at - self._aura_reveal_started_at
                )
                self._aura_reveal_frames.append(color)
                self._aura_reveal_frame_times.append(elapsed_seconds)
                self.record_detection_debug_frame(
                    color, frame_index, elapsed_seconds, "reveal"
                )

            if source == "Window not found":
                self.finish_aura_reveal(
                    "Roblox window disappeared during the reveal."
                )
                return

            elapsed = time.monotonic() - self._aura_reveal_started_at
            if (
                elapsed >= 4.5
                or self._aura_reveal_attempts >= 240
                or len(self._aura_reveal_frames) >= 240
            ):
                self.finish_aura_reveal()
            return

        if mode == "vfe_buffer":
            if not self._virtual_fatal_error_buffering:
                return
            if color is not None:
                frame_index = len(self._virtual_fatal_error_frames)
                elapsed = max(
                    0.0, captured_at - self._aura_reveal_started_at
                )
                self._virtual_fatal_error_frames.append(color)
                self._virtual_fatal_error_frame_times.append(elapsed)
                self.record_detection_debug_frame(
                    color, frame_index, elapsed, "late-buffer"
                )

            if (
                time.monotonic() >= self._virtual_fatal_error_buffer_deadline
                or len(self._virtual_fatal_error_frames) >= 600
            ):
                self._virtual_fatal_error_buffering = False
                if not self._virtual_fatal_error_pending:
                    self.aura_capture_timer.stop()
                    self.aura_capture_timer.setInterval(
                        self._aura_capture_default_interval_ms
                    )
                if self._chromatic_verification_pending:
                    self.finish_chromatic_verification()
            return

        if mode == "vfe_verify":
            if not self._virtual_fatal_error_pending:
                return
            self._virtual_fatal_error_attempts += 1
            if color is not None:
                frame_index = len(self._virtual_fatal_error_frames)
                elapsed = max(
                    0.0, captured_at - self._aura_reveal_started_at
                )
                self._virtual_fatal_error_frames.append(color)
                self._virtual_fatal_error_frame_times.append(elapsed)
                self.record_detection_debug_frame(
                    color, frame_index, elapsed, "VFE-verification"
                )

            if (
                time.monotonic() >= self._virtual_fatal_error_deadline
                or self._virtual_fatal_error_attempts >= 600
            ):
                self.finish_virtual_fatal_error_verification()

    def capture_star_scan_frame(self):
        """Request one pre-roll frame without blocking the Qt UI thread."""
        if (
            not self.monitoring_active
            or self._aura_reveal_pending
            or self._virtual_fatal_error_pending
            or self._virtual_fatal_error_buffering
            or self._matrix_overdrive_pending
            or self._aura_recognition_worker is not None
        ):
            return

        window_handle = self.roblox_window_handle
        if not window_handle or not window_is_valid(window_handle):
            window_handle, _title = find_roblox_window()
            self.roblox_window_handle = window_handle
        if not window_handle:
            return

        self._request_background_capture("star_scan", window_handle)

    def _maybe_queue_biome_detection(self, record):
        """Sample the fixed lower-left biome label at low frequency."""
        if (
            not self.monitoring_active
            or self._app_minimized
            or self._biome_detection_in_flight
            or self._biome_detection_worker is not None
            or self._biome_ocr_error_shown
        ):
            return
        now = time.monotonic()
        if now - self._last_biome_detection_submitted < 2.0:
            return
        frame = _star_scan_record_rgb(record)
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            return

        self._last_biome_detection_submitted = now
        self._biome_detection_in_flight = True
        # Reuse the immutable capture pixels. No second full-frame snapshot is
        # made unless the user explicitly opens the OCR preview.
        snapshot = np.ascontiguousarray(frame[:, :, :3])
        preview = self._biome_ocr_preview_dialog
        include_preview = bool(preview is not None and preview.isVisible())
        generation = self._scan_generation
        worker = FunctionWorker(
            lambda: detect_biome_from_frame(
                snapshot,
                include_preview=include_preview,
            )
        )
        self._biome_detection_worker = worker
        worker.signals.finished.connect(
            lambda result, scan_generation=generation:
                self._on_biome_detection_finished(scan_generation, result)
        )
        worker.signals.failed.connect(
            lambda message, scan_generation=generation:
                self._on_biome_detection_failed(scan_generation, message)
        )
        self.biome_thread_pool.start(worker)

    def _on_biome_detection_finished(self, generation, result):
        self._biome_detection_worker = None
        self._biome_detection_in_flight = False
        if (
            generation != self._scan_generation
            or not self.monitoring_active
            or self._app_minimized
        ):
            return

        result = result if isinstance(result, dict) else {}
        period = result.get("time_period")
        if period in ("DAY", "NIGHT"):
            self._last_time_period_read_at = time.monotonic()
            self._time_period_tracker.observe(period)
        else:
            # A missing label makes the state too old to trust at roll time.
            self._last_time_period_read_at = None
            self._time_period_tracker.observe(None)

        preview = self._biome_ocr_preview_dialog
        if preview is not None and preview.isVisible():
            self._last_biome_ocr_result = result
            preview.update_result(result)
        else:
            # A preview may have closed while inference was running. Never
            # retain its diagnostic full-frame/crop images in that case.
            self._last_biome_ocr_result = {
                key: value
                for key, value in result.items()
                if key not in ("frame_preview", "ocr_preview", "binary_preview")
            }

        biome = result.get("biome")
        if biome not in BIOME_NAMES:
            self._biome_tracker.reset_pending()
            reason = str(result.get("reason") or "Unknown OCR result")
            if is_biome_ocr_engine_error(reason):
                # Native/model failures are latched for this monitoring
                # session; don't repeatedly reinitialize ONNX every two seconds.
                self._biome_ocr_error_shown = True
            raw_text = " ".join(str(result.get("raw_text") or "").split())
            confidence = float(result.get("confidence") or 0.0)
            frame_size = result.get("frame_size") or []
            roi_size = result.get("roi_size") or []
            frame_text = (
                f"{frame_size[0]}×{frame_size[1]}"
                if len(frame_size) >= 2 else "unknown"
            )
            roi_text = (
                f"{roi_size[0]}×{roi_size[1]}"
                if len(roi_size) >= 2 else "unknown"
            )

            if "could not load rapidocr" in reason.casefold():
                display_text = "BIOME · OCR import error · see tooltip"
            elif "OCR is not installed" in reason:
                display_text = "BIOME · OCR missing · install requirements"
            elif "initialization failed" in reason.casefold():
                display_text = "BIOME · OCR initialization error"
            elif "inference failed" in reason.casefold():
                display_text = "BIOME · OCR inference error"
            elif raw_text:
                display_text = f"BIOME · unread label: {raw_text[:32]}"
            else:
                display_text = "BIOME · no label text detected"

            if hasattr(self, "current_biome_label"):
                if self._biome_tracker.current_biome:
                    display_text = f"BIOME · {self._biome_tracker.current_biome}"
                    current_period = self._time_period_tracker.current_period
                    if current_period:
                        display_text += f" · {current_period}"
                    display_text += " · latest read failed"
                self.current_biome_label.setText(display_text)
                self.current_biome_label.setToolTip(
                    f"Biome OCR diagnostics\n"
                    f"Reason: {reason}\n"
                    f"Raw OCR: {raw_text or 'no text'}\n"
                    f"Confidence: {confidence:.3f}\n"
                    f"Frame: {frame_text}\n"
                    f"OCR crop: {roi_text}\n"
                    + (
                        "Automatic OCR retries paused after this engine error. "
                        "Stop and restart monitoring after fixing dependencies."
                        if self._biome_ocr_error_shown else ""
                    )
                )
            return

        self._last_biome_read_at = time.monotonic()
        transition = self._biome_tracker.observe(biome)
        current = self._biome_tracker.current_biome
        if current and hasattr(self, "current_biome_label"):
            current_period = self._time_period_tracker.current_period
            status = f"BIOME · {current}"
            if current_period:
                status += f" · {current_period}"
            self.current_biome_label.setText(status)
            self.current_biome_label.setToolTip(
                "Recognized from the Roblox HUD biome and separate Day/Night labels. "
                f"OCR text: {result.get('raw_text') or 'unavailable'}"
            )

        # The first confirmed reading is also useful: when Jane starts
        # monitoring mid-biome, report the biome that is already active.
        # Subsequent notifications happen only after a confirmed transition.
        if transition:
            self._handle_confirmed_biome_transition(
                transition["biome"],
                first_observation=transition.get("first_observation", False),
            )

    def _cancel_pending_starfall_alert(self):
        self._starfall_alert_timer.stop()
        self._pending_starfall_alert = False
        self._pending_starfall_first_observation = False

    def _show_biome_tray_notification(self, biome_name, *, first_observation=False):
        if self.tray_icon is None:
            return
        self.tray_icon.showMessage(
            "Biome detected" if first_observation else "New biome detected",
            str(biome_name),
            QSystemTrayIcon.MessageIcon.Information,
            5500,
        )

    def _handle_confirmed_biome_transition(
        self, biome_name, *, first_observation=False
    ):
        name = str(biome_name or "").strip().upper()
        self._cancel_pending_starfall_alert()

        # NORMAL is still tracked for context, but never creates an alert.
        if name == "NORMAL" or name not in BIOME_NAMES:
            return

        # STARFALL can be replaced by SINGULARITY. Wait for the replacement
        # window before sending either the Discord message or tray warning.
        if name == "STARFALL":
            self._pending_starfall_alert = True
            self._pending_starfall_first_observation = bool(first_observation)
            self._starfall_alert_timer.start(15_000)
            return

        self.queue_discord_biome_notification(name)
        self._show_biome_tray_notification(
            name, first_observation=first_observation
        )

    def _send_delayed_starfall_alert(self):
        if not self._pending_starfall_alert:
            return
        first_observation = self._pending_starfall_first_observation
        self._pending_starfall_alert = False
        self._pending_starfall_first_observation = False

        # Any newly confirmed biome transition cancels this alert. This final
        # check also prevents sending Starfall after Singularity has replaced it.
        if self._biome_tracker.current_biome != "STARFALL":
            return

        self.queue_discord_biome_notification("STARFALL")
        self._show_biome_tray_notification(
            "STARFALL", first_observation=first_observation
        )

    def _on_biome_detection_failed(self, generation, message):
        self._biome_detection_worker = None
        self._biome_detection_in_flight = False
        if (
            generation != self._scan_generation
            or not self.monitoring_active
            or self._app_minimized
        ):
            return
        self._biome_ocr_error_shown = True
        if hasattr(self, "current_biome_label"):
            current = self._biome_tracker.current_biome
            prefix = f"BIOME · {current} · " if current else "BIOME · "
            self.current_biome_label.setText(prefix + "detector worker error")
            self.current_biome_label.setToolTip(
                "Biome detector worker failed: " + str(message or "unknown error")
            )

    def show_biome_ocr_preview(self):
        """Open a live preview of exactly what Jane sends into biome OCR."""
        if self._biome_ocr_preview_dialog is None:
            self._biome_ocr_preview_dialog = BiomeOCRPreviewDialog(self)
            self._biome_ocr_preview_dialog.finished.connect(
                self._on_biome_ocr_preview_closed
            )
        self._biome_ocr_preview_dialog.update_result(
            self._last_biome_ocr_result
        )
        self._biome_ocr_preview_dialog.show()
        self._biome_ocr_preview_dialog.raise_()
        self._biome_ocr_preview_dialog.activateWindow()

    def _on_biome_ocr_preview_closed(self, _result):
        """Drop diagnostic image arrays as soon as the optional preview closes."""
        if isinstance(self._last_biome_ocr_result, dict):
            self._last_biome_ocr_result = {
                key: value
                for key, value in self._last_biome_ocr_result.items()
                if key not in ("frame_preview", "ocr_preview", "binary_preview")
            }

    def queue_discord_biome_notification(self, biome_name):
        """Queue a webhook for a non-NORMAL confirmed biome."""
        name = str(biome_name or "").strip().upper()
        if name == "NORMAL" or name not in BIOME_NAMES:
            return

        biome_enabled = (
            hasattr(self, "biome_notifications_checkbox")
            and self.biome_notifications_checkbox.isChecked()
        )
        # Backward compatibility: users who already enabled Jane's Discord
        # notifications for auras are opted in to biome alerts on that same
        # saved webhook. The dedicated biome toggle can enable them separately.
        aura_notifications_enabled = (
            hasattr(self, "discord_notifications_checkbox")
            and self.discord_notifications_checkbox.isChecked()
        )
        if not (biome_enabled or aura_notifications_enabled):
            return
        webhook_url = self._discord_webhook_url
        if not webhook_url:
            if hasattr(self, "discord_webhook_status_label"):
                self.discord_webhook_status_label.setText(
                    "Biome notifications are enabled, but no webhook URL is saved."
                )
            return
        mention = ""
        if name not in EVENT_BIOMES:
            mention_key = (
                "discord/biome_mentions/"
                + name.casefold().replace(" ", "_")
            )
            mention = self.user_settings.value(mention_key, "", type=str).strip()
        private_server_url = self.user_settings.value(
            "discord/private_server_url", "", type=str
        ).strip()
        auto_current_server = (
            hasattr(self, "auto_current_server_link_checkbox")
            and self.auto_current_server_link_checkbox.isChecked()
        )
        current_server_url = (
            build_current_server_join_url(self._current_roblox_server)
            if auto_current_server and self._current_roblox_server
            else ""
        )
        self._start_discord_background_task(
            "biome",
            lambda: send_biome_notification(
                webhook_url,
                name,
                mention=mention,
                private_server_url=private_server_url,
                current_server_url=current_server_url,
            ),
        )

    def scan_for_roll_button(self):
        """Compare the fixed center against a rolling pre-star gameplay baseline."""
        if (
            not self.monitoring_active or self._roll_scan_worker is not None
            or self._aura_reveal_pending or self._virtual_fatal_error_pending
            or self._virtual_fatal_error_buffering or self._matrix_overdrive_pending
        ):
            return
        window_handle = self.roblox_window_handle
        window_title = "Roblox"
        if not window_handle or not window_is_valid(window_handle):
            window_handle, window_title = find_roblox_window()
            self.roblox_window_handle = window_handle
        if window_handle is None:
            self.aura_result_label.setText(
                "Live scan: Roblox game window not found. Keep the game open."
            )
            self._roll_match_hits = 0
            self._roll_match_misses = 0
            self._roll_button_visible = False
            self._roll_button_was_seen = False
            self._last_roll_ui_frame = None
            self._star_scan_baseline_frame = None
            self._star_scan_baseline_frozen_at = None
            self._roll_last_match_signature = None
            self._roll_last_match_scale = None
            self._roll_last_match_result = (False, 0.0)
            self.set_monitor_status("Waiting for the Roblox window…")
            return

        buffered_records = [
            record for record in self._star_scan_frame_buffer
            if record["sequence"] > self._last_star_scan_processed_sequence
        ]
        if not buffered_records:
            self.capture_star_scan_frame()
            buffered_records = [
                record for record in self._star_scan_frame_buffer
                if record["sequence"] > self._last_star_scan_processed_sequence
            ]
        if not buffered_records:
            self.aura_result_label.setText("Live scan: waiting for a fresh Roblox frame.")
            return

        screenshot = buffered_records[-1]["gray"]
        scale = buffered_records[-1]["display_scale"]
        signature = cv2.resize(
            screenshot,
            (160, 90),
            interpolation=cv2.INTER_AREA,
        )
        previous_signature = self._roll_last_match_signature
        previous_scale = self._roll_last_match_scale
        reuse_match = (
            isinstance(previous_signature, np.ndarray)
            and previous_signature.shape == signature.shape
            and previous_scale is not None
            and abs(float(previous_scale) - float(scale)) < 0.0001
        )
        if reuse_match:
            difference = cv2.absdiff(signature, previous_signature)
            changed_ratio = float(np.count_nonzero(difference > 4)) / float(
                max(1, difference.size)
            )
            reuse_match = changed_ratio <= 0.0005
        cached_match, cached_confidence = self._roll_last_match_result
        template = self.roll_template
        generation = self._scan_generation
        # Captured frames are immutable after insertion into the buffer.
        # Keep a reference to the last stable star-free screen instead of
        # copying a full screenshot on every scan.
        baseline_reference = (
            self._star_scan_baseline_frame
            if isinstance(self._star_scan_baseline_frame, np.ndarray) else None
        )
        self._last_star_scan_processed_sequence = buffered_records[-1]["sequence"]

        def frame_rgb_for_analysis(record):
            return _star_scan_record_rgb(record)

        def inspect_roll_ui():
            if reuse_match:
                matched, confidence = cached_match, cached_confidence
            else:
                matched, confidence = find_roll_button_match(
                    screenshot, template, display_scale=scale
                )
            center_hits = []
            center_candidate_seen = False
            baseline_transition_seen = False
            cutscene_obscured_seen = False
            baseline_hold_started_at = None
            # Do not require a recognized Roll button. Compare every buffered
            # frame with the last stable, star-free gameplay reference. This
            # also catches a star that appears a little after the first fade.
            for index, record in enumerate(buffered_records):
                # The obscuration gate works on the already-retained grayscale
                # frame. Run it first so ordinary gameplay frames never incur
                # a full-resolution BGRA->RGB conversion or center-color scan.
                obscuration = detect_cutscene_obscuration(record["gray"])
                # A color patch alone is never enough: the reveal must also
                # hide the surrounding gameplay and HUD in this same frame.
                if not obscuration.get("detected"):
                    continue

                cutscene_obscured_seen = True
                record_rgb = frame_rgb_for_analysis(record)
                if not isinstance(record_rgb, np.ndarray) or record_rgb.size == 0:
                    continue
                center_color = detect_center_star_color(record_rgb)
                if center_color.get("detected"):
                    center_candidate_seen = True
                    if baseline_hold_started_at is None:
                        baseline_hold_started_at = float(
                            record.get("captured_at") or time.monotonic()
                        )

                if baseline_reference is None:
                    continue
                transition = detect_reveal_transition(
                    baseline_reference, record["gray"]
                )
                if not transition.get("detected"):
                    continue

                baseline_transition_seen = True
                if baseline_hold_started_at is None:
                    baseline_hold_started_at = float(
                        record.get("captured_at") or time.monotonic()
                    )
                if center_color.get("detected"):
                    center_hits.append({
                        "index": index,
                        "captured_at": record["captured_at"],
                        "color": center_color,
                        "transition": transition,
                        "obscuration": obscuration,
                    })

            star_capture_frames = []
            star_capture_started_at = None
            if center_hits:
                first_index = center_hits[0]["index"]
                strongest = max(
                    center_hits,
                    key=lambda item: (
                        float(item["color"].get("coverage") or 0.0)
                        + float(item["color"].get("contrast") or 0.0) / 255.0
                    ),
                )
                color = strongest["color"]
                star_cutscene = {
                    "detected": True,
                    "reason": "Centered star color found after a scene transition",
                    "trigger_mode": "center_color",
                    "template": "center color",
                    "template_score": float(color.get("coverage") or 0.0),
                    "dark_ratio": 0.0,
                    "shape_similarity": 0.0,
                    "box": None,
                    "center_box": color.get("box"),
                    "center_rgb": color.get("rgb"),
                    "center_hsv": color.get("hsv"),
                    "center_coverage": color.get("coverage"),
                    "center_contrast": color.get("contrast"),
                    "transition": strongest["transition"],
                    "batch_hits": len(center_hits),
                }
                star_capture_started_at = center_hits[0]["captured_at"]
                star_capture_frames = [
                    {
                        "captured_at": record["captured_at"],
                        "color": frame_rgb_for_analysis(record),
                    }
                    for record in buffered_records[first_index:]
                ]
                star_capture_frames = [
                    item for item in star_capture_frames
                    if isinstance(item.get("color"), np.ndarray)
                    and item["color"].size
                ]
            else:
                star_cutscene = {
                    "detected": False,
                    "reason": (
                        "Building the initial gameplay reference"
                        if baseline_reference is None
                        else "Gameplay background/UI still visible; waiting for an obscured reveal backdrop"
                    ),
                    "template_score": 0.0,
                    "shape_similarity": 0.0,
                    "dark_ratio": 0.0,
                    "background_edge_ratio": 0.0,
                    "box": None,
                    "trigger_mode": "center_color",
                }

            return {
                "generation": generation,
                "window_title": window_title,
                "screenshot": screenshot,
                "matched": matched,
                "confidence": confidence,
                "match_signature": signature,
                "match_scale": scale,
                "star_cutscene": star_cutscene,
                "star_capture_frames": star_capture_frames,
                "star_capture_started_at": star_capture_started_at,
                "center_candidate_seen": center_candidate_seen,
                "baseline_transition_seen": baseline_transition_seen,
                "cutscene_obscured_seen": cutscene_obscured_seen,
                "baseline_hold_started_at": baseline_hold_started_at,
                "baseline_candidate": (
                    screenshot if not cutscene_obscured_seen else None
                ),
            }

        worker = FunctionWorker(inspect_roll_ui)
        self._roll_scan_worker = worker
        worker.signals.finished.connect(self.on_roll_scan_finished)
        worker.signals.failed.connect(self.on_roll_scan_failed)
        self.thread_pool.start(worker)

    def on_roll_scan_finished(self, result):
        self._roll_scan_worker = None
        if (
            not self.monitoring_active
            or result.get("generation") != self._scan_generation
        ):
            return

        screenshot = result["screenshot"]
        matched = bool(result["matched"])
        confidence = float(result["confidence"])
        signature = result.get("match_signature")
        if isinstance(signature, np.ndarray):
            self._roll_last_match_signature = signature
        self._roll_last_match_scale = float(result.get("match_scale") or 0.0)
        self._roll_last_match_result = (matched, confidence)
        window_title = result.get("window_title") or "Roblox"
        star = result.get("star_cutscene") or {}

        # Freeze the reference across a real scene transition. If no centered
        # star appears during the hold window, rebase on the new stable screen
        # so later unrelated scene changes cannot compare against stale frames.
        # A qualifying obscured reveal backdrop must also freeze the old
        # gameplay reference while its first frame settles. The separate
        # transition metric remains a stricter requirement for star hits.
        transition_seen = bool(result.get("cutscene_obscured_seen"))
        center_candidate_seen = bool(
            result.get("center_candidate_seen")
            and result.get("cutscene_obscured_seen")
        )
        if (
            (transition_seen or center_candidate_seen)
            and self._star_scan_baseline_frozen_at is None
        ):
            self._star_scan_baseline_frozen_at = float(
                result.get("baseline_hold_started_at") or time.monotonic()
            )
        should_refresh_baseline = (
            self._star_scan_baseline_frame is None
            or should_refresh_star_scan_baseline(
                transition_seen=transition_seen,
                center_candidate_seen=center_candidate_seen,
                hold_started_at=self._star_scan_baseline_frozen_at,
                now=time.monotonic(),
            )
        )
        if should_refresh_baseline:
            baseline_candidate = result.get("baseline_candidate")
            self._star_scan_baseline_frame = (
                baseline_candidate
                if isinstance(baseline_candidate, np.ndarray)
                else screenshot
            )
            self._star_scan_baseline_frozen_at = None

        # A first star-shaped candidate can also start the phased search when
        # the Roll button was never visible in this capture session.
        if star.get("box") is not None and self._star_search_phase_started_at is None:
            self._star_search_phase_started_at = time.monotonic()
        if star.get("detected") and star.get("box") is not None:
            self._last_star_cutscene_box = tuple(star["box"])

        # The star silhouette + backdrop checks are already strong evidence.
        # Start immediately on a high-confidence match so short reveal openings
        # are not missed while waiting for a second scan; keep two-hit confirmation
        # for weaker (but still valid) matches.
        if star.get("detected"):
            self._star_cutscene_streak += 1
            self._star_cutscene_misses = 0
            score = float(star.get("template_score") or 0.0)
            shape = float(star.get("shape_similarity") or 0.0)
            strong_single_frame = False
            buffered_confirmation = (
                star.get("trigger_mode") == "center_color"
                and int(star.get("batch_hits") or 0) >= 2
            )
            if (
                (self._star_cutscene_streak >= 2 or strong_single_frame or buffered_confirmation)
                and not self._star_cutscene_latched
                and not self._aura_reveal_pending
            ):
                self._star_cutscene_latched = True
                self._star_cutscene_streak = 0
                self._roll_button_was_seen = False
                self._last_roll_ui_frame = None
                self._star_scan_baseline_frame = None
                self._star_scan_baseline_frozen_at = None
                score = round(float(star.get("template_score") or 0.0) * 100)
                dark = round(float(star.get("dark_ratio") or 0.0) * 100)
                box = star.get("box")
                box_text = (
                    " · box " + ", ".join(str(int(value)) for value in box)
                    if box is not None else ""
                )
                center_rgb = star.get("center_rgb") or []
                center_hsv = star.get("center_hsv") or []
                color_text = (
                    "RGB " + ", ".join(str(int(value)) for value in center_rgb)
                    if len(center_rgb) >= 3 else "color sample unavailable"
                )
                hsv_text = (
                    "HSV " + ", ".join(str(int(value)) for value in center_hsv)
                    if len(center_hsv) >= 3 else "HSV unavailable"
                )
                contrast = round(float(star.get("center_contrast") or 0.0))
                coverage = round(float(star.get("center_coverage") or 0.0) * 100)
                self.set_star_detection_status(
                    f"STAR DETECTED · center color · {color_text} · "
                    f"coverage {coverage}% · contrast {contrast}"
                )
                self.aura_result_label.setText(
                    "Centered reveal star detected · "
                    f"{color_text} · {hsv_text} · checking aura color across frames"
                )
                self.set_monitor_status(
                    "Reveal cutscene detected · sampling star/RGB frames"
                )
                # Keep the detected frame and all newer pre-roll frames. The
                # opening white star can vanish before the worker returns.
                pre_roll = list(result.get("star_capture_frames") or [])
                latest_buffered = [
                    record for record in self._star_scan_frame_buffer
                    if record["sequence"] > self._last_star_scan_processed_sequence
                ]
                pre_roll.extend(
                    {
                        "captured_at": record["captured_at"],
                        "color": _star_scan_record_rgb(record),
                    }
                    for record in latest_buffered
                )
                pre_roll = [
                    item for item in pre_roll
                    if isinstance(item.get("color"), np.ndarray)
                    and item["color"].size
                ]
                self.begin_aura_reveal_capture(
                    pre_roll_frames=pre_roll,
                    reveal_started_at=result.get("star_capture_started_at"),
                )
                return
        else:
            self._star_cutscene_streak = 0
            self._star_cutscene_misses += 1
            # Rearm only after the star has been absent for several scans.
            if self._star_cutscene_misses >= 5:
                self._star_cutscene_latched = False
                self._last_star_cutscene_box = None
                self._star_search_phase_started_at = None

        # Roll-button detection remains useful as status/context only. It is
        # deliberately not a prerequisite and never starts reveal sampling.
        if matched:
            self._star_search_phase_started_at = None
            self._last_star_cutscene_box = None
            self._roll_match_hits += 1
            self._roll_match_misses = 0
            self._last_roll_ui_frame = screenshot
            if not self._roll_button_visible and self._roll_match_hits >= 2:
                self._roll_button_visible = True
                self._roll_button_was_seen = True
                self.set_monitor_status(
                    f"Roll UI visible · {round(confidence * 100)}% match"
                )
                self.aura_result_label.setText(
                    f"Monitoring Roblox · Roll button visible · {round(confidence * 100)}% template match"
                )
                self.notify_roll_button_detected()
            elif self._aura_reveal_pending:
                self.set_monitor_status("Reveal capture · waiting for result")
            else:
                self.set_monitor_status(
                    f"Waiting for star cutscene · Roll UI visible · {round(confidence * 100)}%"
                )
            return

        self._roll_match_hits = 0
        self._roll_match_misses += 1
        if self._roll_button_visible and self._star_search_phase_started_at is None:
            # The Roll UI disappearing is the first timing cue: widen the star
            # size search briefly, restore the normal range, then widen it again
            # after the star has had time to approach the camera.
            self._star_search_phase_started_at = time.monotonic()
        self._roll_button_visible = False
        if self._aura_reveal_pending:
            self.set_monitor_status("Reveal cutscene detected · sampling aura")
            return

        star_reason = star.get("reason", "waiting for the center star color")
        self.set_monitor_status(f"Waiting for center star color · {star_reason}")
        self.aura_result_label.setText(
            "Center-color scan: " + star_reason + ". Jane compares the exact "
            "center against the stable gameplay reference; Roll-button detection "
            "is only additional context."
        )

    def on_roll_scan_failed(self, message):
        self._roll_scan_worker = None
        if self.monitoring_active:
            self.set_monitor_status(f"Roll scan failed · {message}")

    def _set_aura_library_status(self, message):
        for label_name in (
            "aura_library_status_label",
            "overview_aura_library_status_label",
        ):
            label = getattr(self, label_name, None)
            if label is not None:
                label.setText(message)

    def load_aura_library_async(self):
        if self._aura_library_loading:
            return
        self._aura_library_loading = True
        self._set_aura_library_status("Loading local aura references…")
        worker = FunctionWorker(
            lambda: AuraReferenceLibrary(BASE_DIR / "assets" / "aura_library")
        )
        self._aura_library_worker = worker
        worker.signals.finished.connect(self.on_aura_library_loaded)
        worker.signals.failed.connect(self.on_aura_library_load_failed)
        self.thread_pool.start(worker)

    def on_aura_library_loaded(self, library):
        self._aura_library_loading = False
        self.aura_library = library
        if library.ready:
            message = (
                f"Local aura library ready · {len(library.auras)} auras · "
                f"{library.reference_count} images"
            )
        else:
            message = (
                "Local aura library is empty · add a star image or import "
                "a local video in Settings"
            )
        if self._cutscene_import_summary:
            message = f"{message} · {self._cutscene_import_summary}"
            self._cutscene_import_summary = ""
        if self._custom_aura_summary:
            message = f"{message} · {self._custom_aura_summary}"
            self._custom_aura_summary = ""
        self._set_aura_library_status(message)

    def on_aura_library_load_failed(self, message):
        self._aura_library_loading = False
        self._set_aura_library_status(f"Could not load aura library: {message}")

    def add_custom_aura_reference(self):
        """Collect temporary aura data without changing recognition references."""
        dialog = QDialog(self)
        dialog.setWindowTitle("Collect aura data")
        dialog.setMinimumWidth(560)
        layout = QVBoxLayout(dialog)
        layout.setSpacing(12)

        intro = QLabel(
            "Add the star crop and a full reveal screenshot, plus the aura's "
            "known details. This is stored in a separate collection folder and "
            "does not affect Jane's recognition until you deliberately import it."
        )
        intro.setObjectName("Muted")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        form = QFormLayout()
        form.setSpacing(9)
        name_input = QLineEdit()
        name_input.setPlaceholderText("Aura name")
        rarity_input = QLineEdit()
        rarity_input.setPlaceholderText("e.g. 45000000 or 1 in 45,000,000")

        star_path_input = QLineEdit()
        star_path_input.setReadOnly(True)
        star_path_input.setPlaceholderText("Choose the cropped star image…")
        context_path_input = QLineEdit()
        context_path_input.setReadOnly(True)
        context_path_input.setPlaceholderText("Choose the full reveal screenshot…")

        def add_image_picker(path_input, title):
            row = QHBoxLayout()
            row.addWidget(path_input, 1)
            browse = QPushButton("Browse…")
            browse.clicked.connect(
                lambda: self._choose_aura_collection_image(path_input, title)
            )
            row.addWidget(browse)
            return row

        form.addRow("Aura name", name_input)
        form.addRow("Base rarity", rarity_input)
        form.addRow(
            "Star crop",
            add_image_picker(star_path_input, "Choose the aura star crop"),
        )
        form.addRow(
            "Full context",
            add_image_picker(context_path_input, "Choose the full reveal screenshot"),
        )

        native_biomes_input = QListWidget()
        native_biomes_input.setMinimumHeight(112)
        native_biomes_input.setMaximumHeight(156)
        native_biomes_input.setToolTip(
            "Select every biome where this aura can be obtained. "
            "Leave all unchecked when it is not biome-specific."
        )
        for biome_name in BIOME_NAMES:
            item = QListWidgetItem(biome_name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            native_biomes_input.addItem(item)
        form.addRow("Native biomes (select all that apply)", native_biomes_input)

        period_row = QHBoxLayout()
        day_period_input = QCheckBox("☀ Day")
        night_period_input = QCheckBox("☾ Night")
        day_period_input.setToolTip("Aura can be obtained during in-game daytime.")
        night_period_input.setToolTip("Aura can be obtained during in-game nighttime.")
        period_row.addWidget(day_period_input)
        period_row.addWidget(night_period_input)
        period_row.addStretch(1)
        form.addRow("Available time (select all that apply)", period_row)

        exclusive_input = QComboBox()
        exclusive_input.addItem("Unknown / not checked", None)
        exclusive_input.addItem("Yes — biome-exclusive", True)
        exclusive_input.addItem("No — not exclusive", False)
        form.addRow("Biome-exclusive", exclusive_input)

        notes_input = QLineEdit()
        notes_input.setPlaceholderText(
            "Optional: roll context, breakthrough, source, other details…"
        )
        form.addRow("Notes", notes_input)
        layout.addLayout(form)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel_button = QPushButton("Cancel")
        save_button = QPushButton("Save collected data")
        save_button.setObjectName("PrimaryButton")
        cancel_button.clicked.connect(dialog.reject)
        save_button.clicked.connect(dialog.accept)
        buttons.addWidget(cancel_button)
        buttons.addWidget(save_button)
        layout.addLayout(buttons)

        if dialog.exec() != QDialog.DialogCode.Accepted:
            return

        aura_name = name_input.text().strip()
        star_path = star_path_input.text().strip()
        context_path = context_path_input.text().strip()
        rarity_text = rarity_input.text().strip()
        if not aura_name or not rarity_text or not star_path or not context_path:
            QMessageBox.warning(
                self,
                "Missing aura data",
                "Enter the aura name and rarity, and choose both the star crop "
                "and full-context screenshot.",
            )
            return

        selected_native_biomes = [
            native_biomes_input.item(index).text()
            for index in range(native_biomes_input.count())
            if native_biomes_input.item(index).checkState()
            == Qt.CheckState.Checked
        ]
        selected_native_periods = [
            period
            for period, checkbox in (
                ("DAY", day_period_input),
                ("NIGHT", night_period_input),
            )
            if checkbox.isChecked()
        ]
        try:
            result = save_aura_data_record(
                star_path,
                context_path,
                aura_name,
                rarity_text,
                BASE_DIR / "assets" / "aura_data_collection",
                native_biomes=selected_native_biomes,
                native_periods=selected_native_periods,
                biome_exclusive=exclusive_input.currentData(),
                notes=notes_input.text(),
            )
        except (OSError, RuntimeError, ValueError) as exc:
            QMessageBox.warning(self, "Could not save aura data", str(exc))
            return

        self._set_aura_library_status(
            f"Collected {result['name']} · 1 in {result['rarity']:,} "
            f"· star + full context saved · {result['record_count']} records. "
            "Stored separately; recognition references were not changed."
        )

    def manage_collected_aura_data(self):
        """Browse the temporary aura dataset and delete selected records."""
        collection_dir = BASE_DIR / "assets" / "aura_data_collection"
        try:
            records = list_collected_aura_records(collection_dir)
        except (OSError, RuntimeError, ValueError) as exc:
            QMessageBox.warning(
                self,
                "Could not read aura data",
                f"Jane could not open the collected aura dataset.\n\n{exc}",
            )
            return

        dialog = QDialog(self)
        dialog.setWindowTitle("Manage collected aura data")
        dialog.setMinimumSize(760, 500)
        layout = QVBoxLayout(dialog)
        layout.setSpacing(12)

        intro = QLabel(
            "These are the entries in Jane's separate temporary aura dataset. "
            "Deleting an entry does not change the active recognition library."
        )
        intro.setObjectName("Muted")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        content_row = QHBoxLayout()
        content_row.setSpacing(14)
        aura_list = QListWidget()
        aura_list.setMinimumWidth(240)
        aura_list.setMaximumWidth(300)
        content_row.addWidget(aura_list)

        detail_panel = QVBoxLayout()
        detail_panel.setSpacing(9)
        detail_title = QLabel("Select an aura")
        detail_title.setObjectName("CardTitle")
        detail_title.setTextFormat(Qt.TextFormat.PlainText)
        detail_title.setWordWrap(True)
        detail_panel.addWidget(detail_title)

        detail_text = QLabel("Choose an entry on the left to inspect its data.")
        detail_text.setObjectName("Muted")
        detail_text.setTextFormat(Qt.TextFormat.PlainText)
        detail_text.setWordWrap(True)
        detail_text.setAlignment(Qt.AlignmentFlag.AlignTop)
        detail_panel.addWidget(detail_text)

        preview_row = QHBoxLayout()
        preview_row.setSpacing(10)
        star_preview = QLabel("Star crop\nnot available")
        context_preview = QLabel("Full context\nnot available")
        for preview in (star_preview, context_preview):
            preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
            preview.setMinimumSize(170, 135)
            preview.setMaximumSize(220, 170)
            preview.setObjectName("AuraSessionPreview")
            preview.setWordWrap(True)
        preview_row.addWidget(star_preview, 1)
        preview_row.addWidget(context_preview, 1)
        detail_panel.addLayout(preview_row)
        detail_panel.addStretch(1)
        content_row.addLayout(detail_panel, 1)
        layout.addLayout(content_row, 1)

        footer = QHBoxLayout()
        count_label = QLabel()
        count_label.setObjectName("SmallMuted")
        footer.addWidget(count_label, 1)

        delete_button = QPushButton("Delete selected")
        delete_button.setObjectName("SecondaryButton")
        delete_button.setMinimumHeight(38)
        delete_button.setEnabled(False)
        close_button = QPushButton("Close")
        close_button.setMinimumHeight(38)
        footer.addWidget(delete_button)
        footer.addWidget(close_button)
        layout.addLayout(footer)

        record_by_slug = {}

        def show_preview(label, image_path, fallback):
            label.clear()
            if image_path is None or not image_path.is_file():
                label.setText(fallback + "\nimage missing")
                return
            pixmap = QPixmap(str(image_path))
            if pixmap.isNull():
                label.setText(fallback + "\npreview unavailable")
                return
            label.setPixmap(
                pixmap.scaled(
                    QSize(210, 150),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )

        def refresh_list(selected_slug=None):
            nonlocal records
            try:
                records = list_collected_aura_records(collection_dir)
            except (OSError, RuntimeError, ValueError) as exc:
                QMessageBox.warning(
                    dialog,
                    "Could not refresh aura data",
                    str(exc),
                )
                return
            record_by_slug.clear()
            aura_list.clear()
            for record in records:
                slug = str(record.get("slug") or "")
                name = str(record.get("name") or slug or "Unknown aura")
                rarity = record.get("rarity")
                try:
                    rarity_text = f"1 in {int(rarity):,}" if rarity else "Rarity unknown"
                except (TypeError, ValueError, OverflowError):
                    rarity_text = "Rarity unknown"
                item = QListWidgetItem(f"{name} · {rarity_text}")
                item.setData(Qt.ItemDataRole.UserRole, slug)
                item.setToolTip(name)
                aura_list.addItem(item)
                record_by_slug[slug.casefold()] = record
                if selected_slug and slug.casefold() == selected_slug.casefold():
                    aura_list.setCurrentItem(item)

            count_label.setText(
                f"{len(records)} aura record(s) in the temporary dataset"
            )
            if records and aura_list.currentItem() is None:
                aura_list.setCurrentRow(0)
            elif not records:
                detail_title.setText("No collected auras")
                detail_text.setText(
                    "The dataset is empty. Use “Collect aura data” to add an entry."
                )
                star_preview.setText("Star crop\nnot available")
                context_preview.setText("Full context\nnot available")
                delete_button.setEnabled(False)

        def update_details(item):
            if item is None:
                delete_button.setEnabled(False)
                return
            slug = str(item.data(Qt.ItemDataRole.UserRole) or "")
            record = record_by_slug.get(slug.casefold())
            if not record:
                delete_button.setEnabled(False)
                return

            name = str(record.get("name") or slug or "Unknown aura")
            rarity = record.get("rarity")
            try:
                rarity_text = f"1 in {int(rarity):,}" if rarity else "Unknown"
            except (TypeError, ValueError, OverflowError):
                rarity_text = "Unknown"
            biomes = record.get("native_biomes")
            if biomes is None:
                biomes = [record.get("native_biome")] if record.get("native_biome") else []
            biome_text = ", ".join(str(value) for value in biomes) or "Not specified"
            periods = record.get("native_periods") or []
            period_text = " / ".join(str(value).title() for value in periods) or "Not specified"
            exclusive = record.get("biome_exclusive")
            exclusive_text = (
                "Yes" if exclusive is True
                else "No" if exclusive is False
                else "Unknown / not checked"
            )
            notes = str(record.get("notes") or "").strip() or "None"
            detail_title.setText(name)
            detail_text.setText(
                f"Rarity: {rarity_text}\n"
                f"Native biomes: {biome_text}\n"
                f"Available time: {period_text}\n"
                f"Biome-exclusive: {exclusive_text}\n"
                f"Notes: {notes}\n"
                f"Star image: {record.get('star_image') or 'missing'}\n"
                f"Context image: {record.get('full_context_image') or 'missing'}"
            )
            show_preview(star_preview, record.get("star_path"), "Star crop")
            show_preview(context_preview, record.get("context_path"), "Full context")
            delete_button.setEnabled(True)

        def delete_selected():
            item = aura_list.currentItem()
            if item is None:
                return
            slug = str(item.data(Qt.ItemDataRole.UserRole) or "")
            record = record_by_slug.get(slug.casefold())
            if not record:
                return
            name = str(record.get("name") or slug)
            answer = QMessageBox.question(
                dialog,
                "Delete collected aura data?",
                f"Delete the collected data for “{name}”?\n\n"
                "Its saved images will also be removed when no other entry "
                "references them. This cannot be undone.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
            try:
                result = delete_collected_aura_record(collection_dir, slug)
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                QMessageBox.warning(
                    dialog,
                    "Could not delete aura data",
                    str(exc),
                )
                refresh_list(slug)
                return
            self._set_aura_library_status(
                f"Deleted collected data for {result['name']} · "
                f"{result['record_count']} record(s) remaining."
            )
            refresh_list()

        aura_list.currentItemChanged.connect(
            lambda current, _previous: update_details(current)
        )
        delete_button.clicked.connect(delete_selected)
        close_button.clicked.connect(dialog.accept)

        refresh_list()
        dialog.exec()

    def export_collected_aura_data(self):
        """Export the temporary aura catalog and its referenced images as ZIP."""
        downloads = Path.home() / "Downloads"
        initial_directory = downloads if downloads.is_dir() else Path.home()
        suggested_path = initial_directory / "jane_aura_data_collection.zip"
        archive_path, _selected_filter = QFileDialog.getSaveFileName(
            self,
            "Export collected aura data",
            str(suggested_path),
            "ZIP archives (*.zip)",
        )
        if not archive_path:
            return

        destination = Path(archive_path).expanduser()
        if destination.suffix.casefold() != ".zip":
            destination = destination.with_suffix(".zip")

        collection_dir = BASE_DIR / "assets" / "aura_data_collection"
        try:
            result = export_aura_data_collection(
                collection_dir,
                destination,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            QMessageBox.warning(
                self,
                "Aura data export failed",
                f"Could not export the collected aura data.\n\n{exc}",
            )
            return

        message = (
            f"Exported {result['record_count']} aura records and "
            f"{result['image_count']} referenced images to:\\n"
            f"{result['archive_path']}"
        )
        self._set_aura_library_status(message.replace("\\n", "\n"))
        QMessageBox.information(
            self,
            "Aura data exported",
            message.replace("\\n", "\n"),
        )

    def _choose_aura_collection_image(self, path_input, title):
        image_path, _selected_filter = QFileDialog.getOpenFileName(
            self,
            title,
            str(
                Path.home() / "Pictures"
                if (Path.home() / "Pictures").is_dir()
                else Path.home()
            ),
            "Images (*.png *.jpg *.jpeg *.webp *.bmp);;All files (*)",
        )
        if image_path:
            path_input.setText(image_path)

    def start_cutscene_import(self):
        """Let the user import local cutscene videos as visual references."""
        if self.cutscene_import_process is not None and (
            self.cutscene_import_process.state()
            != QProcess.ProcessState.NotRunning
        ):
            self._set_aura_library_status("Cutscene import is already running…")
            return

        video_paths, _selected_filter = QFileDialog.getOpenFileNames(
            self,
            "Select local cutscene videos or a ZIP archive",
            str(
                Path.home() / "Downloads"
                if (Path.home() / "Downloads").is_dir()
                else Path.home()
            ),
            (
                "Video files (*.mp4 *.webm *.mkv *.avi *.mov);;"
                "ZIP archives (*.zip);;"
                "All files (*)"
            ),
        )
        if not video_paths:
            return

        script_path = BASE_DIR / "tools" / "import_cutscene_videos.py"
        if not script_path.exists():
            self._set_aura_library_status("Cutscene import tool was not found.")
            return

        process = QProcess(self)
        self.cutscene_import_process = process
        process.setWorkingDirectory(str(BASE_DIR))
        process.readyReadStandardOutput.connect(self.on_cutscene_import_output)
        process.readyReadStandardError.connect(self.on_cutscene_import_error_output)
        process.finished.connect(self.on_cutscene_import_finished)
        process.errorOccurred.connect(self.on_cutscene_import_process_error)
        self._set_aura_library_status(
            f"Importing {len(video_paths)} cutscene video(s)…"
        )
        process.start(
            sys.executable,
            ["-u", str(script_path), *video_paths],
        )

    def on_cutscene_import_output(self):
        if self.cutscene_import_process is None:
            return
        output = bytes(
            self.cutscene_import_process.readAllStandardOutput()
        ).decode("utf-8", errors="replace").strip()
        if output:
            self._cutscene_import_summary = output.splitlines()[-1][:180]
            self._set_aura_library_status(self._cutscene_import_summary)

    def on_cutscene_import_error_output(self):
        if self.cutscene_import_process is None:
            return
        output = bytes(
            self.cutscene_import_process.readAllStandardError()
        ).decode("utf-8", errors="replace").strip()
        if output:
            self._cutscene_import_summary = output.splitlines()[-1][:180]
            self._set_aura_library_status(self._cutscene_import_summary)

    def on_cutscene_import_process_error(self, error):
        process = self.cutscene_import_process
        detail = process.errorString() if process is not None else str(error)
        self._set_aura_library_status(
            f"Cutscene import could not start: {detail}"
        )

    def on_cutscene_import_finished(self, exit_code, exit_status):
        # Drain any final output before dropping the process reference.
        self.on_cutscene_import_output()
        summary = self._cutscene_import_summary
        self.cutscene_import_process = None
        if exit_code != 0:
            self._set_aura_library_status(
                summary or "Cutscene import could not produce reference images."
            )
            return
        self._set_aura_library_status(
            "Cutscene import finished · reloading local aura references…"
        )
        self.load_aura_library_async()

    def begin_aura_reveal_capture(
        self,
        pre_roll_frames=None,
        reveal_started_at=None,
    ):
        if self._aura_reveal_pending:
            return
        self._aura_reveal_pending = True
        last_biome_read = self._last_biome_read_at
        biome_read_is_fresh = (
            isinstance(last_biome_read, (int, float))
            and time.monotonic() - float(last_biome_read) <= 4.5
        )
        self._aura_reveal_biome = (
            self._biome_tracker.current_biome
            if (
                self._biome_tracker is not None
                and biome_read_is_fresh
                and not self._biome_tracker.pending_biome
            )
            else None
        )
        last_period_read = self._last_time_period_read_at
        period_read_is_fresh = (
            isinstance(last_period_read, (int, float))
            and time.monotonic() - float(last_period_read) <= 4.5
        )
        self._aura_reveal_time_period = (
            self._time_period_tracker.current_period
            if (
                self._time_period_tracker is not None
                and period_read_is_fresh
                and not self._time_period_tracker.pending_period
            )
            else None
        )
        pre_roll_frames = list(pre_roll_frames or [])
        self._aura_reveal_frames = [
            item["color"]
            for item in pre_roll_frames
            if isinstance(item, dict)
            and isinstance(item.get("color"), np.ndarray)
            and item["color"].size
        ]
        self._aura_reveal_attempts = 0
        self._virtual_fatal_error_buffering = False
        self._virtual_fatal_error_buffer_deadline = 0.0
        self._virtual_fatal_error_initial_frames = []
        self._virtual_fatal_error_frames = []
        self._virtual_fatal_error_reference = None
        self._chromatic_verification_pending = False
        self._chromatic_virtual_diagnostics = None
        self._star_scan_frame_buffer.clear()
        self._aura_reveal_started_at = (
            float(reveal_started_at)
            if isinstance(reveal_started_at, (int, float))
            else time.monotonic()
        )
        self._aura_reveal_frame_times = [
            max(0.0, float(item.get("captured_at", self._aura_reveal_started_at))
                - self._aura_reveal_started_at)
            for item in pre_roll_frames
            if isinstance(item, dict)
            and isinstance(item.get("color"), np.ndarray)
            and item["color"].size
        ]
        self.clear_detection_debug()
        for frame_index, frame in enumerate(self._aura_reveal_frames):
            elapsed = (
                self._aura_reveal_frame_times[frame_index]
                if frame_index < len(self._aura_reveal_frame_times)
                else 0.0
            )
            self.record_detection_debug_frame(
                frame, frame_index, elapsed, "pre-roll"
            )
        self.set_detection_debug_status(
            "Reveal started · recording the same frames sent to recognition."
        )
        # VFE has short ~100ms color pulses; sample fast enough not to alias them.
        self.aura_capture_timer.setInterval(
            self._virtual_fatal_error_capture_interval_ms
        )
        self.aura_capture_timer.start()
        self.set_monitor_status("Reveal screen detected · reading aura")
        self.aura_result_label.setText(
            "Reveal screen detected · sampling frames for a local aura match…"
        )

    def capture_aura_reveal_frame(self):
        """Collect reveal frames or the delayed Matrix: Overdrive verification."""
        if self._virtual_fatal_error_pending:
            self.capture_virtual_fatal_error_frame()
            return
        if self._matrix_overdrive_pending:
            self.capture_matrix_overdrive_frame()
            return
        if self._virtual_fatal_error_buffering:
            self.capture_virtual_fatal_error_buffer_frame()
            return
        if not self._aura_reveal_pending:
            self.aura_capture_timer.stop()
            return

        self._request_background_capture("aura_reveal")



    def capture_virtual_fatal_error_buffer_frame(self):
        """Request one additional frame while the initial recognizer runs."""
        if not self._virtual_fatal_error_buffering:
            return
        self._request_background_capture("vfe_buffer")

    def begin_chromatic_verification(
        self,
        virtual_diagnostics=None,
        white_reference=None,
    ):
        """Wait for the complete reveal when the early Chromatic scan is inconclusive."""
        if self._chromatic_verification_pending:
            return
        self._chromatic_verification_pending = True
        self._chromatic_virtual_diagnostics = virtual_diagnostics
        if isinstance(white_reference, dict):
            self._virtual_fatal_error_reference = white_reference
        self.aura_result_label.setText(
            "Chromatic not confirmed yet · capturing the rest of the color sequence…"
        )
        self.set_monitor_status(
            "Chromatic check · waiting for the complete reveal sequence"
        )
        self.set_detection_debug_status(
            "Chromatic is provisional · collecting the rest of the same reveal for VFE/Chromatic arbitration."
        )
        if self._virtual_fatal_error_buffering:
            self.aura_capture_timer.start()
        else:
            self.finish_chromatic_verification()

    def finish_chromatic_verification(self):
        """Re-run both recognizers on the complete captured reveal."""
        if not self._chromatic_verification_pending:
            return
        self._chromatic_verification_pending = False
        self._virtual_fatal_error_buffering = False
        self._virtual_fatal_error_buffer_deadline = 0.0
        self.aura_capture_timer.stop()
        self.aura_capture_timer.setInterval(
            self._aura_capture_default_interval_ms
        )
        frames = [
            frame for frame in self._virtual_fatal_error_frames
            if isinstance(frame, np.ndarray) and frame.size
        ]
        frame_times = list(self._virtual_fatal_error_frame_times)
        self._virtual_fatal_error_frames = []
        self._virtual_fatal_error_frame_times = []
        if not frames:
            frames = list(self._virtual_fatal_error_initial_frames)
            frame_times = list(self._aura_reveal_frame_times)
        library = self.aura_library
        white_reference = self._virtual_fatal_error_reference
        self._chromatic_virtual_diagnostics = None

        def recognize_full_reveal():
            return recognize_chromatic_or_library(
                frames,
                library,
                frame_times=frame_times,
                white_reference=white_reference,
                final_check=True,
            )

        worker = FunctionWorker(recognize_full_reveal)
        self._aura_recognition_worker = worker
        self._aura_recognition_generation = self._scan_generation
        worker.signals.finished.connect(self.on_aura_recognition_finished)
        worker.signals.failed.connect(self.on_aura_recognition_failed)
        self.aura_result_label.setText(
            "Full reveal captured · checking VFE first, then Chromatic fallback…"
        )
        self.set_monitor_status(
            f"Checking complete reveal · {len(frames)} captured frames"
        )
        self.set_detection_debug_status(
            f"Final analysis running · checking {len(frames)} captured frames."
        )
        self.thread_pool.start(worker)

    def begin_virtual_fatal_error_verification(
        self,
        white_reference=None,
        white_start_seconds=None,
    ):
        """Keep sampling the center until the expected VFE color phase."""
        if self._virtual_fatal_error_pending:
            return
        if isinstance(white_reference, dict):
            self._virtual_fatal_error_reference = white_reference
        self._virtual_fatal_error_pending = True
        if not self._virtual_fatal_error_frames:
            self._virtual_fatal_error_frames = list(
                self._virtual_fatal_error_initial_frames
            )
            self._virtual_fatal_error_frame_times = list(
                self._aura_reveal_frame_times
            )
        self._virtual_fatal_error_buffering = False
        self._virtual_fatal_error_buffer_deadline = 0.0
        self._virtual_fatal_error_attempts = 0
        # Stop only after the delayed color-check window has elapsed from
        # the first white-star frame itself. This prevents an early white
        # opening frame from being mistaken for a completed VFE sequence.
        try:
            white_elapsed = max(0.0, float(white_start_seconds or 0.0))
        except (TypeError, ValueError):
            white_elapsed = 0.0
        target_deadline = (
            self._aura_reveal_started_at + white_elapsed + 8.5
        )
        self._virtual_fatal_error_deadline = max(
            time.monotonic() + 0.25,
            target_deadline,
        )
        self.aura_capture_timer.setInterval(
            self._virtual_fatal_error_capture_interval_ms
        )
        self.aura_result_label.setText(
            "White opening star found · waiting about 6 seconds for blue/green…"
        )
        self.set_monitor_status(
            "VFE provisional · waiting 5.5–8.5 seconds after the white star"
        )
        self.set_detection_debug_status(
            "VFE armed by white center sample · no result until a later blue/green change."
        )
        self.aura_capture_timer.start()

    def capture_virtual_fatal_error_frame(self):
        """Request a verification frame without blocking the UI thread."""
        if not self._virtual_fatal_error_pending:
            self.aura_capture_timer.stop()
            return
        self._request_background_capture("vfe_verify")

    def finish_virtual_fatal_error_verification(self):
        """Finish the shared Chromatic/VFE check using one complete capture."""
        if not self._virtual_fatal_error_pending:
            return

        self.aura_capture_timer.stop()
        self.aura_capture_timer.setInterval(
            self._aura_capture_default_interval_ms
        )
        self._virtual_fatal_error_pending = False
        self._virtual_fatal_error_buffering = False
        self._virtual_fatal_error_buffer_deadline = 0.0
        frames = list(self._virtual_fatal_error_frames)
        frame_times = list(self._virtual_fatal_error_frame_times)
        self._virtual_fatal_error_frames = []
        self._virtual_fatal_error_frame_times = []
        if not frames:
            frames = list(self._virtual_fatal_error_initial_frames)
            frame_times = list(self._aura_reveal_frame_times)
        library = self.aura_library
        white_reference = self._virtual_fatal_error_reference

        def recognize_final_reveal():
            # Chromatic gets first refusal; if it does not qualify, the same
            # saved white-star image is compared with later blue/green frames.
            return recognize_chromatic_or_library(
                frames,
                library,
                frame_times=frame_times,
                white_reference=white_reference,
                final_check=True,
            )

        worker = FunctionWorker(recognize_final_reveal)
        self._aura_recognition_worker = worker
        self._aura_recognition_generation = self._scan_generation
        worker.signals.finished.connect(self.on_aura_recognition_finished)
        worker.signals.failed.connect(self.on_aura_recognition_failed)
        self.aura_result_label.setText(
            "Reveal captured · checking for blue/green about 6 seconds after the white star…"
        )
        self.set_monitor_status(
            f"Final VFE color check · {len(frames)} frames"
        )
        self.set_detection_debug_status(
            f"Final analysis running · {len(frames)} captured frames are being inspected."
        )
        self.thread_pool.start(worker)

    def finish_aura_reveal(self, reason=None, recognition_result=None):
        if not self._aura_reveal_pending:
            return

        self.aura_capture_timer.stop()
        self.aura_capture_timer.setInterval(
            self._aura_capture_default_interval_ms
        )
        self._aura_reveal_pending = False
        frames = [
            frame
            for frame in self._aura_reveal_frames
            if isinstance(frame, np.ndarray) and frame.size
        ]
        self._aura_reveal_frames = []
        self._virtual_fatal_error_initial_frames = list(frames)
        self._virtual_fatal_error_frame_times = list(self._aura_reveal_frame_times)

        if reason:
            self._virtual_fatal_error_initial_frames = []
            self._virtual_fatal_error_frames = []
            self.aura_result_label.setText(reason)
            self.set_monitor_status(reason)
            return

        if recognition_result is not None:
            self.on_aura_recognition_finished(recognition_result)
            return

        if len(frames) < 3:
            self._virtual_fatal_error_initial_frames = []
            message = (
                "Reveal detected, but not enough fresh frames were captured."
            )
            self.aura_result_label.setText(message)
            self.set_monitor_status("Reveal checked · insufficient frames")
            return

        if self._aura_recognition_worker is not None:
            self._virtual_fatal_error_initial_frames = []
            message = (
                "The previous aura check is still running. "
                "This reveal was skipped."
            )
            self.aura_result_label.setText(message)
            self.set_monitor_status("Reveal checked · previous check still running")
            return

        # Keep capturing the same reveal so a white opening can be checked
        # against the later blue/green VFE color window.
        library = self.aura_library
        frame_times = list(self._aura_reveal_frame_times)

        def recognize_reveal():
            return recognize_chromatic_or_library(
                frames,
                library,
                frame_times=frame_times,
                white_reference=self._virtual_fatal_error_reference,
            )

        worker = FunctionWorker(recognize_reveal)
        self._aura_recognition_worker = worker
        self._aura_recognition_generation = self._scan_generation
        worker.signals.finished.connect(self.on_aura_recognition_finished)
        worker.signals.failed.connect(self.on_aura_recognition_failed)
        self.aura_result_label.setText(
            "Reveal captured · checking white-to-blue/green VFE first, then Chromatic"
            + (
                f" and {len(library.auras)} local auras…"
                if library is not None and library.ready
                else "…"
            )
        )
        self.set_monitor_status(
            "Checking the center-color sequence · VFE first, Chromatic fallback"
        )
        self.set_detection_debug_status(
            "Initial reveal analysis running · continuing to collect the same frames."
        )
        # Do not leave a capture gap during the initial analysis. Keep
        # appending frames so the center-color VFE check can reach ~8 seconds.
        self._virtual_fatal_error_frames = list(frames)
        self._virtual_fatal_error_frame_times = list(frame_times)
        self._virtual_fatal_error_buffering = True
        self._virtual_fatal_error_buffer_deadline = (
            self._aura_reveal_started_at + 13.5
        )
        self.aura_capture_timer.setInterval(
            self._virtual_fatal_error_capture_interval_ms
        )
        self.aura_capture_timer.start()
        self.thread_pool.start(worker)

    def on_aura_recognition_finished(self, result):
        self._aura_recognition_worker = None
        if (
            self._app_minimized
            or not self.monitoring_active
            or self._aura_recognition_generation != self._scan_generation
        ):
            return
        if result is None:
            self.publish_detection_debug_result({
                "name": None,
                "debug_error": "Recognition worker returned no result.",
            })
            self.set_detection_debug_status(
                "Recognition returned no result. Captured frames are still available above."
            )
            self._virtual_fatal_error_buffering = False
            self._virtual_fatal_error_buffer_deadline = 0.0
            self._virtual_fatal_error_frames = []
            self.aura_capture_timer.stop()
            self.aura_capture_timer.setInterval(
                self._aura_capture_default_interval_ms
            )
            self._virtual_fatal_error_initial_frames = []
            self.aura_result_label.setText(
                "Aura not identified · no Chromatic RGB animation or reliable local color match."
            )
            self.set_monitor_status("Reveal checked · aura not identified")
            return

        self.publish_detection_debug_result(result)
        chromatic_debug = result.get("_chromatic_diagnostics")
        if result.get("_virtual_fatal_error_candidate"):
            self.set_detection_debug_status(
                "White opening star found · still provisional; waiting about 6 seconds for blue/green."
            )
            virtual_diagnostics = (
                result.get("_virtual_fatal_error_diagnostics") or {}
            )
            self.begin_virtual_fatal_error_verification(
                result.get("_virtual_fatal_error_reference"),
                white_start_seconds=virtual_diagnostics.get(
                    "white_start_seconds"
                ),
            )
            return

        if not result.get("name") and chromatic_debug:
            initial_count = len(self._virtual_fatal_error_initial_frames)
            buffered_count = len(self._virtual_fatal_error_frames)
            has_more_reveal_frames = buffered_count > initial_count
            if self._virtual_fatal_error_buffering or has_more_reveal_frames:
                self.set_detection_debug_status(
                    "Chromatic candidate found · keeping it provisional until VFE has checked the later frames."
                )
                self.begin_chromatic_verification(
                    result.get("_virtual_fatal_error_diagnostics"),
                    result.get("_virtual_fatal_error_reference"),
                )
                return

        # Any non-VFE result ends the overlapping capture buffer. Matrix
        # verification will start its own timer below when applicable.
        self._virtual_fatal_error_buffering = False
        self._virtual_fatal_error_buffer_deadline = 0.0
        self.aura_capture_timer.stop()
        self.aura_capture_timer.setInterval(
            self._aura_capture_default_interval_ms
        )
        self._virtual_fatal_error_frames = []

        # The reveal passed the star-detection flow, but no local aura reference
        # matched it. Send a dedicated Unknown Aura embed; do not turn capture
        # failures or provisional VFE/Chromatic candidates into notifications.
        if (
            not result.get("name")
            and result.get("_unknown_aura_reference_miss")
        ):
            self.queue_discord_aura_notification(
                {
                    "name": "Unknown Aura",
                    "recognition_basis": "unmatched_local_reference",
                },
                session_count=None,
            )

        virtual_debug = result.get("_virtual_fatal_error_diagnostics")
        if not result.get("name") and virtual_debug:
            vfe_summary = (
                "Virtual: Fatal Error not confirmed · "
                + str(virtual_debug.get("reason", "sequence incomplete"))
                + "\n"
                + f"White opening star: {bool(virtual_debug.get('white_start'))} · "
                + f"Stable samples: {int(virtual_debug.get('stable_frames', 0))} · "
                + f"Green/blue samples in target window: "
                + f"{int(virtual_debug.get('green_window_samples', 0)) + int(virtual_debug.get('blue_window_samples', 0))} · "
                + f"White-to-color RGB shift: "
                + f"{round(float(virtual_debug.get('white_to_green_rgb_shift') or 0.0))}"
            )
            if chromatic_debug:
                vfe_summary += (
                    "\nChromatic check: "
                    + str(chromatic_debug.get("reason", "not confirmed"))
                    + f" · template {round(float(chromatic_debug.get('template_score') or 0.0) * 100)}%"
                    + f" · matched {int(chromatic_debug.get('matched_frames') or 0)}/"
                    + f"{int(chromatic_debug.get('samples') or 0)}"
                    + f" · color samples {int(chromatic_debug.get('color_frames') or 0)}"
                    + f" · hue span {round(float(chromatic_debug.get('hue_span') or 0.0))}"
                )
            self.aura_result_label.setText(vfe_summary)
            self.set_monitor_status(
                "Reveal checked · VFE and Chromatic diagnostics available"
            )
            self._virtual_fatal_error_initial_frames = []
            return
        if not result.get("name"):
            if chromatic_debug:
                reason = chromatic_debug.get("reason", "Chromatic check failed")
                color_frames = int(
                    chromatic_debug.get("center_color_samples")
                    or chromatic_debug.get("color_frames") or 0
                )
                debug_samples = int(chromatic_debug.get("samples") or 0)
                rgb_change = round(float(chromatic_debug.get("rgb_change") or 0.0))
                hue_change = round(float(chromatic_debug.get("hue_change") or 0.0))
                hue_span = round(float(chromatic_debug.get("hue_span") or 0.0))
                hue_sectors = int(chromatic_debug.get("hue_sectors") or 0)
                hue_motion = round(float(chromatic_debug.get("hue_motion") or 0.0))
                hist_change = round(
                    float(chromatic_debug.get("hue_histogram_change") or 0.0) * 100
                )
                rgb_trace = chromatic_debug.get("rgb_trace") or []
                rgb_trace_text = " → ".join(
                    "(" + ", ".join(str(int(channel)) for channel in sample) + ")"
                    for sample in rgb_trace[:8]
                )
                color_shift = round(
                    float(chromatic_debug.get("rgb_color_shift") or 0.0)
                )
                color_path = round(
                    float(chromatic_debug.get("rgb_color_path") or 0.0)
                )
                self.aura_result_label.setText(
                    "Chromatic not confirmed · "
                    f"{reason}\n"
                    f"Center color samples {color_frames}/{debug_samples} · "
                    f"RGB shift {rgb_change} · color shift {color_shift} · "
                    f"color path {color_path} · hue span {hue_span} HSV · "
                    f"sectors {hue_sectors} · hue motion {hue_motion}\n"
                    f"RGB trail: {rgb_trace_text or 'unavailable'}"
                )
                self.set_monitor_status("Chromatic check · " + reason)
            else:
                self.aura_result_label.setText(
                    "Aura not identified · no reliable local color match."
                )
                self.set_monitor_status("Reveal checked · aura not identified")
            self._virtual_fatal_error_initial_frames = []
            return

        name = result["name"]
        if str(name).casefold() != "matrix":
            self._virtual_fatal_error_initial_frames = []
        if (
            str(name).casefold() == "matrix"
            and not result.get("_matrix_overdrive_checked")
        ):
            self.begin_matrix_overdrive_verification(result)
            return

        tier = result.get("tier") or "Tier unavailable"
        similarity = round(float(result.get("visual_score") or 0.0) * 100)
        votes = int(result.get("votes") or 0)
        samples = int(result.get("samples") or 0)
        stability = float(result.get("stability") or 0.0)

        if (
            result.get("recognition_basis") in ("center_color", "center_color_grid")
            and (similarity < 78 or votes < 2 or stability < 0.50)
        ):
            position = result.get("match_position") or []
            position_text = (
                f"near {position[0]}%, {position[1]}% of the screen"
                if len(position) == 2 else "near the screen center"
            )
            top_matches = result.get("top_matches") or []
            top_text = " | ".join(
                f"{item.get('name', '?')} {round(float(item.get('score') or 0.0) * 100)}%"
                for item in top_matches[:3]
            )
            observed = result.get("observed_hsv")
            observed_text = (
                f"HSV {observed[0]}, {observed[1]}, {observed[2]}"
                if isinstance(observed, list) and len(observed) >= 3
                else "color sample unavailable"
            )
            self.aura_result_label.setText(
                f"No count · best candidate: {name} · {similarity}% · "
                f"{votes}/{samples} frames · {position_text} · {observed_text}\n"
                f"Top matches: {top_text or 'none'} · required: 78%"
            )
            self.set_monitor_status(
                f"Best local match · {similarity}% · needs 78%"
            )
            return

        # Keep the biome from the reveal's first frame; never classify with a
        # later OCR reading that may belong to the next biome.
        result["biome_at_roll"] = self._aura_reveal_biome
        result["time_period_at_roll"] = self._aura_reveal_time_period
        first_capture = self._first_aura_capture_bytes()
        count = self.record_aura_found(
            result,
            first_capture=first_capture,
        )
        self.queue_discord_aura_notification(result, count)
        self._aura_reveal_biome = None
        self._aura_reveal_time_period = None
        rarity = result.get("rarity")
        rarity_text = f" · 1 in {int(rarity):,}" if rarity else ""
        if result.get("recognition_basis") in (
            "virtual_fatal_error_sequence",
            "virtual_fatal_error_center_color_sequence",
        ):
            sequence = result.get("virtual_sequence") or {}
            detail = (
                "White opening star confirmed · "
                f"{sequence.get('blue_window_samples', 0)} blue + "
                f"{sequence.get('green_window_samples', 0)} green samples "
                "around 8 seconds"
            )
        elif result.get("recognition_basis") == "matrix_overdrive_temporal":
            matrix_debug = result.get("_matrix_overdrive_diagnostics") or {}
            detail = (
                "Delayed red phase confirmed · "
                f"{matrix_debug.get('red_samples', 0)}/{matrix_debug.get('samples', 0)} red samples · "
                f"Matrix saturation delta {round(float(matrix_debug.get('saturation_delta') or 0.0))}"
            )
        elif result.get("recognition_basis") in (
            "chromatic_center_color_sequence",
            "chromatic_star_rgb",
        ):
            rgb_change = round(float(result.get("rgb_change") or 0.0))
            hue_change = round(float(result.get("hue_change") or 0.0))
            color_shift = round(float(result.get("rgb_color_shift") or 0.0))
            color_path = round(float(result.get("rgb_color_path") or 0.0))
            rgb_trace = result.get("rgb_trace") or []
            rgb_trace_text = " → ".join(
                "(" + ", ".join(str(int(channel)) for channel in sample) + ")"
                for sample in rgb_trace[:8]
            )
            sample_label = (
                "Center color samples"
                if result.get("recognition_basis") == "chromatic_center_color_sequence"
                else "Star color samples"
            )
            detail = (
                f"{sample_label} · RGB shift {rgb_change} · "
                f"color shift {color_shift} · color path {color_path} · "
                f"hue shift {hue_change}° · {votes}/{samples} frames\n"
                f"RGB trail: {rgb_trace_text or 'unavailable'}"
            )
        else:
            detail = (
                f"Local color match {similarity}% · {votes}/{samples} frames"
            )
            # Surface the special detector's diagnostics even when the normal
            # color matcher found a competing aura such as Starscourge/Matrix.
            # This makes a Chromatic miss diagnosable instead of hiding it.
            if chromatic_debug:
                debug_reason = chromatic_debug.get(
                    "reason", "Chromatic check did not confirm"
                )
                debug_template = round(
                    float(chromatic_debug.get("template_score") or 0.0) * 100
                )
                debug_matched = int(chromatic_debug.get("matched_frames") or 0)
                debug_total = int(chromatic_debug.get("samples") or 0)
                debug_span = round(float(chromatic_debug.get("hue_span") or 0.0))
                debug_sectors = int(chromatic_debug.get("hue_sectors") or 0)
                debug_motion = round(float(chromatic_debug.get("hue_motion") or 0.0))
                detail += (
                    f"\nChromatic check: {debug_reason} · "
                    f"template {debug_template}% · "
                    f"matched {debug_matched}/{debug_total} · "
                    f"hue span {debug_span} HSV · {debug_sectors} sectors · "
                    f"motion {debug_motion}"
                )
        self.aura_result_label.setText(
            f"Aura found: {name} · {tier}{rarity_text}\n"
            f"{detail} · session count x{count}"
        )
        self.set_monitor_status(f"Aura found · {name} (x{count})")

        notify = self.user_settings.value(
            "macro/notify_aura", True, type=bool
        )
        if notify and self.tray_icon is not None:
            self.tray_icon.showMessage(
                "Aura found",
                f"{name} · session count x{count}",
                QSystemTrayIcon.MessageIcon.Information,
                6500,
            )

    def on_aura_recognition_failed(self, message):
        self._aura_recognition_worker = None
        if (
            self._app_minimized
            or not self.monitoring_active
            or self._aura_recognition_generation != self._scan_generation
        ):
            return
        self._virtual_fatal_error_buffering = False
        self._virtual_fatal_error_buffer_deadline = 0.0
        self._virtual_fatal_error_frames = []
        self._virtual_fatal_error_frame_times = []
        self._chromatic_verification_pending = False
        self._chromatic_virtual_diagnostics = None
        self.aura_capture_timer.stop()
        self.aura_capture_timer.setInterval(
            self._aura_capture_default_interval_ms
        )
        self.aura_result_label.setText(f"Aura verification failed: {message}")
        self.set_monitor_status("Aura verification failed")
        self.set_detection_debug_status(
            "Recognition worker failed · " + str(message)
        )

    def _refresh_ambience_styles(self):
        if self.ambient_background is None:
            return

        daylight = self.ambient_background._target_daylight_level
        warmth = self.ambient_background._target_afternoon_level
        night_amount = 1.0 - daylight

        primary_start = _mix_color(
            QColor("#79eaff"), QColor("#15465b"), night_amount
        )
        primary_end = _mix_color(
            QColor("#087eae"), QColor("#0a2635"), night_amount
        )
        secondary = _mix_color(
            QColor("#102c3d"), QColor("#07131f"), night_amount
        )
        quick = _mix_color(
            QColor("#081f2d"), QColor("#050c15"), night_amount
        )
        active_nav = _mix_color(
            QColor("#15516d"), QColor("#071725"), night_amount
        )
        border = _mix_color(
            QColor("#24516a"), QColor("#101e2c"), night_amount
        )
        foreground = _mix_color(
            QColor("#d2edf7"), QColor("#a9bec8"), night_amount
        )
        depth_mix = _smoothstep(min(1.0, warmth / 0.72))
        primary_start = _mix_color(
            primary_start, QColor("#0c4668"), depth_mix
        )
        primary_end = _mix_color(
            primary_end, QColor("#062d4a"), depth_mix
        )
        secondary = _mix_color(
            secondary, QColor("#0a2a42"), depth_mix
        )
        quick = _mix_color(quick, QColor("#061d31"), depth_mix)
        active_nav = _mix_color(
            active_nav, QColor("#0c3b59"), depth_mix
        )
        border = _mix_color(
            border, QColor("#24607a"), depth_mix
        )
        foreground = _mix_color(
            foreground, QColor("#c7e4ef"), depth_mix
        )

        panel_top = _mix_color(
            QColor("#0a2231"), QColor("#0b2e47"), depth_mix
        )
        panel_bottom = _mix_color(
            QColor("#05141f"), QColor("#061c30"), depth_mix
        )
        row_surface = _mix_color(
            QColor("#081e2c"), QColor("#092a40"), depth_mix
        )
        input_surface = _mix_color(
            QColor("#051622"), QColor("#061d2e"), depth_mix
        )
        accent = _mix_color(
            QColor("#91eaff"), QColor("#78cbe8"), depth_mix
        )
        muted_accent = _mix_color(
            QColor("#7293a8"), QColor("#79a8bd"), depth_mix
        )
        count_text = _mix_color(
            QColor("#b5edff"), QColor("#b3e1f2"), depth_mix
        )

        button_styles = {
            "PrimaryButton": f"""
                QPushButton#PrimaryButton {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 {primary_start.name()}, stop:1 {primary_end.name()});
                    color: {foreground.name()}; border-color: {border.name()};
                    font-size: 10pt; font-weight: 700; padding: 9px 14px; }}
                QPushButton#PrimaryButton:hover {{ background: {primary_start.lighter(112).name()};
                    border-color: {border.lighter(118).name()}; }}
                QPushButton#PrimaryButton:pressed {{ background: {primary_end.darker(108).name()}; }}
            """,
            "SecondaryButton": f"""
                QPushButton#SecondaryButton {{ background: {secondary.name()};
                    color: {foreground.name()}; border-color: {border.name()};
                    font-size: 10pt; font-weight: 650; padding: 9px 12px; }}
                QPushButton#SecondaryButton:hover {{ background: {secondary.lighter(118).name()};
                    border-color: {border.lighter(118).name()}; }}
                QPushButton#SecondaryButton:pressed {{ background: {primary_end.darker(108).name()}; }}
            """,
            "AppearanceModeButton": f"""
                QPushButton#AppearanceModeButton {{ background: {secondary.name()};
                    color: {foreground.name()}; border-color: {border.name()};
                    font-size: 10pt; font-weight: 700; padding: 9px 8px; }}
                QPushButton#AppearanceModeButton:hover {{ background: {secondary.lighter(118).name()};
                    border-color: {border.lighter(118).name()}; }}
                QPushButton#AppearanceModeButton:checked {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 {primary_start.name()}, stop:1 {primary_end.name()});
                    color: {foreground.name()}; border-color: {border.lighter(112).name()}; }}
                QPushButton#AppearanceModeButton:pressed {{ background: {primary_end.darker(108).name()}; }}
            """,
            "StopButton": f"""
                QPushButton#StopButton {{ background: {primary_end.name()};
                    color: {foreground.name()}; border-color: {border.name()}; }}
                QPushButton#StopButton:hover {{ background: {primary_start.name()};
                    border-color: {border.lighter(118).name()}; }}
                QPushButton#StopButton:pressed {{ background: {primary_end.darker(108).name()}; }}
            """,
            "QuickButton": f"""
                QPushButton#QuickButton {{ background: {quick.name()};
                    color: {foreground.name()}; border-color: {border.name()}; }}
                QPushButton#QuickButton:hover {{ background: {secondary.lighter(115).name()};
                    border-color: {border.lighter(118).name()}; }}
                QPushButton#QuickButton:pressed {{ background: {primary_end.darker(108).name()}; }}
            """,
            "NavButton": f"""
                QPushButton#NavButton {{ background: {secondary.name()};
                    color: {foreground.name()}; border-color: {border.name()}; }}
                QPushButton#NavButton:hover {{ background: {secondary.lighter(118).name()};
                    color: {foreground.name()}; }}
                QPushButton#NavButton:checked {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 {active_nav.name()}, stop:1 {primary_end.name()});
                    border-color: {border.name()}; color: {foreground.name()}; }}
                QPushButton#NavButton:pressed {{ background: {primary_end.darker(108).name()}; }}
            """,
        }
        panel_styles = {
            "Sidebar": f"""
                QFrame#Sidebar {{ background: qlineargradient(x1:0, y1:0, x2:0.9, y2:1,
                    stop:0 rgba({panel_top.red()}, {panel_top.green()}, {panel_top.blue()}, 218),
                    stop:1 rgba({panel_bottom.red()}, {panel_bottom.green()}, {panel_bottom.blue()}, 202));
                    border: 1px solid {border.name()}; }}
            """,
            "Card": f"""
                QFrame#Card {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 rgba({panel_top.red()}, {panel_top.green()}, {panel_top.blue()}, 190),
                    stop:1 rgba({panel_bottom.red()}, {panel_bottom.green()}, {panel_bottom.blue()}, 178));
                    border: 1px solid {border.name()}; }}
            """,
            "AuraSessionRow": f"""
                QFrame#AuraSessionRow {{ background: {row_surface.name()};
                    border: 1px solid {border.name()}; }}
            """,
            "AuraSessionCount": f"""
                QLabel#AuraSessionCount {{ color: {count_text.name()};
                    background: {secondary.name()}; }}
            """,
            "TextInput": f"""
                QLineEdit#TextInput {{ background: {input_surface.name()};
                    color: {foreground.name()}; border: 1px solid {border.name()}; }}
            """,
            "BrandMark": f"""
                QLabel#BrandMark {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 {primary_start.name()}, stop:1 {primary_end.name()}); }}
            """,
            "EyebrowAccent": f"QLabel#EyebrowAccent {{ color: {accent.name()}; }}",
            "HotkeyHint": f"QLabel#HotkeyHint {{ color: {accent.name()}; }}",
            "Eyebrow": f"QLabel#Eyebrow {{ color: {muted_accent.name()}; }}",
            "SectionLabel": f"QLabel#SectionLabel {{ color: {muted_accent.name()}; }}",
            "Footer": f"QLabel#Footer {{ color: {muted_accent.name()}; }}",
        }

        # The main window stylesheet remains unchanged after initialization.
        # Restyle only named controls and panels; avoid repolishing the whole UI.
        for widget in self.findChildren(QWidget):
            name = widget.objectName()
            local_style = button_styles.get(name) or panel_styles.get(name)
            if isinstance(widget, QCheckBox):
                local_style = f"""
                    QCheckBox {{ color: {foreground.name()}; }}
                    QCheckBox::indicator {{ background: {input_surface.name()};
                        border: 1px solid {border.name()}; }}
                    QCheckBox::indicator:checked {{ background: {primary_end.name()};
                        border-color: {primary_start.name()}; }}
                """
            if local_style and widget.styleSheet() != local_style:
                widget.setStyleSheet(local_style)

        self._last_ambience_style_levels = (daylight, warmth)

    def _refresh_appearance_mode_note(self):
        if self.appearance_mode_note is None:
            return
        descriptions = {
            "real_time": "Follows local time: daylight, a slightly darker blue afternoon, then night.",
            "day": "Locks the scene to daylight with subtle surface glints and sun rays.",
            "afternoon": "Previews a cooler, slightly darker blue ocean as it sinks toward night.",
            "night": "Darkens the controls while keeping the original ocean background, with the abyss and occasional fish.",
        }
        self.appearance_mode_note.setText(
            descriptions.get(self._appearance_mode, descriptions["real_time"])
        )

    def set_appearance_mode(self, mode):
        if mode not in ("real_time", "day", "afternoon", "night"):
            return

        self._appearance_mode = mode
        if self.ambient_background is not None:
            self.ambient_background.set_time_mode(mode)
        if self.hero_panel is not None:
            self.hero_panel.set_time_mode(mode)
        self._refresh_ambience_styles()

        self.user_settings.setValue("appearance/time_mode", mode)
        self.user_settings.sync()

        for button_mode, button in self.appearance_mode_buttons.items():
            button.setChecked(button_mode == mode)
        self._refresh_appearance_mode_note()

    def save_macro_configuration(self):
        self.user_settings.setValue(
            "macro/notify_roll", self.notify_roll_checkbox.isChecked()
        )
        self.user_settings.setValue(
            "macro/notify_aura", self.notify_aura_checkbox.isChecked()
        )
        self.user_settings.setValue("macro/configured", True)
        self.user_settings.sync()
        self.settings_saved_note.setText("Configuration saved.")
        self.settings_saved_note.setObjectName("StatusOnline")
        self.settings_saved_note.style().unpolish(self.settings_saved_note)
        self.settings_saved_note.style().polish(self.settings_saved_note)

    def save_discord_webhook_settings(self):
        """Save the Discord webhook encrypted for the current Windows user."""
        raw_url = self.discord_webhook_input.text().strip()
        raw_private_server_url = self.discord_private_server_input.text().strip()
        normalized_url = ""
        try:
            normalized_private_server_url = normalize_private_server_url(
                raw_private_server_url
            )
            if raw_url:
                normalized_url = normalize_discord_webhook_url(raw_url)
                encrypted = protect_webhook_secret(normalized_url)
        except (OSError, RuntimeError, ValueError) as exc:
            self.discord_webhook_status_label.setText(str(exc))
            return

        if normalized_private_server_url:
            self.user_settings.setValue(
                "discord/private_server_url", normalized_private_server_url
            )
        else:
            self.user_settings.remove("discord/private_server_url")

        self.user_settings.setValue(
            "discord/auto_current_server_link",
            self.auto_current_server_link_checkbox.isChecked(),
        )

        for biome_name, field in self.biome_mention_inputs.items():
            setting_key = (
                "discord/biome_mentions/"
                + biome_name.casefold().replace(" ", "_")
            )
            mention_value = field.text().strip()
            if mention_value:
                self.user_settings.setValue(setting_key, mention_value)
            else:
                self.user_settings.remove(setting_key)

        if raw_url:
            self.user_settings.setValue(
                "discord/webhook_secret", encrypted
            )
            self._discord_webhook_url = normalized_url
            self._discord_secret_load_error = False
        else:
            self.user_settings.remove("discord/webhook_secret")
            self._discord_webhook_url = ""

        enabled = self.discord_notifications_checkbox.isChecked()
        biome_enabled = self.biome_notifications_checkbox.isChecked()
        self.user_settings.setValue(
            "discord/notifications_enabled", enabled
        )
        self.user_settings.setValue(
            "discord/biome_notifications_enabled", biome_enabled
        )
        self.user_settings.sync()

        if self._discord_webhook_url and (enabled or biome_enabled):
            enabled_items = []
            if enabled:
                enabled_items.extend(("aura", "biome"))
            elif biome_enabled:
                enabled_items.append("biome")
            status = (
                "Webhook saved securely · "
                + " and ".join(enabled_items)
                + " notifications enabled."
            )
        elif self._discord_webhook_url:
            status = "Webhook saved securely · notifications are currently off."
        else:
            status = "Webhook cleared. Enter a URL to enable Discord notifications."
        self.discord_webhook_status_label.setText(status)

    def _start_discord_background_task(self, kind, callback):
        worker = FunctionWorker(callback)
        self._discord_notification_workers.add(worker)
        worker.signals.finished.connect(
            lambda result, current=worker, task_kind=kind:
                self._on_discord_task_finished(current, task_kind, result)
        )
        worker.signals.failed.connect(
            lambda message, current=worker, task_kind=kind:
                self._on_discord_task_failed(current, task_kind, message)
        )
        self.thread_pool.start(worker)

    def _on_discord_task_finished(self, worker, kind, result):
        self._discord_notification_workers.discard(worker)
        if kind == "test":
            self.discord_test_button.setEnabled(True)
            self.discord_webhook_status_label.setText(
                "Test message sent to Discord successfully."
            )
            return

        result = result if isinstance(result, dict) else {}
        if kind == "biome":
            parts = [
                f"Biome notification sent · {result.get('biome', 'unknown')}"
            ]
            if result.get("wiki_preview_attached"):
                parts.append("biome preview included")
            if result.get("biome_icon_attached"):
                parts.append("biome icon attached")
            self.discord_webhook_status_label.setText(
                " · ".join(parts) + "."
            )
            return

        parts = ["Discord notification sent"]
        if result.get("wiki_found"):
            parts.append("wiki details included")
        else:
            parts.append("wiki details unavailable")
        if result.get("star_image_attached"):
            parts.append("best star frame attached")
        else:
            parts.append("no clear star frame available")
        self.discord_webhook_status_label.setText(" · ".join(parts) + ".")

    def _on_discord_task_failed(self, worker, kind, message):
        self._discord_notification_workers.discard(worker)
        if kind == "test":
            self.discord_test_button.setEnabled(True)
        safe_message = str(message or "Unknown Discord error")
        # Webhook request errors are deliberately sanitized in the worker;
        # never place the secret URL/token in the UI or logs.
        if kind == "biome":
            prefix = "Biome notification failed"
        elif kind == "aura":
            prefix = "Aura notification failed"
        else:
            prefix = "Discord test failed"
        self.discord_webhook_status_label.setText(
            f"{prefix}: {safe_message}"
        )

    def test_discord_webhook(self):
        """Send a harmless test embed without saving or exposing the URL."""
        raw_url = self.discord_webhook_input.text().strip()
        try:
            webhook_url = normalize_discord_webhook_url(
                raw_url or self._discord_webhook_url
            )
        except ValueError as exc:
            self.discord_webhook_status_label.setText(str(exc))
            return

        self.discord_webhook_status_label.setText(
            "Sending test message to Discord…"
        )
        self.discord_test_button.setEnabled(False)
        self._start_discord_background_task(
            "test",
            lambda: send_test_notification(webhook_url),
        )

    def queue_discord_aura_notification(self, aura_result, session_count):
        """Queue an aura embed after a result has passed Jane's recognition gates."""
        if (
            not hasattr(self, "discord_notifications_checkbox")
            or not self.discord_notifications_checkbox.isChecked()
        ):
            return
        webhook_url = self._discord_webhook_url
        if not webhook_url:
            self.discord_webhook_status_label.setText(
                "Discord notifications are enabled, but no webhook URL is saved."
            )
            return

        # Prefer the original reveal captures, then use the debugger's compact
        # frame trail as a fallback (including delayed VFE verification frames).
        frames = [
            record["image"].copy()
            for record in self._detection_debug_frames
            if isinstance(record, dict)
            and isinstance(record.get("image"), np.ndarray)
            and record["image"].size
        ]
        frames.extend(
            frame.copy()
            for frame in self._aura_reveal_frames
            if isinstance(frame, np.ndarray) and frame.size
        )

        payload = {
            key: aura_result.get(key)
            for key in (
                "name", "tier", "rarity", "recognition_basis",
                "visual_score", "confidence",
            )
        }
        self._start_discord_background_task(
            "aura",
            lambda: send_aura_notification(
                webhook_url, payload, frames, session_count=session_count
            ),
        )

    def register_global_hotkeys(self):
        if sys.platform != "win32":
            self.hotkey_hint.setText("F7 Start · F8 Stop (Windows only)")
            return

        try:
            from ctypes import wintypes

            class NativePoint(ctypes.Structure):
                _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

            class NativeMessage(ctypes.Structure):
                _fields_ = [
                    ("hwnd", wintypes.HWND),
                    ("message", wintypes.UINT),
                    ("wParam", ctypes.c_size_t),
                    ("lParam", ctypes.c_ssize_t),
                    ("time", wintypes.DWORD),
                    ("pt", NativePoint),
                ]

            user32, _gdi32 = _get_win32_apis()
            user32.RegisterHotKey.argtypes = [
                wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT
            ]
            user32.RegisterHotKey.restype = wintypes.BOOL
            user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
            user32.UnregisterHotKey.restype = wintypes.BOOL
            user32.PeekMessageW.argtypes = [
                ctypes.POINTER(NativeMessage),
                wintypes.HWND,
                wintypes.UINT,
                wintypes.UINT,
                wintypes.UINT,
            ]
            user32.PeekMessageW.restype = wintypes.BOOL

            self._hotkey_user32 = user32
            self._hotkey_message_type = NativeMessage
            hotkeys = ((0x4A01, 0x76), (0x4A02, 0x77))  # F7 and F8
            for hotkey_id, virtual_key in hotkeys:
                if user32.RegisterHotKey(
                    None, hotkey_id, 0x4000, virtual_key
                ):
                    self._registered_hotkeys.append(hotkey_id)

            if self._registered_hotkeys:
                if not hasattr(self, "hotkey_poll_timer"):
                    self.hotkey_poll_timer = QTimer(self)
                    self.hotkey_poll_timer.setInterval(25)
                    self.hotkey_poll_timer.timeout.connect(
                        self.poll_global_hotkeys
                    )
                if not self.hotkey_poll_timer.isActive():
                    self.hotkey_poll_timer.start()

            if len(self._registered_hotkeys) == 2:
                self.hotkey_hint.setText("F7  Start    ·    F8  Stop")
            else:
                self.hotkey_hint.setText(
                    "F7/F8 unavailable · use the Start/Stop button"
                )
        except (AttributeError, OSError, TypeError):
            self.hotkey_hint.setText(
                "F7/F8 unavailable · use the Start/Stop button"
            )

    def poll_global_hotkeys(self):
        if self._hotkey_user32 is None or self._hotkey_message_type is None:
            return

        message = self._hotkey_message_type()
        while self._hotkey_user32.PeekMessageW(
            ctypes.byref(message), None, 0x0312, 0x0312, 0x0001
        ):
            hotkey_id = int(message.wParam)
            if hotkey_id == 0x4A01:
                self.request_start_monitoring()
            elif hotkey_id == 0x4A02:
                self.stop_monitoring()

    def refresh_roblox_status(self):
        # A persisted parked handle can become stale if Roblox was closed
        # while Jane was not running. Clear it so a new session can be parked.
        if (
            self._roblox_parked
            and not window_is_valid(self._parked_roblox_handle)
        ):
            self.clear_parked_window_state()

        window_handle, _window_title = find_roblox_window()
        self.roblox_window_handle = window_handle
        connected = window_handle is not None

        previous_state = getattr(self, "_roblox_detected", None)
        self.roblox_indicator.set_online(
            connected,
            animate=previous_state is not None and previous_state != connected,
        )
        self._roblox_detected = connected

        # Tail only the active Player log and keep the server state fresh.
        # The watcher stores PlaceId/JobId only; it never retains server IPs.
        self._current_roblox_server = self._roblox_server_watcher.poll(
            is_running=connected
        )
        server_status_label = getattr(
            self, "roblox_server_link_status_label", None
        )
        if server_status_label is not None:
            current_server = self._current_roblox_server
            if current_server:
                server_status_label.setText(
                    "Current Roblox server detected · "
                    f"Place ID {current_server['place_id']} · "
                    f"Job ID {current_server['job_id'][:8]}…"
                )
                server_status_label.setToolTip(
                    "The server-specific Roblox join link is generated from "
                    "this Place ID and Job ID."
                )
            elif connected:
                server_status_label.setText(
                    "Roblox is open · waiting for a confirmed game server."
                )
                server_status_label.setToolTip(
                    "Jane reads the active Roblox Player log and waits for "
                    "the network connection confirmation."
                )
            else:
                server_status_label.setText(
                    "Current server: Roblox is not detected."
                )
                server_status_label.setToolTip("Open Roblox to detect its server.")

        self.update_park_restore_button(window_handle)
        self.session_status.setText(
            "Roblox detected" if connected else "Not detected"
        )
        self.session_status.setObjectName(
            "StatusOnline" if connected else "StatusOffline"
        )
        self.session_status.style().unpolish(self.session_status)
        self.session_status.style().polish(self.session_status)

        self.session_note.setText(
            "Game window found"
            if connected
            else "Open the Roblox game to detect it."
        )

        self.session_metric_value.setText(
            "Detected" if connected else "Not detected"
        )
        self.session_metric_note.setText(
            "Roblox game window is open"
            if connected
            else "Waiting for the Roblox game"
        )

    def metric_card(self, label, value, hint):
        card = Card()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 15, 16, 15)
        layout.setSpacing(7)

        top = QLabel(label.upper())
        top.setObjectName("Eyebrow")
        number = QLabel(value)
        number.setObjectName("MetricValue")
        note = QLabel(hint)
        note.setObjectName("SmallMuted")

        layout.addWidget(top)
        layout.addWidget(number)
        layout.addWidget(note)

        if label == "Roblox":
            self.session_metric_value = number
            self.session_metric_note = note
        elif label == "Tracked auras":
            self.tracked_auras_metric_value = number
            self.tracked_auras_metric_note = note

        return card

    def build_overview(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(14)

        hero = GradientPanel(time_mode=self._appearance_mode)
        self.hero_panel = hero
        hero_layout = QHBoxLayout(hero)
        hero_layout.setContentsMargins(24, 22, 24, 22)

        hero_text = QVBoxLayout()
        hero_text.setSpacing(7)

        eyebrow = QLabel("YOUR WORKSPACE")
        eyebrow.setObjectName("EyebrowAccent")
        title = QLabel("Sol's RNG, in one place.")
        title.setObjectName("HeroTitle")
        description = QLabel(
            "Track auras, manage inventory, and see when Roblox is open."
        )
        description.setObjectName("HeroDescription")
        description.setWordWrap(True)

        hero_text.addWidget(eyebrow)
        hero_text.addWidget(title)
        hero_text.addWidget(description)
        hero_text.addSpacing(8)

        actions = QHBoxLayout()
        actions.setSpacing(10)

        self.start_button = MotionButton("Start detection")
        self.start_button.setObjectName("PrimaryButton")
        self.start_button.setIcon(icon("overview.svg"))
        self.start_button.set_motion_icon_size(16)
        self.start_button.setFixedWidth(158)
        self.register_intro_button(self.start_button)
        self.start_button.clicked.connect(self.toggle_monitoring)
        actions.addWidget(self.start_button)

        settings_button = MotionButton("Open settings")
        settings_button.setObjectName("SecondaryButton")
        settings_button.setIcon(icon("settings.svg"))
        settings_button.set_motion_icon_size(16)
        settings_button.setFixedWidth(158)
        self.register_intro_button(settings_button)
        settings_button.clicked.connect(lambda: self.navigate(3))
        actions.addWidget(settings_button)

        inspect_button = MotionButton("Inspect star")
        inspect_button.setObjectName("SecondaryButton")
        inspect_button.setIcon(icon("overview.svg"))
        inspect_button.set_motion_icon_size(16)
        inspect_button.setFixedWidth(142)
        self.register_intro_button(inspect_button)
        inspect_button.clicked.connect(self.inspect_star_now)
        actions.addWidget(inspect_button)

        self.park_restore_button = MotionButton(
            "Bring Roblox back" if self._roblox_parked else "Park Roblox off-screen"
        )
        self.park_restore_button.setObjectName("SecondaryButton")
        self.park_restore_button.setIcon(icon("overview.svg"))
        self.park_restore_button.set_motion_icon_size(16)
        self.park_restore_button.setFixedWidth(205)
        self.register_intro_button(self.park_restore_button)
        self.park_restore_button.clicked.connect(self.toggle_roblox_parking)
        self.park_restore_button.setEnabled(self._roblox_parked)
        actions.addWidget(self.park_restore_button)
        actions.addStretch()
        hero_text.addLayout(actions)

        self.monitor_status_label = QLabel("Detection stopped")
        self.monitor_status_label.setObjectName("SmallMuted")
        self.hotkey_hint = QLabel("F7  Start    ·    F8  Stop")
        self.hotkey_hint.setObjectName("HotkeyHint")
        hero_text.addWidget(self.monitor_status_label)
        hero_text.addWidget(self.hotkey_hint)

        hero_layout.addLayout(hero_text, 1)

        hero_art = QLabel()
        hero_art.setAlignment(Qt.AlignCenter)
        hero_art.setFixedSize(116, 116)
        if HERO_IMAGE.exists():
            hero_art.setPixmap(icon_from_path(HERO_IMAGE).pixmap(QSize(116, 116)))
        hero_layout.addWidget(hero_art)
        layout.addWidget(hero)

        metrics = QGridLayout()
        metrics.setSpacing(12)
        metrics.addWidget(
            self.metric_card("Tracked auras", "0", "No aura rolls this session"),
            0,
            0,
        )
        metrics.addWidget(
            self.metric_card("Inventory items", "0", "No items recorded yet"),
            0,
            1,
        )
        metrics.addWidget(
            self.metric_card("Roblox", "Not detected", "Waiting for the Roblox game"),
            0,
            2,
        )
        layout.addLayout(metrics)

        lower = QHBoxLayout()
        lower.setSpacing(12)

        activity = Card()
        activity_layout = QVBoxLayout(activity)
        activity_layout.setContentsMargins(17, 16, 17, 16)
        activity_layout.setSpacing(10)

        activity_title = QLabel("Recent activity")
        activity_title.setObjectName("CardTitle")
        activity_hint = QLabel("Aura reveals confirmed by repeated visual checks.")
        activity_hint.setObjectName("Muted")
        self.star_detection_status_label = QLabel(self._star_detection_status)
        self.star_detection_status_label.setObjectName("EyebrowAccent")
        self.star_detection_status_label.setWordWrap(True)
        self.aura_result_label = QLabel("No aura reveals analyzed yet")
        self.aura_result_label.setObjectName("EmptyState")
        self.aura_result_label.setWordWrap(True)
        self.overview_aura_library_status_label = QLabel("Aura reference library: checking…")
        self.overview_aura_library_status_label.setObjectName("SmallMuted")
        self.overview_aura_library_status_label.setWordWrap(True)

        activity_layout.addWidget(activity_title)
        activity_layout.addWidget(activity_hint)
        activity_layout.addWidget(self.star_detection_status_label)
        activity_layout.addWidget(self.aura_result_label, 1)
        activity_layout.addWidget(self.overview_aura_library_status_label)

        shortcuts = Card()
        shortcuts_layout = QVBoxLayout(shortcuts)
        shortcuts_layout.setContentsMargins(17, 16, 17, 16)
        shortcuts_layout.setSpacing(10)

        shortcuts_title = QLabel("Shortcuts")
        shortcuts_title.setObjectName("CardTitle")
        shortcuts_layout.addWidget(shortcuts_title)

        shortcut_items = [
            ("Browse auras", "auras.svg", 1),
            ("Open inventory", "inventory.svg", 2),
            ("Jane settings", "settings.svg", 3),
        ]
        for label, icon_name, target in shortcut_items:
            button = MotionButton(label)
            button.setObjectName("QuickButton")
            button.setIcon(icon(icon_name))
            button.set_motion_icon_size(18)
            self.register_intro_button(button)
            button.clicked.connect(
                lambda checked=False, i=target: self.navigate(i)
            )
            shortcuts_layout.addWidget(button)

        shortcuts_layout.addStretch()
        lower.addWidget(activity, 1)
        lower.addWidget(shortcuts, 1)
        layout.addLayout(lower, 1)
        return page

    def build_auras_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(12)

        card = Card()
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(20, 18, 20, 18)
        card_layout.setSpacing(12)

        header = QHBoxLayout()
        title = QLabel("Aura session")
        title.setObjectName("CardTitle")
        header.addWidget(title)
        header.addStretch()
        self.current_biome_label = QLabel(
            f"BIOME · {self._biome_tracker.current_biome or 'Waiting for Roblox…'}"
        )
        self.current_biome_label.setObjectName("AuraSessionMeta")
        self.current_biome_label.setToolTip(
            "Current biome recognized from the lower-left Roblox label."
        )
        header.addWidget(self.current_biome_label)
        self.biome_ocr_preview_button = MotionButton("View OCR")
        self.biome_ocr_preview_button.setObjectName("SecondaryButton")
        self.biome_ocr_preview_button.setFixedWidth(96)
        self.biome_ocr_preview_button.setToolTip(
            "Show the exact game crop and processed images Jane uses for biome OCR."
        )
        self.biome_ocr_preview_button.clicked.connect(
            self.show_biome_ocr_preview
        )
        header.addWidget(self.biome_ocr_preview_button)
        clear_button = MotionButton("Clear session")
        clear_button.setObjectName("SecondaryButton")
        clear_button.setFixedWidth(132)
        clear_button.clicked.connect(self.clear_aura_session)
        header.addWidget(clear_button)

        self.aura_session_summary = QLabel(
            "0 rolls · 0 unique auras found this session"
        )
        self.aura_session_summary.setObjectName("Muted")
        self.aura_session_empty = QLabel(
            "No auras found this session yet. Start detection and Jane will "
            "add each recognized reveal here."
        )
        self.aura_session_empty.setObjectName("EmptyState")
        self.aura_session_empty.setWordWrap(True)
        self.aura_session_empty.setAlignment(Qt.AlignCenter)

        self.aura_session_rows = QVBoxLayout()
        self.aura_session_rows.setContentsMargins(0, 4, 0, 0)
        self.aura_session_rows.setSpacing(8)
        self.aura_session_rows.addWidget(self.aura_session_empty)
        self.aura_session_rows.addStretch(1)

        rows_widget = QWidget()
        rows_widget.setLayout(self.aura_session_rows)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(rows_widget)

        card_layout.addLayout(header)
        card_layout.addWidget(self.aura_session_summary)
        card_layout.addWidget(scroll, 1)
        layout.addWidget(card, 1)
        return page

    def _aura_reference_metadata(self, aura_name):
        """Return the locally saved biome/rareness metadata for one aura."""
        library = getattr(self, "aura_library", None)
        if library is None:
            return {}
        wanted = str(aura_name or "").strip().casefold()
        for item in getattr(library, "auras", []):
            if str(item.get("name") or "").strip().casefold() == wanted:
                return item
        return {}

    def _first_aura_capture_bytes(self):
        """Encode the first captured frame that contains the reveal star."""
        frames = [
            frame for frame in self._aura_reveal_frames
            if isinstance(frame, np.ndarray) and frame.size
        ]
        if not frames:
            frames = [
                item["image"]
                for item in self._detection_debug_frames
                if isinstance(item, dict)
                and isinstance(item.get("image"), np.ndarray)
                and item["image"].size
            ]
        if not frames:
            return None

        selected = frames[0]
        # Search only the opening portion so building a session thumbnail
        # cannot add a long full-frame color-analysis pass to the UI callback.
        for frame in frames[:40]:
            try:
                if detect_center_star_color(frame).get("detected"):
                    selected = frame
                    break
            except (cv2.error, TypeError, ValueError):
                continue

        rgb = np.ascontiguousarray(selected[:, :, :3])
        height, width = rgb.shape[:2]
        scale = min(1.0, 1280.0 / max(width, height))
        if scale < 1.0:
            rgb = cv2.resize(
                rgb,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        ok, encoded = cv2.imencode(
            ".jpg",
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 82],
        )
        return encoded.tobytes() if ok else None

    @staticmethod
    def _set_session_preview(label, image_bytes):
        """Display a small local capture without repeatedly decoding it."""
        if image_bytes:
            pixmap = QPixmap()
            if pixmap.loadFromData(image_bytes):
                label.setPixmap(
                    pixmap.scaled(
                        92, 58,
                        Qt.KeepAspectRatio,
                        Qt.SmoothTransformation,
                    )
                )
                label.setText("")
                return
        label.setPixmap(QPixmap())
        label.setText("NO PRINT")

    def _format_aura_session_metadata(self, entry):
        result = entry.get("result") or {}
        parts = []
        if result.get("tier"):
            parts.append(str(result["tier"]))
        rarity = result.get("rarity")
        if rarity:
            try:
                parts.append(f"1 in {int(rarity):,}")
            except (TypeError, ValueError, OverflowError):
                pass
        native_biome_value = result.get("native_biomes")
        if native_biome_value is None:
            native_biome_value = result.get("native_biome")
        native_biomes = normalize_native_biomes(native_biome_value)
        if native_biomes:
            parts.append(f"Native · {', '.join(native_biomes)}")
        native_periods = normalize_time_periods(result.get("native_periods"))
        if native_periods and len(native_periods) < 2:
            parts.append(
                f"Time · {' / '.join(period.title() for period in native_periods)}"
            )
        breakdown = entry.get("breakthrough_counts") or {}
        if breakdown.get("breakthrough"):
            parts.append(f"Breakthrough ×{breakdown['breakthrough']}")
        if breakdown.get("regular"):
            parts.append(f"Non-breakthrough ×{breakdown['regular']}")
        if native_biomes and not (
            breakdown.get("breakthrough") or breakdown.get("regular")
        ):
            if result.get("biome_exclusive") is None:
                parts.append("Breakthrough · unconfigured")
            elif not result.get("biome_at_roll"):
                parts.append("Breakthrough · biome unknown")
            elif native_periods and len(native_periods) < 2 and not result.get("time_period_at_roll"):
                parts.append("Breakthrough · in-game time unknown")
        if not parts:
            parts.append("Click to view Sol's RNG Wiki details")
        return " · ".join(parts)

    def record_aura_found(self, result, first_capture=None):
        name = str(result.get("name") or "Unknown aura").strip()
        key = name.casefold()
        reference = self._aura_reference_metadata(name)
        result = dict(result or {})
        native_biome_value = result.get("native_biomes")
        if native_biome_value is None:
            native_biome_value = result.get("native_biome")
        native_biomes = normalize_native_biomes(native_biome_value)
        if not native_biomes:
            reference_biome_value = reference.get("native_biomes")
            if reference_biome_value is None:
                reference_biome_value = reference.get("native_biome")
            native_biomes = normalize_native_biomes(reference_biome_value)
        native_biome = (
            native_biomes[0] if len(native_biomes) == 1 else None
        )
        biome_exclusive = (
            result.get("biome_exclusive")
            if "biome_exclusive" in result
            else reference.get("biome_exclusive")
        )
        biome_at_roll = result.get("biome_at_roll")
        native_periods_value = result.get("native_periods")
        if native_periods_value is None:
            native_periods_value = reference.get("native_periods")
        native_periods = normalize_time_periods(native_periods_value)
        time_period_at_roll = result.get("time_period_at_roll")
        result["native_biome"] = native_biome
        result["native_biomes"] = native_biomes
        result["native_periods"] = native_periods
        result["biome_exclusive"] = biome_exclusive
        result["biome_at_roll"] = biome_at_roll
        result["time_period_at_roll"] = time_period_at_roll
        result["breakthrough"] = classify_breakthrough(
            native_biomes,
            biome_exclusive,
            biome_at_roll,
            native_periods=native_periods,
            current_period=time_period_at_roll,
        )

        entry = self._aura_session_counts.get(key)
        if entry is None:
            if self.aura_session_rows.indexOf(self.aura_session_empty) >= 0:
                self.aura_session_rows.removeWidget(self.aura_session_empty)
                self.aura_session_empty.hide()

            row = ClickableFrame()
            row.setObjectName("AuraSessionRow")
            row.setCursor(Qt.PointingHandCursor)
            row.setToolTip("Click to view this aura's Sol's RNG Wiki details.")
            row.clicked.connect(
                lambda current_key=key:
                    self.open_aura_session_details(current_key)
            )
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(12, 9, 12, 9)
            row_layout.setSpacing(12)

            preview_label = QLabel()
            preview_label.setObjectName("AuraSessionPreview")
            preview_label.setFixedSize(92, 58)
            preview_label.setAlignment(Qt.AlignCenter)
            preview_label.setStyleSheet(
                "background:#061521; border:1px solid #1b465c; "
                "border-radius:7px; color:#7893a4; font-size:8pt;"
            )
            preview_label.setAttribute(Qt.WA_TransparentForMouseEvents, True)
            self._set_session_preview(preview_label, first_capture)

            name_label = QLabel(name)
            name_label.setObjectName("AuraSessionName")
            name_label.setAttribute(Qt.WA_TransparentForMouseEvents, True)
            metadata_label = QLabel()
            metadata_label.setObjectName("AuraSessionMeta")
            metadata_label.setWordWrap(True)
            metadata_label.setAttribute(Qt.WA_TransparentForMouseEvents, True)
            count_label = QLabel("x1")
            count_label.setObjectName("AuraSessionCount")
            count_label.setAlignment(Qt.AlignCenter)
            count_label.setAttribute(Qt.WA_TransparentForMouseEvents, True)

            text_column = QVBoxLayout()
            text_column.setSpacing(3)
            text_column.addWidget(name_label)
            text_column.addWidget(metadata_label)
            row_layout.addWidget(preview_label)
            row_layout.addLayout(text_column, 1)
            row_layout.addWidget(count_label)

            insert_at = max(0, self.aura_session_rows.count() - 1)
            self.aura_session_rows.insertWidget(insert_at, row)
            self._refresh_ambience_styles()
            entry = {
                "count": 0,
                "row": row,
                "count_label": count_label,
                "preview_label": preview_label,
                "metadata_label": metadata_label,
                "result": dict(result),
                "first_capture": first_capture,
                "breakthrough_counts": {
                    "breakthrough": 0,
                    "regular": 0,
                },
            }
            self._aura_session_counts[key] = entry
        elif not entry.get("first_capture") and first_capture:
            # Keep the first usable print for this aura in the session.
            entry["first_capture"] = first_capture
            self._set_session_preview(entry["preview_label"], first_capture)

        entry["count"] += 1
        self._aura_session_total += 1
        if result.get("breakthrough") is True:
            entry["breakthrough_counts"]["breakthrough"] += 1
        elif result.get("breakthrough") is False and result.get("native_biomes"):
            entry["breakthrough_counts"]["regular"] += 1
        entry["metadata_label"].setText(
            self._format_aura_session_metadata(entry)
        )
        entry["count_label"].setText(f"x{entry['count']}")

        unique_count = len(self._aura_session_counts)
        self.aura_session_summary.setText(
            f"{self._aura_session_total} rolls · "
            f"{unique_count} unique aura{'s' if unique_count != 1 else ''} found this session"
        )
        self.tracked_auras_metric_value.setText(str(unique_count))
        self.tracked_auras_metric_note.setText(
            f"{self._aura_session_total} total aura rolls this session"
        )
        return entry["count"]

    def open_aura_session_details(self, key):
        """Open a non-blocking details dialog and load its Wiki content off-thread."""
        entry = self._aura_session_counts.get(str(key))
        if not entry:
            return

        result = entry.get("result") or {}
        name = str(result.get("name") or "Unknown aura")
        dialog = QDialog(self)
        dialog.setWindowTitle(f"{name} · Aura details")
        dialog.resize(820, 620)
        dialog.setMinimumSize(680, 500)
        dialog_layout = QVBoxLayout(dialog)
        dialog_layout.setContentsMargins(18, 16, 18, 16)
        dialog_layout.setSpacing(10)

        heading = QLabel(name)
        heading.setObjectName("CardTitle")
        heading.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        dialog_layout.addWidget(heading)

        facts = []
        if result.get("tier"):
            facts.append(str(result["tier"]))
        rarity = result.get("rarity")
        if rarity:
            try:
                facts.append(f"1 in {int(rarity):,}")
            except (TypeError, ValueError, OverflowError):
                pass
        if result.get("biome_at_roll"):
            facts.append(f"Biome · {result['biome_at_roll']}")
        if result.get("time_period_at_roll"):
            facts.append(
                f"Time at roll · {str(result['time_period_at_roll']).title()}"
            )
        native_biome_value = result.get("native_biomes")
        if native_biome_value is None:
            native_biome_value = result.get("native_biome")
        native_biomes = normalize_native_biomes(native_biome_value)
        if native_biomes:
            facts.append(f"Native biomes · {', '.join(native_biomes)}")
        native_periods = normalize_time_periods(result.get("native_periods"))
        if native_periods:
            facts.append(
                "Available time · "
                + " / ".join(period.title() for period in native_periods)
            )
        if result.get("breakthrough") is True:
            facts.append("BREAKTHROUGH")
        elif result.get("breakthrough") is False and native_biomes:
            facts.append("NON-BREAKTHROUGH")
        else:
            if native_biomes and not result.get("biome_at_roll"):
                facts.append("Breakthrough status · biome unavailable")
            elif native_periods and len(native_periods) < 2 and not result.get("time_period_at_roll"):
                facts.append("Breakthrough status · in-game time unavailable")
            else:
                facts.append("Breakthrough status · not configured")
        counts = entry.get("breakthrough_counts") or {}
        if counts.get("breakthrough") or counts.get("regular"):
            facts.append(
                f"Session outcomes · BT {counts.get('breakthrough', 0)}"
                f" / non-BT {counts.get('regular', 0)}"
            )
        facts_label = QLabel(" · ".join(facts) or "Local aura match")
        facts_label.setObjectName("Muted")
        facts_label.setWordWrap(True)
        dialog_layout.addWidget(facts_label)

        image_row = QHBoxLayout()
        image_row.setSpacing(12)
        first_print = QLabel()
        first_print.setAlignment(Qt.AlignCenter)
        first_print.setMinimumSize(300, 190)
        first_print.setStyleSheet(
            "background:#061521; border:1px solid #1b465c; border-radius:8px; "
            "color:#7893a4; padding:5px;"
        )
        first_pixmap = QPixmap()
        if entry.get("first_capture") and first_pixmap.loadFromData(
            entry["first_capture"]
        ):
            first_print.setPixmap(
                first_pixmap.scaled(
                    410, 260,
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation,
                )
            )
        else:
            first_print.setText("First aura print unavailable")
        first_column = QVBoxLayout()
        first_title = QLabel("First captured aura print")
        first_title.setObjectName("SmallMuted")
        first_column.addWidget(first_title)
        first_column.addWidget(first_print, 1)
        image_row.addLayout(first_column, 3)

        wiki_preview = QLabel("Loading Wiki preview…")
        wiki_preview.setAlignment(Qt.AlignCenter)
        wiki_preview.setMinimumSize(180, 190)
        wiki_preview.setStyleSheet(
            "background:#061521; border:1px solid #1b465c; border-radius:8px; "
            "color:#7893a4; padding:5px;"
        )
        wiki_column = QVBoxLayout()
        wiki_title = QLabel("Sol's RNG Wiki preview")
        wiki_title.setObjectName("SmallMuted")
        wiki_column.addWidget(wiki_title)
        wiki_column.addWidget(wiki_preview, 1)
        image_row.addLayout(wiki_column, 2)
        dialog_layout.addLayout(image_row, 1)

        description_title = QLabel("Wiki information")
        description_title.setObjectName("CardTitle")
        description_label = QLabel("Loading aura information from the Wiki…")
        description_label.setObjectName("Muted")
        description_label.setWordWrap(True)
        description_label.setTextInteractionFlags(
            Qt.TextSelectableByMouse
        )
        dialog_layout.addWidget(description_title)
        dialog_layout.addWidget(description_label)

        bottom_row = QHBoxLayout()
        bottom_row.addStretch()
        wiki_button = MotionButton("Open Sol's RNG Wiki")
        wiki_button.setObjectName("SecondaryButton")
        wiki_button.setEnabled(False)
        close_button = MotionButton("Close")
        close_button.setObjectName("SecondaryButton")
        close_button.clicked.connect(dialog.close)
        bottom_row.addWidget(wiki_button)
        bottom_row.addWidget(close_button)
        dialog_layout.addLayout(bottom_row)

        dialog_token = id(dialog)
        self._aura_detail_dialogs[dialog_token] = {
            "dialog": dialog,
            "description": description_label,
            "preview": wiki_preview,
            "wiki_button": wiki_button,
            "facts": facts_label,
        }
        dialog.finished.connect(
            lambda _result, token=dialog_token:
                self._aura_detail_dialogs.pop(token, None)
        )
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

        worker = FunctionWorker(
            lambda: fetch_wiki_aura_details(name)
        )
        worker_token = id(worker)
        self._aura_detail_workers[worker_token] = worker
        worker.signals.finished.connect(
            lambda metadata, token=worker_token, target=dialog_token:
                self._on_aura_wiki_details_loaded(token, target, metadata)
        )
        worker.signals.failed.connect(
            lambda message, token=worker_token, target=dialog_token:
                self._on_aura_wiki_details_failed(token, target, message)
        )
        self.thread_pool.start(worker)

    def _on_aura_wiki_details_loaded(self, worker_token, dialog_token, metadata):
        self._aura_detail_workers.pop(worker_token, None)
        context = self._aura_detail_dialogs.get(dialog_token)
        if context is None:
            return
        dialog = context["dialog"]
        description_label = context["description"]
        preview_label = context["preview"]
        wiki_button = context["wiki_button"]
        facts_label = context["facts"]
        metadata = metadata if isinstance(metadata, dict) else {}
        description_label.setText(
            str(metadata.get("description") or
                "No description was available on the Sol's RNG Wiki.")
        )
        if metadata.get("rarity"):
            existing_facts = facts_label.text()
            try:
                rarity_text = f"1 in {int(metadata['rarity']):,}"
            except (TypeError, ValueError, OverflowError):
                rarity_text = ""
            if rarity_text and rarity_text not in existing_facts:
                facts_label.setText(
                    (existing_facts + " · " if existing_facts else "")
                    + "Wiki rarity · " + rarity_text
                )
        image_bytes = metadata.get("image_bytes")
        if image_bytes:
            pixmap = QPixmap()
            if pixmap.loadFromData(image_bytes):
                preview_label.setPixmap(
                    pixmap.scaled(
                        320, 260,
                        Qt.KeepAspectRatio,
                        Qt.SmoothTransformation,
                    )
                )
                preview_label.setText("")
            else:
                preview_label.setText("Wiki preview unavailable")
        else:
            preview_label.setText("Wiki preview unavailable")
        wiki_url = str(metadata.get("url") or "")
        if wiki_url.startswith("https://"):
            wiki_button.setEnabled(True)
            wiki_button.clicked.connect(
                lambda _checked=False, target=wiki_url:
                    QDesktopServices.openUrl(QUrl(target))
            )

    def _on_aura_wiki_details_failed(
        self, worker_token, dialog_token, message,
    ):
        self._aura_detail_workers.pop(worker_token, None)
        context = self._aura_detail_dialogs.get(dialog_token)
        if context is not None:
            context["description"].setText(
                "Jane could not load the Wiki details. "
                + str(message or "Unknown error")[:200]
            )

    def clear_aura_session(self):
        while self.aura_session_rows.count():
            item = self.aura_session_rows.takeAt(0)
            widget = item.widget()
            if widget is not None and widget is not self.aura_session_empty:
                widget.deleteLater()
        self._aura_session_counts.clear()
        self._aura_session_total = 0
        self.aura_session_empty.show()
        self.aura_session_rows.addWidget(self.aura_session_empty)
        self.aura_session_rows.addStretch(1)
        self.aura_session_summary.setText(
            "0 rolls · 0 unique auras found this session"
        )
        self.tracked_auras_metric_value.setText("0")
        self.tracked_auras_metric_note.setText("No aura rolls this session")

    def build_placeholder(self, title_text, description_text):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 0)

        card = Card()
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(24, 24, 24, 24)

        heading = QLabel(title_text)
        heading.setObjectName("CardTitle")
        description = QLabel(description_text)
        description.setObjectName("Muted")
        description.setWordWrap(True)
        empty = QLabel("Nothing to show yet.")
        empty.setObjectName("EmptyState")
        empty.setAlignment(Qt.AlignCenter)

        card_layout.addWidget(heading)
        card_layout.addWidget(description)
        card_layout.addWidget(empty, 1)
        layout.addWidget(card, 1)
        return page


    def save_auto_updates_preference(self, enabled):
        self._auto_updates_enabled = bool(enabled)
        self.user_settings.setValue(
            "updates/automatic", self._auto_updates_enabled
        )
        self.user_settings.sync()
        if hasattr(self, "update_check_timer"):
            if self._auto_updates_enabled:
                self.update_check_timer.start()
                QTimer.singleShot(800, self.check_for_updates)
            else:
                self.update_check_timer.stop()

    def check_for_updates(self, manual=False):
        if self._app_minimized:
            if not manual:
                self._deferred_update_check = True
            return

        if self._update_check_worker is not None:
            if manual:
                QMessageBox.information(
                    self, "Update check", "Jane is already checking GitHub."
                )
            return

        self._manual_update_check = bool(manual)
        worker = FunctionWorker(lambda: check_for_update(BASE_DIR))
        worker.signals.finished.connect(self._on_update_check_finished)
        worker.signals.failed.connect(self._on_update_check_failed)
        self._update_check_worker = worker
        self.thread_pool.start(worker)

    def _on_update_check_finished(self, result):
        self._update_check_worker = None
        manual = self._manual_update_check
        self._manual_update_check = False

        if not isinstance(result, dict):
            if manual:
                QMessageBox.warning(
                    self, "Update check", "Jane received an invalid update response."
                )
            return

        if not result.get("available"):
            if manual:
                QMessageBox.information(
                    self, "Jane is up to date",
                    "You already have the latest version from GitHub."
                )
            return

        if not manual and not self._auto_updates_enabled:
            return

        deferred_sha = self.user_settings.value(
            "updates/deferred_sha", "", type=str
        )
        if not manual and deferred_sha == result.get("remote_sha"):
            return

        self._pending_update_info = result
        import_running = (
            self.cutscene_import_process is not None
            and self.cutscene_import_process.state()
            != QProcess.ProcessState.NotRunning
        )
        if self.monitoring_active or import_running:
            if self.tray_icon is not None:
                self.tray_icon.showMessage(
                    "Jane update available",
                    f"About {format_data_size(result.get('estimated_bytes'))}. "
                    "Jane will offer the update when monitoring/import is idle.",
                    QSystemTrayIcon.MessageIcon.Information,
                    7000,
                )
            return
        self._show_update_available_dialog()

    def _on_update_check_failed(self, message):
        self._update_check_worker = None
        manual = self._manual_update_check
        self._manual_update_check = False
        if manual:
            QMessageBox.warning(self, "Update check failed", str(message))

    def _show_update_available_dialog(self):
        update = self._pending_update_info
        if not update:
            return

        estimate = format_data_size(update.get("estimated_bytes"))
        if update.get("estimated_bytes") is None:
            size_line = (
                "Estimated download size: unavailable. Jane could not read the "
                "private repository's file-size details, but GitHub access is "
                "still available through Git."
            )
        else:
            size_line = f"Estimated download: about {estimate}"

        messages = update.get("commit_messages") or []
        changes = "\n".join(f"• {item}" for item in messages[:3])
        details = (
            f"GitHub version: {update.get('remote_sha', '')[:7]}\n"
            f"Commits to install: {update.get('ahead_by', 'unknown')}\n"
            f"{size_line}\n\n"
            "Jane will close, update its files, preserve your local aura library, "
            "and reopen automatically."
        )
        if changes:
            details += f"\n\nWhat's included:\n{changes}"

        dialog = QMessageBox(self)
        dialog.setWindowTitle("Jane update available")
        dialog.setIcon(QMessageBox.Icon.Information)
        dialog.setText("A newer version of Jane is available on GitHub.")
        dialog.setInformativeText(details)
        update_button = dialog.addButton(
            "Update & restart", QMessageBox.ButtonRole.AcceptRole
        )
        later_button = dialog.addButton(
            "Later", QMessageBox.ButtonRole.RejectRole
        )
        dialog.exec()

        if dialog.clickedButton() == update_button:
            self.user_settings.remove("updates/deferred_sha")
            self.start_update_install(update)
        elif dialog.clickedButton() == later_button:
            self.user_settings.setValue(
                "updates/deferred_sha", update.get("remote_sha", "")
            )
            self.user_settings.sync()

    def start_update_install(self, update):
        if self.monitoring_active:
            QMessageBox.information(
                self, "Stop monitoring first",
                "Stop Jane's Roblox monitoring before installing an update."
            )
            return

        if (
            self.cutscene_import_process is not None
            and self.cutscene_import_process.state()
            != QProcess.ProcessState.NotRunning
        ):
            QMessageBox.information(
                self, "Import in progress",
                "Let the local video import finish before updating Jane."
            )
            return

        helper_path = BASE_DIR / "tools" / "update_helper.py"
        target_sha = str(update.get("remote_sha") or "")
        if not helper_path.is_file() or len(target_sha) != 40:
            QMessageBox.warning(
                self, "Update unavailable",
                "Jane could not prepare the update helper. No files were changed."
            )
            return

        command = [
            sys.executable,
            str(helper_path),
            "--parent-pid", str(os.getpid()),
            "--target-sha", target_sha,
            "--restart-args", json.dumps(sys.argv[1:]),
        ]
        creation_flags = 0
        if sys.platform == "win32":
            creation_flags = (
                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                | getattr(subprocess, "DETACHED_PROCESS", 0)
                | getattr(subprocess, "CREATE_NO_WINDOW", 0)
            )

        try:
            subprocess.Popen(
                command,
                cwd=str(BASE_DIR),
                close_fds=True,
                creationflags=creation_flags,
            )
        except OSError as exc:
            QMessageBox.warning(
                self, "Could not start updater",
                f"Jane could not start its update helper.\n\n{exc}"
            )
            return

        self.close()

    def build_detection_debugger_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(10)

        controls = Card()
        controls_layout = QVBoxLayout(controls)
        controls_layout.setContentsMargins(16, 13, 16, 13)
        controls_layout.setSpacing(8)

        top = QHBoxLayout()
        title = QLabel("Live detection capture")
        title.setObjectName("CardTitle")
        top.addWidget(title)
        top.addStretch()

        clear_button = MotionButton("Clear")
        clear_button.setObjectName("SecondaryButton")
        clear_button.setFixedWidth(86)
        clear_button.clicked.connect(self.clear_detection_debug)
        top.addWidget(clear_button)

        export_button = MotionButton("Export debug bundle")
        export_button.setObjectName("PrimaryButton")
        export_button.setFixedWidth(174)
        export_button.clicked.connect(self.export_detection_debug_bundle)
        top.addWidget(export_button)

        self.debugger_status_label = QLabel(self._detection_debug_status)
        self.debugger_status_label.setObjectName("SmallMuted")
        self.debugger_status_label.setWordWrap(True)
        self.debugger_star_status_label = QLabel(self._star_detection_status)
        self.debugger_star_status_label.setObjectName("EyebrowAccent")
        self.debugger_star_status_label.setWordWrap(True)
        self.debugger_performance_label = QLabel(
            "Jane CPU: measuring… · OpenGL renderer starting · Ocean update / Paint: waiting"
        )
        self.debugger_performance_label.setObjectName("SmallMuted")
        self.debugger_performance_label.setWordWrap(True)

        counts = QHBoxLayout()
        self.debugger_capture_count = QLabel("0 captured frames")
        self.debugger_capture_count.setObjectName("Muted")
        self.debugger_vfe_state = QLabel("VFE: waiting")
        self.debugger_vfe_state.setObjectName("Muted")
        self.debugger_chromatic_state = QLabel("Chromatic: waiting")
        self.debugger_chromatic_state.setObjectName("Muted")
        counts.addWidget(self.debugger_capture_count)
        counts.addStretch()
        counts.addWidget(self.debugger_vfe_state)
        counts.addSpacing(14)
        counts.addWidget(self.debugger_chromatic_state)

        controls_layout.addLayout(top)
        controls_layout.addWidget(self.debugger_status_label)
        controls_layout.addWidget(self.debugger_star_status_label)
        controls_layout.addWidget(self.debugger_performance_label)
        controls_layout.addLayout(counts)
        layout.addWidget(controls)

        timeline_card = Card()
        timeline_layout = QVBoxLayout(timeline_card)
        timeline_layout.setContentsMargins(14, 11, 14, 11)
        timeline_layout.setSpacing(7)

        timeline_title = QLabel("Captured frame timeline")
        timeline_title.setObjectName("CardTitle")
        timeline_note = QLabel(
            "Select a thumbnail to inspect that exact capture and its measurements. "
            "Jane keeps a compact sample of the reveal locally in memory."
        )
        timeline_note.setObjectName("SmallMuted")
        timeline_note.setWordWrap(True)

        self.debugger_timeline = QListWidget()
        self.debugger_timeline.setViewMode(QListWidget.ViewMode.IconMode)
        self.debugger_timeline.setIconSize(QSize(132, 74))
        self.debugger_timeline.setGridSize(QSize(148, 104))
        self.debugger_timeline.setFixedHeight(126)
        self.debugger_timeline.setSpacing(4)
        self.debugger_timeline.setWrapping(False)
        self.debugger_timeline.setHorizontalScrollBarPolicy(
            Qt.ScrollBarAsNeeded
        )
        self.debugger_timeline.setVerticalScrollBarPolicy(
            Qt.ScrollBarAlwaysOff
        )
        self.debugger_timeline.setStyleSheet(
            "QListWidget { background:#071927; border:1px solid #1b465c; "
            "border-radius:9px; padding:5px; } "
            "QListWidget::item { color:#c9e1ee; border-radius:6px; padding:3px; } "
            "QListWidget::item:selected { background:#174660; border:1px solid #4ba9cb; }"
        )
        self.debugger_timeline.currentItemChanged.connect(
            self.render_detection_debug_selection
        )

        timeline_layout.addWidget(timeline_title)
        timeline_layout.addWidget(timeline_note)
        timeline_layout.addWidget(self.debugger_timeline)
        layout.addWidget(timeline_card)

        inspection_row = QHBoxLayout()
        inspection_row.setSpacing(10)

        image_card = Card()
        image_layout = QVBoxLayout(image_card)
        image_layout.setContentsMargins(14, 12, 14, 12)
        image_layout.setSpacing(8)
        image_title = QLabel("Selected frame · tracked star overlay")
        image_title.setObjectName("CardTitle")

        self.debugger_frame_preview = QLabel(
            "Captured frames will appear here when a reveal starts."
        )
        self.debugger_frame_preview.setAlignment(Qt.AlignCenter)
        self.debugger_frame_preview.setMinimumSize(390, 240)
        self.debugger_frame_preview.setStyleSheet(
            "background:#061521; border:1px solid #1b465c; border-radius:8px; "
            "color:#86a6ba; padding:6px;"
        )
        self.debugger_frame_preview.setScaledContents(False)

        crop_row = QHBoxLayout()
        crop_title = QLabel("Matched star crop")
        crop_title.setObjectName("SmallMuted")
        crop_row.addWidget(crop_title)
        crop_row.addStretch()
        self.debugger_crop_label = QLabel("No star match on this frame")
        self.debugger_crop_label.setObjectName("SmallMuted")
        crop_row.addWidget(self.debugger_crop_label)

        self.debugger_crop_preview = QLabel()
        self.debugger_crop_preview.setAlignment(Qt.AlignCenter)
        self.debugger_crop_preview.setMinimumHeight(92)
        self.debugger_crop_preview.setMaximumHeight(132)
        self.debugger_crop_preview.setMinimumWidth(150)
        self.debugger_crop_preview.setStyleSheet(
            "background:#061521; border:1px solid #1b465c; border-radius:8px;"
        )

        image_layout.addWidget(image_title)
        image_layout.addWidget(self.debugger_frame_preview, 1)
        image_layout.addLayout(crop_row)
        image_layout.addWidget(self.debugger_crop_preview, 0, Qt.AlignLeft)

        details_card = Card()
        details_layout = QVBoxLayout(details_card)
        details_layout.setContentsMargins(14, 12, 14, 12)
        details_layout.setSpacing(8)
        details_title = QLabel("Detector measurements and decision data")
        details_title.setObjectName("CardTitle")
        details_note = QLabel(
            "Raw diagnostic values from the recognizers: template scores, "
            "coordinates, RGB samples, color labels, timing windows and thresholds."
        )
        details_note.setObjectName("SmallMuted")
        details_note.setWordWrap(True)

        self.debugger_details = QPlainTextEdit()
        self.debugger_details.setReadOnly(True)
        self.debugger_details.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.debugger_details.setPlaceholderText(
            "Select a captured frame. Full VFE and Chromatic diagnostics "
            "will appear here after Jane finishes checking the reveal."
        )
        self.debugger_details.setStyleSheet(
            "QPlainTextEdit { background:#061521; color:#c8e0ed; "
            "border:1px solid #1b465c; border-radius:8px; padding:8px; "
            "font-family:Consolas; font-size:9pt; }"
        )

        details_layout.addWidget(details_title)
        details_layout.addWidget(details_note)
        details_layout.addWidget(self.debugger_details, 1)

        inspection_row.addWidget(image_card, 1)
        inspection_row.addWidget(details_card, 1)
        layout.addLayout(inspection_row, 1)
        return page

    @staticmethod
    def _debug_qimage(array):
        if not isinstance(array, np.ndarray) or array.size == 0:
            return None
        image = array
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.ndim == 3 and image.shape[2] >= 3:
            image = image[:, :, :3]
        else:
            return None
        image = np.ascontiguousarray(image, dtype=np.uint8)
        return QImage(
            image.data,
            image.shape[1],
            image.shape[0],
            image.strides[0],
            QImage.Format.Format_RGB888,
        ).copy()

    @staticmethod
    def _debug_json_safe(value):
        if isinstance(value, np.ndarray):
            return {
                "type": "image",
                "shape": list(value.shape),
                "dtype": str(value.dtype),
            }
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, dict):
            return {
                str(key): JaneWindow._debug_json_safe(item)
                for key, item in value.items()
                if key not in ("_white_reference",)
            }
        if isinstance(value, (list, tuple)):
            return [JaneWindow._debug_json_safe(item) for item in value]
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        return repr(value)

    def set_detection_debug_status(self, message):
        self._detection_debug_status = str(message)
        if hasattr(self, "debugger_status_label"):
            self.debugger_status_label.setText(self._detection_debug_status)

    def _append_detection_debug_timeline_item(
        self,
        record,
        make_current=False,
    ):
        timeline = self.debugger_timeline
        while timeline.count() >= 72:
            timeline.takeItem(0)

        image = self._debug_qimage(record["image"])
        if image is None:
            return

        pixmap = QPixmap.fromImage(image).scaled(
            132, 74, Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        item = QListWidgetItem(
            QIcon(pixmap),
            f"{float(record['elapsed_seconds']):.2f}s\n{str(record['phase'])}",
        )
        item.setData(Qt.UserRole, int(record["sequence"]))
        item.setToolTip(
            f"Capture #{record['sequence']} · frame {record['frame_index']} · "
            f"{record['elapsed_seconds']:.3f}s · {record['phase']}"
        )
        timeline.addItem(item)
        if make_current:
            timeline.setCurrentItem(item)

    def _refresh_detection_debug_timeline(self):
        if not hasattr(self, "debugger_timeline"):
            return

        timeline = self.debugger_timeline
        timeline.setUpdatesEnabled(False)
        timeline.clear()
        for record in self._detection_debug_frames:
            self._append_detection_debug_timeline_item(record)
        timeline.setUpdatesEnabled(True)

        if timeline.count():
            timeline.setCurrentRow(timeline.count() - 1)
        if hasattr(self, "debugger_capture_count"):
            self.debugger_capture_count.setText(
                f"{len(self._detection_debug_frames)} stored frame samples"
            )

    def record_detection_debug_frame(
        self,
        frame,
        frame_index,
        elapsed_seconds,
        phase,
    ):
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            return

        sequence = self._detection_debug_sequence
        self._detection_debug_sequence += 1
        # Keep every fifth capture: enough temporal detail for troubleshooting
        # without retaining hundreds of full-size frames in memory.
        if sequence % 5 != 0 and sequence != 1:
            return

        height, width = frame.shape[:2]
        scale = min(1.0, 360.0 / max(width, height))
        if scale < 1.0:
            frame = cv2.resize(
                frame,
                (
                    max(1, round(width * scale)),
                    max(1, round(height * scale)),
                ),
                interpolation=cv2.INTER_AREA,
            )
        stored = np.ascontiguousarray(frame[:, :, :3]).copy()
        record = {
            "sequence": int(sequence),
            "frame_index": int(frame_index),
            "elapsed_seconds": float(elapsed_seconds),
            "phase": str(phase),
            "image": stored,
        }

        was_following_latest = (
            not hasattr(self, "debugger_timeline")
            or self.debugger_timeline.currentRow()
            in (-1, self.debugger_timeline.count() - 1)
        )
        self._detection_debug_frames.append(record)
        if len(self._detection_debug_frames) > 72:
            self._detection_debug_frames.pop(0)

        diagnostics_visible = (
            hasattr(self, "pages")
            and self.pages.currentIndex() == 4
            and hasattr(self, "debugger_timeline")
        )
        if diagnostics_visible:
            self._append_detection_debug_timeline_item(
                record,
                make_current=was_following_latest,
            )
            if hasattr(self, "debugger_capture_count"):
                self.debugger_capture_count.setText(
                    f"{len(self._detection_debug_frames)} stored frame samples"
                )

    def render_detection_debug_selection(self, current, _previous=None):
        if current is None:
            if hasattr(self, "debugger_frame_preview"):
                self.debugger_frame_preview.setPixmap(QPixmap())
                self.debugger_frame_preview.setText(
                    "Captured frames will appear here when a reveal starts."
                )
                self.debugger_crop_preview.clear()
                self.debugger_crop_label.setText("No star match on this frame")
            return

        sequence = current.data(Qt.UserRole)
        record = next(
            (
                item for item in self._detection_debug_frames
                if item["sequence"] == sequence
            ),
            None,
        )
        if record is None:
            return

        analysis = self._detection_debug_analysis_by_frame.get(
            int(record["frame_index"])
        )
        preview_array = (
            analysis.get("image")
            if isinstance(analysis, dict) and analysis.get("image") is not None
            else record["image"]
        )
        qimage = self._debug_qimage(preview_array)
        if qimage is not None:
            self.debugger_frame_preview.setText("")
            self.debugger_frame_preview.setPixmap(
                QPixmap.fromImage(qimage).scaled(
                    self.debugger_frame_preview.size(),
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation,
                )
            )

        crop = analysis.get("star_crop") if isinstance(analysis, dict) else None
        crop_image = self._debug_qimage(crop)
        if crop_image is not None:
            self.debugger_crop_preview.setPixmap(
                QPixmap.fromImage(crop_image).scaled(
                    230, 120, Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
            )
            self.debugger_crop_label.setText("Matched crop available")
        else:
            self.debugger_crop_preview.setPixmap(QPixmap())
            self.debugger_crop_label.setText(
                "No matched star in this sampled frame"
            )

        selected = {
            "capture": {
                key: value for key, value in record.items()
                if key != "image"
            },
            "analysis_for_this_frame": (
                {
                    key: value for key, value in analysis.items()
                    if key not in ("image", "star_crop")
                }
                if isinstance(analysis, dict)
                else "This selected thumbnail was not one of the final analyzed samples."
            ),
            "run_summary": {
                "status": self._detection_debug_status,
                "vfe": self._detection_debug_vfe,
                "chromatic": self._detection_debug_chromatic,
                "final_result": self._detection_debug_result,
            },
        }
        self.debugger_details.setPlainText(
            json.dumps(
                self._debug_json_safe(selected),
                ensure_ascii=False,
                indent=2,
            )
        )

    def publish_detection_debug_result(self, result):
        result = result if isinstance(result, dict) else {}
        self._detection_debug_result = {
            key: value for key, value in result.items()
            if key not in (
                "_white_reference",
                "_virtual_fatal_error_reference",
            )
        }
        vfe = (
            result.get("_virtual_fatal_error_diagnostics")
            or result.get("virtual_sequence")
            or {}
        )
        chromatic = result.get("_chromatic_diagnostics") or {}
        if (
            not chromatic
            and result.get("recognition_basis") in (
                "chromatic_center_color_sequence",
                "chromatic_star_rgb",
            )
        ):
            chromatic = {
                key: value for key, value in result.items()
                if key not in (
                    "_virtual_fatal_error_diagnostics",
                    "virtual_sequence",
                )
            }
        self._detection_debug_vfe = dict(vfe) if isinstance(vfe, dict) else {}
        self._detection_debug_chromatic = (
            dict(chromatic) if isinstance(chromatic, dict) else {}
        )
        self._detection_debug_analysis_frames = list(
            self._detection_debug_vfe.get("debug_frames") or []
        )
        self._detection_debug_analysis_by_frame = {
            int(item["frame_index"]): item
            for item in self._detection_debug_analysis_frames
            if isinstance(item, dict) and "frame_index" in item
        }

        name = result.get("name") or "No aura confirmed"
        vfe_reason = self._detection_debug_vfe.get(
            "reason", "not evaluated"
        )
        chromatic_reason = self._detection_debug_chromatic.get(
            "reason", "not evaluated"
        )
        self.set_detection_debug_status(
            f"Analysis complete · result: {name} · "
            f"VFE: {vfe_reason} · Chromatic: {chromatic_reason}"
        )
        if hasattr(self, "debugger_vfe_state"):
            self.debugger_vfe_state.setText(
                "VFE: " + str(vfe_reason)
            )
            self.debugger_chromatic_state.setText(
                "Chromatic: " + str(chromatic_reason)
            )
        if (
            hasattr(self, "debugger_timeline")
            and self.debugger_timeline.count()
            and hasattr(self, "pages")
            and self.pages.currentIndex() == 4
        ):
            self.render_detection_debug_selection(
                self.debugger_timeline.currentItem()
            )

    def clear_detection_debug(self):
        self._detection_debug_frames.clear()
        self._detection_debug_sequence = 0
        self._detection_debug_vfe = {}
        self._detection_debug_chromatic = {}
        self._detection_debug_result = {}
        self._detection_debug_analysis_frames = []
        self._detection_debug_analysis_by_frame = {}
        if hasattr(self, "debugger_timeline"):
            self.debugger_timeline.clear()
            self.debugger_frame_preview.setPixmap(QPixmap())
            self.debugger_frame_preview.setText(
                "Waiting for the next captured frame."
            )
            self.debugger_crop_preview.setPixmap(QPixmap())
            self.debugger_crop_label.setText("No star match on this frame")
            self.debugger_details.clear()
            self.debugger_capture_count.setText("0 stored frame samples")
            self.debugger_vfe_state.setText("VFE: waiting")
            self.debugger_chromatic_state.setText("Chromatic: waiting")
        self.set_detection_debug_status(
            "Debug capture cleared. The next reveal will start a fresh timeline."
        )

    def export_detection_debug_bundle(self):
        if not self._detection_debug_frames:
            QMessageBox.information(
                self,
                "No capture data",
                "Jane has not stored any reveal frames yet. Start detection and wait for a reveal.",
            )
            return

        path, _selected = QFileDialog.getSaveFileName(
            self,
            "Export detection debug bundle",
            str(BASE_DIR / f"jane_detection_debug_{datetime.now():%Y%m%d_%H%M%S}.zip"),
            "ZIP archive (*.zip)",
        )
        if not path:
            return
        if not path.lower().endswith(".zip"):
            path += ".zip"

        report = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "status": self._detection_debug_status,
            "captures": [
                {
                    key: value for key, value in record.items()
                    if key != "image"
                }
                for record in self._detection_debug_frames
            ],
            "vfe": self._detection_debug_vfe,
            "chromatic": self._detection_debug_chromatic,
            "final_result": self._detection_debug_result,
        }
        try:
            with zipfile.ZipFile(
                path, "w", compression=zipfile.ZIP_DEFLATED
            ) as archive:
                archive.writestr(
                    "report.json",
                    json.dumps(
                        self._debug_json_safe(report),
                        ensure_ascii=False,
                        indent=2,
                    ),
                )
                for index, record in enumerate(self._detection_debug_frames):
                    image = record.get("image")
                    if isinstance(image, np.ndarray) and image.size:
                        ok, encoded = cv2.imencode(
                            ".jpg",
                            image,
                            [cv2.IMWRITE_JPEG_QUALITY, 92],
                        )
                        if ok:
                            archive.writestr(
                                f"captures/frame_{index:03d}_{record['elapsed_seconds']:.2f}s.jpg",
                                encoded.tobytes(),
                            )
                for index, record in enumerate(self._detection_debug_analysis_frames):
                    image = record.get("image")
                    if isinstance(image, np.ndarray) and image.size:
                        ok, encoded = cv2.imencode(".jpg", image)
                        if ok:
                            archive.writestr(
                                f"analysis/annotated_{index:03d}.jpg",
                                encoded.tobytes(),
                            )
                    crop = record.get("star_crop")
                    if isinstance(crop, np.ndarray) and crop.size:
                        ok, encoded = cv2.imencode(".png", crop)
                        if ok:
                            archive.writestr(
                                f"analysis/star_crop_{index:03d}.png",
                                encoded.tobytes(),
                            )
        except (OSError, ValueError, zipfile.BadZipFile) as exc:
            QMessageBox.warning(
                self, "Export failed", f"Could not create the debug bundle.\n\n{exc}"
            )
            return

        QMessageBox.information(
            self,
            "Debug bundle exported",
            f"Saved the captured frames and detector measurements to:\n{path}",
        )

    def build_settings(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(0)

        scroll = QScrollArea(page)
        scroll.setObjectName("SettingsScrollArea")
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setStyleSheet(
            "QScrollArea#SettingsScrollArea { "
            "background: transparent; border: none; }"
        )

        card = Card()
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(22, 20, 22, 20)
        card_layout.setSpacing(14)

        appearance_title = QLabel("Ocean ambience")
        appearance_title.setObjectName("CardTitle")
        appearance_note = QLabel(
            "Let the ocean follow your local clock, or preview day, afternoon and night."
        )
        appearance_note.setObjectName("Muted")
        appearance_note.setWordWrap(True)

        mode_row = QHBoxLayout()
        mode_row.setSpacing(8)
        mode_options = (
            ("real_time", "☀☾  Real time"),
            ("day", "☀  Day"),
            ("afternoon", "🌇  Afternoon"),
            ("night", "☾  Night"),
        )
        for mode, label in mode_options:
            mode_button = QPushButton(label)
            mode_button.setObjectName("AppearanceModeButton")
            mode_button.setCheckable(True)
            mode_button.setMinimumSize(116, 46)
            mode_button.setCursor(Qt.PointingHandCursor)
            mode_button.setChecked(self._appearance_mode == mode)
            mode_button.clicked.connect(
                lambda checked=False, selected=mode:
                    self.set_appearance_mode(selected)
            )
            self.appearance_mode_buttons[mode] = mode_button
            mode_row.addWidget(mode_button, 1)

        self.appearance_mode_note = QLabel()
        self.appearance_mode_note.setObjectName("SmallMuted")
        self._refresh_appearance_mode_note()

        title = QLabel("Macro configuration")
        title.setObjectName("CardTitle")
        note = QLabel(
            "Review these preferences before starting. In this build, Jane "
            "watches the Roblox window and compares reveal stars with your "
            "local image references. Jane does not press buttons or automate gameplay."
        )
        note.setObjectName("Muted")
        note.setWordWrap(True)

        self.notify_roll_checkbox = QCheckBox(
            "Show a Windows notification when the Roll button appears"
        )
        self.notify_roll_checkbox.setChecked(
            self.user_settings.value("macro/notify_roll", True, type=bool)
        )
        self.notify_aura_checkbox = QCheckBox(
            "Show a Windows notification when an aura is recognized"
        )
        self.notify_aura_checkbox.setChecked(
            self.user_settings.value("macro/notify_aura", True, type=bool)
        )

        self.aura_library_status_label = QLabel(
            "Aura library: checking local files…"
        )
        self.aura_library_status_label.setObjectName("SmallMuted")
        self.aura_library_status_label.setWordWrap(True)

        add_aura_button = MotionButton("Collect aura data")
        add_aura_button.setObjectName("PrimaryButton")
        add_aura_button.set_motion_icon_size(16)
        add_aura_button.setFixedWidth(250)
        add_aura_button.setMinimumHeight(44)
        add_aura_button.clicked.connect(self.add_custom_aura_reference)

        add_aura_note = QLabel(
            "Collect the star crop, full reveal context, rarity and biome details "
            "in a separate temporary dataset. It does not affect recognition."
        )
        add_aura_note.setObjectName("SmallMuted")
        add_aura_note.setWordWrap(True)

        export_aura_data_button = MotionButton("Export aura data (.zip)")
        export_aura_data_button.setObjectName("SecondaryButton")
        export_aura_data_button.set_motion_icon_size(16)
        export_aura_data_button.setFixedWidth(250)
        export_aura_data_button.setMinimumHeight(44)
        export_aura_data_button.clicked.connect(
            self.export_collected_aura_data
        )

        export_aura_data_note = QLabel(
            "Export the catalog and all referenced star/context images "
            "together in one portable ZIP archive."
        )
        export_aura_data_note.setObjectName("SmallMuted")
        export_aura_data_note.setWordWrap(True)

        manage_aura_data_button = MotionButton("View / delete aura data")
        manage_aura_data_button.setObjectName("SecondaryButton")
        manage_aura_data_button.set_motion_icon_size(16)
        manage_aura_data_button.setFixedWidth(250)
        manage_aura_data_button.setMinimumHeight(44)
        manage_aura_data_button.clicked.connect(self.manage_collected_aura_data)

        manage_aura_data_note = QLabel(
            "Browse saved aura names, rarity, biome/time details and image previews. "
            "Delete individual entries from the temporary dataset."
        )
        manage_aura_data_note.setObjectName("SmallMuted")
        manage_aura_data_note.setWordWrap(True)

        import_cutscene_button = MotionButton("Import local videos")
        import_cutscene_button.setObjectName("SecondaryButton")
        import_cutscene_button.set_motion_icon_size(16)
        import_cutscene_button.setFixedWidth(250)
        import_cutscene_button.setMinimumHeight(44)
        import_cutscene_button.clicked.connect(self.start_cutscene_import)

        import_cutscene_note = QLabel(
            "Choose MP4/WebM/MKV clips from your computer. Jane extracts "
            "star crops and reveal screenshots into its local library; "
            "the original videos stay where they are."
        )
        import_cutscene_note.setObjectName("SmallMuted")
        import_cutscene_note.setWordWrap(True)


        discord_title = QLabel("Discord aura notifications")
        discord_title.setObjectName("CardTitle")
        discord_note = QLabel(
            "Send recognized auras and biome detections to a Discord channel "
            "using the same saved webhook. Existing aura notifications also "
            "enable biome alerts; the biome option can enable them separately. "
            "NORMAL is ignored. Set an optional Discord mention for each regular "
            "biome below; event-exclusive biomes are intentionally excluded. "
            "A private-server join link is optional."
        )
        discord_note.setObjectName("Muted")
        discord_note.setWordWrap(True)

        self.discord_webhook_input = QLineEdit()
        self.discord_webhook_input.setObjectName("TextInput")
        self.discord_webhook_input.setMinimumHeight(42)
        self.discord_webhook_input.setPlaceholderText(
            "https://discord.com/api/webhooks/…"
        )
        self.discord_webhook_input.setEchoMode(QLineEdit.Password)
        self.discord_webhook_input.setText(self._discord_webhook_url)

        private_server_title = QLabel("Private server link (optional)")
        private_server_title.setObjectName("SectionLabel")
        self.discord_private_server_input = QLineEdit()
        self.discord_private_server_input.setObjectName("TextInput")
        self.discord_private_server_input.setMinimumHeight(38)
        self.discord_private_server_input.setPlaceholderText(
            "https://www.roblox.com/share?code=…&type=Server"
        )
        self.discord_private_server_input.setText(
            self.user_settings.value("discord/private_server_url", "", type=str)
        )
        private_server_note = QLabel(
            "Fallback invite link. Jane uses this only when automatic "
            "current-server detection is disabled or no live server is found."
        )
        private_server_note.setObjectName("SmallMuted")
        private_server_note.setWordWrap(True)

        self.auto_current_server_link_checkbox = QCheckBox(
            "Automatically detect and include my current Roblox server"
        )
        self.auto_current_server_link_checkbox.setChecked(
            self.user_settings.value(
                "discord/auto_current_server_link", True, type=bool
            )
        )
        self.roblox_server_link_status_label = QLabel(
            "Current server: checking Roblox logs…"
        )
        self.roblox_server_link_status_label.setObjectName("SmallMuted")
        self.roblox_server_link_status_label.setWordWrap(True)

        auto_server_link_note = QLabel(
            "Jane reads the local Roblox Player log for the Place ID and Job ID. "
            "The generated server-specific link uses Roblox's legacy instance "
            "join format and may not be honored by Roblox every time."
        )
        auto_server_link_note.setObjectName("SmallMuted")
        auto_server_link_note.setWordWrap(True)

        self.discord_notifications_checkbox = QCheckBox(
            "Send a Discord message whenever Jane recognizes an aura"
        )
        self.discord_notifications_checkbox.setChecked(
            self.user_settings.value(
                "discord/notifications_enabled", False, type=bool
            )
        )
        self.biome_notifications_checkbox = QCheckBox(
            "Send a Discord message whenever a new biome appears"
        )
        self.biome_notifications_checkbox.setChecked(
            self.user_settings.value(
                "discord/biome_notifications_enabled", False, type=bool
            )
        )

        biome_mentions_title = QLabel("Optional Discord mention per biome")
        biome_mentions_title.setObjectName("SectionLabel")
        biome_mentions_note = QLabel(
            "Enter @here, @everyone, a role mention such as <@&ROLE_ID>, "
            "or other text. Leave a field empty for no ping."
        )
        biome_mentions_note.setObjectName("SmallMuted")
        biome_mentions_note.setWordWrap(True)
        self.biome_mention_inputs = {}

        def add_biome_mention_fields(grid, biome_names):
            grid.setHorizontalSpacing(10)
            grid.setVerticalSpacing(6)
            for index, biome_name in enumerate(biome_names):
                row = index // 2
                column = (index % 2) * 2
                label = QLabel(biome_name.title())
                field = QLineEdit()
                field.setObjectName("TextInput")
                field.setMaximumHeight(34)
                field.setMaxLength(120)
                field.setPlaceholderText("No mention")
                setting_key = (
                    "discord/biome_mentions/"
                    + biome_name.casefold().replace(" ", "_")
                )
                field.setText(
                    self.user_settings.value(setting_key, "", type=str)
                )
                field.setToolTip(
                    "Optional text or Discord mention sent with this biome alert."
                )
                self.biome_mention_inputs[biome_name] = field
                grid.addWidget(label, row, column)
                grid.addWidget(field, row, column + 1)

        regular_biomes_title = QLabel("Regular biomes")
        regular_biomes_title.setObjectName("SectionLabel")
        regular_biome_mention_grid = QGridLayout()
        add_biome_mention_fields(
            regular_biome_mention_grid, BIOME_MENTION_REGULAR_NAMES
        )

        rare_biomes_title = QLabel("Rare biomes")
        rare_biomes_title.setObjectName("SectionLabel")
        rare_biome_mention_grid = QGridLayout()
        add_biome_mention_fields(
            rare_biome_mention_grid, BIOME_MENTION_RARE_NAMES
        )

        discord_buttons = QHBoxLayout()
        discord_buttons.setSpacing(8)
        save_discord_button = MotionButton("Save webhook")
        save_discord_button.setObjectName("PrimaryButton")
        save_discord_button.set_motion_icon_size(16)
        save_discord_button.setFixedWidth(170)
        save_discord_button.setMinimumHeight(44)
        save_discord_button.clicked.connect(
            self.save_discord_webhook_settings
        )
        self.discord_test_button = MotionButton("Send test message")
        self.discord_test_button.setObjectName("SecondaryButton")
        self.discord_test_button.set_motion_icon_size(16)
        self.discord_test_button.setFixedWidth(190)
        self.discord_test_button.setMinimumHeight(44)
        self.discord_test_button.clicked.connect(self.test_discord_webhook)
        discord_buttons.addWidget(save_discord_button)
        discord_buttons.addWidget(self.discord_test_button)
        discord_buttons.addStretch(1)

        initial_discord_status = (
            "Saved webhook could not be decrypted. Enter it again."
            if self._discord_secret_load_error
            else "Webhook saved securely."
            if self._discord_webhook_url
            else "No Discord webhook configured."
        )
        self.discord_webhook_status_label = QLabel(initial_discord_status)
        self.discord_webhook_status_label.setObjectName("SmallMuted")
        self.discord_webhook_status_label.setWordWrap(True)

        updates_title = QLabel("Jane updates")
        updates_title.setObjectName("CardTitle")
        updates_note = QLabel(
            "Jane can check GitHub for new versions and update itself. "
            "Updates show an estimated download size before installation."
        )
        updates_note.setObjectName("Muted")
        updates_note.setWordWrap(True)

        self.auto_updates_checkbox = QCheckBox(
            "Automatically check GitHub for Jane updates"
        )
        self.auto_updates_checkbox.setChecked(self._auto_updates_enabled)
        self.auto_updates_checkbox.toggled.connect(
            self.save_auto_updates_preference
        )

        check_updates_button = MotionButton("Check for updates now")
        check_updates_button.setObjectName("SecondaryButton")
        check_updates_button.set_motion_icon_size(16)
        check_updates_button.setFixedWidth(230)
        check_updates_button.setMinimumHeight(44)
        check_updates_button.clicked.connect(
            lambda: self.check_for_updates(manual=True)
        )

        self.settings_saved_note = QLabel(
            "Configuration saved."
            if self.user_settings.value("macro/configured", False, type=bool)
            else "Not configured yet."
        )
        self.settings_saved_note.setObjectName("SmallMuted")

        save_button = MotionButton("Save configuration")
        save_button.setObjectName("PrimaryButton")
        save_button.set_motion_icon_size(16)
        save_button.setFixedWidth(190)
        save_button.setMinimumHeight(44)
        save_button.clicked.connect(self.save_macro_configuration)

        card_layout.addWidget(appearance_title)
        card_layout.addWidget(appearance_note)
        card_layout.addLayout(mode_row)
        card_layout.addWidget(self.appearance_mode_note)
        card_layout.addSpacing(6)
        card_layout.addWidget(updates_title)
        card_layout.addWidget(updates_note)
        card_layout.addWidget(self.auto_updates_checkbox)
        card_layout.addWidget(check_updates_button, 0, Qt.AlignLeft)
        card_layout.addSpacing(6)
        card_layout.addWidget(title)
        card_layout.addWidget(note)
        card_layout.addSpacing(8)
        card_layout.addWidget(self.notify_roll_checkbox)
        card_layout.addWidget(self.notify_aura_checkbox)
        card_layout.addSpacing(6)
        card_layout.addWidget(discord_title)
        card_layout.addWidget(discord_note)
        card_layout.addWidget(self.discord_webhook_input)
        card_layout.addWidget(private_server_title)
        card_layout.addWidget(self.discord_private_server_input)
        card_layout.addWidget(private_server_note)
        card_layout.addWidget(self.auto_current_server_link_checkbox)
        card_layout.addWidget(self.roblox_server_link_status_label)
        card_layout.addWidget(auto_server_link_note)
        card_layout.addWidget(self.discord_notifications_checkbox)
        card_layout.addWidget(self.biome_notifications_checkbox)
        card_layout.addWidget(biome_mentions_title)
        card_layout.addWidget(biome_mentions_note)
        card_layout.addWidget(regular_biomes_title)
        card_layout.addLayout(regular_biome_mention_grid)
        card_layout.addWidget(rare_biomes_title)
        card_layout.addLayout(rare_biome_mention_grid)
        card_layout.addLayout(discord_buttons)
        card_layout.addWidget(self.discord_webhook_status_label)
        card_layout.addSpacing(4)
        card_layout.addWidget(add_aura_button, 0, Qt.AlignLeft)
        card_layout.addWidget(add_aura_note)
        card_layout.addWidget(export_aura_data_button, 0, Qt.AlignLeft)
        card_layout.addWidget(export_aura_data_note)
        card_layout.addWidget(manage_aura_data_button, 0, Qt.AlignLeft)
        card_layout.addWidget(manage_aura_data_note)
        card_layout.addWidget(import_cutscene_button, 0, Qt.AlignLeft)
        card_layout.addWidget(import_cutscene_note)
        card_layout.addWidget(self.aura_library_status_label)
        card_layout.addWidget(save_button, 0, Qt.AlignLeft)
        card_layout.addWidget(self.settings_saved_note)
        card_layout.addStretch()

        card.adjustSize()
        card.setMinimumHeight(card.sizeHint().height())
        scroll.setWidget(card)
        layout.addWidget(scroll, 1)
        return page

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange:
            self._handle_minimized_state(self.isMinimized())

    def _handle_minimized_state(self, minimized):
        """Suspend recurring work while minimized and restore it on show."""
        minimized = bool(minimized)
        if minimized == self._app_minimized:
            return

        if minimized:
            self._app_minimized = True
            self._minimized_monitoring_was_active = self.monitoring_active
            self._suspended_ui_timers = []
            detection_timers = (
                getattr(self, "roll_detection_timer", None),
                getattr(self, "star_scan_capture_timer", None),
                getattr(self, "aura_capture_timer", None),
                getattr(self, "capture_result_timer", None),
                getattr(self, "hotkey_poll_timer", None),
            )
            for timer in self.findChildren(QTimer):
                if any(timer is item for item in detection_timers):
                    continue
                if not timer.isActive():
                    continue
                self._suspended_ui_timers.append((
                    timer,
                    timer.isSingleShot(),
                    timer.interval(),
                    max(1, timer.remainingTime()),
                ))
                timer.stop()

            if self.monitoring_active:
                self.stop_monitoring()
                self.set_monitor_status("Paused while Jane is minimized")
                self.set_star_detection_status(
                    "STAR SCAN PAUSED · Jane is minimized."
                )

            if hasattr(self, "hotkey_poll_timer"):
                self.hotkey_poll_timer.stop()
            if self._hotkey_user32 is not None:
                for hotkey_id in self._registered_hotkeys:
                    self._hotkey_user32.UnregisterHotKey(None, hotkey_id)
            self._registered_hotkeys.clear()
            self._performance_last_wall = time.monotonic()
            self._performance_last_process = time.process_time()
            return

        self._app_minimized = False
        now = time.monotonic()
        self._performance_last_wall = now
        self._performance_last_process = time.process_time()
        if self.ambient_background is not None:
            self.ambient_background._last_animation_tick = now

        suspended = self._suspended_ui_timers
        self._suspended_ui_timers = []
        for timer, single_shot, interval, remaining in suspended:
            if timer.isActive():
                continue
            if single_shot:
                timer.start(max(1, remaining))
            else:
                timer.start(max(1, interval))

        if sys.platform == "win32":
            self.register_global_hotkeys()

        if self._minimized_monitoring_was_active:
            self._minimized_monitoring_was_active = False
            self.start_monitoring()

        if self._deferred_update_check and self._auto_updates_enabled:
            self._deferred_update_check = False
            QTimer.singleShot(1000, self.check_for_updates)
        else:
            self._deferred_update_check = False

    def closeEvent(self, event):
        self.stop_monitoring()
        if self._biome_ocr_preview_dialog is not None:
            self._biome_ocr_preview_dialog.close()
        if not self.biome_thread_pool.waitForDone(3000):
            event.ignore()
            QTimer.singleShot(250, self.close)
            return
        capture_worker = self._monitor_capture_worker
        if capture_worker is not None:
            if not capture_worker.shutdown(5000):
                event.ignore()
                QTimer.singleShot(250, self.close)
                return
            self._monitor_capture_worker = None
        if self.cutscene_import_process is not None:
            if (
                self.cutscene_import_process.state()
                != QProcess.ProcessState.NotRunning
            ):
                self.cutscene_import_process.terminate()
                if not self.cutscene_import_process.waitForFinished(1500):
                    self.cutscene_import_process.kill()
        if self._roblox_parked:
            self.restore_roblox_window(show_feedback=False)
        if hasattr(self, "hotkey_poll_timer"):
            self.hotkey_poll_timer.stop()
        if self._hotkey_user32 is not None:
            for hotkey_id in self._registered_hotkeys:
                self._hotkey_user32.UnregisterHotKey(None, hotkey_id)
        self._registered_hotkeys.clear()
        super().closeEvent(event)

    def apply_style(self):
        self.setStyleSheet("""
            QMainWindow {
                background: #06131f;
            }
            QWidget {
                background: transparent;
                color: #edf0fa;
                font-family: 'Segoe UI';
                font-size: 10pt;
            }
            QLabel { background: transparent; }
            #Sidebar {
                background: qlineargradient(x1:0, y1:0, x2:0.9, y2:1,
                    stop:0 rgba(8, 28, 42, 218), stop:1 rgba(5, 18, 29, 202));
                border: 1px solid #123e55;
                border-radius: 16px;
            }
            #BrandMark {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #8beaff, stop:1 #168fc4);
                color: #06131f;
                border-radius: 11px;
                font-size: 21pt;
                font-weight: 800;
            }
            #Brand {
                color: #e7faff;
                font-size: 19pt;
                font-weight: 750;
            }
            #Eyebrow, #SectionLabel {
                color: #7293a8;
                font-size: 8pt;
                font-weight: 700;
                letter-spacing: 1px;
            }
            #SectionLabel { padding: 0 8px 5px 8px; }
            #NavButton {
                color: #9bb9c9;
                background: transparent;
                border: 0;
                border-radius: 9px;
                text-align: left;
                padding: 12px 10px;
                spacing: 12px;
                font-weight: 600;
            }
            #NavButton:hover {
                background: #1a2131;
                color: #e9fbff;
            }
            #NavButton:checked {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #15516d, stop:1 #0b3048);
                border: 1px solid #216184;
                color: #a9efff;
            }
            #NavButton:pressed {
                background: #15516f;
                padding-top: 14px;
                padding-bottom: 10px;
            }
            #Card {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 rgba(10, 34, 49, 190), stop:1 rgba(5, 20, 31, 178));
                border: 1px solid #17445b;
                border-radius: 14px;
            }
            #PageTitle {
                color: #eafaff;
                font-size: 22pt;
                font-weight: 750;
            }
            #Muted, #SmallMuted { color: #8992a8; }
            #SmallMuted { font-size: 9pt; }
            #Hero {
                border: 0;
                border-radius: 16px;
            }
            #EyebrowAccent {
                color: #91eaff;
                font-size: 8pt;
                font-weight: 800;
                letter-spacing: 1.3px;
            }
            #HeroTitle {
                color: #f0fcff;
                font-size: 23pt;
                font-weight: 750;
            }
            #HeroDescription {
                color: #a1c4d3;
                font-size: 10pt;
            }
            #PrimaryButton {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #79eaff, stop:1 #087eae);
                color: #04121c;
                border: 0;
                border-radius: 8px;
                padding: 10px 14px;
                font-weight: 750;
            }
            #PrimaryButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #a3f1ff, stop:1 #35bfe9);
            }
            #PrimaryButton:pressed {
                background: #126f9b;
                padding-top: 12px;
                padding-bottom: 8px;
            }
            #SecondaryButton {
                background: #102c3d;
                color: #d2edf7;
                border: 1px solid #24516a;
                border-radius: 8px;
                padding: 10px 12px;
                font-weight: 650;
            }
            #SecondaryButton:hover {
                background: #16435c;
                border-color: #35a9d1;
                color: #effcff;
            }
            #SecondaryButton:pressed {
                background: #10364e;
                padding-top: 12px;
                padding-bottom: 8px;
            }
            #StopButton {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #168fc4, stop:1 #075077);
                color: #f0fcff;
                border: 1px solid #67dfff;
                border-radius: 8px;
                padding: 10px 12px;
                font-weight: 750;
            }
            #StopButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #2bb6e6, stop:1 #0d719e);
            }
            #StopButton:pressed {
                background: #083a56;
                padding-top: 12px;
                padding-bottom: 8px;
            }
            #HotkeyHint {
                color: #83cde4;
                font-size: 8pt;
                font-weight: 650;
                letter-spacing: 0.5px;
            }
            #AppearanceModeButton {
                background: rgba(8, 31, 45, 150);
                color: #9bb9c9;
                border: 1px solid #1c4a61;
                border-radius: 9px;
                padding: 9px 10px;
                font-weight: 650;
            }
            #AppearanceModeButton:hover {
                background: rgba(19, 65, 87, 205);
                border-color: #347b99;
                color: #e8faff;
            }
            #AppearanceModeButton:checked {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #15516d, stop:1 #0b3048);
                border: 1px solid #55bad9;
                color: #c2f4ff;
            }
            #AppearanceModeButton:pressed {
                background: #103b53;
                padding-top: 11px;
                padding-bottom: 7px;
            }
            QCheckBox {
                color: #cbd1e1;
                spacing: 9px;
                padding: 5px 0;
            }
            QCheckBox::indicator {
                width: 17px;
                height: 17px;
                border-radius: 4px;
                border: 1px solid #35627a;
                background: #111622;
            }
            QCheckBox::indicator:checked {
                background: #67dfff;
                border-color: #8beaff;
            }
            #PrimaryButton:pressed {
                background: #126f9b;
                padding-top: 12px;
                padding-bottom: 8px;
            }
            #MetricValue {
                color: #eafaff;
                font-size: 19pt;
                font-weight: 750;
            }
            #CardTitle {
                color: #eef0f8;
                font-size: 13pt;
                font-weight: 700;
            }
            #AuraSessionRow {
                background: rgba(8, 30, 44, 178);
                border: 1px solid #1b4257;
                border-radius: 9px;
            }
            #AuraSessionName {
                color: #edf0fa;
                font-weight: 650;
            }
            #AuraSessionMeta {
                color: #8992a8;
                font-size: 9pt;
            }
            #AuraSessionCount {
                color: #b5edff;
                background: rgba(12, 48, 68, 188);
                border-radius: 7px;
                padding: 5px 10px;
                font-weight: 750;
                min-width: 38px;
            }
            #EmptyState { color: #727d94; font-size: 11pt; }
            #QuickButton {
                background: rgba(8, 31, 45, 188);
                color: #c6cde0;
                border: 1px solid #1b4257;
                border-radius: 9px;
                padding: 12px;
                text-align: left;
                spacing: 12px;
            }
            #QuickButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #16445b, stop:1 #0e344b);
                border-color: #269ac5;
                color: #e1f8ff;
            }
            #QuickButton:pressed {
                background: #12415c;
                border-color: #67dfff;
                padding-top: 14px;
                padding-bottom: 10px;
            }
            #StatusOffline {
                color: #e4b879;
                font-weight: 700;
            }
            #StatusOnline {
                color: #61d6a5;
                font-weight: 700;
            }
            #Footer {
                color: #64889b;
                font-size: 8pt;
                padding-top: 10px;
            }
            #FieldLabel {
                color: #aeb6c9;
                font-weight: 600;
            }
            #TextInput {
                background: rgba(5, 22, 34, 196);
                border: 1px solid #245066;
                border-radius: 8px;
                padding: 10px;
                color: #e8f9ff;
            }
        """)


def icon_from_path(path: Path) -> QIcon:
    return QIcon(str(path))


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setWindowIcon(load_app_icon())
    app.setFont(QFont("Segoe UI", 10))
    window = JaneWindow()
    window.show()
    QTimer.singleShot(0, window.start_intro_animation)
    sys.exit(app.exec())
