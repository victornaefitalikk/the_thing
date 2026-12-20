"""Windows process-memory diagnostics, including native allocations.

Working-set and private-commit counters come from the Windows process API,
so allocations made by Qt, OpenCV, NumPy and other native extensions are
included rather than relying only on Python object accounting.
"""
from __future__ import annotations

import ctypes
import sys
import tracemalloc
from ctypes import wintypes
from functools import lru_cache


class _ProcessMemoryCountersEx(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


@lru_cache(maxsize=1)
def _process_memory_api():
    """Load and configure the Windows APIs once per process."""
    if sys.platform != "win32":
        return None
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        user32.GetGuiResources.argtypes = (ctypes.c_void_p, wintypes.DWORD)
        user32.GetGuiResources.restype = wintypes.DWORD
        psapi.GetProcessMemoryInfo.argtypes = (
            ctypes.c_void_p,
            ctypes.POINTER(_ProcessMemoryCountersEx),
            wintypes.DWORD,
        )
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        return kernel32, psapi, user32
    except (AttributeError, OSError):
        return None


def get_process_memory_info() -> dict[str, int] | None:
    """Return current and peak process memory, including native allocations.

    Working set is resident physical memory. Private bytes is the process's
    private committed memory and is generally the more useful leak indicator.
    """
    api = _process_memory_api()
    if api is None:
        return None

    kernel32, psapi, user32 = api
    counters = _ProcessMemoryCountersEx()
    counters.cb = ctypes.sizeof(counters)
    process = kernel32.GetCurrentProcess()
    if not psapi.GetProcessMemoryInfo(
        process, ctypes.byref(counters), counters.cb
    ):
        return None

    return {
        "working_set_bytes": int(counters.WorkingSetSize),
        "private_bytes": int(counters.PrivateUsage),
        "peak_working_set_bytes": int(counters.PeakWorkingSetSize),
        "page_faults": int(counters.PageFaultCount),
        "gdi_objects": int(user32.GetGuiResources(process, 0)),
        "user_objects": int(user32.GetGuiResources(process, 1)),
    }


def format_memory_size(byte_count: int) -> str:
    """Format a non-negative byte count using binary megabytes."""
    value = max(0, int(byte_count))
    mib = value / (1024.0 * 1024.0)
    if mib >= 1024.0:
        return f"{mib / 1024.0:.2f} GB"
    return f"{mib:.0f} MB"


def start_python_memory_tracking() -> None:
    """Start low-overhead Python allocation tracing once for this process."""
    if not tracemalloc.is_tracing():
        tracemalloc.start(1)


def get_python_memory_info() -> dict[str, int] | None:
    """Return traced Python allocation bytes, excluding untracked native heaps."""
    if not tracemalloc.is_tracing():
        return None
    current_bytes, peak_bytes = tracemalloc.get_traced_memory()
    return {
        "current_bytes": int(current_bytes),
        "peak_bytes": int(peak_bytes),
    }

