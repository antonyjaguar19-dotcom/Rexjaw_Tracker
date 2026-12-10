"""How much of the machine RexJaw may use without starving it.

The frame cache is the big user of RAM. Whatever the preference asks for, it
is held to a share of the physical memory and leaves room for the OS, the
GPU driver and the decode processes, so a large plate cannot push the machine
into swapping or an out-of-memory crash.
"""
from __future__ import annotations

import logging
import os
import sys

log = logging.getLogger("rexjaw.core")

CACHE_SHARE = 0.5            # at most half the physical RAM for decoded frames
HEADROOM_MB = 6 * 1024       # and always leave this much for everything else
MIN_CACHE_MB = 512


def total_ram_mb() -> int | None:
    """Physical memory in MB, or None when it cannot be read."""
    try:
        import psutil  # type: ignore

        return int(psutil.virtual_memory().total // (1024 * 1024))
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            import ctypes

            class MEMSTAT(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            m = MEMSTAT()
            m.dwLength = ctypes.sizeof(MEMSTAT)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return int(m.ullTotalPhys // (1024 * 1024))
        except Exception:
            return None
        return None
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // (1024 * 1024))
    except (ValueError, OSError, AttributeError):
        return None


def safe_cache_mb(requested: int) -> int:
    """The frame cache size to use for a requested size (MB)."""
    total = total_ram_mb()
    if not total:
        return int(requested)
    cap = max(MIN_CACHE_MB, min(int(total * CACHE_SHARE), total - HEADROOM_MB))
    if requested > cap:
        log.info("Frame cache %d MB held to %d MB (%d MB RAM in this machine)", requested, cap, total)
        return cap
    return int(requested)
