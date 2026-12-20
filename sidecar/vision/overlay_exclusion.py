"""Win32 overlay exclusion, display affinity, and monitor geometry utilities."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import sys
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

WDA_NONE = 0x00000000
WDA_MONITOR = 0x00000001
WDA_EXCLUDEFROMCAPTURE = 0x00000011

SM_CXSCREEN = 0
SM_CYSCREEN = 1
SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

DWMWA_EXTENDED_FRAME_BOUNDS = 9
DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4

IS_WINDOWS = sys.platform == "win32"


@dataclass(frozen=True)
class ExcludedRect:
    """Screen-space rectangle to verify or mask from capture."""

    left: int
    top: int
    right: int
    bottom: int
    hwnd: Optional[int] = None
    label: str = "overlay"

    @property
    def width(self) -> int:
        return max(0, self.right - self.left)

    @property
    def height(self) -> int:
        return max(0, self.bottom - self.top)

    def to_frame_bounds(
        self,
        frame_width: int,
        frame_height: int,
        monitor_origin: Tuple[int, int] = (0, 0),
    ) -> Optional[Tuple[int, int, int, int]]:
        """Translate screen coordinates to clamped frame-local (x1, y1, x2, y2)."""
        ox, oy = monitor_origin
        x1 = max(0, min(frame_width, self.left - ox))
        y1 = max(0, min(frame_height, self.top - oy))
        x2 = max(0, min(frame_width, self.right - ox))
        y2 = max(0, min(frame_height, self.bottom - oy))
        if x2 <= x1 or y2 <= y1:
            return None
        return (x1, y1, x2, y2)


def _get_user32():
    if not IS_WINDOWS:
        return None
    user32 = ctypes.windll.user32
    user32.GetWindowDisplayAffinity.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowDisplayAffinity.restype = wintypes.BOOL
    user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
    user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetWindowRect.restype = wintypes.BOOL
    user32.IsWindow.argtypes = [wintypes.HWND]
    user32.IsWindow.restype = wintypes.BOOL
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.IsIconic.restype = wintypes.BOOL
    user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    user32.GetSystemMetrics.restype = ctypes.c_int
    return user32


def enable_per_monitor_dpi_awareness() -> bool:
    """Enable Per-Monitor V2 DPI awareness so Win32 coordinates match physical pixels."""
    user32 = _get_user32()
    if user32 is None:
        return False
    try:
        fn = getattr(user32, "SetProcessDpiAwarenessContext", None)
        if fn is not None:
            fn.argtypes = [ctypes.c_void_p]
            fn.restype = wintypes.BOOL
            if fn(ctypes.c_void_p(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)):
                return True
        return bool(user32.SetProcessDPIAware())
    except Exception:
        return False


def get_window_display_affinity(hwnd: int) -> Optional[int]:
    """Query Win32 GetWindowDisplayAffinity for `hwnd`, or None if unavailable."""
    user32 = _get_user32()
    if user32 is None or not hwnd:
        return None
    affinity = wintypes.DWORD(0)
    try:
        ok = user32.GetWindowDisplayAffinity(wintypes.HWND(hwnd), ctypes.byref(affinity))
        return int(affinity.value) if ok else None
    except Exception:
        return None


def set_window_display_affinity(hwnd: int, affinity: int = WDA_EXCLUDEFROMCAPTURE) -> bool:
    """Apply Win32 SetWindowDisplayAffinity (defaults to WDA_EXCLUDEFROMCAPTURE)."""
    user32 = _get_user32()
    if user32 is None or not hwnd:
        return False
    try:
        return bool(user32.SetWindowDisplayAffinity(wintypes.HWND(hwnd), wintypes.DWORD(affinity)))
    except Exception:
        return False


def is_window_excluded_from_capture(hwnd: int) -> bool:
    """Return True when `hwnd` currently carries WDA_EXCLUDEFROMCAPTURE."""
    return get_window_display_affinity(hwnd) == WDA_EXCLUDEFROMCAPTURE


def is_window_visible_on_screen(hwnd: int) -> bool:
    """Return True when `hwnd` is a live, visible, non-minimized Win32 window."""
    user32 = _get_user32()
    if user32 is None or not hwnd:
        return False
    try:
        handle = wintypes.HWND(hwnd)
        return bool(
            user32.IsWindow(handle)
            and user32.IsWindowVisible(handle)
            and not user32.IsIconic(handle)
        )
    except Exception:
        return False


def get_window_rect(hwnd: int, label: str = "window") -> Optional[ExcludedRect]:
    """Return screen bounds of `hwnd`, preferring DWM extended frame bounds."""
    if not IS_WINDOWS or not hwnd:
        return None
    rect = wintypes.RECT()
    try:
        dwmapi = ctypes.windll.dwmapi
        hr = dwmapi.DwmGetWindowAttribute(
            wintypes.HWND(hwnd),
            wintypes.DWORD(DWMWA_EXTENDED_FRAME_BOUNDS),
            ctypes.byref(rect),
            ctypes.sizeof(rect),
        )
        if hr == 0:
            return ExcludedRect(rect.left, rect.top, rect.right, rect.bottom, hwnd=hwnd, label=label)
    except Exception:
        pass

    user32 = _get_user32()
    if user32 is None:
        return None
    try:
        if user32.GetWindowRect(wintypes.HWND(hwnd), ctypes.byref(rect)):
            return ExcludedRect(rect.left, rect.top, rect.right, rect.bottom, hwnd=hwnd, label=label)
    except Exception:
        pass
    return None


def get_virtual_screen_bounds() -> Tuple[int, int, int, int]:
    """Return (left, top, width, height) of the Windows virtual desktop."""
    user32 = _get_user32()
    if user32 is None:
        return (0, 0, 1920, 1080)
    left = int(user32.GetSystemMetrics(SM_XVIRTUALSCREEN))
    top = int(user32.GetSystemMetrics(SM_YVIRTUALSCREEN))
    width = int(user32.GetSystemMetrics(SM_CXVIRTUALSCREEN))
    height = int(user32.GetSystemMetrics(SM_CYVIRTUALSCREEN))
    if width <= 0 or height <= 0:
        width = max(1, int(user32.GetSystemMetrics(SM_CXSCREEN)))
        height = max(1, int(user32.GetSystemMetrics(SM_CYSCREEN)))
        return (0, 0, width, height)
    return (left, top, width, height)


def apply_exclusion_masks(
    frame: np.ndarray,
    rects: Sequence[ExcludedRect],
    monitor_origin: Tuple[int, int] = (0, 0),
    fill_value: int = 0,
) -> np.ndarray:
    """Zero out explicit overlay rects when hardware WDA_EXCLUDEFROMCAPTURE is absent."""
    if not rects or frame.size == 0:
        return frame
    height, width = frame.shape[:2]
    masked = frame.copy()
    for rect in rects:
        bounds = rect.to_frame_bounds(width, height, monitor_origin=monitor_origin)
        if bounds is None:
            continue
        x1, y1, x2, y2 = bounds
        masked[y1:y2, x1:x2] = fill_value
    return masked
