"""Automation module for three-tier grounding (UIA, CDP, Vision) and Win32 SendInput control."""

from .cdp import (
    CDPAutomation,
    ViewportMetrics,
    dom_rect_to_screen_bbox,
    is_dom_rect_in_viewport,
    match_ax_nodes,
)
from .input import (
    DEFAULT_TAKEBACK_THRESHOLD_PX,
    ForegroundMismatchError,
    InputBackend,
    InputSimulator,
    MousePosition,
    SKYDIVE_EXTRA_INFO,
    TakebackAbortError,
    Win32InputBackend,
    build_mouse_move_input,
    build_unicode_key_inputs,
    clamp_to_virtual_bounds,
    screen_to_absolute_virtual,
)
from .router import HybridGroundingRouter
from .uia import (
    BROWSER_PROCESS_NAMES,
    UIAutomation,
    UIAElement,
    WindowInfo,
    find_window_by_title,
    get_foreground_hwnd,
    get_window_info,
)

__all__ = [
    "BROWSER_PROCESS_NAMES",
    "CDPAutomation",
    "DEFAULT_TAKEBACK_THRESHOLD_PX",
    "ForegroundMismatchError",
    "HybridGroundingRouter",
    "InputBackend",
    "InputSimulator",
    "MousePosition",
    "SKYDIVE_EXTRA_INFO",
    "TakebackAbortError",
    "UIAutomation",
    "UIAElement",
    "ViewportMetrics",
    "Win32InputBackend",
    "WindowInfo",
    "build_mouse_move_input",
    "build_unicode_key_inputs",
    "clamp_to_virtual_bounds",
    "dom_rect_to_screen_bbox",
    "find_window_by_title",
    "get_foreground_hwnd",
    "get_window_info",
    "is_dom_rect_in_viewport",
    "match_ax_nodes",
    "screen_to_absolute_virtual",
]
