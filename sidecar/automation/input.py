"""Hardware-level Win32 SendInput execution with foreground HWND assertion and takeback abort."""

from __future__ import annotations

import asyncio
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import inspect
import math
import sys
import threading
import time
from typing import Any, Callable, List, Optional, Protocol, Tuple

from loguru import logger

from vision.overlay_exclusion import enable_per_monitor_dpi_awareness, get_virtual_screen_bounds

IS_WINDOWS = sys.platform == "win32"

# Win32 constants
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
INPUT_HARDWARE = 2

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004
KEYEVENTF_SCANCODE = 0x0008

GA_ROOT = 2

VK_BACK = 0x08
VK_TAB = 0x09
VK_RETURN = 0x0D
VK_SHIFT = 0x10
VK_CONTROL = 0x11
VK_MENU = 0x12
VK_ESCAPE = 0x1B
VK_SPACE = 0x20
VK_LEFT = 0x25
VK_UP = 0x26
VK_RIGHT = 0x27
VK_DOWN = 0x28
VK_DELETE = 0x2E
VK_LWIN = 0x5B
VK_RWIN = 0x5C

EXTENDED_VKS = frozenset({0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E, 0x5B, 0x5C})
SKYDIVE_EXTRA_INFO = 0x534B5944  # 'SKYD'
DEFAULT_TAKEBACK_THRESHOLD_PX = 24


class ForegroundMismatchError(RuntimeError):
    """Raised before SendInput when foreground HWND/title does not match expected target."""

    def __init__(self, expected_hwnd: Optional[int], actual_hwnd: int, message: str):
        self.expected_hwnd = expected_hwnd
        self.actual_hwnd = actual_hwnd
        super().__init__(message)


class TakebackAbortError(RuntimeError):
    """Raised immediately when physical mouse delta exceeds the takeback threshold."""

    def __init__(self, delta_px: float, threshold_px: int, message: str):
        self.delta_px = delta_px
        self.threshold_px = threshold_px
        super().__init__(message)


# Win32 SendInput C structures (only instantiated/used for real or structured dispatch)
ULONG_PTR = ctypes.c_size_t


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class INPUT(ctypes.Structure):
    class _INPUT(ctypes.Union):
        _fields_ = [
            ("mi", MOUSEINPUT),
            ("ki", KEYBDINPUT),
            ("hi", HARDWAREINPUT),
        ]

    _anonymous_ = ("_input",)
    _fields_ = [
        ("type", wintypes.DWORD),
        ("_input", _INPUT),
    ]


@dataclass(frozen=True)
class MousePosition:
    x: int
    y: int


class InputBackend(Protocol):
    """Pluggable Win32 API boundary for deterministic testing and live execution."""

    def get_cursor_pos(self) -> MousePosition: ...

    def get_foreground_window(self) -> int: ...

    def get_root_window(self, hwnd: int) -> int: ...

    def get_window_title(self, hwnd: int) -> str: ...

    def get_virtual_screen_bounds(self) -> Tuple[int, int, int, int]: ...

    def send_inputs(self, inputs: List[INPUT]) -> int: ...


class Win32InputBackend:
    """Real Win32 user32 SendInput / GetForegroundWindow / GetCursorPos backend."""

    def __init__(self) -> None:
        if not IS_WINDOWS:
            raise RuntimeError("Win32InputBackend requires Windows")
        self.user32 = ctypes.windll.user32
        self._bind_prototypes(self.user32)

    @staticmethod
    def _bind_prototypes(user32: Any) -> None:
        user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
        user32.GetCursorPos.restype = wintypes.BOOL
        user32.GetForegroundWindow.argtypes = []
        user32.GetForegroundWindow.restype = wintypes.HWND
        user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
        user32.GetAncestor.restype = wintypes.HWND
        user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        user32.GetWindowTextW.restype = ctypes.c_int
        user32.SendInput.argtypes = [wintypes.UINT, ctypes.c_void_p, ctypes.c_int]
        user32.SendInput.restype = wintypes.UINT

    def get_cursor_pos(self) -> MousePosition:
        pt = wintypes.POINT()
        self.user32.GetCursorPos(ctypes.byref(pt))
        return MousePosition(int(pt.x), int(pt.y))

    def get_foreground_window(self) -> int:
        return int(self.user32.GetForegroundWindow() or 0)

    def get_root_window(self, hwnd: int) -> int:
        if not hwnd:
            return 0
        root = self.user32.GetAncestor(wintypes.HWND(hwnd), GA_ROOT)
        return int(root or hwnd)

    def get_window_title(self, hwnd: int) -> str:
        if not hwnd:
            return ""
        buf = ctypes.create_unicode_buffer(512)
        self.user32.GetWindowTextW(wintypes.HWND(hwnd), buf, len(buf))
        return buf.value

    def get_virtual_screen_bounds(self) -> Tuple[int, int, int, int]:
        return get_virtual_screen_bounds()

    def send_inputs(self, inputs: List[INPUT]) -> int:
        if not inputs:
            return 0
        arr = (INPUT * len(inputs))(*inputs)
        return int(self.user32.SendInput(len(inputs), arr, ctypes.sizeof(INPUT)))


def clamp_to_virtual_bounds(
    x: int,
    y: int,
    virtual_bounds: Tuple[int, int, int, int],
) -> Tuple[int, int]:
    """Clamp screen pixel coordinates to the active virtual desktop bounds."""
    vx, vy, vw, vh = virtual_bounds
    cx = max(vx, min(vx + max(1, vw) - 1, int(round(x))))
    cy = max(vy, min(vy + max(1, vh) - 1, int(round(y))))
    return cx, cy


def screen_to_absolute_virtual(
    x: int,
    y: int,
    virtual_bounds: Tuple[int, int, int, int],
) -> Tuple[int, int]:
    """
    Convert physical screen pixels `(x, y)` to Win32 0..65535 virtual-desktop coordinates.

    Handles negative secondary monitor origins and exact endpoint mapping without off-by-one.
    """
    vx, vy, vw, vh = virtual_bounds
    cx, cy = clamp_to_virtual_bounds(x, y, virtual_bounds)
    norm_x = int(round((cx - vx) * 65535 / float(max(1, vw - 1))))
    norm_y = int(round((cy - vy) * 65535 / float(max(1, vh - 1))))
    return max(0, min(65535, norm_x)), max(0, min(65535, norm_y))


def build_mouse_move_input(
    x: int,
    y: int,
    virtual_bounds: Tuple[int, int, int, int],
    absolute: bool = True,
) -> INPUT:
    if absolute:
        abs_x, abs_y = screen_to_absolute_virtual(x, y, virtual_bounds)
        flags = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK
        dx, dy = abs_x, abs_y
    else:
        flags = MOUSEEVENTF_MOVE
        dx, dy = int(x), int(y)
    return INPUT(
        type=INPUT_MOUSE,
        mi=MOUSEINPUT(
            dx=dx,
            dy=dy,
            mouseData=0,
            dwFlags=flags,
            time=0,
            dwExtraInfo=SKYDIVE_EXTRA_INFO,
        ),
    )


def build_unicode_key_inputs(text: str) -> List[INPUT]:
    """Encode arbitrary Unicode text (including surrogate pairs, Enter, Tab) into KEYBDINPUTs."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    special_vks = {"\n": VK_RETURN, "\t": VK_TAB}
    inputs: List[INPUT] = []
    for ch in normalized:
        if ch in special_vks:
            vk = special_vks[ch]
            for flags in (0, KEYEVENTF_KEYUP):
                inputs.append(
                    INPUT(
                        type=INPUT_KEYBOARD,
                        ki=KEYBDINPUT(
                            wVk=vk,
                            wScan=0,
                            dwFlags=flags,
                            time=0,
                            dwExtraInfo=SKYDIVE_EXTRA_INFO,
                        ),
                    )
                )
            continue

        utf16 = ch.encode("utf-16-le")
        for idx in range(0, len(utf16), 2):
            code_unit = int.from_bytes(utf16[idx : idx + 2], "little")
            for flags in (KEYEVENTF_UNICODE, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP):
                inputs.append(
                    INPUT(
                        type=INPUT_KEYBOARD,
                        ki=KEYBDINPUT(
                            wVk=0,
                            wScan=code_unit,
                            dwFlags=flags,
                            time=0,
                            dwExtraInfo=SKYDIVE_EXTRA_INFO,
                        ),
                    )
                )
    return inputs


class InputSimulator:
    """
    Hardware-level Win32 SendInput mouse and keyboard driver.

    Guards every execution with:
      1. Foreground HWND (and optional window title) assertion before clicks/keystrokes.
      2. Immediate physical mouse-delta takeback abort (>24 px displacement from expected AI cursor).
    """

    def __init__(
        self,
        backend: Optional[InputBackend] = None,
        takeback_threshold_px: int = DEFAULT_TAKEBACK_THRESHOLD_PX,
        on_abort: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
    ):
        if takeback_threshold_px < 1:
            raise ValueError("takeback_threshold_px must be >= 1")
        self.backend: Optional[InputBackend] = backend
        self._physical_mouse_threshold = takeback_threshold_px
        self._on_abort = on_abort

        self._expected_cursor: Optional[MousePosition] = None
        self._cursor_lock = threading.RLock()
        self._aborted = False
        self._abort_reason: Optional[str] = None
        self._monitoring = False
        self.user32 = None

    @property
    def aborted(self) -> bool:
        return self._aborted

    @property
    def abort_reason(self) -> Optional[str]:
        return self._abort_reason

    @property
    def expected_cursor(self) -> Optional[MousePosition]:
        with self._cursor_lock:
            return self._expected_cursor

    def _ensure_backend(self) -> InputBackend:
        if self.backend is None:
            self.backend = Win32InputBackend()
            self.user32 = self.backend.user32
        return self.backend

    async def initialize(self) -> None:
        """Initialize Win32 backend, Per-Monitor V2 DPI awareness, and baseline cursor."""
        enable_per_monitor_dpi_awareness()
        backend = self._ensure_backend()
        with self._cursor_lock:
            self._expected_cursor = backend.get_cursor_pos()
            self._aborted = False
            self._abort_reason = None
        logger.info("Input simulator initialized")

    def reset_abort(self, reanchor_cursor: bool = True) -> None:
        """Clear takeback abort state and optionally re-anchor expected cursor to live position."""
        with self._cursor_lock:
            self._aborted = False
            self._abort_reason = None
            if reanchor_cursor:
                backend = self._ensure_backend()
                self._expected_cursor = backend.get_cursor_pos()

    def anchor_cursor(self) -> MousePosition:
        """Anchor expected cursor tracking to current cursor position without triggering abort."""
        backend = self._ensure_backend()
        with self._cursor_lock:
            pos = backend.get_cursor_pos()
            self._expected_cursor = pos
            return pos

    def get_mouse_position(self) -> MousePosition:
        backend = self._ensure_backend()
        return backend.get_cursor_pos()

    def _evaluate_takeback(self) -> Tuple[bool, float, Optional[MousePosition]]:
        backend = self._ensure_backend()
        with self._cursor_lock:
            current = backend.get_cursor_pos()
            if self._expected_cursor is None:
                self._expected_cursor = current
                return False, 0.0, current
            delta = math.hypot(
                current.x - self._expected_cursor.x,
                current.y - self._expected_cursor.y,
            )
            if delta > float(self._physical_mouse_threshold):
                msg = (
                    f"Aborted by physical mouse takeback: moved {delta:.1f} px "
                    f"(threshold {self._physical_mouse_threshold} px)"
                )
                self._trigger_abort(
                    "physical_mouse_takeback",
                    msg,
                    delta_px=delta,
                    expected=self._expected_cursor,
                    actual=current,
                )
                return True, delta, current
            return False, delta, current

    def check_mouse_takeover(self) -> bool:
        """
        Return True if physical cursor moved beyond threshold from expected AI cursor position.
        """
        with self._cursor_lock:
            if self._aborted:
                return True
            triggered, _, _ = self._evaluate_takeback()
            return triggered

    def assert_no_takeback(self) -> None:
        """Raise TakebackAbortError if already aborted or physical cursor moved > threshold."""
        with self._cursor_lock:
            if self._aborted:
                raise TakebackAbortError(
                    0.0,
                    self._physical_mouse_threshold,
                    self._abort_reason or "Input execution aborted",
                )
            triggered, delta, _ = self._evaluate_takeback()
            if triggered:
                raise TakebackAbortError(
                    delta,
                    self._physical_mouse_threshold,
                    self._abort_reason or "Aborted by physical mouse takeback",
                )

    def assert_foreground_hwnd(
        self,
        expected_hwnd: Optional[int],
        expected_title_substr: Optional[str] = None,
    ) -> int:
        """
        Verify foreground HWND (or root ancestor) and optional title before SendInput.
        """
        backend = self._ensure_backend()
        actual_hwnd = backend.get_foreground_window()
        if expected_hwnd is not None:
            if not expected_hwnd:
                raise ForegroundMismatchError(
                    expected_hwnd, actual_hwnd, "expected_hwnd must be a non-zero HWND"
                )
            expected_root = backend.get_root_window(expected_hwnd) or expected_hwnd
            if actual_hwnd != expected_hwnd and actual_hwnd != expected_root:
                actual_title = backend.get_window_title(actual_hwnd)
                msg = (
                    f"Foreground HWND assertion failed: expected {expected_hwnd} "
                    f"(root {expected_root}), got {actual_hwnd} ({actual_title!r})"
                )
                raise ForegroundMismatchError(expected_hwnd, actual_hwnd, msg)

        if expected_title_substr:
            actual_title = backend.get_window_title(actual_hwnd)
            if expected_title_substr.lower() not in actual_title.lower():
                msg = (
                    f"Foreground window title assertion failed: expected substring "
                    f"{expected_title_substr!r}, got {actual_title!r}"
                )
                raise ForegroundMismatchError(expected_hwnd, actual_hwnd, msg)

        return actual_hwnd

    def _trigger_abort(self, code: str, reason: str, **details: Any) -> None:
        self._aborted = True
        self._abort_reason = reason
        self._monitoring = False
        logger.warning(reason)
        if self._on_abort is not None:
            try:
                res = self._on_abort(code, {"reason": reason, **details})
                if inspect.isawaitable(res):
                    try:
                        loop = asyncio.get_running_loop()
                        loop.create_task(res)
                    except RuntimeError:
                        pass
            except Exception as exc:
                logger.error(f"Abort callback raised: {exc}")

    def _dispatch(self, inputs: List[INPUT]) -> bool:
        backend = self._ensure_backend()
        sent = backend.send_inputs(inputs)
        return sent == len(inputs)

    def _assert_action_ready(
        self,
        expected_hwnd: Optional[int],
        expected_title_substr: Optional[str],
    ) -> None:
        self.assert_no_takeback()
        if expected_hwnd is not None or expected_title_substr is not None:
            self.assert_foreground_hwnd(expected_hwnd, expected_title_substr)

    def move_mouse(
        self,
        x: int,
        y: int,
        absolute: bool = True,
        check_takeback: bool = True,
    ) -> bool:
        """Move mouse cursor via SendInput while tracking expected coordinates atomically."""
        backend = self._ensure_backend()
        with self._cursor_lock:
            if check_takeback:
                self.assert_no_takeback()

            virtual_bounds = backend.get_virtual_screen_bounds()
            prev_expected = self._expected_cursor
            if absolute:
                cx, cy = clamp_to_virtual_bounds(x, y, virtual_bounds)
            else:
                base = self._expected_cursor or backend.get_cursor_pos()
                cx, cy = clamp_to_virtual_bounds(base.x + x, base.y + y, virtual_bounds)

            # Update expected cursor under lock before dispatching SendInput so concurrent
            # monitor_mouse_takeover polling cannot race against the AI cursor jump.
            self._expected_cursor = MousePosition(cx, cy)
            inp = build_mouse_move_input(x, y, virtual_bounds, absolute=absolute)
            ok = self._dispatch([inp])
            if not ok:
                self._expected_cursor = prev_expected
            return ok

    def move_mouse_smooth(
        self,
        x: int,
        y: int,
        steps: int = 8,
        step_delay_s: float = 0.005,
        expected_hwnd: Optional[int] = None,
        expected_title_substr: Optional[str] = None,
    ) -> bool:
        """
        Interpolate AI cursor movement toward `(x, y)` while polling takeback & HWND at each step.
        """
        backend = self._ensure_backend()
        steps = max(1, int(steps))
        if self._expected_cursor is None:
            self._expected_cursor = backend.get_cursor_pos()
        start = self._expected_cursor

        for idx in range(1, steps + 1):
            self._assert_action_ready(expected_hwnd, expected_title_substr)
            t = idx / float(steps)
            nx = int(round(start.x + (x - start.x) * t))
            ny = int(round(start.y + (y - start.y) * t))
            if not self.move_mouse(nx, ny, absolute=True, check_takeback=False):
                return False
            if idx < steps and step_delay_s > 0:
                time.sleep(step_delay_s)
        return True

    def click(
        self,
        button: str = "left",
        double: bool = False,
        expected_hwnd: Optional[int] = None,
        expected_title_substr: Optional[str] = None,
        check_takeback: bool = True,
    ) -> bool:
        """Click mouse button via SendInput after asserting foreground HWND and no takeback."""
        if check_takeback:
            self._assert_action_ready(expected_hwnd, expected_title_substr)
        elif expected_hwnd is not None or expected_title_substr is not None:
            self.assert_foreground_hwnd(expected_hwnd, expected_title_substr)

        if button == "left":
            down_flag, up_flag = MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP
        elif button == "right":
            down_flag, up_flag = MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP
        elif button == "middle":
            down_flag, up_flag = MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP
        else:
            raise ValueError(f"Unsupported mouse button: {button!r}")

        def _make_btn_input(flag: int) -> INPUT:
            return INPUT(
                type=INPUT_MOUSE,
                mi=MOUSEINPUT(
                    dx=0,
                    dy=0,
                    mouseData=0,
                    dwFlags=flag,
                    time=0,
                    dwExtraInfo=SKYDIVE_EXTRA_INFO,
                ),
            )

        ok = self._dispatch([_make_btn_input(down_flag), _make_btn_input(up_flag)])
        if not ok:
            return False
        if double:
            time.sleep(0.03)
            if check_takeback:
                self._assert_action_ready(expected_hwnd, expected_title_substr)
            elif expected_hwnd is not None or expected_title_substr is not None:
                self.assert_foreground_hwnd(expected_hwnd, expected_title_substr)
            ok = self._dispatch([_make_btn_input(down_flag), _make_btn_input(up_flag)])
        return ok

    def click_at(
        self,
        x: int,
        y: int,
        button: str = "left",
        double: bool = False,
        expected_hwnd: Optional[int] = None,
        expected_title_substr: Optional[str] = None,
        smooth: bool = False,
        steps: int = 8,
    ) -> bool:
        """
        Assert foreground HWND and cursor safety, move to `(x, y)`, re-assert, then click.
        """
        self._assert_action_ready(expected_hwnd, expected_title_substr)

        if smooth:
            moved = self.move_mouse_smooth(
                x,
                y,
                steps=steps,
                expected_hwnd=expected_hwnd,
                expected_title_substr=expected_title_substr,
            )
        else:
            moved = self.move_mouse(x, y, absolute=True, check_takeback=True)

        if not moved:
            return False

        return self.click(
            button=button,
            double=double,
            expected_hwnd=expected_hwnd,
            expected_title_substr=expected_title_substr,
            check_takeback=True,
        )

    def drag(
        self,
        start_x: int,
        start_y: int,
        end_x: int,
        end_y: int,
        steps: int = 10,
        expected_hwnd: Optional[int] = None,
        expected_title_substr: Optional[str] = None,
    ) -> bool:
        """Execute mouse drag while enforcing foreground HWND and takeback abort."""
        self._assert_action_ready(expected_hwnd, expected_title_substr)

        if not self.move_mouse(start_x, start_y, absolute=True, check_takeback=True):
            return False

        down_inp = INPUT(
            type=INPUT_MOUSE,
            mi=MOUSEINPUT(
                dx=0,
                dy=0,
                mouseData=0,
                dwFlags=MOUSEEVENTF_LEFTDOWN,
                time=0,
                dwExtraInfo=SKYDIVE_EXTRA_INFO,
            ),
        )
        up_inp = INPUT(
            type=INPUT_MOUSE,
            mi=MOUSEINPUT(
                dx=0,
                dy=0,
                mouseData=0,
                dwFlags=MOUSEEVENTF_LEFTUP,
                time=0,
                dwExtraInfo=SKYDIVE_EXTRA_INFO,
            ),
        )
        if not self._dispatch([down_inp]):
            return False
        try:
            return self.move_mouse_smooth(
                end_x,
                end_y,
                steps=steps,
                expected_hwnd=expected_hwnd,
                expected_title_substr=expected_title_substr,
            )
        finally:
            # Always release left mouse button even if aborted mid-drag so button isn't stuck down.
            self._dispatch([up_inp])

    def scroll(
        self,
        delta: int,
        expected_hwnd: Optional[int] = None,
        expected_title_substr: Optional[str] = None,
    ) -> bool:
        """Scroll mouse wheel (e.g. +120 up, -120 down) with foreground HWND & takeback checks."""
        self._assert_action_ready(expected_hwnd, expected_title_substr)

        inp = INPUT(
            type=INPUT_MOUSE,
            mi=MOUSEINPUT(
                dx=0,
                dy=0,
                mouseData=ctypes.c_uint32(int(delta)).value,
                dwFlags=MOUSEEVENTF_WHEEL,
                time=0,
                dwExtraInfo=SKYDIVE_EXTRA_INFO,
            ),
        )
        return self._dispatch([inp])

    def key_press(
        self,
        vk: int,
        up: bool = False,
        expected_hwnd: Optional[int] = None,
        expected_title_substr: Optional[str] = None,
    ) -> bool:
        """Press or release a virtual key via SendInput."""
        self._assert_action_ready(expected_hwnd, expected_title_substr)

        flags = KEYEVENTF_KEYUP if up else 0
        if vk in EXTENDED_VKS:
            flags |= KEYEVENTF_EXTENDEDKEY
        inp = INPUT(
            type=INPUT_KEYBOARD,
            ki=KEYBDINPUT(
                wVk=vk,
                wScan=0,
                dwFlags=flags,
                time=0,
                dwExtraInfo=SKYDIVE_EXTRA_INFO,
            ),
        )
        return self._dispatch([inp])

    def key_combination(
        self,
        *vks: int,
        expected_hwnd: Optional[int] = None,
        expected_title_substr: Optional[str] = None,
    ) -> bool:
        """Press and release a key combination atomically via SendInput."""
        if not vks:
            return False
        self._assert_action_ready(expected_hwnd, expected_title_substr)

        inputs: List[INPUT] = []
        for vk in vks:
            flags = KEYEVENTF_EXTENDEDKEY if vk in EXTENDED_VKS else 0
            inputs.append(
                INPUT(
                    type=INPUT_KEYBOARD,
                    ki=KEYBDINPUT(
                        wVk=vk,
                        wScan=0,
                        dwFlags=flags,
                        time=0,
                        dwExtraInfo=SKYDIVE_EXTRA_INFO,
                    ),
                )
            )
        for vk in reversed(vks):
            flags = KEYEVENTF_KEYUP | (KEYEVENTF_EXTENDEDKEY if vk in EXTENDED_VKS else 0)
            inputs.append(
                INPUT(
                    type=INPUT_KEYBOARD,
                    ki=KEYBDINPUT(
                        wVk=vk,
                        wScan=0,
                        dwFlags=flags,
                        time=0,
                        dwExtraInfo=SKYDIVE_EXTRA_INFO,
                    ),
                )
            )
        return self._dispatch(inputs)

    def type_text(
        self,
        text: str,
        expected_hwnd: Optional[int] = None,
        expected_title_substr: Optional[str] = None,
        chunk_size: int = 16,
    ) -> bool:
        """Type Unicode text via SendInput KEYEVENTF_UNICODE with safety guards per chunk."""
        if not text:
            return True
        chunk_size = max(1, int(chunk_size))
        for start in range(0, len(text), chunk_size):
            self._assert_action_ready(expected_hwnd, expected_title_substr)
            chunk = text[start : start + chunk_size]
            inputs = build_unicode_key_inputs(chunk)
            if not self._dispatch(inputs):
                return False
        return True

    async def monitor_mouse_takeover(self, callback: Callable[[], Any], poll_s: float = 0.02) -> None:
        """Continuously monitor for physical mouse takeover (>24 px delta)."""
        self._monitoring = True
        if self._expected_cursor is None:
            self.anchor_cursor()
        while self._monitoring:
            if self.check_mouse_takeover():
                res = callback()
                if inspect.isawaitable(res):
                    await res
                break
            await asyncio.sleep(poll_s)

    def stop_monitoring(self) -> None:
        self._monitoring = False

    async def shutdown(self) -> None:
        self.stop_monitoring()
        logger.info("Input simulator shutdown")
