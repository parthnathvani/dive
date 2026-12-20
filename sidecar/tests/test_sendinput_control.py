"""Deterministic unit and sandboxed tests for Win32 SendInput, foreground HWND assertion, and mouse-delta takeback abort."""

from __future__ import annotations

from ctypes import wintypes
from pathlib import Path
import sys
import unittest
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from automation.input import (  # noqa: E402
    DEFAULT_TAKEBACK_THRESHOLD_PX,
    ForegroundMismatchError,
    INPUT,
    INPUT_KEYBOARD,
    INPUT_MOUSE,
    InputSimulator,
    KEYEVENTF_KEYUP,
    KEYEVENTF_UNICODE,
    MOUSEEVENTF_ABSOLUTE,
    MOUSEEVENTF_LEFTDOWN,
    MOUSEEVENTF_LEFTUP,
    MOUSEEVENTF_MOVE,
    MOUSEEVENTF_VIRTUALDESK,
    MousePosition,
    SKYDIVE_EXTRA_INFO,
    TakebackAbortError,
    VK_CONTROL,
    VK_RETURN,
    VK_SHIFT,
    VK_TAB,
    Win32InputBackend,
    build_unicode_key_inputs,
    screen_to_absolute_virtual,
)


class _FakeWin32Backend:
    def __init__(
        self,
        cursor: MousePosition = MousePosition(100, 100),
        foreground_hwnd: int = 500,
        titles: Dict[int, str] | None = None,
        roots: Dict[int, int] | None = None,
        virtual_bounds: Tuple[int, int, int, int] = (0, 0, 1920, 1200),
    ):
        self.cursor = cursor
        self.foreground_hwnd = foreground_hwnd
        self.titles = titles or {500: "Target Editor", 999: "Other App"}
        self.roots = roots or {}
        self.virtual_bounds = virtual_bounds
        self.sent_batches: List[List[INPUT]] = []

    def get_cursor_pos(self) -> MousePosition:
        return self.cursor

    def get_foreground_window(self) -> int:
        return self.foreground_hwnd

    def get_root_window(self, hwnd: int) -> int:
        return self.roots.get(hwnd, hwnd)

    def get_window_title(self, hwnd: int) -> str:
        return self.titles.get(hwnd, "")

    def get_virtual_screen_bounds(self) -> Tuple[int, int, int, int]:
        return self.virtual_bounds

    def send_inputs(self, inputs: List[INPUT]) -> int:
        self.sent_batches.append(list(inputs))
        vx, vy, vw, vh = self.virtual_bounds
        for inp in inputs:
            if inp.type == INPUT_MOUSE and (inp.mi.dwFlags & MOUSEEVENTF_ABSOLUTE):
                nx = inp.mi.dx / 65535.0
                ny = inp.mi.dy / 65535.0
                self.cursor = MousePosition(
                    vx + int(round(nx * max(1, vw - 1))),
                    vy + int(round(ny * max(1, vh - 1))),
                )
        return len(inputs)

    @property
    def total_sent(self) -> int:
        return sum(len(b) for b in self.sent_batches)


class TestSendInputControl(unittest.TestCase):
    def test_virtual_desktop_coordinate_mapping(self) -> None:
        """Goal: verify exact virtual desktop 0..65535 mapping including negative multi-monitor origins."""
        self.assertEqual(screen_to_absolute_virtual(0, 0, (0, 0, 1920, 1200)), (0, 0))
        self.assertEqual(screen_to_absolute_virtual(1919, 1199, (0, 0, 1920, 1200)), (65535, 65535))
        self.assertEqual(screen_to_absolute_virtual(-1920, 0, (-1920, 0, 3840, 1200)), (0, 0))
        self.assertEqual(screen_to_absolute_virtual(1919, 1199, (-1920, 0, 3840, 1200)), (65535, 65535))
        # Clamped beyond bounds
        self.assertEqual(screen_to_absolute_virtual(9999, -50, (0, 0, 1920, 1200)), (65535, 0))

    def test_foreground_hwnd_assertion_blocks_mismatch_with_zero_events(self) -> None:
        """Goal: assert foreground HWND/title before SendInput and block mismatched windows cleanly."""
        backend = _FakeWin32Backend(foreground_hwnd=500)
        sim = InputSimulator(backend=backend)
        sim.anchor_cursor()

        # Matching HWND and title succeeds and dispatches move + down + up
        ok = sim.click_at(
            400,
            300,
            expected_hwnd=500,
            expected_title_substr="Target Editor",
        )
        self.assertTrue(ok)
        self.assertEqual(backend.total_sent, 3)  # move + leftdown + leftup
        self.assertEqual(backend.sent_batches[0][0].mi.dwFlags & MOUSEEVENTF_VIRTUALDESK, MOUSEEVENTF_VIRTUALDESK)

        # Child control whose root window is foreground 500 also passes
        backend.roots[501] = 500
        self.assertTrue(sim.click(expected_hwnd=501))

        # Foreground focus changes to another window -> zero new SendInput events!
        sent_before = backend.total_sent
        backend.foreground_hwnd = 999
        with self.assertRaises(ForegroundMismatchError):
            sim.click_at(450, 320, expected_hwnd=500)
        self.assertEqual(backend.total_sent, sent_before)

        # Wrong window title even on same HWND -> zero SendInput events!
        backend.foreground_hwnd = 500
        with self.assertRaises(ForegroundMismatchError):
            sim.type_text("secret", expected_hwnd=500, expected_title_substr="Finance")
        self.assertEqual(backend.total_sent, sent_before)

    def test_physical_mouse_delta_takeback_abort_during_smooth_move(self) -> None:
        """Goal: immediate physical mouse-delta (>24 px) takeback abort stops cursor motion and later clicks."""
        events: List[Tuple[str, dict]] = []
        backend = _FakeWin32Backend(cursor=MousePosition(100, 100), foreground_hwnd=500)
        sim = InputSimulator(
            backend=backend,
            takeback_threshold_px=DEFAULT_TAKEBACK_THRESHOLD_PX,
            on_abort=lambda code, info: events.append((code, info)),
        )
        sim.anchor_cursor()

        # Small physical jitter <= 24 px does not abort
        backend.cursor = MousePosition(120, 100)  # +20 px <= 24 px
        self.assertFalse(sim.check_mouse_takeover())
        self.assertFalse(sim.aborted)

        # Physical hand moves mouse +30 px (>24 px) during smooth cursor motion
        backend_steps = {"count": 0}
        orig_send = backend.send_inputs

        def send_with_user_takeback(inputs: List[INPUT]) -> int:
            res = orig_send(inputs)
            backend_steps["count"] += 1
            if backend_steps["count"] == 2:
                # Simulate physical hand yanking the mouse 40 px away right after step 2
                backend.cursor = MousePosition(backend.cursor.x + 40, backend.cursor.y)
            return res

        backend.send_inputs = send_with_user_takeback  # type: ignore[method-assign]

        with self.assertRaises(TakebackAbortError):
            sim.move_mouse_smooth(900, 600, steps=6, step_delay_s=0.0, expected_hwnd=500)

        self.assertTrue(sim.aborted)
        self.assertEqual(backend_steps["count"], 2)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0][0], "physical_mouse_takeback")

        # Subsequent clicks/typing remain blocked until explicit reset_abort()
        sent_after_abort = backend.total_sent
        with self.assertRaises(TakebackAbortError):
            sim.click(expected_hwnd=500)
        with self.assertRaises(TakebackAbortError):
            sim.type_text("abc", expected_hwnd=500)
        self.assertEqual(backend.total_sent, sent_after_abort)

        sim.reset_abort()
        self.assertFalse(sim.aborted)
        self.assertTrue(sim.click(expected_hwnd=500))

    def test_drag_always_releases_left_button_when_aborted_mid_drag(self) -> None:
        """Goal: drag must send MOUSEEVENTF_LEFTUP even if takeback triggers mid-drag."""
        backend = _FakeWin32Backend(cursor=MousePosition(50, 50), foreground_hwnd=500)
        sim = InputSimulator(backend=backend)
        sim.anchor_cursor()

        calls = {"n": 0}
        orig_send = backend.send_inputs

        def inject_takeback_on_move(inputs: List[INPUT]) -> int:
            res = orig_send(inputs)
            calls["n"] += 1
            if calls["n"] == 3:  # after initial move (1), leftdown (2), first smooth step (3)
                backend.cursor = MousePosition(backend.cursor.x + 50, backend.cursor.y)
            return res

        backend.send_inputs = inject_takeback_on_move  # type: ignore[method-assign]

        with self.assertRaises(TakebackAbortError):
            sim.drag(100, 100, 500, 500, steps=5, expected_hwnd=500)

        last_batch = backend.sent_batches[-1]
        self.assertEqual(len(last_batch), 1)
        self.assertEqual(last_batch[0].mi.dwFlags, MOUSEEVENTF_LEFTUP)

    def test_unicode_surrogate_special_keys_and_negative_scroll(self) -> None:
        """Goal: verify SendInput Unicode surrogate pairs, Enter/Tab, and signed scroll wheel encoding."""
        # 'A' (1 unit -> 2 inputs), '\n' (2 inputs), '\t' (2 inputs), '🚀' (2 UTF-16 units -> 4 inputs)
        inputs = build_unicode_key_inputs("A\n\t🚀")
        self.assertEqual(len(inputs), 10)
        self.assertEqual(inputs[0].type, INPUT_KEYBOARD)
        self.assertEqual(inputs[0].ki.dwFlags, KEYEVENTF_UNICODE)
        self.assertEqual(inputs[0].ki.wScan, ord("A"))
        self.assertEqual(inputs[0].ki.dwExtraInfo, SKYDIVE_EXTRA_INFO)
        self.assertEqual(inputs[2].ki.wVk, VK_RETURN)
        self.assertEqual(inputs[4].ki.wVk, VK_TAB)
        self.assertEqual(inputs[9].ki.dwFlags, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP)

        backend = _FakeWin32Backend(foreground_hwnd=500)
        sim = InputSimulator(backend=backend)
        sim.anchor_cursor()
        self.assertTrue(sim.scroll(-120, expected_hwnd=500))
        wheel_val = backend.sent_batches[-1][0].mi.mouseData
        self.assertEqual(wheel_val, (-120) & 0xFFFFFFFF)

        # Key combination presses in order and releases in reverse order
        self.assertTrue(sim.key_combination(VK_CONTROL, VK_SHIFT, expected_hwnd=500))
        combo = backend.sent_batches[-1]
        self.assertEqual(len(combo), 4)
        self.assertEqual((combo[0].ki.wVk, combo[0].ki.dwFlags), (VK_CONTROL, 0))
        self.assertEqual((combo[1].ki.wVk, combo[1].ki.dwFlags), (VK_SHIFT, 0))
        self.assertEqual((combo[2].ki.wVk, combo[2].ki.dwFlags), (VK_SHIFT, KEYEVENTF_KEYUP))
        self.assertEqual((combo[3].ki.wVk, combo[3].ki.dwFlags), (VK_CONTROL, KEYEVENTF_KEYUP))

        # Double-click asserts foreground HWND before second click too
        self.assertTrue(sim.click(double=True, expected_hwnd=500))
        self.assertEqual(len(backend.sent_batches[-1]), 2)
        self.assertEqual(len(backend.sent_batches[-2]), 2)

        # CRLF emits a single VK_RETURN rather than both Unicode CR and VK_RETURN
        crlf_inputs = build_unicode_key_inputs("a\r\nb\rc")
        self.assertEqual(len(crlf_inputs), 10)
        self.assertFalse(any(inp.ki.wScan == 13 for inp in crlf_inputs))

    def test_win32_hwnd_prototypes_and_atomic_expected_cursor_update(self) -> None:
        """Goal: verify Win32 HWND prototypes avoid 32-bit sign extension and move_mouse updates expected cursor before SendInput."""
        if sys.platform == "win32":
            import ctypes
            from automation.uia import _get_win32_apis

            user32, kernel32 = _get_win32_apis()
            Win32InputBackend._bind_prototypes(user32)
            self.assertIs(user32.GetForegroundWindow.restype, wintypes.HWND)
            self.assertIs(user32.GetAncestor.restype, wintypes.HWND)
            self.assertIs(kernel32.OpenProcess.restype, wintypes.HANDLE)

        backend = _FakeWin32Backend(cursor=MousePosition(100, 100), foreground_hwnd=0x80001234)
        sim = InputSimulator(backend=backend)
        sim.anchor_cursor()

        seen_during_send: List[Tuple[MousePosition | None, bool]] = []
        orig_send = backend.send_inputs

        def probe_during_send(inputs: List[INPUT]) -> int:
            res = orig_send(inputs)
            # Simulate concurrent check_mouse_takeover inside move_mouse dispatch
            seen_during_send.append((sim.expected_cursor, sim.check_mouse_takeover()))
            return res

        backend.send_inputs = probe_during_send  # type: ignore[method-assign]
        self.assertTrue(sim.move_mouse(800, 600))
        self.assertEqual(seen_during_send, [(MousePosition(800, 600), False)])
        self.assertFalse(sim.aborted)


if __name__ == "__main__":
    unittest.main()
