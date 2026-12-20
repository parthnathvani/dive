"""Deterministic unit and sandboxed pipeline tests for DXGI capture, overlay exclusion, and perceptual FrameDiff."""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vision.capture import (  # noqa: E402
    MAX_CAPTURE_FPS,
    MIN_CAPTURE_FPS,
    ScreenCapture,
    clamp_capture_fps,
)
from vision.diff import FrameDiff  # noqa: E402
from vision.overlay_exclusion import (  # noqa: E402
    ExcludedRect,
    apply_exclusion_masks,
    is_window_visible_on_screen,
)


def _make_bgra_frame(width: int = 640, height: int = 480, bg: tuple[int, int, int, int] = (20, 24, 32, 255)) -> np.ndarray:
    frame = np.empty((height, width, 4), dtype=np.uint8)
    frame[:, :] = bg
    return frame


class TestCaptureAndFrameDiff(unittest.TestCase):
    def test_fps_clamping_and_validation(self) -> None:
        """Goal: enforce 15-30 fps capture range and reject invalid FPS."""
        self.assertEqual(clamp_capture_fps(5), MIN_CAPTURE_FPS)
        self.assertEqual(clamp_capture_fps(15), 15)
        self.assertEqual(clamp_capture_fps(24), 24)
        self.assertEqual(clamp_capture_fps(30), 30)
        self.assertEqual(clamp_capture_fps(60), MAX_CAPTURE_FPS)

        with self.assertRaises(ValueError):
            clamp_capture_fps(0)
        with self.assertRaises(ValueError):
            clamp_capture_fps(-15)
        with self.assertRaises(ValueError):
            clamp_capture_fps(True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            clamp_capture_fps(10, strict=True)

    def test_overlay_exclusion_masks_multi_monitor_origin(self) -> None:
        """Goal: exclude assistant overlay rectangle relative to monitor origin."""
        frame = _make_bgra_frame(640, 480, bg=(80, 120, 200, 255))
        rect = ExcludedRect(left=-1820, top=40, right=-1620, bottom=120, label="hud")
        masked = apply_exclusion_masks(frame, [rect], monitor_origin=(-1920, 0), fill_value=0)

        # Region inside overlay [40:120, 100:300] must be zeroed; outside untouched
        self.assertTrue(np.all(masked[40:120, 100:300] == 0))
        self.assertTrue(np.all(masked[0:30, 0:50] == np.array([80, 120, 200, 255], dtype=np.uint8)))
        self.assertTrue(np.all(frame[40:120, 100:300] == np.array([80, 120, 200, 255], dtype=np.uint8)))

    def test_capture_gated_skips_idle_and_overlay_only_updates(self) -> None:
        """Goal: perceptual frame-diff gating skips unchanged frames and masked overlay updates."""
        base = _make_bgra_frame(640, 480, bg=(18, 22, 28, 255))
        overlay_only = base.copy()
        overlay_only[16:96, 120:520] = [255, 255, 255, 255]  # Unprotected overlay area

        desktop_changed = base.copy()
        desktop_changed[220:340, 180:360] = [240, 200, 60, 255]  # Real app button change

        sequence = [base, base.copy(), overlay_only, desktop_changed, desktop_changed.copy()]
        idx = {"i": 0}

        def next_frame():
            val = sequence[idx["i"]]
            idx["i"] = min(idx["i"] + 1, len(sequence) - 1)
            return val

        async def run_flow():
            cap = ScreenCapture(fps=24, backend="mock", frame_source=next_frame, monitor_origin=(0, 0))
            cap.register_excluded_rect(ExcludedRect(120, 16, 520, 96, label="hud"))
            await cap.initialize()
            diff = FrameDiff(threshold=0.01, emit_first_frame=True)

            f0, d0 = await cap.capture_gated(diff)
            self.assertIsNotNone(f0)
            self.assertTrue(d0.changed)

            f1, d1 = await cap.capture_gated(diff)
            self.assertIsNone(f1)
            self.assertTrue(d1.skipped)

            # Change inside excluded overlay rect must be masked before diff and skipped
            f2, d2 = await cap.capture_gated(diff)
            self.assertIsNone(f2)
            self.assertFalse(d2.changed)

            # Real desktop content change must pass diff gate with accurate region
            f3, d3 = await cap.capture_gated(diff)
            self.assertIsNotNone(f3)
            self.assertTrue(d3.changed)
            self.assertGreaterEqual(len(d3.regions), 1)
            r = d3.regions[0]
            self.assertLessEqual(abs(r.x - 180), 8)
            self.assertLessEqual(abs(r.y - 220), 8)
            self.assertGreaterEqual(r.width, 160)
            self.assertGreaterEqual(r.height, 100)

            # Repeat unchanged frame must skip again
            f4, d4 = await cap.capture_gated(diff)
            self.assertIsNone(f4)
            self.assertFalse(d4.changed)
            self.assertEqual(cap.metrics.frames_gated_changed, 2)
            self.assertEqual(cap.metrics.frames_gated_skipped, 3)

            await cap.shutdown()

        asyncio.run(run_flow())

    def test_frame_diff_keyframe_prevents_gradual_drift_miss(self) -> None:
        """Goal: unchanged frames must not overwrite reference keyframe and swallow slow transitions."""
        diff = FrameDiff(
            threshold=0.01,
            pixel_delta_threshold=20,
            hash_distance_threshold=64,
            emit_first_frame=False,
        )
        base = _make_bgra_frame(640, 480, bg=(20, 20, 20, 255))
        changed_0, _ = diff.compare(base)
        self.assertFalse(changed_0)

        # Five small +6 steps in a large box: each step alone is <20 luma delta,
        # but cumulatively +30 luma delta crosses threshold vs the held keyframe.
        triggered = False
        for step in range(1, 6):
            frame = base.copy()
            val = 20 + step * 6
            frame[100:260, 100:260] = [val, val, val, 255]
            res = diff.evaluate(frame)
            if step < 4:
                self.assertFalse(res.changed)
            else:
                if res.changed:
                    triggered = True
        self.assertTrue(triggered)

    def test_frame_diff_ignore_rects_and_captured_frame_compat(self) -> None:
        """Goal: ignore_rects suppresses blinking cursor regions while detecting external updates."""
        diff = FrameDiff(
            threshold=0.01,
            ignore_rects=[ExcludedRect(20, 20, 60, 80, label="caret")],
        )
        f1 = _make_bgra_frame(640, 480, bg=(15, 15, 15, 255))
        f2 = f1.copy()
        f2[20:80, 20:60] = [255, 255, 255, 255]  # Inside ignored caret rect
        f3 = f1.copy()
        f3[300:400, 300:420] = [255, 255, 255, 255]  # Outside ignored rect

        self.assertFalse(diff.compare(f1)[0])
        self.assertFalse(diff.compare(f2)[0])

        # Also check CapturedFrame input compatibility (used by sidecar/main.py)
        async def check_captured_frame():
            cap = ScreenCapture(backend="mock", frame_source=lambda: f3)
            await cap.initialize()
            captured = await cap.capture_frame()
            await cap.shutdown()
            changed, regions = diff.compare(captured)
            self.assertTrue(changed)
            self.assertGreaterEqual(len(regions), 1)
            self.assertFalse(hasattr(diff, "previous_frame"))

        asyncio.run(check_captured_frame())

    def test_capture_concurrent_exclusions_and_async_lifecycle(self) -> None:
        """Goal: verify exclusion mutations and async update_config/shutdown synchronize safely."""
        frame = _make_bgra_frame(320, 240, bg=(50, 60, 70, 255))

        async def run_concurrent():
            cap = ScreenCapture(fps=20, backend="mock", frame_source=lambda: frame)
            await cap.initialize()

            async def capture_loop():
                for _ in range(10):
                    await cap.capture_frame()

            async def mutate_exclusions():
                for i in range(5):
                    cap.register_excluded_rect(ExcludedRect(i, i, i + 10, i + 10, label=f"r{i}"))
                    await cap.update_config({"fps": 25})
                    cap.clear_exclusions()

            await asyncio.gather(capture_loop(), mutate_exclusions())
            await cap.shutdown()
            self.assertEqual(cap.active_backend, "stopped")

        asyncio.run(run_concurrent())

    def test_hidden_or_minimized_overlay_hwnd_not_masked(self) -> None:
        """Bugfix (live DXGI validation): hidden overlays return WDA_NONE on Windows and must not black out underlying pixels."""
        self.assertFalse(is_window_visible_on_screen(0))

        base = _make_bgra_frame(640, 480, bg=(30, 140, 70, 255))
        cap = ScreenCapture(fps=24, backend="mock", frame_source=lambda: base, monitor_origin=(0, 0))
        cap._excluded_hwnds.append(12345)
        cap.active_backend = "mock"
        hidden_rect = ExcludedRect(100, 100, 300, 220, hwnd=12345, label="hud")

        with (
            patch("vision.capture.is_window_visible_on_screen", return_value=False),
            patch("vision.capture.is_window_excluded_from_capture", return_value=False),
            patch("vision.capture.get_window_rect", return_value=hidden_rect),
        ):
            self.assertEqual(cap.get_active_exclusion_rects(), [])
            captured = cap.capture_frame_sync()
            self.assertIsNotNone(captured)
            self.assertTrue(np.all(captured.data[120:200, 120:280] == np.array([30, 140, 70, 255], dtype=np.uint8)))

        with (
            patch("vision.capture.is_window_visible_on_screen", return_value=True),
            patch("vision.capture.is_window_excluded_from_capture", return_value=False),
            patch("vision.capture.get_window_rect", return_value=hidden_rect),
        ):
            captured_vis = cap.capture_frame_sync()
            self.assertIsNotNone(captured_vis)
            self.assertTrue(np.all(captured_vis.data[120:200, 120:280] == 0))

        cap.active_backend = "dxgi"
        with (
            patch("vision.capture.is_window_visible_on_screen", return_value=True),
            patch("vision.capture.is_window_excluded_from_capture", return_value=True),
            patch("vision.capture.get_window_rect", return_value=hidden_rect),
        ):
            self.assertEqual(cap.get_active_exclusion_rects(), [])


if __name__ == "__main__":
    unittest.main()
