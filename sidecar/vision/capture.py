"""Windows DXGI Desktop Duplication capture with overlay exclusion and diff gating."""

from __future__ import annotations

import asyncio
import ctypes
from dataclasses import dataclass, field
from datetime import datetime, timezone
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
from uuid import UUID, uuid4

from loguru import logger
import numpy as np

from .diff import DiffResult, FrameDiff
from .overlay_exclusion import (
    ExcludedRect,
    apply_exclusion_masks,
    enable_per_monitor_dpi_awareness,
    get_window_rect,
    is_window_excluded_from_capture,
    is_window_visible_on_screen,
    set_window_display_affinity,
)

try:
    import dxcam

    DXCAM_AVAILABLE = True
except ImportError:
    dxcam = None  # type: ignore[assignment]
    DXCAM_AVAILABLE = False
    logger.warning("dxcam not available, using fallback capture")

try:
    import mss

    MSS_AVAILABLE = True
except ImportError:
    mss = None  # type: ignore[assignment]
    MSS_AVAILABLE = False
    logger.warning("mss not available")


MIN_CAPTURE_FPS = 15
MAX_CAPTURE_FPS = 30
DEFAULT_CAPTURE_FPS = 30


def clamp_capture_fps(fps: int, strict: bool = False) -> int:
    """Validate and clamp target capture FPS to the 15-30 fps perceptual budget."""
    if not isinstance(fps, int) or isinstance(fps, bool) or fps <= 0:
        raise ValueError(f"Capture FPS must be a positive integer, got {fps!r}")
    if strict and not (MIN_CAPTURE_FPS <= fps <= MAX_CAPTURE_FPS):
        raise ValueError(
            f"Capture FPS must be within [{MIN_CAPTURE_FPS}, {MAX_CAPTURE_FPS}], got {fps}"
        )
    return max(MIN_CAPTURE_FPS, min(MAX_CAPTURE_FPS, fps))


@dataclass
class CapturedFrame:
    """A captured screen frame with monitor origin and exclusion metadata."""

    frame_id: UUID
    timestamp: datetime
    width: int
    height: int
    data: np.ndarray  # BGRA uint8
    monitor_index: int = 0
    monitor_origin: Tuple[int, int] = (0, 0)
    backend: str = "dxgi"
    sequence: int = 0
    capture_latency_ms: float = 0.0
    excluded_hwnds: Tuple[int, ...] = ()
    is_duplicate: bool = False


@dataclass
class CaptureMetrics:
    """Runtime statistics for screen capture and diff gating."""

    frames_captured: int = 0
    frames_gated_changed: int = 0
    frames_gated_skipped: int = 0
    none_reads: int = 0
    last_latency_ms: float = 0.0
    avg_latency_ms: float = 0.0
    measured_fps: float = 0.0
    excluded_overlays_verified: int = 0


def _create_mss():
    if not MSS_AVAILABLE or mss is None:
        return None
    cls = getattr(mss, "MSS", None) or mss.mss
    return cls()


def _get_monitor_origin(monitor_index: int) -> Tuple[int, int]:
    """Resolve monitor (left, top) origin in virtual screen coordinates."""
    if MSS_AVAILABLE and mss is not None:
        try:
            with _create_mss() as sct:
                idx = monitor_index + 1
                if 0 <= idx < len(sct.monitors):
                    mon = sct.monitors[idx]
                    return (int(mon["left"]), int(mon["top"]))
        except Exception:
            pass
    return (0, 0)


class ScreenCapture:
    """
    High-speed screen capture using Windows DXGI Desktop Duplication (15-30 fps).

    Supports:
    - Hardware exclusion via Win32 WDA_EXCLUDEFROMCAPTURE on assistant overlay HWNDs
    - Fallback region masking for unprotected overlay rects or non-DXGI capture
    - Perceptual frame-diff gating via `capture_gated`
    - Injectable frame source for deterministic sandboxed tests
    """

    def __init__(
        self,
        monitor_index: int = 0,
        fps: int = DEFAULT_CAPTURE_FPS,
        strict_fps: bool = False,
        backend: str = "auto",
        frame_source: Optional[Callable[[], Optional[np.ndarray]]] = None,
        monitor_origin: Optional[Tuple[int, int]] = None,
        mask_unprotected_overlays: bool = True,
    ):
        self.monitor_index = monitor_index
        self.target_fps = clamp_capture_fps(fps, strict=strict_fps)
        self.backend_preference = backend
        self._frame_source = frame_source
        self._monitor_origin = monitor_origin
        self.mask_unprotected_overlays = mask_unprotected_overlays

        self.camera: Any = None
        self.mss_capture: Any = None
        self.active_backend: str = "uninitialized"
        self.running = False
        self._config: Dict[str, Any] = {}
        self._lock = threading.Lock()
        self._excluded_hwnds: List[int] = []
        self._excluded_rects: List[ExcludedRect] = []
        self._sequence = 0
        self._last_raw_frame: Optional[np.ndarray] = None
        self._start_time: Optional[float] = None
        self.metrics = CaptureMetrics()

    @property
    def monitor_origin(self) -> Tuple[int, int]:
        if self._monitor_origin is not None:
            return self._monitor_origin
        self._monitor_origin = _get_monitor_origin(self.monitor_index)
        return self._monitor_origin

    async def initialize(self) -> None:
        """Initialize the requested capture backend (DXGI primary, MSS fallback)."""
        enable_per_monitor_dpi_awareness()

        if self._frame_source is not None or self.backend_preference == "mock":
            self.active_backend = "mock"
            self.running = True
            self._start_time = time.perf_counter()
            logger.info("ScreenCapture initialized with injected frame source")
            return

        if self.backend_preference in ("auto", "dxgi") and DXCAM_AVAILABLE:
            try:
                self.camera = dxcam.create(
                    output_idx=self.monitor_index,
                    output_color="BGRA",
                )
                if self.camera is None:
                    raise RuntimeError("dxcam.create returned None")
                self.camera.start(target_fps=self.target_fps, video_mode=False)
                self.active_backend = "dxgi"
                self.running = True
                self._start_time = time.perf_counter()
                logger.info(
                    f"DXGI capture initialized on monitor {self.monitor_index} at {self.target_fps} FPS"
                )
                return
            except Exception as exc:
                logger.warning(f"DXGI capture failed: {exc}, falling back to MSS")
                self._release_dxcam()

        if self.backend_preference in ("auto", "mss") and MSS_AVAILABLE:
            self.mss_capture = _create_mss()
            self.active_backend = "mss"
            self.running = True
            self._start_time = time.perf_counter()
            logger.info(f"MSS capture initialized on monitor {self.monitor_index}")
            return

        raise RuntimeError("No screen capture backend available")

    def register_overlay_hwnd(self, hwnd: int, enforce_affinity: bool = True) -> bool:
        """
        Register an assistant overlay window HWND to exclude from screen capture.

        Enforces and verifies Win32 WDA_EXCLUDEFROMCAPTURE when running on Windows.
        """
        if not hwnd:
            return False
        excluded = is_window_excluded_from_capture(hwnd)
        if not excluded and enforce_affinity:
            set_window_display_affinity(hwnd, 0x00000011)
            excluded = is_window_excluded_from_capture(hwnd)
        with self._lock:
            if hwnd not in self._excluded_hwnds:
                self._excluded_hwnds.append(hwnd)
            self._refresh_verified_overlay_count_locked()
        return excluded

    def unregister_overlay_hwnd(self, hwnd: int) -> None:
        with self._lock:
            self._excluded_hwnds = [h for h in self._excluded_hwnds if h != hwnd]
            self._refresh_verified_overlay_count_locked()

    def register_excluded_rect(self, rect: ExcludedRect) -> None:
        with self._lock:
            self._excluded_rects.append(rect)

    def clear_exclusions(self) -> None:
        with self._lock:
            self._excluded_hwnds.clear()
            self._excluded_rects.clear()
            self.metrics.excluded_overlays_verified = 0

    def _refresh_verified_overlay_count_locked(self) -> None:
        self.metrics.excluded_overlays_verified = sum(
            1 for h in self._excluded_hwnds if is_window_excluded_from_capture(h)
        )

    def _get_active_exclusion_rects_locked(self) -> List[ExcludedRect]:
        rects: List[ExcludedRect] = list(self._excluded_rects)
        if not self.mask_unprotected_overlays:
            return rects
        for hwnd in self._excluded_hwnds:
            # Windows reports WDA_NONE while an overlay is hidden or minimized, so
            # skip non-visible windows instead of blacking out underlying desktop content.
            if not is_window_visible_on_screen(hwnd):
                continue
            # Hardware WDA_EXCLUDEFROMCAPTURE omits the overlay cleanly under DXGI,
            # leaving underlying pixels intact. Only mask if affinity isn't active or on MSS.
            if self.active_backend == "dxgi" and is_window_excluded_from_capture(hwnd):
                continue
            rect = get_window_rect(hwnd, label=f"hwnd:{hwnd}")
            if rect is not None:
                rects.append(rect)
        return rects

    def get_active_exclusion_rects(self) -> List[ExcludedRect]:
        """Collect screen rectangles that must be masked if hardware affinity is absent."""
        with self._lock:
            return self._get_active_exclusion_rects_locked()

    def capture_frame_sync(self) -> Optional[CapturedFrame]:
        """Synchronous frame grab suitable for dedicated worker threads and tight loops."""
        t0 = time.perf_counter()
        raw_frame: Optional[np.ndarray] = None
        is_duplicate = False

        with self._lock:
            if self.active_backend == "mock" and self._frame_source is not None:
                raw_frame = self._frame_source()
            elif self.active_backend == "dxgi" and self.camera is not None:
                # dxcam runs its own capture thread after start(); read only via get_latest_frame()
                # to avoid racing concurrent grab() calls against the active capture thread.
                raw_frame = self.camera.get_latest_frame()
                if raw_frame is None and self._last_raw_frame is not None:
                    self.metrics.none_reads += 1
                    raw_frame = self._last_raw_frame
                    is_duplicate = True
            elif self.active_backend == "mss" and self.mss_capture is not None:
                idx = min(self.monitor_index + 1, len(self.mss_capture.monitors) - 1)
                monitor = self.mss_capture.monitors[idx]
                screenshot = self.mss_capture.grab(monitor)
                raw_frame = np.array(screenshot, dtype=np.uint8)
                self._monitor_origin = (int(monitor["left"]), int(monitor["top"]))

            if raw_frame is None:
                self.metrics.none_reads += 1
                return None

            self._last_raw_frame = raw_frame
            exclusion_rects = self._get_active_exclusion_rects_locked()
            origin = self.monitor_origin
            backend_name = self.active_backend
            excluded_hwnds = tuple(self._excluded_hwnds)
            if exclusion_rects:
                raw_frame = apply_exclusion_masks(
                    raw_frame, exclusion_rects, monitor_origin=origin
                )

            self._sequence += 1
            seq = self._sequence
            latency_ms = (time.perf_counter() - t0) * 1000.0
            self._update_metrics_locked(latency_ms)

        height, width = raw_frame.shape[:2]

        return CapturedFrame(
            frame_id=uuid4(),
            timestamp=datetime.now(timezone.utc),
            width=width,
            height=height,
            data=raw_frame,
            monitor_index=self.monitor_index,
            monitor_origin=origin,
            backend=backend_name,
            sequence=seq,
            capture_latency_ms=latency_ms,
            excluded_hwnds=excluded_hwnds,
            is_duplicate=is_duplicate,
        )

    async def capture_frame(self) -> Optional[CapturedFrame]:
        """Capture a single frame without blocking the asyncio event loop."""
        return await asyncio.to_thread(self.capture_frame_sync)

    async def capture_gated(
        self, frame_diff: FrameDiff
    ) -> Tuple[Optional[CapturedFrame], Optional[DiffResult]]:
        """
        Capture a frame and gate it through perceptual FrameDiff.

        Returns `(frame, diff_result)` when changed, or `(None, diff_result)` when skipped.
        """
        frame = await self.capture_frame()
        if frame is None:
            return None, None

        diff_result = frame_diff.evaluate(frame)
        if diff_result.changed:
            self.metrics.frames_gated_changed += 1
            return frame, diff_result
        self.metrics.frames_gated_skipped += 1
        return None, diff_result

    def _update_metrics_locked(self, latency_ms: float) -> None:
        n = self.metrics.frames_captured
        self.metrics.frames_captured = n + 1
        self.metrics.last_latency_ms = latency_ms
        self.metrics.avg_latency_ms = (
            (self.metrics.avg_latency_ms * n + latency_ms) / float(n + 1)
        )
        if self._start_time is not None:
            elapsed = max(1e-6, time.perf_counter() - self._start_time)
            self.metrics.measured_fps = self.metrics.frames_captured / elapsed

    def _update_config_sync(self, config: Dict[str, Any]) -> None:
        if "fps" in config:
            next_fps = clamp_capture_fps(int(config["fps"]))
            with self._lock:
                self.target_fps = next_fps
                if self.camera is not None:
                    self.camera.stop()
                    self.camera.start(target_fps=self.target_fps, video_mode=False)
        if "overlay_hwnd" in config and config["overlay_hwnd"]:
            self.register_overlay_hwnd(int(config["overlay_hwnd"]))

    async def update_config(self, config: Dict[str, Any]) -> None:
        """Update capture configuration (FPS clamped to 15-30, overlay exclusions)."""
        self._config.update(config)
        await asyncio.to_thread(self._update_config_sync, dict(config))

    def _release_dxcam(self) -> None:
        if self.camera is not None:
            try:
                self.camera.stop()
            except Exception:
                pass
            try:
                self.camera.release()
            except Exception:
                pass
            self.camera = None

    def _shutdown_sync(self) -> None:
        with self._lock:
            self.running = False
            self._release_dxcam()
            if self.mss_capture is not None:
                try:
                    self.mss_capture.close()
                except Exception:
                    pass
                self.mss_capture = None
            self.active_backend = "stopped"

    async def shutdown(self) -> None:
        """Stop capture backends and release resources without blocking the asyncio loop."""
        await asyncio.to_thread(self._shutdown_sync)
        logger.info("Screen capture shutdown")
