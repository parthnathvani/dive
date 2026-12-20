"""Perceptual frame differencing and idle-frame gating for screen perception."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from .overlay_exclusion import ExcludedRect

try:
    import cv2

    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False


@dataclass(frozen=True)
class DiffRegion:
    """A changed region detected between keyframes in frame coordinates."""

    x: int
    y: int
    width: int
    height: int
    change_score: float
    mean_delta: float = 0.0

    def to_dict(self) -> dict:
        return {
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "change_score": self.change_score,
            "mean_delta": self.mean_delta,
        }


@dataclass(frozen=True)
class DiffResult:
    """Detailed outcome of perceptual frame-diff gating."""

    changed: bool
    skipped: bool
    change_score: float
    changed_pixel_ratio: float
    mean_luma_delta: float
    dhash_distance: int
    regions: List[DiffRegion]
    frame_hash: str
    elapsed_ms: float

    def to_dict(self) -> dict:
        return {
            "changed": self.changed,
            "skipped": self.skipped,
            "change_score": self.change_score,
            "changed_pixel_ratio": self.changed_pixel_ratio,
            "mean_luma_delta": self.mean_luma_delta,
            "dhash_distance": self.dhash_distance,
            "regions": [r.to_dict() for r in self.regions],
            "frame_hash": self.frame_hash,
            "elapsed_ms": self.elapsed_ms,
        }


def _extract_frame_array(frame_or_array: Any) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Support either raw np.ndarray frames or CapturedFrame objects."""
    if isinstance(frame_or_array, np.ndarray):
        return frame_or_array, (0, 0)
    data = getattr(frame_or_array, "data", None)
    if isinstance(data, np.ndarray):
        origin = getattr(frame_or_array, "monitor_origin", (0, 0))
        return data, origin
    raise TypeError(f"Expected numpy.ndarray or CapturedFrame, got {type(frame_or_array).__name__}")


def _to_luma(frame: np.ndarray) -> np.ndarray:
    """Convert BGRA/BGR/RGB/Gray uint8 frame to perceptual 8-bit luma."""
    if frame.ndim == 2:
        return frame.astype(np.uint8, copy=False)
    channels = frame.shape[2]
    if CV2_AVAILABLE:
        if channels == 4:
            return cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
        if channels == 3:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # ITU-R BT.601 luma weights for BGRA/BGR fallback without OpenCV
    b = frame[:, :, 0].astype(np.float32)
    g = frame[:, :, 1].astype(np.float32)
    r = frame[:, :, 2].astype(np.float32)
    return np.clip(0.114 * b + 0.587 * g + 0.299 * r, 0, 255).astype(np.uint8)


def _resize_area(luma: np.ndarray, width: int, height: int) -> np.ndarray:
    if CV2_AVAILABLE:
        return cv2.resize(luma, (width, height), interpolation=cv2.INTER_AREA)
    y_idx = np.linspace(0, luma.shape[0] - 1, height).astype(int)
    x_idx = np.linspace(0, luma.shape[1] - 1, width).astype(int)
    return luma[np.ix_(y_idx, x_idx)]


def compute_dhash(luma: np.ndarray, hash_size: int = 8) -> int:
    """Compute a 64-bit horizontal gradient perceptual difference hash."""
    small = _resize_area(luma, hash_size + 1, hash_size)
    diff = small[:, 1:] > small[:, :-1]
    bits = 0
    for val in diff.ravel():
        bits = (bits << 1) | int(bool(val))
    return bits


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


class FrameDiff:
    """
    Perceptual frame-diff gate that skips unchanged/idle desktop frames.

    Only updates its reference keyframe when a change crosses thresholds, preventing
    slow drift or multi-frame fade transitions from silently passing unnoticed.
    """

    def __init__(
        self,
        threshold: float = 0.01,
        min_region_size: int = 16,
        max_regions: int = 10,
        downscale_factor: int = 4,
        pixel_delta_threshold: int = 18,
        hash_distance_threshold: int = 3,
        min_hash_pixel_ratio: float = 0.002,
        emit_first_frame: bool = False,
        ignore_rects: Optional[Sequence[ExcludedRect]] = None,
    ):
        if downscale_factor < 1:
            raise ValueError("downscale_factor must be >= 1")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0.0 and 1.0")
        self.threshold = threshold
        self.min_region_size = min_region_size
        self.max_regions = max_regions
        self.downscale_factor = downscale_factor
        self.pixel_delta_threshold = pixel_delta_threshold
        self.hash_distance_threshold = hash_distance_threshold
        self.min_hash_pixel_ratio = min_hash_pixel_ratio
        self.emit_first_frame = emit_first_frame
        self.ignore_rects: List[ExcludedRect] = list(ignore_rects or [])

        self.previous_downscaled: Optional[np.ndarray] = None
        self._previous_hash: Optional[int] = None
        self._last_result: Optional[DiffResult] = None
        self.total_frames = 0
        self.emitted_frames = 0
        self.skipped_frames = 0

    @property
    def last_result(self) -> Optional[DiffResult]:
        return self._last_result

    def set_ignore_rects(self, rects: Sequence[ExcludedRect]) -> None:
        self.ignore_rects = list(rects)

    def compare(self, current_frame: Any) -> Tuple[bool, List[DiffRegion]]:
        """Backward-compatible tuple interface returning (changed, regions)."""
        result = self.evaluate(current_frame)
        return result.changed, result.regions

    def evaluate(
        self,
        current_frame: Any,
        extra_ignore_rects: Optional[Sequence[ExcludedRect]] = None,
    ) -> DiffResult:
        """Evaluate perceptual diff against the current reference keyframe."""
        t0 = time.perf_counter()
        array, monitor_origin = _extract_frame_array(current_frame)
        if array.size == 0 or array.shape[0] == 0 or array.shape[1] == 0:
            raise ValueError("Cannot diff an empty frame")

        self.total_frames += 1
        height, width = array.shape[:2]
        downscaled = self._downscale_luma(array)
        curr_hash = compute_dhash(downscaled)
        hash_hex = f"{curr_hash:016x}"

        # Shape/resolution switch resets baseline and flags a change.
        if (
            self.previous_downscaled is None
            or self.previous_downscaled.shape != downscaled.shape
        ):
            is_resolution_change = self.previous_downscaled is not None
            self.previous_downscaled = downscaled
            self._previous_hash = curr_hash
            changed = self.emit_first_frame or is_resolution_change
            regions = (
                [DiffRegion(0, 0, width, height, 1.0, 255.0)]
                if changed
                else []
            )
            if changed:
                self.emitted_frames += 1
            else:
                self.skipped_frames += 1
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._last_result = DiffResult(
                changed=changed,
                skipped=not changed,
                change_score=1.0 if changed else 0.0,
                changed_pixel_ratio=1.0 if changed else 0.0,
                mean_luma_delta=0.0,
                dhash_distance=64 if changed else 0,
                regions=regions,
                frame_hash=hash_hex,
                elapsed_ms=elapsed_ms,
            )
            return self._last_result

        diff_luma = np.abs(
            downscaled.astype(np.int16) - self.previous_downscaled.astype(np.int16)
        ).astype(np.uint8)

        active_mask = self._build_active_mask(
            downscaled.shape[1],
            downscaled.shape[0],
            width,
            height,
            monitor_origin,
            extra_ignore_rects,
        )
        if active_mask is not None:
            diff_luma = np.where(active_mask, diff_luma, 0).astype(np.uint8)
            active_pixels = int(np.count_nonzero(active_mask))
        else:
            active_pixels = int(diff_luma.size)

        if active_pixels <= 0:
            self.skipped_frames += 1
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._last_result = DiffResult(
                changed=False,
                skipped=True,
                change_score=0.0,
                changed_pixel_ratio=0.0,
                mean_luma_delta=0.0,
                dhash_distance=0,
                regions=[],
                frame_hash=hash_hex,
                elapsed_ms=elapsed_ms,
            )
            return self._last_result

        binary = (diff_luma >= self.pixel_delta_threshold).astype(np.uint8) * 255
        changed_pixels = int(np.count_nonzero(binary))
        changed_pixel_ratio = changed_pixels / float(active_pixels)
        mean_luma_delta = float(diff_luma.sum()) / float(active_pixels)
        dhash_dist = (
            hamming_distance(self._previous_hash, curr_hash)
            if self._previous_hash is not None
            else 0
        )

        regions = self._extract_regions(binary, diff_luma, width, height)
        total_region_coverage = (
            sum(r.width * r.height for r in regions) / float(width * height)
            if regions
            else 0.0
        )
        change_score = max(changed_pixel_ratio, total_region_coverage)

        changed = bool(
            (len(regions) > 0 and change_score >= self.threshold)
            or (changed_pixel_ratio >= self.threshold)
            or (
                dhash_dist >= self.hash_distance_threshold
                and changed_pixel_ratio >= self.min_hash_pixel_ratio
            )
        )

        if changed:
            self.previous_downscaled = downscaled
            self._previous_hash = curr_hash
            self.emitted_frames += 1
        else:
            self.skipped_frames += 1

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._last_result = DiffResult(
            changed=changed,
            skipped=not changed,
            change_score=change_score,
            changed_pixel_ratio=changed_pixel_ratio,
            mean_luma_delta=mean_luma_delta,
            dhash_distance=dhash_dist,
            regions=regions if changed else [],
            frame_hash=hash_hex,
            elapsed_ms=elapsed_ms,
        )
        return self._last_result

    def _downscale_luma(self, frame: np.ndarray) -> np.ndarray:
        luma = _to_luma(frame)
        h, w = luma.shape[:2]
        new_h = max(8, h // self.downscale_factor)
        new_w = max(8, w // self.downscale_factor)
        return _resize_area(luma, new_w, new_h)

    def _build_active_mask(
        self,
        dw: int,
        dh: int,
        orig_w: int,
        orig_h: int,
        monitor_origin: Tuple[int, int],
        extra_ignore_rects: Optional[Sequence[ExcludedRect]],
    ) -> Optional[np.ndarray]:
        rects = list(self.ignore_rects)
        if extra_ignore_rects:
            rects.extend(extra_ignore_rects)
        if not rects:
            return None

        mask = np.ones((dh, dw), dtype=bool)
        scale_x = dw / float(max(1, orig_w))
        scale_y = dh / float(max(1, orig_h))
        for rect in rects:
            bounds = rect.to_frame_bounds(orig_w, orig_h, monitor_origin=monitor_origin)
            if bounds is None:
                continue
            x1, y1, x2, y2 = bounds
            dx1 = max(0, int(x1 * scale_x))
            dy1 = max(0, int(y1 * scale_y))
            dx2 = min(dw, int(np.ceil(x2 * scale_x)))
            dy2 = min(dh, int(np.ceil(y2 * scale_y)))
            if dx2 > dx1 and dy2 > dy1:
                mask[dy1:dy2, dx1:dx2] = False
        return mask

    def _extract_regions(
        self,
        binary: np.ndarray,
        diff_luma: np.ndarray,
        orig_w: int,
        orig_h: int,
    ) -> List[DiffRegion]:
        dh, dw = binary.shape[:2]
        scale_x = orig_w / float(max(1, dw))
        scale_y = orig_h / float(max(1, dh))
        regions: List[DiffRegion] = []

        if CV2_AVAILABLE:
            contours, _ = cv2.findContours(
                binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                ox = int(round(x * scale_x))
                oy = int(round(y * scale_y))
                ow = int(round(w * scale_x))
                oh = int(round(h * scale_y))
                if ow < self.min_region_size or oh < self.min_region_size:
                    continue
                patch_bin = binary[y : y + h, x : x + w]
                patch_diff = diff_luma[y : y + h, x : x + w]
                density = float(np.count_nonzero(patch_bin)) / float(max(1, w * h))
                mean_delta = float(patch_diff.mean()) if patch_diff.size else 0.0
                regions.append(DiffRegion(ox, oy, ow, oh, density, mean_delta))
        else:
            ys, xs = np.nonzero(binary)
            if ys.size > 0:
                x1, x2 = int(xs.min()), int(xs.max()) + 1
                y1, y2 = int(ys.min()), int(ys.max()) + 1
                ox = int(round(x1 * scale_x))
                oy = int(round(y1 * scale_y))
                ow = int(round((x2 - x1) * scale_x))
                oh = int(round((y2 - y1) * scale_y))
                if ow >= self.min_region_size and oh >= self.min_region_size:
                    patch = binary[y1:y2, x1:x2]
                    density = float(np.count_nonzero(patch)) / float(max(1, patch.size))
                    mean_delta = float(diff_luma[y1:y2, x1:x2].mean())
                    regions.append(DiffRegion(ox, oy, ow, oh, density, mean_delta))

        regions.sort(key=lambda r: (r.width * r.height, r.change_score), reverse=True)
        return regions[: self.max_regions]

    def reset(self) -> None:
        """Clear reference keyframe and counters."""
        self.previous_downscaled = None
        self._previous_hash = None
        self._last_result = None
        self.total_frames = 0
        self.emitted_frames = 0
        self.skipped_frames = 0
