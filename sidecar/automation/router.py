"""Three-tier hybrid grounding router: (1) UIA -> (2) Playwright/CDP -> (3) Vision."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from vision.capture import ScreenCapture
from vision.grounding import (
    GroundingFailure,
    GroundingMatch,
    GroundingTarget,
    GroundingTier,
    VisualGroundingAdapter,
)

from .cdp import CDPAutomation
from .uia import (
    BROWSER_PROCESS_NAMES,
    UIAutomation,
    WindowInfo,
    find_window_by_title,
    get_foreground_hwnd,
    get_window_info,
)


class HybridGroundingRouter:
    """
    Routes element grounding requests across three tiers:
      1. Windows UI Automation (UIA) for native Win32/WPF/UWP/Office apps (<12 ms target)
      2. Playwright/CDP accessibility bridge for Chrome and Edge
      3. Visual element grounding (VLM bounding boxes / OmniParser v2) for custom canvases
    """

    def __init__(
        self,
        uia: Optional[UIAutomation] = None,
        cdp: Optional[CDPAutomation] = None,
        vision: Optional[VisualGroundingAdapter] = None,
        capture: Optional[ScreenCapture] = None,
        window_inspector: Optional[Callable[[int], Optional[WindowInfo]]] = None,
        foreground_hwnd_provider: Optional[Callable[[], int]] = None,
        window_title_finder: Optional[Callable[[str], int]] = None,
    ):
        self.uia = uia
        self.cdp = cdp
        self.vision = vision
        self.capture = capture
        self._inspect_window = window_inspector or get_window_info
        self._get_foreground_hwnd = foreground_hwnd_provider or get_foreground_hwnd
        self._find_window_by_title = window_title_finder or find_window_by_title

    def select_tier_order(
        self,
        target: GroundingTarget,
        window_info: Optional[WindowInfo],
    ) -> List[GroundingTier]:
        """Choose ordered grounding tiers for `target` and `window_info`."""
        is_browser = self._is_browser_target(target, window_info)
        if target.preferred_tier == GroundingTier.VISION:
            order = [GroundingTier.VISION]
        elif target.preferred_tier == GroundingTier.CDP:
            order = [GroundingTier.CDP, GroundingTier.UIA, GroundingTier.VISION]
        elif target.preferred_tier == GroundingTier.UIA:
            order = [GroundingTier.UIA, GroundingTier.CDP, GroundingTier.VISION]
        elif is_browser:
            # Browsers use CDP DOM/AXTree first; native tab/address chrome may still resolve via UIA.
            order = [GroundingTier.CDP, GroundingTier.UIA, GroundingTier.VISION]
        else:
            order = [GroundingTier.UIA, GroundingTier.VISION]

        if not target.allow_vision_fallback:
            order = [t for t in order if t != GroundingTier.VISION]
        return order

    def _is_browser_target(
        self,
        target: GroundingTarget,
        window_info: Optional[WindowInfo],
    ) -> bool:
        if target.selector:
            return True
        if target.process_name and target.process_name.lower() in BROWSER_PROCESS_NAMES:
            return True
        if window_info is not None and window_info.is_browser:
            return True
        return False

    async def ground(
        self,
        target: GroundingTarget,
        frame: Optional[np.ndarray] = None,
        monitor_origin: Tuple[int, int] = (0, 0),
    ) -> GroundingMatch | GroundingFailure:
        """Execute three-tier hybrid grounding and return match or explicit failure."""
        hwnd: int
        window_info: Optional[WindowInfo] = None

        if target.hwnd is not None:
            if target.hwnd <= 0:
                return GroundingFailure(
                    reason=f"Invalid explicit target HWND: {target.hwnd}",
                    tiers_tried=[],
                    timings_ms={},
                )
            hwnd = target.hwnd
            window_info = self._inspect_window(hwnd)
            if window_info is None:
                return GroundingFailure(
                    reason=f"Target HWND {hwnd} is not an active window",
                    tiers_tried=[],
                    timings_ms={},
                )
        elif target.window_title:
            hwnd = self._find_window_by_title(target.window_title)
            if not hwnd:
                return GroundingFailure(
                    reason=f"No window found matching title {target.window_title!r}",
                    tiers_tried=[],
                    timings_ms={},
                )
            window_info = self._inspect_window(hwnd)
            if window_info is None:
                return GroundingFailure(
                    reason=f"Resolved HWND {hwnd} for {target.window_title!r} is no longer valid",
                    tiers_tried=[],
                    timings_ms={},
                )
        else:
            hwnd = self._get_foreground_hwnd()
            window_info = self._inspect_window(hwnd) if hwnd else None

        order = self.select_tier_order(target, window_info)

        tiers_tried: List[str] = []
        timings_ms: Dict[str, float] = {}
        errors: Dict[str, str] = {}

        for tier in order:
            tiers_tried.append(tier.value)
            if tier == GroundingTier.UIA:
                match, elapsed_ms, err = await self._try_uia(target, hwnd)
            elif tier == GroundingTier.CDP:
                match, elapsed_ms, err = await self._try_cdp(target, hwnd)
            elif tier == GroundingTier.VISION:
                match, elapsed_ms, err = await self._try_vision(
                    target,
                    frame=frame,
                    monitor_origin=monitor_origin,
                    window_info=window_info,
                )
            else:
                continue

            timings_ms[tier.value] = elapsed_ms
            if err:
                errors[tier.value] = err
            if match is not None:
                match.metadata.setdefault("tiers_tried", list(tiers_tried))
                match.metadata.setdefault("timings_ms", dict(timings_ms))
                if window_info is not None:
                    match.metadata.setdefault("hwnd", window_info.hwnd)
                    match.metadata.setdefault("process_name", window_info.process_name)
                return match

        return GroundingFailure(
            reason=f"Target '{target.label}' could not be grounded by tiers {tiers_tried}",
            tiers_tried=tiers_tried,
            timings_ms=timings_ms,
            errors=errors,
        )

    async def _try_uia(
        self,
        target: GroundingTarget,
        hwnd: int,
    ) -> Tuple[Optional[GroundingMatch], float, Optional[str]]:
        if self.uia is None:
            return None, 0.0, "UIA backend not attached"
        # Tier-1 UIA requires at least one native property when targeting controls.
        if not (target.automation_id or target.label or target.class_name or target.role):
            return None, 0.0, "No UIA query criteria provided"
        t0 = time.perf_counter()
        try:
            el = await self.uia.find_element(
                automation_id=target.automation_id or "",
                name=target.label if not target.automation_id else "",
                class_name=target.class_name or "",
                control_type=target.role or "",
                hwnd=hwnd,
            )
            # Retry by name alone if role/control_type filter was overly strict
            if el is None and target.role and target.label and not target.automation_id:
                el = await self.uia.find_element(
                    name=target.label,
                    class_name=target.class_name or "",
                    hwnd=hwnd,
                )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if el is None or el.bbox is None:
                return None, elapsed_ms, "UIA element not found or lacks visible bounds"
            return (
                GroundingMatch(
                    tier=GroundingTier.UIA,
                    label=el.name or el.automation_id or target.label,
                    bbox=el.bbox,
                    center=el.bbox.center,
                    confidence=1.0,
                    elapsed_ms=el.lookup_ms or elapsed_ms,
                    metadata={
                        "automation_id": el.automation_id,
                        "control_type": el.control_type,
                        "from_cache": el.from_cache,
                    },
                ),
                el.lookup_ms or elapsed_ms,
                None,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return None, elapsed_ms, str(exc)

    async def _try_cdp(
        self,
        target: GroundingTarget,
        hwnd: int,
    ) -> Tuple[Optional[GroundingMatch], float, Optional[str]]:
        if self.cdp is None or not self.cdp.is_connected:
            return None, 0.0, "CDP session not connected"
        t0 = time.perf_counter()
        try:
            res = await self.cdp.ground_element(
                label=target.label,
                role=target.role,
                selector=target.selector,
                hwnd=hwnd or None,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if not res:
                return None, elapsed_ms, "CDP element not found"
            bbox = res["bbox"]
            return (
                GroundingMatch(
                    tier=GroundingTier.CDP,
                    label=str(res.get("label") or target.label),
                    bbox=bbox,
                    center=bbox.center,
                    confidence=1.0,
                    elapsed_ms=float(res.get("elapsed_ms", elapsed_ms)),
                    metadata={
                        "source": res.get("source"),
                        "role": res.get("role", ""),
                        "selector": target.selector,
                    },
                ),
                elapsed_ms,
                None,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return None, elapsed_ms, str(exc)

    async def _try_vision(
        self,
        target: GroundingTarget,
        frame: Optional[np.ndarray],
        monitor_origin: Tuple[int, int],
        window_info: Optional[WindowInfo] = None,
    ) -> Tuple[Optional[GroundingMatch], float, Optional[str]]:
        if self.vision is None:
            return None, 0.0, "Tier-3 visual adapter not attached"
        t0 = time.perf_counter()
        active_frame = frame
        origin = monitor_origin
        if active_frame is None and self.capture is not None:
            captured = await self.capture.capture_frame()
            if captured is not None:
                active_frame = captured.data
                origin = captured.monitor_origin
        if active_frame is None:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return None, elapsed_ms, "No screen frame available for Tier-3 vision grounding"

        res = await self.vision.ground(active_frame, target, monitor_origin=origin)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if isinstance(res, GroundingMatch):
            if window_info is not None and window_info.rect is not None:
                win_rect = window_info.rect
                if not win_rect.contains(*res.center):
                    return (
                        None,
                        elapsed_ms,
                        (
                            f"Tier-3 match center {res.center} lies outside target window "
                            f"bounds ({win_rect.left}, {win_rect.top}, {win_rect.right}, {win_rect.bottom})"
                        ),
                    )
            return res, res.elapsed_ms, None
        return None, elapsed_ms, res.reason
