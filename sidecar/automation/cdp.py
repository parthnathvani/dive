"""Tier-2 Playwright/CDP accessibility bridge for Chrome and Edge."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import math
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from loguru import logger

from vision.grounding import BoundingBox

try:
    from playwright.async_api import async_playwright

    PLAYWRIGHT_AVAILABLE = True
except ImportError:
    async_playwright = None  # type: ignore[assignment]
    PLAYWRIGHT_AVAILABLE = False
    logger.warning("playwright not available")

IS_WINDOWS = sys.platform == "win32"


@dataclass(frozen=True)
class ViewportMetrics:
    """Browser window and viewport geometry needed to map DOM rects to screen coordinates."""

    viewport_left: float
    viewport_top: float
    device_pixel_ratio: float = 1.0
    page_zoom: float = 1.0
    inner_width: Optional[float] = None
    inner_height: Optional[float] = None

    @classmethod
    def from_window_bounds(
        cls,
        window_left: float,
        window_top: float,
        chrome_offset_x: float = 0.0,
        chrome_offset_y: float = 0.0,
        device_pixel_ratio: float = 1.0,
        page_zoom: float = 1.0,
        inner_width: Optional[float] = None,
        inner_height: Optional[float] = None,
    ) -> "ViewportMetrics":
        scale = device_pixel_ratio * page_zoom
        return cls(
            viewport_left=window_left + chrome_offset_x * scale,
            viewport_top=window_top + chrome_offset_y * scale,
            device_pixel_ratio=device_pixel_ratio,
            page_zoom=page_zoom,
            inner_width=inner_width,
            inner_height=inner_height,
        )


def is_dom_rect_in_viewport(
    dom_rect: Dict[str, float],
    metrics: ViewportMetrics,
) -> bool:
    """Return True when the DOM rect has positive size and its center lies in the viewport."""
    x = float(dom_rect.get("x", dom_rect.get("left", 0.0)))
    y = float(dom_rect.get("y", dom_rect.get("top", 0.0)))
    width = float(dom_rect.get("width", 0.0))
    height = float(dom_rect.get("height", 0.0))
    if not all(math.isfinite(v) for v in (x, y, width, height)):
        return False
    if width <= 0.0 or height <= 0.0:
        return False

    cx = x + width / 2.0
    cy = y + height / 2.0
    if metrics.inner_width is not None and metrics.inner_width > 0.0:
        if x + width <= 0.0 or x >= metrics.inner_width or not (0.0 <= cx <= metrics.inner_width):
            return False
    if metrics.inner_height is not None and metrics.inner_height > 0.0:
        if y + height <= 0.0 or y >= metrics.inner_height or not (0.0 <= cy <= metrics.inner_height):
            return False
    return True


def dom_rect_to_screen_bbox(
    dom_rect: Dict[str, float],
    metrics: ViewportMetrics,
    use_physical_pixels: bool = True,
) -> BoundingBox:
    """
    Map a DOM viewport bounding rect (`x/left`, `y/top`, `width`, `height`) to screen pixels.
    """
    x = float(dom_rect.get("x", dom_rect.get("left", 0.0)))
    y = float(dom_rect.get("y", dom_rect.get("top", 0.0)))
    width = float(dom_rect.get("width", 0.0))
    height = float(dom_rect.get("height", 0.0))
    if not all(math.isfinite(v) for v in (x, y, width, height)):
        raise ValueError(f"DOM rect has non-finite values: {dom_rect!r}")
    if width <= 0.0 or height <= 0.0:
        raise ValueError(f"DOM rect must have positive width and height: {dom_rect!r}")

    scale = (metrics.device_pixel_ratio * metrics.page_zoom) if use_physical_pixels else 1.0
    left = int(round(metrics.viewport_left + x * scale))
    top = int(round(metrics.viewport_top + y * scale))
    right = int(round(metrics.viewport_left + (x + width) * scale))
    bottom = int(round(metrics.viewport_top + (y + height) * scale))
    if right <= left:
        right = left + 1
    if bottom <= top:
        bottom = top + 1
    return BoundingBox(left=left, top=top, right=right, bottom=bottom)


def _ax_value(prop: Any) -> str:
    if isinstance(prop, dict):
        return str(prop.get("value", "") or "")
    return str(prop or "")


def match_ax_nodes(
    ax_nodes: List[Dict[str, Any]],
    name: str = "",
    role: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Filter CDP Accessibility.getFullAXTree nodes by accessible name and optional ARIA role.

    Exact normalized matches rank ahead of substring matches; ignored nodes are excluded.
    """
    target_name = " ".join(name.lower().split())
    target_role = role.lower().strip() if role else None
    exact: List[Dict[str, Any]] = []
    partial: List[Dict[str, Any]] = []

    for node in ax_nodes:
        if not isinstance(node, dict) or node.get("ignored", False):
            continue
        node_role = _ax_value(node.get("role")).lower()
        node_name = " ".join(_ax_value(node.get("name")).lower().split())
        if target_role and node_role != target_role:
            continue
        if not target_name:
            if node.get("backendDOMNodeId"):
                exact.append(node)
            continue
        if node_name == target_name:
            exact.append(node)
        elif target_name in node_name:
            partial.append(node)

    return exact + partial


def _get_win32_client_rect(hwnd: int) -> Optional[Tuple[int, int, int, int]]:
    """Return physical screen coordinates (client_x, client_y, client_w, client_h) for `hwnd`."""
    if not IS_WINDOWS or not hwnd:
        return None
    user32 = ctypes.windll.user32
    user32.IsWindow.argtypes = [wintypes.HWND]
    user32.IsWindow.restype = wintypes.BOOL
    user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetClientRect.restype = wintypes.BOOL
    user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
    user32.ClientToScreen.restype = wintypes.BOOL
    if not user32.IsWindow(wintypes.HWND(hwnd)):
        return None
    client = wintypes.RECT()
    origin = wintypes.POINT(0, 0)
    if not user32.GetClientRect(wintypes.HWND(hwnd), ctypes.byref(client)):
        return None
    if not user32.ClientToScreen(wintypes.HWND(hwnd), ctypes.byref(origin)):
        return None
    return (int(origin.x), int(origin.y), int(client.right), int(client.bottom))


class CDPAutomation:
    """
    Playwright / Chrome DevTools Protocol (CDP) bridge for Chrome and Edge.

    Connects cleanly on demand to an active CDP debugging endpoint without spawning
    unexpected browser windows during startup.
    """

    def __init__(self, cdp_url: str = "http://127.0.0.1:9222"):
        self.cdp_url = cdp_url
        self.playwright: Any = None
        self.browser: Any = None
        self.context: Any = None
        self.page: Any = None
        self.cdp_session: Any = None
        self._owns_browser = False

    @property
    def is_connected(self) -> bool:
        return self.cdp_session is not None and self.page is not None

    async def initialize(self, auto_connect: bool = False) -> None:
        """Prepare Playwright runtime; optionally connect if a CDP browser is already listening."""
        if not PLAYWRIGHT_AVAILABLE:
            logger.warning("Playwright not available")
            return
        if auto_connect:
            await self.connect(self.cdp_url)

    async def connect(self, cdp_url: Optional[str] = None, page_url_substring: Optional[str] = None) -> bool:
        """Attach to an existing Chrome or Edge instance exposing CDP."""
        if not PLAYWRIGHT_AVAILABLE or async_playwright is None:
            return False
        target_url = cdp_url or self.cdp_url
        try:
            if self.playwright is None:
                self.playwright = await async_playwright().start()
            self.browser = await self.playwright.chromium.connect_over_cdp(target_url)
            self._owns_browser = False
            self.context = (
                self.browser.contexts[0]
                if self.browser.contexts
                else await self.browser.new_context()
            )
            pages = self.context.pages
            selected = None
            if page_url_substring:
                for candidate in pages:
                    if page_url_substring in (candidate.url or ""):
                        selected = candidate
                        break
            self.page = selected or (pages[0] if pages else await self.context.new_page())
            self.cdp_session = await self.page.context.new_cdp_session(self.page)
            logger.info(f"CDP Automation connected to {target_url}")
            return True
        except Exception as exc:
            logger.warning(f"CDP connection to {target_url} failed: {exc}")
            return False

    def attach_session(self, page: Any, cdp_session: Any) -> None:
        """Attach an externally managed Playwright page and CDP session (e.g. sandbox tests)."""
        self.page = page
        self.cdp_session = cdp_session

    async def execute_cdp(self, method: str, params: Optional[Dict[str, Any]] = None) -> Any:
        """Execute a raw CDP command."""
        if not self.cdp_session:
            return {"error": "CDP session not available"}
        try:
            return await self.cdp_session.send(method, params or {})
        except Exception as exc:
            logger.error(f"CDP command {method} failed: {exc}")
            return {"error": str(exc)}

    async def get_accessibility_tree(self) -> Dict[str, Any]:
        """Fetch full Chromium Accessibility Tree via CDP."""
        return await self.execute_cdp("Accessibility.getFullAXTree", {})

    async def get_viewport_metrics(self, hwnd: Optional[int] = None) -> ViewportMetrics:
        """Compute exact screen origin of the Chromium web viewport."""
        js = (
            "() => ({ screenX: window.screenX, screenY: window.screenY, "
            "outerWidth: window.outerWidth, outerHeight: window.outerHeight, "
            "innerWidth: window.innerWidth, innerHeight: window.innerHeight, "
            "dpr: window.devicePixelRatio || 1 })"
        )
        info = await self.evaluate(js)
        if not isinstance(info, dict):
            return ViewportMetrics(0.0, 0.0, 1.0, 1.0)

        dpr = float(info.get("dpr", 1.0) or 1.0)
        inner_w = float(info.get("innerWidth", 0.0) or 0.0)
        inner_h = float(info.get("innerHeight", 0.0) or 0.0)
        outer_w = float(info.get("outerWidth", inner_w) or inner_w)
        outer_h = float(info.get("outerHeight", inner_h) or inner_h)

        if hwnd:
            client = _get_win32_client_rect(hwnd)
            if client is not None:
                client_x, client_y, client_w, client_h = client
                viewport_w_px = inner_w * dpr
                viewport_h_px = inner_h * dpr
                left_offset = max(0.0, (client_w - viewport_w_px) / 2.0)
                top_offset = max(0.0, client_h - viewport_h_px)
                return ViewportMetrics(
                    viewport_left=client_x + left_offset,
                    viewport_top=client_y + top_offset,
                    device_pixel_ratio=dpr,
                    page_zoom=1.0,
                    inner_width=inner_w if inner_w > 0 else None,
                    inner_height=inner_h if inner_h > 0 else None,
                )

        # Fallback estimate from DOM window metrics when HWND client bounds are unavailable.
        side_chrome = max(0.0, (outer_w - inner_w) / 2.0)
        top_chrome = max(0.0, outer_h - inner_h - side_chrome)
        return ViewportMetrics.from_window_bounds(
            window_left=float(info.get("screenX", 0.0) or 0.0) * dpr,
            window_top=float(info.get("screenY", 0.0) or 0.0) * dpr,
            chrome_offset_x=side_chrome,
            chrome_offset_y=top_chrome,
            device_pixel_ratio=dpr,
            page_zoom=1.0,
            inner_width=inner_w if inner_w > 0 else None,
            inner_height=inner_h if inner_h > 0 else None,
        )

    async def ground_element(
        self,
        label: str = "",
        role: Optional[str] = None,
        selector: Optional[str] = None,
        hwnd: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Resolve a browser element to screen coordinates via CSS selector or CDP AXTree.

        Returns None when no matching element is visible inside the viewport.
        """
        if not self.is_connected:
            return None

        t0 = time.perf_counter()
        metrics = await self.get_viewport_metrics(hwnd=hwnd)

        # 1. Explicit CSS selector path via Playwright
        if selector:
            el = await self.page.query_selector(selector)
            if el is None:
                return None
            box = await el.bounding_box()
            if not box or not is_dom_rect_in_viewport(box, metrics):
                return None
            screen_box = dom_rect_to_screen_bbox(box, metrics)
            return {
                "label": label or selector,
                "role": role or "",
                "selector": selector,
                "dom_rect": box,
                "bbox": screen_box,
                "center": screen_box.center,
                "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                "source": "selector",
            }

        # 2. Accessibility tree lookup via CDP Accessibility.getFullAXTree
        ax_resp = await self.get_accessibility_tree()
        ax_nodes = ax_resp.get("nodes", []) if isinstance(ax_resp, dict) else []
        candidates = match_ax_nodes(ax_nodes, name=label, role=role)
        for node in candidates:
            backend_id = node.get("backendDOMNodeId")
            if not backend_id:
                continue
            dom_rect = await self._resolve_backend_node_rect(int(backend_id))
            if dom_rect is None or not is_dom_rect_in_viewport(dom_rect, metrics):
                continue
            screen_box = dom_rect_to_screen_bbox(dom_rect, metrics)
            return {
                "label": _ax_value(node.get("name")) or label,
                "role": _ax_value(node.get("role")),
                "backend_node_id": int(backend_id),
                "dom_rect": dom_rect,
                "bbox": screen_box,
                "center": screen_box.center,
                "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                "source": "ax_tree",
            }

        return None

    async def _resolve_backend_node_rect(self, backend_node_id: int) -> Optional[Dict[str, float]]:
        resolved = await self.execute_cdp(
            "DOM.resolveNode", {"backendNodeId": backend_node_id}
        )
        obj = resolved.get("object") if isinstance(resolved, dict) else None
        object_id = obj.get("objectId") if isinstance(obj, dict) else None
        if object_id:
            rect_resp = await self.execute_cdp(
                "Runtime.callFunctionOn",
                {
                    "objectId": object_id,
                    "functionDeclaration": (
                        "function() { const r = this.getBoundingClientRect(); "
                        "return { x: r.left, y: r.top, width: r.width, height: r.height }; }"
                    ),
                    "returnByValue": True,
                },
            )
            value = (
                rect_resp.get("result", {}).get("value")
                if isinstance(rect_resp, dict)
                else None
            )
            if (
                isinstance(value, dict)
                and float(value.get("width", 0.0)) > 0
                and float(value.get("height", 0.0)) > 0
            ):
                return {
                    "x": float(value["x"]),
                    "y": float(value["y"]),
                    "width": float(value["width"]),
                    "height": float(value["height"]),
                }

        # Fallback to DOM.getBoxModel if Runtime.callFunctionOn isn't usable
        box_resp = await self.execute_cdp(
            "DOM.getBoxModel", {"backendNodeId": backend_node_id}
        )
        model = box_resp.get("model") if isinstance(box_resp, dict) else None
        border = model.get("border") if isinstance(model, dict) else None
        if isinstance(border, list) and len(border) >= 8:
            xs = [float(border[i]) for i in (0, 2, 4, 6)]
            ys = [float(border[i]) for i in (1, 3, 5, 7)]
            w = max(xs) - min(xs)
            h = max(ys) - min(ys)
            if w > 0 and h > 0:
                return {"x": min(xs), "y": min(ys), "width": w, "height": h}
        return None

    async def find_element(self, selector: str) -> Optional[Dict[str, Any]]:
        """Find element by CSS selector."""
        if not self.page:
            return None
        try:
            element = await self.page.query_selector(selector)
            if element:
                box = await element.bounding_box()
                return {
                    "selector": selector,
                    "bounding_box": box,
                    "element": element,
                }
        except Exception as exc:
            logger.error(f"Find element failed: {exc}")
        return None

    async def evaluate(self, script: str) -> Any:
        """Evaluate JavaScript in page context."""
        if not self.page:
            return None
        try:
            return await self.page.evaluate(script)
        except Exception as exc:
            logger.error(f"Evaluate failed: {exc}")
            return None

    async def shutdown(self) -> None:
        """Detach CDP session and stop Playwright cleanly without killing user browsers."""
        if self.cdp_session is not None:
            try:
                await self.cdp_session.detach()
            except Exception:
                pass
            self.cdp_session = None
        if self._owns_browser and self.browser is not None:
            try:
                await self.browser.close()
            except Exception:
                pass
        self.browser = None
        self.context = None
        self.page = None
        if self.playwright is not None:
            try:
                await self.playwright.stop()
            except Exception:
                pass
            self.playwright = None
        logger.info("CDP Automation shutdown")
