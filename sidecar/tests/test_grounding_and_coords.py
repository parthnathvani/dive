"""Deterministic unit and sandboxed tests for coordinate mapping, Tier-1/2/3 grounding, and hybrid routing."""

from __future__ import annotations

import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import unittest
from typing import Any, Dict, List, Optional

import aiohttp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from automation.cdp import (  # noqa: E402
    CDPAutomation,
    ViewportMetrics,
    dom_rect_to_screen_bbox,
    match_ax_nodes,
)
from automation.router import HybridGroundingRouter  # noqa: E402
from automation.uia import UIAutomation, UIAElement, WindowInfo  # noqa: E402
from vision.grounding import (  # noqa: E402
    BoundingBox,
    CoordFormat,
    GroundingFailure,
    GroundingMatch,
    GroundingTarget,
    GroundingTier,
    VisualGroundingAdapter,
    normalize_bbox_to_screen,
)


class _FakeMockVLMHandler(BaseHTTPRequestHandler):
    routes: Dict[str, Any] = {}

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8") if length else "{}"
        payload = json.loads(body)
        handler = self.routes.get(self.path)
        if handler is None:
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b'{"error":"not found"}')
            return
        status, resp_obj = handler(payload)
        encoded = json.dumps(resp_obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


class _FakeUIA:
    def __init__(self, mapping: Dict[str, UIAElement]):
        self.mapping = mapping
        self.calls: List[Dict[str, Any]] = []

    async def find_element(
        self,
        automation_id: str = "",
        name: str = "",
        class_name: str = "",
        control_type: str = "",
        parent: Optional[UIAElement] = None,
        hwnd: Optional[int] = None,
        use_cache: bool = True,
    ) -> Optional[UIAElement]:
        self.calls.append(
            {
                "automation_id": automation_id,
                "name": name,
                "class_name": class_name,
                "control_type": control_type,
                "hwnd": hwnd,
            }
        )
        key = automation_id or name
        return self.mapping.get(key)


class _FakePage:
    def __init__(self, selectors: Dict[str, Dict[str, float]], viewport_js: Dict[str, float]):
        self._selectors = selectors
        self._viewport_js = viewport_js

    async def query_selector(self, selector: str):
        rect = self._selectors.get(selector)
        if rect is None:
            return None

        class _El:
            async def bounding_box(self_inner):
                return rect

        return _El()

    async def evaluate(self, _script: str):
        return dict(self._viewport_js)


class _FakeCDPSession:
    def __init__(
        self,
        ax_nodes: List[Dict[str, Any]],
        backend_rects: Dict[int, Dict[str, float]],
    ):
        self.ax_nodes = ax_nodes
        self.backend_rects = backend_rects

    async def send(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        params = params or {}
        if method == "Accessibility.getFullAXTree":
            return {"nodes": self.ax_nodes}
        if method == "DOM.resolveNode":
            bid = int(params["backendNodeId"])
            if bid not in self.backend_rects:
                return {}
            return {"object": {"objectId": f"obj-{bid}"}}
        if method == "Runtime.callFunctionOn":
            oid = str(params["objectId"])
            bid = int(oid.split("-")[1])
            return {"result": {"value": self.backend_rects[bid]}}
        return {}


class TestGroundingAndCoordinates(unittest.TestCase):
    def test_normalize_bbox_formats_with_monitor_origin_and_dpi(self) -> None:
        """Goal: verify deterministic coordinate mapping across VLM, Gemini, OmniParser, and pixel formats."""
        # OpenAI/VLM [0..1000] xyxy on 1920x1080 monitor offset at (1920, 0)
        b1 = normalize_bbox_to_screen(
            [100, 200, 300, 400],
            CoordFormat.NORM_1000_XYXY,
            1920,
            1080,
            monitor_origin=(1920, 0),
            dpi_scale=1.0,
        )
        self.assertEqual(b1, BoundingBox(1920 + 192, 216, 1920 + 576, 432))
        self.assertEqual(b1.center, (1920 + 384, 324))

        # Gemini [0..1000] yxyx ([ymin, xmin, ymax, xmax])
        b2 = normalize_bbox_to_screen(
            [200, 100, 400, 300],
            CoordFormat.NORM_1000_YXYX,
            1000,
            1000,
        )
        self.assertEqual(b2, BoundingBox(100, 200, 300, 400))

        # OmniParser v2 [0..1] xyxy with 1.25x DPI scale
        b3 = normalize_bbox_to_screen(
            [0.25, 0.5, 0.5, 0.75],
            CoordFormat.NORM_1_XYXY,
            800,
            400,
            dpi_scale=1.25,
        )
        self.assertEqual(b3, BoundingBox(250, 250, 500, 375))

        # Pixel xywh
        b4 = normalize_bbox_to_screen(
            [50, 60, 120, 40],
            CoordFormat.PIXEL_XYWH,
            1280,
            720,
            monitor_origin=(100, 50),
        )
        self.assertEqual(b4, BoundingBox(150, 110, 270, 150))

    def test_normalize_bbox_rejects_invalid_and_degenerate_boxes(self) -> None:
        """Goal: reject out-of-range, inverted, non-finite, or wrong-arity boxes instead of guessing."""
        for bad_box, fmt in [
            ([500, 100, 300, 400], CoordFormat.NORM_1000_XYXY),  # x2 < x1
            ([0, 0, 1500, 500], CoordFormat.NORM_1000_XYXY),    # out of range
            ([0.1, 0.2, 1.5, 0.8], CoordFormat.NORM_1_XYXY),    # > 1.05
            ([10, 20, 30], CoordFormat.PIXEL_XYXY),             # wrong arity
            ([0, float("nan"), 100, 200], CoordFormat.PIXEL_XYXY),
        ]:
            with self.assertRaises(ValueError):
                normalize_bbox_to_screen(bad_box, fmt, 1920, 1080)

    def test_cdp_dom_rect_to_screen_mapping_and_ax_matching(self) -> None:
        """Goal: verify Playwright/CDP viewport-to-screen mapping and AXTree filtering."""
        metrics = ViewportMetrics.from_window_bounds(
            window_left=100.0,
            window_top=50.0,
            chrome_offset_x=8.0,
            chrome_offset_y=84.0,
            device_pixel_ratio=1.5,
            page_zoom=1.0,
        )
        # viewport_left = 100 + 8*1.5 = 112; viewport_top = 50 + 84*1.5 = 176
        # dom (200, 100, 120, 40) * 1.5 = (300, 150, 180, 60) -> (412, 326, 592, 386)
        screen_box = dom_rect_to_screen_bbox(
            {"x": 200.0, "y": 100.0, "width": 120.0, "height": 40.0},
            metrics,
        )
        self.assertEqual(screen_box, BoundingBox(412, 326, 592, 386))
        self.assertEqual(screen_box.center, (502, 356))

        nodes = [
            {"ignored": True, "role": {"value": "button"}, "name": {"value": "Export"}, "backendDOMNodeId": 1},
            {"ignored": False, "role": {"value": "button"}, "name": {"value": "Export CSV (Legacy)"}, "backendDOMNodeId": 2},
            {"ignored": False, "role": {"value": "button"}, "name": {"value": "Export CSV"}, "backendDOMNodeId": 3},
        ]
        matched = match_ax_nodes(nodes, name="export csv", role="button")
        self.assertEqual([m["backendDOMNodeId"] for m in matched], [3, 2])

    def test_tier3_visual_grounding_with_local_http_server(self) -> None:
        """Goal: verify Tier-3 OmniParser v2, OpenAI VLM, Gemini VLM, and failure handling via HTTP."""
        routes = {
            "/parse": lambda _p: (
                200,
                {
                    "parsed_content_list": [
                        {"type": "icon", "content": "Unlabeled Canvas Play", "interactivity": True, "bbox": [0.2, 0.3, 0.4, 0.5]},
                        {"type": "text", "content": "Status label", "interactivity": False, "bbox": [0.0, 0.0, 0.1, 0.1]},
                    ]
                },
            ),
            "/v1/chat/completions": lambda p: (
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    '```json\n{"found": true, "bbox": [250, 500, 350, 600], '
                                    '"coord_format": "norm_1000_xyxy", "confidence": 0.94, "label": "Brush Tool"}\n```'
                                )
                            }
                        }
                    ]
                }
                if "Brush Tool" in json.dumps(p)
                else {
                    "choices": [
                        {"message": {"content": '{"found": false, "confidence": 0.0}'}}
                    ]
                },
            ),
            "/gemini": lambda _p: (
                200,
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": '{"found": true, "bbox": [100, 200, 300, 400], "coord_format": "norm_1000_yxyx", "confidence": 0.91}'
                                    }
                                ]
                            }
                        }
                    ]
                },
            ),
            "/broken": lambda _p: (200, {"choices": [{"message": {"content": "not-json"}}]}),
        }
        _FakeMockVLMHandler.routes = routes
        server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeMockVLMHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        frame = np.zeros((1000, 1000, 4), dtype=np.uint8)

        async def run_checks():
            # 1. OmniParser v2 adapter
            omni = VisualGroundingAdapter(
                provider="omniparser",
                omniparser_endpoint=f"http://127.0.0.1:{port}/parse",
            )
            m1 = await omni.ground(frame, GroundingTarget(label="Unlabeled Canvas Play", role="icon"))
            self.assertIsInstance(m1, GroundingMatch)
            assert isinstance(m1, GroundingMatch)
            self.assertEqual(m1.tier, GroundingTier.VISION)
            self.assertEqual(m1.bbox, BoundingBox(200, 300, 400, 500))
            self.assertEqual(m1.center, (300, 400))

            # Absent label fails cleanly
            miss = await omni.ground(frame, GroundingTarget(label="Nonexistent Control"))
            self.assertIsInstance(miss, GroundingFailure)

            # 2. OpenAI-compatible VLM adapter (strips ```json fences)
            vlm = VisualGroundingAdapter(
                provider="openai_vlm",
                vlm_endpoint=f"http://127.0.0.1:{port}/v1/chat/completions",
            )
            m2 = await vlm.ground(frame, GroundingTarget(label="Brush Tool"))
            self.assertIsInstance(m2, GroundingMatch)
            assert isinstance(m2, GroundingMatch)
            self.assertEqual(m2.bbox, BoundingBox(250, 500, 350, 600))

            m2_miss = await vlm.ground(frame, GroundingTarget(label="Missing Button"))
            self.assertIsInstance(m2_miss, GroundingFailure)

            # 3. Gemini VLM adapter ([ymin, xmin, ymax, xmax])
            gem = VisualGroundingAdapter(
                provider="gemini_vlm",
                gemini_endpoint=f"http://127.0.0.1:{port}/gemini",
            )
            m3 = await gem.ground(frame, GroundingTarget(label="Layer Toggle"))
            self.assertIsInstance(m3, GroundingMatch)
            assert isinstance(m3, GroundingMatch)
            self.assertEqual(m3.bbox, BoundingBox(200, 100, 400, 300))

            # 4. Malformed JSON returns GroundingFailure
            broken = VisualGroundingAdapter(
                provider="openai_vlm",
                vlm_endpoint=f"http://127.0.0.1:{port}/broken",
            )
            m4 = await broken.ground(frame, GroundingTarget(label="Anything"))
            self.assertIsInstance(m4, GroundingFailure)

        try:
            asyncio.run(run_checks())
        finally:
            server.shutdown()
            server.server_close()

    def test_hybrid_router_routes_native_to_uia_and_falls_back_to_vision(self) -> None:
        """Goal: verify 3-tier router uses UIA first for native Win32 apps and falls back to Vision on custom canvas."""
        uia_el = UIAElement(
            automation_id="btnSave",
            name="Save",
            control_type="Button",
            bounding_rect={"left": 100, "top": 200, "right": 220, "bottom": 240, "width": 120, "height": 40},
            hwnd=101,
            lookup_ms=2.4,
        )
        fake_uia = _FakeUIA({"Save": uia_el})

        async def mock_post(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout_s: float):
            return {
                "parsed_content_list": [
                    {"type": "icon", "content": "Custom Canvas Node", "interactivity": True, "bbox": [0.5, 0.5, 0.7, 0.7]}
                ]
            }

        vision = VisualGroundingAdapter(
            provider="omniparser",
            omniparser_endpoint="http://127.0.0.1:0/parse",
            http_post=mock_post,
        )
        router = HybridGroundingRouter(
            uia=fake_uia,  # type: ignore[arg-type]
            vision=vision,
            window_inspector=lambda hwnd: WindowInfo(
                hwnd=hwnd,
                title="Custom App",
                class_name="Win32App",
                process_name="notepad.exe",
                pid=1234,
            ),
            foreground_hwnd_provider=lambda: 101,
        )

        async def run_routing():
            # Tier 1 UIA hit
            hit = await router.ground(GroundingTarget(label="Save"))
            self.assertIsInstance(hit, GroundingMatch)
            assert isinstance(hit, GroundingMatch)
            self.assertEqual(hit.tier, GroundingTier.UIA)
            self.assertEqual(hit.center, (160, 220))
            self.assertLess(hit.elapsed_ms, 12.0)

            # UIA miss on custom canvas -> falls back to Tier 3 Vision
            frame = np.zeros((400, 800, 4), dtype=np.uint8)
            vis_hit = await router.ground(GroundingTarget(label="Custom Canvas Node"), frame=frame)
            self.assertIsInstance(vis_hit, GroundingMatch)
            assert isinstance(vis_hit, GroundingMatch)
            self.assertEqual(vis_hit.tier, GroundingTier.VISION)
            self.assertEqual(vis_hit.bbox, BoundingBox(400, 200, 560, 280))
            self.assertEqual(vis_hit.metadata["tiers_tried"], ["uia", "vision"])

        asyncio.run(run_routing())

    def test_hybrid_router_resolves_window_by_title_when_hwnd_omitted(self) -> None:
        """Goal: verify router resolves target HWND via window_title when hwnd is omitted."""
        uia_el = UIAElement(
            automation_id="btnRun",
            name="Run",
            control_type="Button",
            bounding_rect={"left": 10, "top": 20, "right": 90, "bottom": 50, "width": 80, "height": 30},
            hwnd=777,
            lookup_ms=1.5,
        )
        fake_uia = _FakeUIA({"Run": uia_el})
        router = HybridGroundingRouter(
            uia=fake_uia,  # type: ignore[arg-type]
            window_inspector=lambda hwnd: WindowInfo(
                hwnd=hwnd,
                title="Target Window",
                class_name="Win32App",
                process_name="app.exe",
                pid=4321,
            ),
            foreground_hwnd_provider=lambda: 999,
            window_title_finder=lambda title: 777 if "Target Window" in title else 0,
        )

        match = asyncio.run(router.ground(GroundingTarget(label="Run", window_title="Target Window")))
        self.assertIsInstance(match, GroundingMatch)
        assert isinstance(match, GroundingMatch)
        self.assertEqual(match.tier, GroundingTier.UIA)
        self.assertEqual(fake_uia.calls[0]["hwnd"], 777)

    def test_router_rejects_unmatched_title_invalid_hwnd_and_out_of_window_vision(self) -> None:
        """Goal: verify router fails explicitly on unresolvable targets and constrains Vision to window bounds."""
        async def mock_post(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout_s: float):
            return {
                "parsed_content_list": [
                    {"type": "icon", "content": "Far Offscreen Icon", "interactivity": True, "bbox": [0.7, 0.7, 0.8, 0.8]},
                    {"type": "icon", "content": "In Window Icon", "interactivity": True, "bbox": [0.1, 0.1, 0.2, 0.2]},
                ]
            }

        vision = VisualGroundingAdapter(
            provider="omniparser",
            omniparser_endpoint="http://127.0.0.1:0/parse",
            http_post=mock_post,
        )
        fake_uia = _FakeUIA({})
        router = HybridGroundingRouter(
            uia=fake_uia,  # type: ignore[arg-type]
            vision=vision,
            window_inspector=lambda hwnd: (
                WindowInfo(
                    hwnd=hwnd,
                    title="Bounded App",
                    class_name="Win32App",
                    process_name="app.exe",
                    pid=42,
                    rect=BoundingBox(0, 0, 400, 400),
                )
                if hwnd == 303
                else None
            ),
            foreground_hwnd_provider=lambda: 303,
            window_title_finder=lambda _title: 0,
        )

        frame = np.zeros((1000, 1000, 4), dtype=np.uint8)

        async def run_checks():
            # Unmatched window_title must fail cleanly, never fall back to foreground 303
            miss_title = await router.ground(
                GroundingTarget(label="In Window Icon", window_title="Missing Window"),
                frame=frame,
            )
            self.assertIsInstance(miss_title, GroundingFailure)
            self.assertEqual(miss_title.tiers_tried, [])

            # Invalid explicit HWND <= 0 or closed HWND must fail cleanly
            miss_zero = await router.ground(GroundingTarget(label="Save", hwnd=0), frame=frame)
            miss_closed = await router.ground(GroundingTarget(label="Save", hwnd=99999), frame=frame)
            self.assertIsInstance(miss_zero, GroundingFailure)
            self.assertIsInstance(miss_closed, GroundingFailure)
            self.assertEqual(len(fake_uia.calls), 0)

            # Out-of-window Vision bbox (750, 750) outside (0,0,400,400) must be rejected
            out_match = await router.ground(
                GroundingTarget(label="Far Offscreen Icon", hwnd=303),
                frame=frame,
            )
            self.assertIsInstance(out_match, GroundingFailure)

            # In-window Vision bbox (150, 150) inside (0,0,400,400) succeeds
            in_match = await router.ground(
                GroundingTarget(label="In Window Icon", hwnd=303),
                frame=frame,
            )
            self.assertIsInstance(in_match, GroundingMatch)

        asyncio.run(run_checks())

    def test_cdp_rejects_off_viewport_dom_elements(self) -> None:
        """Goal: verify CDP ignores DOM rects scrolled outside the visible browser viewport."""
        cdp = CDPAutomation()
        fake_page = _FakePage(
            selectors={
                "#scrolled-away": {"x": 50.0, "y": 850.0, "width": 120.0, "height": 32.0},
                "#visible-btn": {"x": 50.0, "y": 200.0, "width": 120.0, "height": 32.0},
            },
            viewport_js={
                "screenX": 0.0,
                "screenY": 0.0,
                "outerWidth": 1000.0,
                "outerHeight": 800.0,
                "innerWidth": 1000.0,
                "innerHeight": 700.0,
                "dpr": 1.0,
            },
        )
        fake_session = _FakeCDPSession(
            ax_nodes=[
                {"ignored": False, "role": {"value": "button"}, "name": {"value": "Footer Action"}, "backendDOMNodeId": 10},
                {"ignored": False, "role": {"value": "button"}, "name": {"value": "Footer Action"}, "backendDOMNodeId": 11},
            ],
            backend_rects={
                10: {"x": 40.0, "y": -100.0, "width": 100.0, "height": 30.0},
                11: {"x": 40.0, "y": 300.0, "width": 100.0, "height": 30.0},
            },
        )
        cdp.attach_session(fake_page, fake_session)

        async def run_checks():
            self.assertIsNone(await cdp.ground_element(selector="#scrolled-away"))
            vis = await cdp.ground_element(selector="#visible-btn")
            self.assertIsNotNone(vis)
            ax_hit = await cdp.ground_element(label="Footer Action", role="button")
            self.assertIsNotNone(ax_hit)
            assert ax_hit is not None
            self.assertEqual(ax_hit["backend_node_id"], 11)

        asyncio.run(run_checks())

    def test_uia_unknown_control_type_and_desktop_guard(self) -> None:
        """Goal: reject unknown COM control types instead of matching root and guard Desktop queries."""
        class _FakeCOM:
            def CreatePropertyCondition(self, *_args):
                return ("prop", _args)

            def CreateTrueCondition(self):
                return "TRUE"

            def CreateAndCondition(self, a, b):
                return ("and", a, b)

        uia = UIAutomation()
        uia.uia = _FakeCOM()
        self.assertIsNone(uia._build_com_condition("", "", "", "NonexistentWidget"))
        self.assertIsNotNone(uia._build_com_condition("", "Save", "", "Button"))

        class _FakeDesktop:
            def __init__(self):
                self.windows_called = False

            def windows(self, **criteria):
                self.windows_called = True
                return ["win"] if criteria.get("class_name") == "Shell_TrayWnd" else []

        uia_pyw = UIAutomation()
        uia_pyw.desktop = _FakeDesktop()
        self.assertEqual(uia_pyw._query_pywinauto("", "", "", "", None, 0), [])
        self.assertEqual(uia_pyw._query_pywinauto("", "", "Shell_TrayWnd", "", None, 0), ["win"])
        self.assertTrue(uia_pyw.desktop.windows_called)

    def test_hybrid_router_routes_edge_and_chrome_to_cdp_first(self) -> None:
        """Goal: verify Chrome and Edge windows route to Tier-2 Playwright/CDP before UIA/Vision."""
        cdp = CDPAutomation()
        fake_page = _FakePage(
            selectors={"#export-btn": {"x": 20.0, "y": 40.0, "width": 100.0, "height": 30.0}},
            viewport_js={
                "screenX": 10.0,
                "screenY": 20.0,
                "outerWidth": 1016.0,
                "outerHeight": 800.0,
                "innerWidth": 1000.0,
                "innerHeight": 700.0,
                "dpr": 1.0,
            },
        )
        fake_session = _FakeCDPSession(
            ax_nodes=[
                {"ignored": False, "role": {"value": "button"}, "name": {"value": "Send Mail"}, "backendDOMNodeId": 77}
            ],
            backend_rects={77: {"x": 300.0, "y": 150.0, "width": 90.0, "height": 32.0}},
        )
        cdp.attach_session(fake_page, fake_session)
        fake_uia = _FakeUIA({})

        router = HybridGroundingRouter(
            uia=fake_uia,  # type: ignore[arg-type]
            cdp=cdp,
            window_inspector=lambda hwnd: WindowInfo(
                hwnd=hwnd,
                title="Report - Microsoft Edge",
                class_name="Chrome_WidgetWin_1",
                process_name="msedge.exe",
                pid=999,
            ),
            foreground_hwnd_provider=lambda: 202,
        )

        async def run_checks():
            # Selector route via Tier 2
            res_sel = await router.ground(GroundingTarget(label="Export", selector="#export-btn"))
            self.assertIsInstance(res_sel, GroundingMatch)
            assert isinstance(res_sel, GroundingMatch)
            self.assertEqual(res_sel.tier, GroundingTier.CDP)
            self.assertEqual(len(fake_uia.calls), 0)

            # AXTree route via Tier 2 (no selector)
            res_ax = await router.ground(GroundingTarget(label="Send Mail", role="button"))
            self.assertIsInstance(res_ax, GroundingMatch)
            assert isinstance(res_ax, GroundingMatch)
            self.assertEqual(res_ax.tier, GroundingTier.CDP)
            self.assertEqual(res_ax.label, "Send Mail")

            # Missing target without vision fallback fails cleanly with explicit failure
            miss = await router.ground(
                GroundingTarget(label="Missing DOM Item", selector="#nope", allow_vision_fallback=False)
            )
            self.assertIsInstance(miss, GroundingFailure)
            assert isinstance(miss, GroundingFailure)
            self.assertEqual(miss.tiers_tried, ["cdp", "uia"])

        asyncio.run(run_checks())

    def test_uia_ttl_cache_behavior(self) -> None:
        """Goal: verify Tier-1 UIA TTL cache returns cached elements fast and invalidates on expiry."""
        uia = UIAutomation(cache_ttl_s=0.05)
        cached_el = UIAElement(
            automation_id="id1",
            name="Confirm",
            control_type="Button",
            bounding_rect={"left": 10, "top": 10, "right": 90, "bottom": 40, "width": 80, "height": 30},
            hwnd=0,
        )
        import time

        key = (0, "id1", "", "", "button", 0)
        uia._cache[key] = (time.monotonic() + 0.05, cached_el)
        hit = asyncio.run(uia.find_element(automation_id="id1", control_type="Button", hwnd=0))
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertTrue(hit.from_cache)
        self.assertEqual(hit.center, (50, 25))

        time.sleep(0.06)
        miss = asyncio.run(uia.find_element(automation_id="id1", control_type="Button", hwnd=0))
        self.assertIsNone(miss)


if __name__ == "__main__":
    unittest.main()
