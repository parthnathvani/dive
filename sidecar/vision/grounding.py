"""Tier-3 visual element grounding adapter (VLM bounding boxes & OmniParser v2)."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from enum import Enum
import io
import json
import math
import re
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

from loguru import logger
import numpy as np

try:
    import aiohttp

    AIOHTTP_AVAILABLE = True
except ImportError:
    aiohttp = None  # type: ignore[assignment]
    AIOHTTP_AVAILABLE = False

try:
    from PIL import Image

    PIL_AVAILABLE = True
except ImportError:
    Image = None  # type: ignore[assignment]
    PIL_AVAILABLE = False

try:
    import cv2

    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False


class GroundingTier(str, Enum):
    UIA = "uia"
    CDP = "cdp"
    VISION = "vision"


class CoordFormat(str, Enum):
    NORM_1000_XYXY = "norm_1000_xyxy"
    NORM_1000_YXYX = "norm_1000_yxyx"
    NORM_1_XYXY = "norm_1_xyxy"
    NORM_1_XYWH = "norm_1_xywh"
    PIXEL_XYXY = "pixel_xyxy"
    PIXEL_XYWH = "pixel_xywh"


@dataclass(frozen=True)
class BoundingBox:
    """Screen-space bounding box in integer pixels."""

    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return max(0, self.right - self.left)

    @property
    def height(self) -> int:
        return max(0, self.bottom - self.top)

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self) -> Tuple[int, int]:
        return (self.left + self.width // 2, self.top + self.height // 2)

    def contains(self, x: int, y: int) -> bool:
        return self.left <= x <= self.right and self.top <= y <= self.bottom

    def to_dict(self) -> Dict[str, int]:
        cx, cy = self.center
        return {
            "left": self.left,
            "top": self.top,
            "right": self.right,
            "bottom": self.bottom,
            "width": self.width,
            "height": self.height,
            "center_x": cx,
            "center_y": cy,
        }


@dataclass
class GroundingTarget:
    """Target specification passed into the three-tier grounding router."""

    label: str
    role: Optional[str] = None
    automation_id: Optional[str] = None
    selector: Optional[str] = None
    class_name: Optional[str] = None
    hwnd: Optional[int] = None
    window_title: Optional[str] = None
    process_name: Optional[str] = None
    preferred_tier: Optional[GroundingTier] = None
    allow_vision_fallback: bool = True
    timeout_ms: float = 12.0
    min_confidence: float = 0.25


@dataclass
class GroundingMatch:
    """Successful element resolution with screen coordinates."""

    tier: GroundingTier
    label: str
    bbox: BoundingBox
    center: Tuple[int, int]
    confidence: float
    elapsed_ms: float
    grounded: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "grounded": self.grounded,
            "tier": self.tier.value,
            "label": self.label,
            "bbox": self.bbox.to_dict(),
            "center": list(self.center),
            "confidence": self.confidence,
            "elapsed_ms": self.elapsed_ms,
            "metadata": self.metadata,
        }


@dataclass
class GroundingFailure:
    """Explicit failure returned when no tier can ground a target."""

    reason: str
    tiers_tried: List[str]
    timings_ms: Dict[str, float]
    errors: Dict[str, str] = field(default_factory=dict)
    grounded: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "grounded": self.grounded,
            "reason": self.reason,
            "tiers_tried": self.tiers_tried,
            "timings_ms": self.timings_ms,
            "errors": self.errors,
        }


def normalize_bbox_to_screen(
    raw_bbox: Sequence[float],
    coord_format: CoordFormat | str,
    frame_width: int,
    frame_height: int,
    monitor_origin: Tuple[int, int] = (0, 0),
    dpi_scale: float = 1.0,
) -> BoundingBox:
    """
    Convert a model or parser bounding box into clamped screen-space pixel coordinates.

    `dpi_scale` converts frame pixels to target screen coordinates (1.0 when both are
    physical pixels under Per-Monitor V2 DPI awareness).
    """
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError(f"Frame dimensions must be positive, got {frame_width}x{frame_height}")
    if dpi_scale <= 0 or not math.isfinite(dpi_scale):
        raise ValueError(f"dpi_scale must be finite and > 0, got {dpi_scale!r}")
    if len(raw_bbox) != 4:
        raise ValueError(f"Expected 4 bbox coordinates, got {len(raw_bbox)}")

    vals = [float(v) for v in raw_bbox]
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"Bounding box contains non-finite numbers: {raw_bbox!r}")

    fmt = CoordFormat(coord_format)

    if fmt in (CoordFormat.NORM_1000_XYXY, CoordFormat.NORM_1000_YXYX):
        for v in vals:
            if v < -50.0 or v > 1050.0:
                raise ValueError(f"Normalized [0..1000] bbox value out of range: {v}")
        if fmt == CoordFormat.NORM_1000_YXYX:
            ymin, xmin, ymax, xmax = vals
            x1_n, y1_n, x2_n, y2_n = xmin / 1000.0, ymin / 1000.0, xmax / 1000.0, ymax / 1000.0
        else:
            x1, y1, x2, y2 = vals
            x1_n, y1_n, x2_n, y2_n = x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0
        px1 = x1_n * frame_width
        py1 = y1_n * frame_height
        px2 = x2_n * frame_width
        py2 = y2_n * frame_height
    elif fmt == CoordFormat.NORM_1_XYXY:
        for v in vals:
            if v < -0.05 or v > 1.05:
                raise ValueError(f"Normalized [0..1] bbox value out of range: {v}")
        px1 = vals[0] * frame_width
        py1 = vals[1] * frame_height
        px2 = vals[2] * frame_width
        py2 = vals[3] * frame_height
    elif fmt == CoordFormat.NORM_1_XYWH:
        for v in vals:
            if v < -0.05 or v > 1.05:
                raise ValueError(f"Normalized [0..1] xywh value out of range: {v}")
        px1 = vals[0] * frame_width
        py1 = vals[1] * frame_height
        px2 = (vals[0] + vals[2]) * frame_width
        py2 = (vals[1] + vals[3]) * frame_height
    elif fmt == CoordFormat.PIXEL_XYXY:
        px1, py1, px2, py2 = vals
    elif fmt == CoordFormat.PIXEL_XYWH:
        px1, py1 = vals[0], vals[1]
        px2, py2 = vals[0] + vals[2], vals[1] + vals[3]
    else:
        raise ValueError(f"Unsupported coordinate format: {coord_format}")

    # Reject wildly off-frame boxes (>5% margin) before clamping small edge tolerances.
    margin_x = max(20.0, frame_width * 0.05)
    margin_y = max(20.0, frame_height * 0.05)
    if (
        px1 < -margin_x
        or py1 < -margin_y
        or px2 > frame_width + margin_x
        or py2 > frame_height + margin_y
    ):
        raise ValueError(
            f"Bounding box ({px1:.1f}, {py1:.1f}, {px2:.1f}, {py2:.1f}) outside {frame_width}x{frame_height}"
        )

    px1 = max(0.0, min(float(frame_width), px1))
    py1 = max(0.0, min(float(frame_height), py1))
    px2 = max(0.0, min(float(frame_width), px2))
    py2 = max(0.0, min(float(frame_height), py2))

    if px2 <= px1 or py2 <= py1:
        raise ValueError(
            f"Degenerate bounding box after scaling: ({px1:.1f}, {py1:.1f}, {px2:.1f}, {py2:.1f})"
        )

    ox, oy = monitor_origin
    return BoundingBox(
        left=ox + int(round(px1 * dpi_scale)),
        top=oy + int(round(py1 * dpi_scale)),
        right=ox + int(round(px2 * dpi_scale)),
        bottom=oy + int(round(py2 * dpi_scale)),
    )


def encode_frame_png_base64(frame: np.ndarray) -> str:
    """Encode a BGRA/BGR/RGB uint8 frame into base64 PNG."""
    if frame.size == 0:
        raise ValueError("Cannot encode empty frame")
    if CV2_AVAILABLE:
        ok, buf = cv2.imencode(".png", frame)
        if ok:
            return base64.b64encode(buf.tobytes()).decode("ascii")
    if PIL_AVAILABLE and Image is not None:
        if frame.ndim == 3 and frame.shape[2] == 4:
            # BGRA -> RGBA
            rgba = frame[:, :, [2, 1, 0, 3]]
            img = Image.fromarray(rgba, mode="RGBA")
        elif frame.ndim == 3 and frame.shape[2] == 3:
            rgb = frame[:, :, [2, 1, 0]]
            img = Image.fromarray(rgb, mode="RGB")
        else:
            img = Image.fromarray(frame)
        bio = io.BytesIO()
        img.save(bio, format="PNG")
        return base64.b64encode(bio.getvalue()).decode("ascii")
    raise RuntimeError("Neither OpenCV nor Pillow is available to encode PNG frames")


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    fence = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```$", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    return text


def _token_match_score(query: str, candidate: str) -> float:
    q = " ".join(query.lower().split())
    c = " ".join(candidate.lower().split())
    if not q or not c:
        return 0.0
    if q == c:
        return 1.0
    if q in c:
        return 0.85
    if c in q:
        return 0.72
    q_tokens = set(re.findall(r"[a-z0-9]+", q))
    c_tokens = set(re.findall(r"[a-z0-9]+", c))
    if not q_tokens or not c_tokens:
        return 0.0
    overlap = len(q_tokens & c_tokens)
    if overlap == 0:
        return 0.0
    return 0.65 * (overlap / float(len(q_tokens)))


HttpPostFn = Callable[[str, Dict[str, Any], Dict[str, str], float], Awaitable[Dict[str, Any]]]


async def _default_aiohttp_post(
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    timeout_s: float,
) -> Dict[str, Any]:
    if not AIOHTTP_AVAILABLE or aiohttp is None:
        raise RuntimeError("aiohttp is required for HTTP VLM/OmniParser grounding calls")
    timeout = aiohttp.ClientTimeout(total=timeout_s)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.post(url, json=payload, headers=headers) as resp:
            text = await resp.text()
            if resp.status >= 400:
                raise RuntimeError(f"HTTP {resp.status} from {url}: {text[:300]}")
            return json.loads(text)


class VisualGroundingAdapter:
    """
    Tier-3 visual element grounding adapter for custom canvases and unlabeled icons.

    Supports OmniParser v2 element parsing services, OpenAI-compatible VLM endpoints
    (including local VLM servers at 127.0.0.1:8080/v1), and Gemini multimodal APIs.
    """

    def __init__(
        self,
        provider: str = "auto",
        omniparser_endpoint: Optional[str] = None,
        vlm_endpoint: Optional[str] = None,
        vlm_model: str = "gpt-4o-mini",
        openai_api_key: Optional[str] = None,
        gemini_endpoint: Optional[str] = None,
        gemini_api_key: Optional[str] = None,
        gemini_model: str = "gemini-2.5-flash",
        timeout_s: float = 10.0,
        dpi_scale: float = 1.0,
        http_post: Optional[HttpPostFn] = None,
    ):
        self.provider = provider
        self.omniparser_endpoint = omniparser_endpoint
        self.vlm_endpoint = vlm_endpoint
        self.vlm_model = vlm_model
        self.openai_api_key = openai_api_key
        self.gemini_endpoint = gemini_endpoint
        self.gemini_api_key = gemini_api_key
        self.gemini_model = gemini_model
        self.timeout_s = timeout_s
        self.dpi_scale = dpi_scale
        self._http_post: HttpPostFn = http_post or _default_aiohttp_post

    def is_configured(self) -> bool:
        return bool(
            self.omniparser_endpoint
            or self.vlm_endpoint
            or self.openai_api_key
            or self.gemini_endpoint
            or self.gemini_api_key
        )

    def _resolve_provider(self) -> Optional[str]:
        if self.provider != "auto":
            return self.provider
        if self.omniparser_endpoint:
            return "omniparser"
        if self.vlm_endpoint or self.openai_api_key:
            return "openai_vlm"
        if self.gemini_endpoint or self.gemini_api_key:
            return "gemini_vlm"
        return None

    async def ground(
        self,
        frame: np.ndarray,
        target: GroundingTarget,
        monitor_origin: Tuple[int, int] = (0, 0),
    ) -> GroundingMatch | GroundingFailure:
        """Locate `target` in `frame` using configured VLM or OmniParser v2 adapter."""
        t0 = time.perf_counter()
        if frame is None or frame.size == 0:
            return GroundingFailure(
                reason="Cannot ground empty frame in Tier-3 vision adapter",
                tiers_tried=[GroundingTier.VISION.value],
                timings_ms={GroundingTier.VISION.value: 0.0},
            )

        provider = self._resolve_provider()
        if provider is None:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return GroundingFailure(
                reason="No Tier-3 VLM or OmniParser v2 endpoint/API key configured",
                tiers_tried=[GroundingTier.VISION.value],
                timings_ms={GroundingTier.VISION.value: elapsed_ms},
            )

        height, width = frame.shape[:2]
        try:
            image_b64 = encode_frame_png_base64(frame)
            if provider == "omniparser":
                return await self._ground_omniparser(
                    image_b64, width, height, monitor_origin, target, t0
                )
            if provider == "openai_vlm":
                return await self._ground_openai_vlm(
                    image_b64, width, height, monitor_origin, target, t0
                )
            if provider == "gemini_vlm":
                return await self._ground_gemini_vlm(
                    image_b64, width, height, monitor_origin, target, t0
                )
            raise ValueError(f"Unknown Tier-3 vision provider: {provider!r}")
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logger.warning(f"Tier-3 vision grounding failed: {exc}")
            return GroundingFailure(
                reason=f"Tier-3 vision grounding failed: {exc}",
                tiers_tried=[GroundingTier.VISION.value],
                timings_ms={GroundingTier.VISION.value: elapsed_ms},
                errors={GroundingTier.VISION.value: str(exc)},
            )

    async def _ground_omniparser(
        self,
        image_b64: str,
        width: int,
        height: int,
        monitor_origin: Tuple[int, int],
        target: GroundingTarget,
        t0: float,
    ) -> GroundingMatch | GroundingFailure:
        if not self.omniparser_endpoint:
            raise RuntimeError("omniparser_endpoint is not configured")

        data = await self._http_post(
            self.omniparser_endpoint,
            {"base64_image": image_b64, "query": target.label},
            {"Content-Type": "application/json"},
            self.timeout_s,
        )
        elements = data.get("parsed_content_list") or data.get("elements") or []
        if not isinstance(elements, list):
            raise ValueError("OmniParser response missing parsed_content_list/elements list")

        best_elem: Optional[Dict[str, Any]] = None
        best_score = 0.0
        for elem in elements:
            if not isinstance(elem, dict):
                continue
            text = str(elem.get("content") or elem.get("label") or elem.get("text") or "")
            score = _token_match_score(target.label, text)
            if score <= 0.0:
                continue
            if elem.get("interactivity") is True:
                score += 0.05
            if target.role and str(elem.get("type", "")).lower() == target.role.lower():
                score += 0.05
            if score > best_score:
                best_score = score
                best_elem = elem

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if best_elem is None or min(best_score, 1.0) < target.min_confidence:
            return GroundingFailure(
                reason=f"OmniParser found no element matching '{target.label}'",
                tiers_tried=[GroundingTier.VISION.value],
                timings_ms={GroundingTier.VISION.value: elapsed_ms},
            )

        raw_bbox = best_elem.get("bbox")
        if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
            raise ValueError(f"Invalid OmniParser bbox: {raw_bbox!r}")
        coord_fmt = best_elem.get("coord_format") or data.get(
            "coord_format", CoordFormat.NORM_1_XYXY.value
        )
        bbox = normalize_bbox_to_screen(
            raw_bbox,
            coord_fmt,
            width,
            height,
            monitor_origin=monitor_origin,
            dpi_scale=self.dpi_scale,
        )
        return GroundingMatch(
            tier=GroundingTier.VISION,
            label=str(best_elem.get("content") or best_elem.get("label") or target.label),
            bbox=bbox,
            center=bbox.center,
            confidence=min(1.0, best_score),
            elapsed_ms=elapsed_ms,
            metadata={"provider": "omniparser", "element_type": best_elem.get("type")},
        )

    async def _ground_openai_vlm(
        self,
        image_b64: str,
        width: int,
        height: int,
        monitor_origin: Tuple[int, int],
        target: GroundingTarget,
        t0: float,
    ) -> GroundingMatch | GroundingFailure:
        endpoint = self.vlm_endpoint or "https://api.openai.com/v1/chat/completions"
        if endpoint.rstrip("/").endswith("/v1"):
            endpoint = endpoint.rstrip("/") + "/chat/completions"

        headers = {"Content-Type": "application/json"}
        if self.openai_api_key:
            headers["Authorization"] = f"Bearer {self.openai_api_key}"

        prompt = (
            f"Locate the UI element '{target.label}'"
            + (f" (role: {target.role})" if target.role else "")
            + ". Return strictly JSON: "
            '{"found": true|false, "bbox": [x1, y1, x2, y2], '
            '"coord_format": "norm_1000_xyxy", "confidence": 0.0-1.0, "label": "..."}.'
        )
        payload = {
            "model": self.vlm_model,
            "temperature": 0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                        },
                    ],
                }
            ],
        }
        data = await self._http_post(endpoint, payload, headers, self.timeout_s)
        choices = data.get("choices") or []
        if not choices:
            raise ValueError("OpenAI VLM response missing choices")
        raw_content = choices[0].get("message", {}).get("content", "")
        return self._parse_vlm_json_answer(
            raw_content,
            default_format=CoordFormat.NORM_1000_XYXY,
            provider_name="openai_vlm",
            width=width,
            height=height,
            monitor_origin=monitor_origin,
            target=target,
            t0=t0,
        )

    async def _ground_gemini_vlm(
        self,
        image_b64: str,
        width: int,
        height: int,
        monitor_origin: Tuple[int, int],
        target: GroundingTarget,
        t0: float,
    ) -> GroundingMatch | GroundingFailure:
        endpoint = self.gemini_endpoint
        if not endpoint:
            endpoint = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{self.gemini_model}:generateContent"
            )
        headers = {"Content-Type": "application/json"}
        if self.gemini_api_key:
            headers["x-goog-api-key"] = self.gemini_api_key

        prompt = (
            f"Locate the UI element '{target.label}'"
            + (f" (role: {target.role})" if target.role else "")
            + ". Return strictly JSON: "
            '{"found": true|false, "bbox": [ymin, xmin, ymax, xmax], '
            '"coord_format": "norm_1000_yxyx", "confidence": 0.0-1.0, "label": "..."}.'
        )
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/png", "data": image_b64}},
                    ]
                }
            ],
            "generationConfig": {"temperature": 0},
        }
        data = await self._http_post(endpoint, payload, headers, self.timeout_s)
        candidates = data.get("candidates") or []
        if not candidates:
            raise ValueError("Gemini VLM response missing candidates")
        parts = candidates[0].get("content", {}).get("parts", [])
        raw_content = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
        return self._parse_vlm_json_answer(
            raw_content,
            default_format=CoordFormat.NORM_1000_YXYX,
            provider_name="gemini_vlm",
            width=width,
            height=height,
            monitor_origin=monitor_origin,
            target=target,
            t0=t0,
        )

    def _parse_vlm_json_answer(
        self,
        raw_content: str,
        default_format: CoordFormat,
        provider_name: str,
        width: int,
        height: int,
        monitor_origin: Tuple[int, int],
        target: GroundingTarget,
        t0: float,
    ) -> GroundingMatch | GroundingFailure:
        cleaned = _strip_json_fences(raw_content)
        parsed = json.loads(cleaned)
        if not isinstance(parsed, dict):
            raise ValueError("VLM response JSON must be an object")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if not parsed.get("found", False):
            return GroundingFailure(
                reason=f"VLM reported target '{target.label}' not visible on canvas",
                tiers_tried=[GroundingTier.VISION.value],
                timings_ms={GroundingTier.VISION.value: elapsed_ms},
            )

        confidence = float(parsed.get("confidence", 0.9))
        if not math.isfinite(confidence) or confidence < target.min_confidence:
            return GroundingFailure(
                reason=(
                    f"VLM confidence {confidence:.2f} below threshold "
                    f"{target.min_confidence:.2f} for '{target.label}'"
                ),
                tiers_tried=[GroundingTier.VISION.value],
                timings_ms={GroundingTier.VISION.value: elapsed_ms},
            )

        raw_bbox = parsed.get("bbox")
        if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
            raise ValueError(f"VLM response missing 4-element bbox: {raw_bbox!r}")

        coord_fmt = parsed.get("coord_format") or default_format.value
        bbox = normalize_bbox_to_screen(
            raw_bbox,
            coord_fmt,
            width,
            height,
            monitor_origin=monitor_origin,
            dpi_scale=self.dpi_scale,
        )
        return GroundingMatch(
            tier=GroundingTier.VISION,
            label=str(parsed.get("label") or target.label),
            bbox=bbox,
            center=bbox.center,
            confidence=min(1.0, max(0.0, confidence)),
            elapsed_ms=elapsed_ms,
            metadata={"provider": provider_name, "coord_format": coord_fmt},
        )
