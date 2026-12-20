"""
Shared JSON-RPC/IPC event schema for Skydive Assistant (Python version)
Matches src-tauri/src/ipc/schema.rs and src/types/ipc.ts across UI,
capture/control, voice, and agent modules.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from typing import Any, Optional, Union
from uuid import UUID


class RequestId:
    """Request ID can be string, number, or null"""

    def __init__(self, value: Union[str, int, None]):
        self.value = value

    def to_json(self) -> Any:
        return self.value

    @classmethod
    def from_json(cls, data: Any) -> "RequestId":
        return cls(data)


class JsonRpcError(Exception):
    def __init__(self, code: int, message: str, data: Any = None):
        self.code = code
        self.message = message
        self.data = data
        super().__init__(message)


@dataclass
class JsonRpcRequest:
    jsonrpc: str = "2.0"
    id: Union[str, int, None] = None
    method: str = ""
    params: Optional[dict] = None

    def to_json(self) -> str:
        data: dict[str, Any] = {
            "jsonrpc": self.jsonrpc,
            "id": self.id,
            "method": self.method,
        }
        if self.params is not None:
            data["params"] = self.params
        return json.dumps(data)

    @classmethod
    def from_json(cls, data: str) -> "JsonRpcRequest":
        obj = json.loads(data)
        return cls(
            jsonrpc=obj.get("jsonrpc", "2.0"),
            id=obj.get("id"),
            method=obj.get("method", ""),
            params=obj.get("params"),
        )


@dataclass
class JsonRpcResponse:
    jsonrpc: str = "2.0"
    id: Union[str, int, None] = None
    result: Any = None
    error: Optional[JsonRpcError] = None

    def to_json(self) -> str:
        data: dict[str, Any] = {
            "jsonrpc": self.jsonrpc,
            "id": self.id,
        }
        if self.result is not None:
            data["result"] = self.result
        if self.error is not None:
            data["error"] = {
                "code": self.error.code,
                "message": self.error.message,
                "data": self.error.data,
            }
        return json.dumps(data)

    @classmethod
    def from_json(cls, data: str) -> "JsonRpcResponse":
        obj = json.loads(data)
        error = None
        if obj.get("error"):
            e = obj["error"]
            error = JsonRpcError(e["code"], e["message"], e.get("data"))
        return cls(
            jsonrpc=obj.get("jsonrpc", "2.0"),
            id=obj.get("id"),
            result=obj.get("result"),
            error=error,
        )


@dataclass
class JsonRpcNotification:
    jsonrpc: str = "2.0"
    method: str = ""
    params: Optional[dict] = None

    def to_json(self) -> str:
        data: dict[str, Any] = {
            "jsonrpc": self.jsonrpc,
            "method": self.method,
        }
        if self.params is not None:
            data["params"] = self.params
        return json.dumps(data)

    @classmethod
    def from_json(cls, data: str) -> "JsonRpcNotification":
        obj = json.loads(data)
        return cls(
            jsonrpc=obj.get("jsonrpc", "2.0"),
            method=obj.get("method", ""),
            params=obj.get("params"),
        )


class HudDock(str, Enum):
    PILL = "pill"
    RAIL = "rail"


class AssistantMode(str, Enum):
    ACTION = "action"
    GUIDANCE = "guidance"
    VOICE = "voice"
    CONFIRM = "confirm"
    OVERVIEW = "overview"


class AgentState(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    ACTING = "acting"
    GUIDING = "guiding"
    AWAITING_CONFIRMATION = "awaiting_confirmation"
    ABORTED = "aborted"


class AgentPlanStepStatus(str, Enum):
    PENDING = "pending"
    ACTIVE = "active"
    DONE = "done"
    BLOCKED = "blocked"


class AiEngine(str, Enum):
    HYBRID_CLOUD = "hybrid-cloud"
    CLOUD_REALTIME = "cloud-realtime"
    LOCAL_FIRST = "local-first"


class DesktopStack(str, Enum):
    TAURI_PYTHON = "tauri-python"
    TAURI_RUST = "tauri-rust"
    ELECTRON_TS = "electron-ts"


class SafetyMode(str, Enum):
    BALANCED_GATES = "balanced-gates"
    GUIDANCE_FIRST = "guidance-first"
    FAST_AUTOPILOT = "fast-autopilot"


class AutomationActionType(str, Enum):
    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    RIGHT_CLICK = "right_click"
    TYPE = "type"
    KEY_PRESS = "key_press"
    KEY_COMBINATION = "key_combination"
    SCROLL = "scroll"
    DRAG = "drag"
    WAIT = "wait"


class TrayEventType(str, Enum):
    LEFT_CLICK = "left_click"
    RIGHT_CLICK = "right_click"
    DOUBLE_CLICK = "double_click"
    MENU_ITEM_CLICK = "menu_item_click"


class SidecarStatus(str, Enum):
    STARTING = "starting"
    READY = "ready"
    BUSY = "busy"
    ERROR = "error"
    STOPPED = "stopped"


@dataclass
class OverlayBounds:
    x: int
    y: int
    width: int
    height: int


@dataclass
class OverlayConfig:
    enabled: bool = True
    content_protected: bool = True
    transparent: bool = True
    always_on_top: bool = True
    ignore_cursor_events: bool = True
    bounds: Optional[OverlayBounds] = None
    dock: HudDock = HudDock.PILL

    def to_camel_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "enabled": self.enabled,
            "contentProtected": self.content_protected,
            "transparent": self.transparent,
            "alwaysOnTop": self.always_on_top,
            "ignoreCursorEvents": self.ignore_cursor_events,
            "dock": self.dock.value,
        }
        if self.bounds is not None:
            payload["bounds"] = asdict(self.bounds)
        return payload


@dataclass
class HotkeySettings:
    invoke: str = "Ctrl+Space"
    kill_switch: str = "Esc x2"
    toggle_overlay: str = "Ctrl+Shift+O"
    toggle_mode: str = "Ctrl+Shift+M"


@dataclass
class ProviderSettings:
    openai_api_key: Optional[str] = None
    gemini_api_key: Optional[str] = None
    openai_base_url: Optional[str] = "https://api.openai.com/v1"
    local_vlm_endpoint: Optional[str] = "http://127.0.0.1:8080/v1"
    sidecar_endpoint: Optional[str] = "127.0.0.1:8765"
    openai_realtime_model: str = "gpt-realtime"
    gemini_live_model: str = "gemini-live"
    local_whisper_model: str = "faster-whisper-base"
    local_tts_model: str = "kokoro-82m"


@dataclass
class VoiceSettings:
    vad_threshold: float = 0.5
    vad_min_speech_duration_ms: int = 250
    vad_min_silence_duration_ms: int = 500
    barge_in_enabled: bool = True
    sample_rate: int = 16000
    channels: int = 1


@dataclass
class Settings:
    ai_engine: AiEngine = AiEngine.HYBRID_CLOUD
    desktop_stack: DesktopStack = DesktopStack.TAURI_PYTHON
    safety_mode: SafetyMode = SafetyMode.BALANCED_GATES
    hotkeys: HotkeySettings = field(default_factory=HotkeySettings)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)
    providers: ProviderSettings = field(default_factory=ProviderSettings)
    voice: VoiceSettings = field(default_factory=VoiceSettings)

    def to_camel_dict(self) -> dict[str, Any]:
        return {
            "aiEngine": self.ai_engine.value,
            "desktopStack": self.desktop_stack.value,
            "safetyMode": self.safety_mode.value,
            "hotkeys": {
                "invoke": self.hotkeys.invoke,
                "killSwitch": self.hotkeys.kill_switch,
                "toggleOverlay": self.hotkeys.toggle_overlay,
                "toggleMode": self.hotkeys.toggle_mode,
            },
            "overlay": self.overlay.to_camel_dict(),
            "providers": {
                "openaiApiKey": self.providers.openai_api_key,
                "geminiApiKey": self.providers.gemini_api_key,
                "openaiBaseUrl": self.providers.openai_base_url,
                "localVlmEndpoint": self.providers.local_vlm_endpoint,
                "sidecarEndpoint": self.providers.sidecar_endpoint,
                "openaiRealtimeModel": self.providers.openai_realtime_model,
                "geminiLiveModel": self.providers.gemini_live_model,
                "localWhisperModel": self.providers.local_whisper_model,
                "localTtsModel": self.providers.local_tts_model,
            },
            "voice": {
                "vadThreshold": self.voice.vad_threshold,
                "vadMinSpeechDurationMs": self.voice.vad_min_speech_duration_ms,
                "vadMinSilenceDurationMs": self.voice.vad_min_silence_duration_ms,
                "bargeInEnabled": self.voice.barge_in_enabled,
                "sampleRate": self.voice.sample_rate,
                "channels": self.voice.channels,
            },
        }


@dataclass
class AutomationResult:
    success: bool
    message: Optional[str] = None
    duration_ms: int = 0

    def to_camel_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "message": self.message,
            "durationMs": self.duration_ms,
        }


@dataclass
class IpcEvent:
    event: str
    data: dict[str, Any]

    @classmethod
    def hud_visibility_changed(cls, visible: bool) -> "IpcEvent":
        return cls("hud_visibility_changed", {"visible": visible})

    @classmethod
    def hud_dock_changed(cls, dock: HudDock) -> "IpcEvent":
        return cls("hud_dock_changed", {"dock": dock.value})

    @classmethod
    def hotkey_pressed(cls, hotkey: str) -> "IpcEvent":
        return cls("hotkey_pressed", {"hotkey": hotkey})

    @classmethod
    def kill_switch_triggered(cls) -> "IpcEvent":
        return cls("kill_switch_triggered", {})

    @classmethod
    def voice_activity(cls, active: bool, confidence: float) -> "IpcEvent":
        return cls("voice_activity", {"active": active, "confidence": confidence})

    @classmethod
    def voice_barge_in(
        cls,
        transcript: str,
        *,
        turn_id: Optional[str] = None,
        latency_ms: Optional[float] = None,
        interrupted_speaking: Optional[bool] = None,
        interrupted_acting: Optional[bool] = None,
    ) -> "IpcEvent":
        data: dict[str, Any] = {"transcript": transcript}
        if turn_id is not None:
            data["turnId"] = turn_id
        if latency_ms is not None:
            data["latencyMs"] = round(latency_ms, 3)
        if interrupted_speaking is not None:
            data["interruptedSpeaking"] = interrupted_speaking
        if interrupted_acting is not None:
            data["interruptedActing"] = interrupted_acting
        return cls("voice_barge_in", data)

    @classmethod
    def voice_telemetry(
        cls,
        rms: float,
        peak: float,
        bands: list[float],
        vad_confidence: float,
        speech_active: bool,
        *,
        dbfs: float = -96.0,
        assistant_speaking: bool = False,
        adapter: str = "local-fallback",
        latency_ms: float = 0.0,
    ) -> "IpcEvent":
        return cls(
            "voice_telemetry",
            {
                "rms": round(rms, 5),
                "peak": round(peak, 5),
                "dbfs": round(dbfs, 2),
                "bands": [round(b, 4) for b in bands],
                "vadConfidence": round(vad_confidence, 4),
                "speechActive": speech_active,
                "assistantSpeaking": assistant_speaking,
                "adapter": adapter,
                "latencyMs": round(latency_ms, 3),
            },
        )

    @classmethod
    def voice_transcript(
        cls,
        text: str,
        is_final: bool,
        source: str = "user",
        adapter: str = "local-fallback",
    ) -> "IpcEvent":
        return cls(
            "voice_transcript",
            {
                "text": text,
                "isFinal": is_final,
                "source": source,
                "adapter": adapter,
            },
        )

    @classmethod
    def overlay_config_updated(cls, config: OverlayConfig) -> "IpcEvent":
        return cls("overlay_config_updated", {"config": config.to_camel_dict()})

    @classmethod
    def settings_changed(cls, settings: Settings) -> "IpcEvent":
        return cls("settings_changed", {"settings": settings.to_camel_dict()})

    @classmethod
    def mode_changed(cls, mode: AssistantMode) -> "IpcEvent":
        return cls("mode_changed", {"mode": mode.value})

    @classmethod
    def cursor_position(cls, x: float, y: float) -> "IpcEvent":
        return cls("cursor_position", {"x": x, "y": y})

    @classmethod
    def automation_action(
        cls,
        action: AutomationActionType,
        target: str,
        result: AutomationResult,
    ) -> "IpcEvent":
        return cls(
            "automation_action",
            {
                "action": action.value,
                "target": target,
                "result": result.to_camel_dict(),
            },
        )

    @classmethod
    def safety_gate_triggered(
        cls,
        action: str,
        requires_confirmation: bool,
        request_id: Optional[str] = None,
        reason: Optional[str] = None,
    ) -> "IpcEvent":
        data: dict[str, Any] = {
            "action": action,
            "requiresConfirmation": requires_confirmation,
        }
        if request_id is not None:
            data["requestId"] = request_id
        if reason is not None:
            data["reason"] = reason
        return cls("safety_gate_triggered", data)

    @classmethod
    def safety_gate_decision(cls, request_id: str, action: str, approved: bool) -> "IpcEvent":
        return cls(
            "safety_gate_decision",
            {"requestId": request_id, "action": action, "approved": approved},
        )

    @classmethod
    def agent_status_changed(cls, state: AgentState, summary: Optional[str] = None) -> "IpcEvent":
        data: dict[str, Any] = {"state": state.value}
        if summary is not None:
            data["summary"] = summary
        return cls("agent_status_changed", data)

    @classmethod
    def agent_plan_step(
        cls,
        step_index: int,
        total_steps: int,
        label: str,
        status: AgentPlanStepStatus,
    ) -> "IpcEvent":
        return cls(
            "agent_plan_step",
            {
                "stepIndex": step_index,
                "totalSteps": total_steps,
                "label": label,
                "status": status.value,
            },
        )

    @classmethod
    def guidance_annotation(cls, step: int, label: str, bounds: OverlayBounds) -> "IpcEvent":
        return cls(
            "guidance_annotation",
            {"step": step, "label": label, "bounds": asdict(bounds)},
        )

    @classmethod
    def tray_event(cls, event: TrayEventType, menu_id: str = "") -> "IpcEvent":
        data: dict[str, Any] = {"event": event.value}
        if menu_id:
            data["menuId"] = menu_id
        return cls("tray_event", data)

    @classmethod
    def sidecar_status(cls, status: SidecarStatus, message: str = "") -> "IpcEvent":
        data: dict[str, Any] = {"status": status.value}
        if message:
            data["message"] = message
        return cls("sidecar_status", data)

    @classmethod
    def frame_ready(cls, frame_id: UUID, timestamp: datetime, width: int, height: int) -> "IpcEvent":
        return cls(
            "frame_ready",
            {
                "frameId": str(frame_id),
                "timestamp": timestamp.isoformat(),
                "width": width,
                "height": height,
            },
        )

    @classmethod
    def error(cls, message: str, code: str) -> "IpcEvent":
        return cls("error", {"message": message, "code": code})

    def to_json(self) -> str:
        return json.dumps({"event": self.event, "data": self.data})


class IpcMessage:
    """Union envelope for all IPC messages"""

    def __init__(self, message: Union[JsonRpcRequest, JsonRpcResponse, JsonRpcNotification, IpcEvent]):
        self.message = message

    def to_json(self) -> str:
        if isinstance(self.message, (JsonRpcRequest, JsonRpcResponse, JsonRpcNotification)):
            return self.message.to_json()
        if isinstance(self.message, IpcEvent):
            return self.message.to_json()
        raise ValueError("Unknown message type")

    @classmethod
    def from_json(cls, data: str) -> "IpcMessage":
        obj = json.loads(data)
        if "type" in obj and "payload" in obj:
            msg_type = obj["type"]
            payload_json = json.dumps(obj["payload"])
            if msg_type == "request":
                return cls(JsonRpcRequest.from_json(payload_json))
            if msg_type == "response":
                return cls(JsonRpcResponse.from_json(payload_json))
            if msg_type == "notification":
                return cls(JsonRpcNotification.from_json(payload_json))
            if msg_type == "event":
                payload = obj["payload"]
                return cls(IpcEvent(payload["event"], payload.get("data", {})))
            raise ValueError(f"Unknown message envelope type: {msg_type}")
        if "method" in obj and "id" in obj:
            return cls(JsonRpcRequest.from_json(data))
        if "method" in obj and "id" not in obj:
            return cls(JsonRpcNotification.from_json(data))
        if "result" in obj or "error" in obj:
            return cls(JsonRpcResponse.from_json(data))
        if "event" in obj:
            return cls(IpcEvent(obj["event"], obj.get("data", {})))
        raise ValueError("Unknown message format")
