"""Unit tests for the shared Python sidecar JSON-RPC/IPC schema."""

from datetime import datetime, timezone
from pathlib import Path
import sys
import unittest
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ipc.schema import (  # noqa: E402
    AgentPlanStepStatus,
    AgentState,
    AiEngine,
    AutomationActionType,
    AutomationResult,
    DesktopStack,
    HudDock,
    IpcEvent,
    IpcMessage,
    JsonRpcRequest,
    JsonRpcResponse,
    OverlayBounds,
    OverlayConfig,
    SafetyMode,
    Settings,
    SidecarStatus,
    TrayEventType,
)


class TestSidecarSchema(unittest.TestCase):
    def test_json_rpc_request_and_response_roundtrip(self) -> None:
        req = JsonRpcRequest(id=1, method="hud.show", params={"dock": "pill"})
        parsed_req = JsonRpcRequest.from_json(req.to_json())
        self.assertEqual(parsed_req.id, 1)
        self.assertEqual(parsed_req.method, "hud.show")
        self.assertEqual(parsed_req.params, {"dock": "pill"})

        resp = JsonRpcResponse(id=1, result={"success": True})
        parsed_resp = JsonRpcResponse.from_json(resp.to_json())
        self.assertEqual(parsed_resp.result, {"success": True})
        self.assertIsNone(parsed_resp.error)

    def test_settings_and_overlay_defaults(self) -> None:
        settings = Settings()
        self.assertEqual(settings.ai_engine, AiEngine.HYBRID_CLOUD)
        self.assertEqual(settings.desktop_stack, DesktopStack.TAURI_PYTHON)
        self.assertEqual(settings.safety_mode, SafetyMode.BALANCED_GATES)
        self.assertEqual(settings.hotkeys.invoke, "Ctrl+Space")
        self.assertEqual(settings.hotkeys.kill_switch, "Esc x2")
        self.assertEqual(settings.providers.local_vlm_endpoint, "http://127.0.0.1:8080/v1")
        self.assertEqual(settings.providers.sidecar_endpoint, "127.0.0.1:8765")

        config = OverlayConfig()
        self.assertTrue(config.content_protected)
        self.assertTrue(config.transparent)
        self.assertTrue(config.always_on_top)
        self.assertTrue(config.ignore_cursor_events)
        self.assertEqual(config.dock, HudDock.PILL)

    def test_events_across_ui_capture_voice_and_agent_modules(self) -> None:
        frame_evt = IpcEvent.frame_ready(
            uuid4(), datetime.now(timezone.utc), 1920, 1080
        )
        self.assertEqual(frame_evt.event, "frame_ready")
        self.assertIn("frameId", frame_evt.data)

        action_evt = IpcEvent.automation_action(
            AutomationActionType.CLICK,
            "Export CSV",
            AutomationResult(success=True, duration_ms=9),
        )
        self.assertEqual(action_evt.data["result"]["durationMs"], 9)

        voice_evt = IpcEvent.voice_barge_in(
            "Wait, save PDF first",
            turn_id="turn-1",
            latency_ms=0.42,
            interrupted_speaking=True,
        )
        self.assertEqual(voice_evt.event, "voice_barge_in")
        self.assertEqual(voice_evt.data["turnId"], "turn-1")

        telemetry_evt = IpcEvent.voice_telemetry(
            rms=0.22,
            peak=0.58,
            bands=[0.2, 0.5, 0.4, 0.1],
            vad_confidence=0.91,
            speech_active=True,
            adapter="gemini-live",
        )
        self.assertEqual(telemetry_evt.event, "voice_telemetry")
        self.assertEqual(len(telemetry_evt.data["bands"]), 4)

        tx_evt = IpcEvent.voice_transcript("Export Q4", is_final=False, source="user", adapter="gemini-live")
        self.assertEqual(tx_evt.event, "voice_transcript")
        self.assertFalse(tx_evt.data["isFinal"])

        agent_evt = IpcEvent.agent_status_changed(AgentState.ACTING, "Clicking Export")
        self.assertEqual(agent_evt.data["state"], "acting")

        step_evt = IpcEvent.agent_plan_step(0, 3, "1. Read table", AgentPlanStepStatus.ACTIVE)
        self.assertEqual(step_evt.data["stepIndex"], 0)

        guide_evt = IpcEvent.guidance_annotation(
            2, "Click Send Mail", OverlayBounds(100, 200, 120, 32)
        )
        self.assertEqual(guide_evt.data["step"], 2)

        gate_evt = IpcEvent.safety_gate_triggered("send_email", True, request_id="gate-1")
        self.assertTrue(gate_evt.data["requiresConfirmation"])

        tray_evt = IpcEvent.tray_event(TrayEventType.MENU_ITEM_CLICK, menu_id="settings")
        self.assertEqual(tray_evt.data["menuId"], "settings")

        sidecar_evt = IpcEvent.sidecar_status(SidecarStatus.READY)
        self.assertEqual(sidecar_evt.data["status"], "ready")

    def test_envelope_parsing(self) -> None:
        wrapped = IpcMessage.from_json(
            '{"type":"event","payload":{"event":"kill_switch_triggered","data":{}}}'
        )
        self.assertIsInstance(wrapped.message, IpcEvent)
        self.assertEqual(wrapped.message.event, "kill_switch_triggered")


if __name__ == "__main__":
    unittest.main()
