//! Shared JSON-RPC/IPC event schema for Skydive Assistant
//! This schema is shared between Rust core, React frontend, and Python sidecar

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// JSON-RPC 2.0 request structure
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct JsonRpcRequest {
    pub jsonrpc: String,
    pub id: RequestId,
    pub method: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub params: Option<serde_json::Value>,
}

/// JSON-RPC 2.0 response structure
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct JsonRpcResponse {
    pub jsonrpc: String,
    pub id: RequestId,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<JsonRpcError>,
}

/// JSON-RPC 2.0 notification structure (no id, no response expected)
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct JsonRpcNotification {
    pub jsonrpc: String,
    pub method: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub params: Option<serde_json::Value>,
}

/// Request ID can be string, number, or null
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum RequestId {
    String(String),
    Number(u64),
    Null,
}

/// JSON-RPC error structure
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct JsonRpcError {
    pub code: i32,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<serde_json::Value>,
}

/// IPC message envelope for inter-process communication
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", content = "payload", rename_all = "snake_case")]
pub enum IpcMessage {
    Request(JsonRpcRequest),
    Response(JsonRpcResponse),
    Notification(JsonRpcNotification),
    Event(IpcEvent),
}

/// Core IPC events across UI, capture/control, voice, and agent modules
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event", content = "data", rename_all = "snake_case")]
pub enum IpcEvent {
    /// HUD visibility changed
    HudVisibilityChanged { visible: bool },
    /// HUD dock layout changed
    HudDockChanged { dock: HudDock },
    /// Hotkey pressed (Ctrl+Space)
    HotkeyPressed { hotkey: String },
    /// Kill-switch triggered (Esc x2)
    KillSwitchTriggered,
    /// Voice activity detected
    VoiceActivity { active: bool, confidence: f32 },
    /// Voice barge-in triggered
    #[serde(rename_all = "camelCase")]
    VoiceBargeIn {
        transcript: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        turn_id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        latency_ms: Option<f32>,
        #[serde(skip_serializing_if = "Option::is_none")]
        interrupted_speaking: Option<bool>,
        #[serde(skip_serializing_if = "Option::is_none")]
        interrupted_acting: Option<bool>,
    },
    /// Real-time audio amplitude telemetry for HUD meter
    #[serde(rename_all = "camelCase")]
    VoiceTelemetry {
        rms: f32,
        peak: f32,
        dbfs: f32,
        bands: Vec<f32>,
        vad_confidence: f32,
        speech_active: bool,
        assistant_speaking: bool,
        adapter: String,
        latency_ms: f32,
    },
    /// Partial or final speech transcript streamed to the HUD
    #[serde(rename_all = "camelCase")]
    VoiceTranscript {
        text: String,
        is_final: bool,
        source: String,
        adapter: String,
    },
    /// Overlay configuration updated
    OverlayConfigUpdated { config: OverlayConfig },
    /// Settings changed
    SettingsChanged { settings: Settings },
    /// Assistant mode changed
    ModeChanged { mode: AssistantMode },
    /// AI cursor position updated
    CursorPosition { x: f32, y: f32 },
    /// Automation action executed
    AutomationAction {
        action: AutomationActionType,
        target: String,
        result: AutomationResult,
    },
    /// Safety gate triggered
    #[serde(rename_all = "camelCase")]
    SafetyGateTriggered {
        action: String,
        requires_confirmation: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        request_id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
    /// Safety gate decision submitted by user
    #[serde(rename_all = "camelCase")]
    SafetyGateDecision {
        request_id: String,
        action: String,
        approved: bool,
    },
    /// Agent orchestrator status transition
    AgentStatusChanged {
        state: AgentState,
        #[serde(skip_serializing_if = "Option::is_none")]
        summary: Option<String>,
    },
    /// Agent plan step update
    #[serde(rename_all = "camelCase")]
    AgentPlanStep {
        step_index: u32,
        total_steps: u32,
        label: String,
        status: AgentPlanStepStatus,
    },
    /// Click-through guidance annotation overlay
    GuidanceAnnotation {
        step: u32,
        label: String,
        bounds: OverlayBounds,
    },
    /// System tray event
    #[serde(rename_all = "camelCase")]
    TrayEvent {
        event: TrayEventType,
        #[serde(skip_serializing_if = "Option::is_none")]
        menu_id: Option<String>,
    },
    /// Python sidecar status
    SidecarStatus {
        status: SidecarStatus,
        #[serde(skip_serializing_if = "Option::is_none")]
        message: Option<String>,
    },
    /// Screen capture frame ready
    #[serde(rename_all = "camelCase")]
    FrameReady {
        frame_id: Uuid,
        timestamp: DateTime<Utc>,
        width: u32,
        height: u32,
    },
    /// Error occurred
    Error { message: String, code: String },
}

/// HUD dock layout options
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum HudDock {
    Pill,
    Rail,
}

/// Assistant operation modes
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum AssistantMode {
    Action,
    Guidance,
    Voice,
    Confirm,
    Overview,
}

/// Agent lifecycle states
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AgentState {
    Idle,
    Listening,
    Thinking,
    Acting,
    Guiding,
    AwaitingConfirmation,
    Aborted,
}

/// Agent plan step states
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum AgentPlanStepStatus {
    Pending,
    Active,
    Done,
    Blocked,
}

/// Overlay configuration for WDA_EXCLUDEFROMCAPTURE
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct OverlayConfig {
    pub enabled: bool,
    pub content_protected: bool,
    pub transparent: bool,
    pub always_on_top: bool,
    pub ignore_cursor_events: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bounds: Option<OverlayBounds>,
    pub dock: HudDock,
}

/// Overlay bounds
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct OverlayBounds {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

/// Application settings
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Settings {
    pub ai_engine: AiEngine,
    pub desktop_stack: DesktopStack,
    pub safety_mode: SafetyMode,
    pub hotkeys: HotkeySettings,
    pub overlay: OverlayConfig,
    pub providers: ProviderSettings,
    pub voice: VoiceSettings,
}

/// AI Engine options
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum AiEngine {
    HybridCloud,
    CloudRealtime,
    LocalFirst,
}

/// Desktop stack options
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum DesktopStack {
    TauriPython,
    TauriRust,
    ElectronTs,
}

/// Safety mode options
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum SafetyMode {
    BalancedGates,
    GuidanceFirst,
    FastAutopilot,
}

/// Hotkey settings
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct HotkeySettings {
    pub invoke: String,      // Default: "Ctrl+Space"
    pub kill_switch: String, // Default: "Esc x2"
    pub toggle_overlay: String,
    pub toggle_mode: String,
}

/// Provider settings (API keys, cloud models, and local endpoints)
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", default)]
pub struct ProviderSettings {
    pub openai_api_key: Option<String>,
    pub gemini_api_key: Option<String>,
    pub openai_base_url: Option<String>,
    pub local_vlm_endpoint: Option<String>,
    pub sidecar_endpoint: Option<String>,
    pub openai_realtime_model: String,
    pub gemini_live_model: String,
    pub local_whisper_model: String,
    pub local_tts_model: String,
}

/// Voice settings
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct VoiceSettings {
    pub vad_threshold: f32,
    pub vad_min_speech_duration_ms: u32,
    pub vad_min_silence_duration_ms: u32,
    pub barge_in_enabled: bool,
    pub sample_rate: u32,
    pub channels: u16,
}

/// Automation action types
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AutomationActionType {
    Click,
    DoubleClick,
    RightClick,
    Type,
    KeyPress,
    KeyCombination,
    Scroll,
    Drag,
    Wait,
}

/// Automation result
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct AutomationResult {
    pub success: bool,
    pub message: Option<String>,
    pub duration_ms: u64,
}

/// System tray event types
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TrayEventType {
    LeftClick,
    RightClick,
    DoubleClick,
    MenuItemClick,
}

/// Python sidecar status
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SidecarStatus {
    Starting,
    Ready,
    Busy,
    Error,
    Stopped,
}

impl Default for OverlayConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            content_protected: true,
            transparent: true,
            always_on_top: true,
            ignore_cursor_events: true,
            bounds: None,
            dock: HudDock::Pill,
        }
    }
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            ai_engine: AiEngine::HybridCloud,
            desktop_stack: DesktopStack::TauriPython,
            safety_mode: SafetyMode::BalancedGates,
            hotkeys: HotkeySettings::default(),
            overlay: OverlayConfig::default(),
            providers: ProviderSettings::default(),
            voice: VoiceSettings::default(),
        }
    }
}

impl Default for HotkeySettings {
    fn default() -> Self {
        Self {
            invoke: "Ctrl+Space".to_string(),
            kill_switch: "Esc x2".to_string(),
            toggle_overlay: "Ctrl+Shift+O".to_string(),
            toggle_mode: "Ctrl+Shift+M".to_string(),
        }
    }
}

impl Default for ProviderSettings {
    fn default() -> Self {
        Self {
            openai_api_key: None,
            gemini_api_key: None,
            openai_base_url: Some("https://api.openai.com/v1".to_string()),
            local_vlm_endpoint: Some("http://127.0.0.1:8080/v1".to_string()),
            sidecar_endpoint: Some("127.0.0.1:8765".to_string()),
            openai_realtime_model: "gpt-realtime".to_string(),
            gemini_live_model: "gemini-live".to_string(),
            local_whisper_model: "faster-whisper-base".to_string(),
            local_tts_model: "kokoro-82m".to_string(),
        }
    }
}

impl Default for VoiceSettings {
    fn default() -> Self {
        Self {
            vad_threshold: 0.5,
            vad_min_speech_duration_ms: 250,
            vad_min_silence_duration_ms: 500,
            barge_in_enabled: true,
            sample_rate: 16000,
            channels: 1,
        }
    }
}

/// Convert IpcMessage to JSON string
pub fn to_json(message: &IpcMessage) -> Result<String, serde_json::Error> {
    serde_json::to_string(message)
}

/// Parse JSON string to IpcMessage
pub fn from_json(json: &str) -> Result<IpcMessage, serde_json::Error> {
    serde_json::from_str(json)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_json_rpc_request_serialization() {
        let request = JsonRpcRequest {
            jsonrpc: "2.0".to_string(),
            id: RequestId::Number(1),
            method: "hud.show".to_string(),
            params: Some(serde_json::json!({ "dock": "pill" })),
        };
        let json = serde_json::to_string(&request).unwrap();
        assert!(json.contains("jsonrpc"));
        assert!(json.contains("hud.show"));
    }

    #[test]
    fn test_json_rpc_response_serialization() {
        let response = JsonRpcResponse {
            jsonrpc: "2.0".to_string(),
            id: RequestId::Number(1),
            result: Some(serde_json::json!({ "success": true })),
            error: None,
        };
        let json = serde_json::to_string(&response).unwrap();
        assert!(json.contains("success"));
    }

    #[test]
    fn test_ipc_event_serialization() {
        let event = IpcEvent::HudVisibilityChanged { visible: true };
        let json = serde_json::to_string(&event).unwrap();
        assert!(json.contains("hud_visibility_changed"));
        assert!(json.contains("true"));
    }

    #[test]
    fn test_agent_event_serialization() {
        let event = IpcEvent::AgentStatusChanged {
            state: AgentState::Acting,
            summary: Some("Clicking Export CSV".to_string()),
        };
        let json = serde_json::to_string(&event).unwrap();
        assert!(json.contains("agent_status_changed"));
        assert!(json.contains("acting"));
    }

    #[test]
    fn test_overlay_config_default() {
        let config = OverlayConfig::default();
        assert!(config.content_protected);
        assert!(config.transparent);
        assert!(config.always_on_top);
        assert!(config.ignore_cursor_events);
        assert_eq!(config.dock, HudDock::Pill);
    }

    #[test]
    fn test_settings_default() {
        let settings = Settings::default();
        assert_eq!(settings.ai_engine, AiEngine::HybridCloud);
        assert_eq!(settings.desktop_stack, DesktopStack::TauriPython);
        assert_eq!(settings.safety_mode, SafetyMode::BalancedGates);
        assert_eq!(settings.hotkeys.invoke, "Ctrl+Space");
        assert_eq!(settings.hotkeys.kill_switch, "Esc x2");
        assert_eq!(
            settings.providers.local_vlm_endpoint.as_deref(),
            Some("http://127.0.0.1:8080/v1")
        );
        assert_eq!(
            settings.providers.sidecar_endpoint.as_deref(),
            Some("127.0.0.1:8765")
        );
    }

    #[test]
    fn test_ipc_message_roundtrip() {
        let original = IpcMessage::Event(IpcEvent::HotkeyPressed {
            hotkey: "Ctrl+Space".to_string(),
        });
        let json = to_json(&original).unwrap();
        assert!(json.contains("\"type\":\"event\""));
        assert!(json.contains("\"payload\""));
        let parsed = from_json(&json).unwrap();
        match parsed {
            IpcMessage::Event(IpcEvent::HotkeyPressed { hotkey }) => {
                assert_eq!(hotkey, "Ctrl+Space");
            }
            _ => panic!("Roundtrip failed"),
        }
    }
}
