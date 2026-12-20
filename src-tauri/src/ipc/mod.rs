//! IPC module for Skydive Assistant
//! Handles JSON-RPC communication between frontend, Rust core, and Python sidecar

pub mod schema;

use crate::ipc::schema::*;
use parking_lot::RwLock;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::mpsc;

/// IPC handler for managing message routing across UI, capture/control, voice, and agent modules.
#[derive(Clone)]
pub struct IpcHandler {
    /// Channel for sending events to frontend
    event_tx: mpsc::UnboundedSender<IpcEvent>,
    /// Pending requests awaiting response
    pending_requests: Arc<RwLock<HashMap<String, tokio::sync::oneshot::Sender<JsonRpcResponse>>>>,
    /// Current settings
    settings: Arc<RwLock<Settings>>,
    /// Current assistant mode
    mode: Arc<RwLock<AssistantMode>>,
}

impl IpcHandler {
    pub fn new() -> (Self, mpsc::UnboundedReceiver<IpcEvent>) {
        let (event_tx, event_rx) = mpsc::unbounded_channel();
        let handler = Self {
            event_tx,
            pending_requests: Arc::new(RwLock::new(HashMap::new())),
            settings: Arc::new(RwLock::new(Settings::default())),
            mode: Arc::new(RwLock::new(AssistantMode::Overview)),
        };
        (handler, event_rx)
    }

    /// Get the event sender for broadcasting events
    pub fn event_sender(&self) -> mpsc::UnboundedSender<IpcEvent> {
        self.event_tx.clone()
    }

    /// Get current settings
    pub fn get_settings(&self) -> Settings {
        self.settings.read().clone()
    }

    /// Update settings while preserving hardcoded Esc x2 kill switch
    pub fn update_settings(&self, mut settings: Settings) {
        settings.hotkeys.kill_switch = "Esc x2".to_string();
        *self.settings.write() = settings;
    }

    /// Get current assistant mode
    pub fn get_mode(&self) -> AssistantMode {
        *self.mode.read()
    }

    /// Set current assistant mode
    pub fn set_mode(&self, mode: AssistantMode) {
        *self.mode.write() = mode;
    }

    /// Handle incoming JSON-RPC request
    pub async fn handle_request(&self, request: JsonRpcRequest) -> JsonRpcResponse {
        match request.method.as_str() {
            "settings.get" => self.handle_get_settings(request.id).await,
            "settings.set" => self.handle_set_settings(request.id, request.params).await,
            "overlay.get_config" => self.handle_get_overlay_config(request.id).await,
            "overlay.set_config" => self.handle_set_overlay_config(request.id, request.params).await,
            "hud.show" => self.handle_hud_show(request.id, request.params).await,
            "hud.hide" => self.handle_hud_hide(request.id).await,
            "hud.set_dock" => self.handle_hud_set_dock(request.id, request.params).await,
            "mode.set" => self.handle_mode_set(request.id, request.params).await,
            "voice.vad_config" => self.handle_vad_config(request.id, request.params).await,
            "automation.execute" => self.handle_automation_execute(request.id, request.params).await,
            "agent.prompt" => self.handle_agent_prompt(request.id, request.params).await,
            "agent.cancel" => self.handle_agent_cancel(request.id).await,
            "agent.confirm" => self.handle_agent_confirm(request.id, request.params).await,
            "kill_switch.trigger" => self.handle_kill_switch(request.id).await,
            _ => JsonRpcResponse {
                jsonrpc: "2.0".to_string(),
                id: request.id,
                result: None,
                error: Some(JsonRpcError {
                    code: -32601,
                    message: format!("Method not found: {}", request.method),
                    data: None,
                }),
            },
        }
    }

    async fn handle_get_settings(&self, id: RequestId) -> JsonRpcResponse {
        let settings = self.get_settings();
        JsonRpcResponse {
            jsonrpc: "2.0".to_string(),
            id,
            result: Some(serde_json::to_value(settings).unwrap()),
            error: None,
        }
    }

    async fn handle_set_settings(&self, id: RequestId, params: Option<Value>) -> JsonRpcResponse {
        if let Some(params) = params {
            if let Ok(settings) = serde_json::from_value::<Settings>(params) {
                self.update_settings(settings.clone());
                let sanitized = self.get_settings();
                self.emit_event(IpcEvent::SettingsChanged {
                    settings: sanitized,
                })
                .await;
                return JsonRpcResponse {
                    jsonrpc: "2.0".to_string(),
                    id,
                    result: Some(serde_json::json!({ "success": true })),
                    error: None,
                };
            }
        }
        JsonRpcResponse {
            jsonrpc: "2.0".to_string(),
            id,
            result: None,
            error: Some(JsonRpcError {
                code: -32602,
                message: "Invalid settings parameters".to_string(),
                data: None,
            }),
        }
    }

    async fn handle_get_overlay_config(&self, id: RequestId) -> JsonRpcResponse {
        let settings = self.get_settings();
        JsonRpcResponse {
            jsonrpc: "2.0".to_string(),
            id,
            result: Some(serde_json::to_value(settings.overlay).unwrap()),
            error: None,
        }
    }

    async fn handle_set_overlay_config(&self, id: RequestId, params: Option<Value>) -> JsonRpcResponse {
        if let Some(params) = params {
            if let Ok(config) = serde_json::from_value::<OverlayConfig>(params) {
                let mut settings = self.get_settings();
                settings.overlay = config.clone();
                self.update_settings(settings);
                self.emit_event(IpcEvent::OverlayConfigUpdated { config }).await;
                return JsonRpcResponse {
                    jsonrpc: "2.0".to_string(),
                    id,
                    result: Some(serde_json::json!({ "success": true })),
                    error: None,
                };
            }
        }
        JsonRpcResponse {
            jsonrpc: "2.0".to_string(),
            id,
            result: None,
            error: Some(JsonRpcError {
                code: -32602,
                message: "Invalid overlay config parameters".to_string(),
                data: None,
            }),
        }
    }

    async fn handle_hud_show(&self, id: RequestId, params: Option<Value>) -> JsonRpcResponse {
        let dock = params
            .and_then(|p| p.get("dock").cloned())
            .and_then(|d| serde_json::from_value::<HudDock>(d).ok())
            .unwrap_or_else(|| self.get_settings().overlay.dock);

        self.emit_event(IpcEvent::HudVisibilityChanged { visible: true }).await;
        self.emit_event(IpcEvent::HudDockChanged { dock }).await;

        JsonRpcResponse {
            jsonrpc: "2.0".to_string(),
            id,
            result: Some(serde_json::json!({ "success": true, "dock": dock })),
            error: None,
        }
    }

    async fn handle_hud_hide(&self, id: RequestId) -> JsonRpcResponse {
        self.emit_event(IpcEvent::HudVisibilityChanged { visible: false }).await;
        JsonRpcResponse {
            jsonrpc: "2.0".to_string(),
            id,
            result: Some(serde_json::json!({ "success": true })),
            error: None,
        }
    }

    async fn handle_hud_set_dock(&self, id: RequestId, params: Option<Value>) -> JsonRpcResponse {
        if let Some(params) = params {
            if let Some(dock_value) = params.get("dock") {
                if let Ok(dock) = serde_json::from_value::<HudDock>(dock_value.clone()) {
                    let mut settings = self.get_settings();
                    settings.overlay.dock = dock;
                    self.update_settings(settings);
                    self.emit_event(IpcEvent::HudDockChanged { dock }).await;
                    return JsonRpcResponse {
                        jsonrpc: "2.0".to_string(),
                        id,
                        result: Some(serde_json::json!({ "success": true, "dock": dock })),
                        error: None,
                    };
                }
            }
        }
        JsonRpcResponse {
            jsonrpc: "2.0".to_string(),
            id,
            result: None,
            error: Some(JsonRpcError {
                code: -32602,
                message: "Invalid dock parameter".to_string(),
                data: None,
            }),
        }
    }

    async fn handle_mode_set(&self, id: RequestId, params: Option<Value>) -> JsonRpcResponse {
        if let Some(params) = params {
            if let Some(mode_value) = params.get("mode") {
                if let Ok(mode) = serde_json::from_value::<AssistantMode>(mode_value.clone()) {
                    self.set_mode(mode);
                    self.emit_event(IpcEvent::ModeChanged { mode }).await;
                    return JsonRpcResponse {
                        jsonrpc: "2.0".to_string(),
                        id,
                        result: Some(serde_json::json!({ "success": true, "mode": mode })),
                        error: None,
                    };
                }
            }
        }
        JsonRpcResponse {
            jsonrpc: "2.0".to_string(),
            id,
            result: None,
            error: Some(JsonRpcError {
                code: -32602,
                message: "Invalid mode parameter".to_string(),
                data: None,
            }),
        }
    }

    async fn handle_vad_config(&self, id: RequestId, params: Option<Value>) -> JsonRpcResponse {
        if let Some(params) = params {
            let mut settings = self.get_settings();
            if let Some(threshold) = params.get("threshold").and_then(|v| v.as_f64()) {
                settings.voice.vad_threshold = threshold as f32;
            }
            if let Some(min_speech) = params.get("minSpeechDurationMs").and_then(|v| v.as_u64()) {
                settings.voice.vad_min_speech_duration_ms = min_speech as u32;
            }
            if let Some(min_silence) = params.get("minSilenceDurationMs").and_then(|v| v.as_u64()) {
                settings.voice.vad_min_silence_duration_ms = min_silence as u32;
            }
            if let Some(barge_in) = params.get("bargeInEnabled").and_then(|v| v.as_bool()) {
                settings.voice.barge_in_enabled = barge_in;
            }
            self.update_settings(settings.clone());
            self.emit_event(IpcEvent::SettingsChanged { settings }).await;
            return JsonRpcResponse {
                jsonrpc: "2.0".to_string(),
                id,
                result: Some(serde_json::json!({ "success": true })),
                error: None,
            };
        }
        JsonRpcResponse {
            jsonrpc: "2.0".to_string(),
            id,
            result: None,
            error: Some(JsonRpcError {
                code: -32602,
                message: "Invalid VAD config parameters".to_string(),
                data: None,
            }),
        }
    }

    async fn handle_automation_execute(&self, id: RequestId, params: Option<Value>) -> JsonRpcResponse {
        if let Some(params) = params {
            let action_type = params.get("action").and_then(|v| v.as_str()).unwrap_or("click");
            let target = params.get("target").and_then(|v| v.as_str()).unwrap_or("");

            let result = AutomationResult {
                success: true,
                message: Some(format!("Executed {} on {}", action_type, target)),
                duration_ms: 10,
            };

            self.emit_event(IpcEvent::AutomationAction {
                action: match action_type {
                    "click" => AutomationActionType::Click,
                    "double_click" => AutomationActionType::DoubleClick,
                    "right_click" => AutomationActionType::RightClick,
                    "type" => AutomationActionType::Type,
                    "key_press" => AutomationActionType::KeyPress,
                    "key_combination" => AutomationActionType::KeyCombination,
                    "scroll" => AutomationActionType::Scroll,
                    "drag" => AutomationActionType::Drag,
                    "wait" => AutomationActionType::Wait,
                    _ => AutomationActionType::Click,
                },
                target: target.to_string(),
                result: result.clone(),
            })
            .await;

            return JsonRpcResponse {
                jsonrpc: "2.0".to_string(),
                id,
                result: Some(serde_json::to_value(result).unwrap()),
                error: None,
            };
        }
        JsonRpcResponse {
            jsonrpc: "2.0".to_string(),
            id,
            result: None,
            error: Some(JsonRpcError {
                code: -32602,
                message: "Invalid automation parameters".to_string(),
                data: None,
            }),
        }
    }

    async fn handle_agent_prompt(&self, id: RequestId, params: Option<Value>) -> JsonRpcResponse {
        let prompt = params
            .as_ref()
            .and_then(|p| p.get("prompt"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();

        if prompt.is_empty() {
            return JsonRpcResponse {
                jsonrpc: "2.0".to_string(),
                id,
                result: None,
                error: Some(JsonRpcError {
                    code: -32602,
                    message: "Prompt must be a non-empty string".to_string(),
                    data: None,
                }),
            };
        }

        self.emit_event(IpcEvent::AgentStatusChanged {
            state: AgentState::Thinking,
            summary: Some(prompt.clone()),
        })
        .await;

        JsonRpcResponse {
            jsonrpc: "2.0".to_string(),
            id,
            result: Some(serde_json::json!({ "accepted": true, "state": "thinking" })),
            error: None,
        }
    }

    async fn handle_agent_cancel(&self, id: RequestId) -> JsonRpcResponse {
        self.set_mode(AssistantMode::Overview);
        self.emit_event(IpcEvent::AgentStatusChanged {
            state: AgentState::Aborted,
            summary: Some("Cancelled by user".to_string()),
        })
        .await;

        JsonRpcResponse {
            jsonrpc: "2.0".to_string(),
            id,
            result: Some(serde_json::json!({ "cancelled": true })),
            error: None,
        }
    }

    async fn handle_agent_confirm(&self, id: RequestId, params: Option<Value>) -> JsonRpcResponse {
        if let Some(params) = params {
            let request_id = params
                .get("requestId")
                .and_then(|v| v.as_str())
                .unwrap_or("pending")
                .to_string();
            let action = params
                .get("action")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown")
                .to_string();
            if let Some(approved) = params.get("approved").and_then(|v| v.as_bool()) {
                self.emit_event(IpcEvent::SafetyGateDecision {
                    request_id: request_id.clone(),
                    action,
                    approved,
                })
                .await;
                return JsonRpcResponse {
                    jsonrpc: "2.0".to_string(),
                    id,
                    result: Some(serde_json::json!({ "recorded": true, "approved": approved })),
                    error: None,
                };
            }
        }
        JsonRpcResponse {
            jsonrpc: "2.0".to_string(),
            id,
            result: None,
            error: Some(JsonRpcError {
                code: -32602,
                message: "Invalid agent.confirm parameters".to_string(),
                data: None,
            }),
        }
    }

    async fn handle_kill_switch(&self, id: RequestId) -> JsonRpcResponse {
        self.set_mode(AssistantMode::Overview);
        self.emit_event(IpcEvent::KillSwitchTriggered).await;
        self.emit_event(IpcEvent::AgentStatusChanged {
            state: AgentState::Aborted,
            summary: Some("Kill switch triggered".to_string()),
        })
        .await;
        JsonRpcResponse {
            jsonrpc: "2.0".to_string(),
            id,
            result: Some(serde_json::json!({ "success": true })),
            error: None,
        }
    }

    async fn emit_event(&self, event: IpcEvent) {
        let _ = self.event_tx.send(event);
    }
}

impl Default for IpcHandler {
    fn default() -> Self {
        let (handler, _rx) = Self::new();
        handler
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_ipc_handler_creation() {
        let (handler, _rx) = IpcHandler::new();
        let settings = handler.get_settings();
        assert_eq!(settings.ai_engine, AiEngine::HybridCloud);
    }

    #[tokio::test]
    async fn test_handle_get_settings() {
        let (handler, _rx) = IpcHandler::new();
        let response = handler
            .handle_request(JsonRpcRequest {
                jsonrpc: "2.0".to_string(),
                id: RequestId::Number(1),
                method: "settings.get".to_string(),
                params: None,
            })
            .await;

        assert!(response.result.is_some());
        assert!(response.error.is_none());
    }

    #[tokio::test]
    async fn test_handle_hud_show() {
        let (handler, mut rx) = IpcHandler::new();
        let response = handler
            .handle_request(JsonRpcRequest {
                jsonrpc: "2.0".to_string(),
                id: RequestId::Number(1),
                method: "hud.show".to_string(),
                params: Some(serde_json::json!({ "dock": "rail" })),
            })
            .await;

        assert!(response.result.is_some());
        assert_eq!(response.result.unwrap()["dock"], "rail");
        assert!(matches!(
            rx.recv().await,
            Some(IpcEvent::HudVisibilityChanged { visible: true })
        ));
    }

    #[tokio::test]
    async fn test_handle_agent_confirm() {
        let (handler, mut rx) = IpcHandler::new();
        let response = handler
            .handle_request(JsonRpcRequest {
                jsonrpc: "2.0".to_string(),
                id: RequestId::Number(2),
                method: "agent.confirm".to_string(),
                params: Some(serde_json::json!({
                    "requestId": "gate-1",
                    "action": "send_email",
                    "approved": true
                })),
            })
            .await;

        assert!(response.error.is_none());
        assert!(matches!(
            rx.recv().await,
            Some(IpcEvent::SafetyGateDecision { approved: true, .. })
        ));
    }

    #[tokio::test]
    async fn test_handle_kill_switch() {
        let (handler, mut rx) = IpcHandler::new();
        let response = handler
            .handle_request(JsonRpcRequest {
                jsonrpc: "2.0".to_string(),
                id: RequestId::Number(1),
                method: "kill_switch.trigger".to_string(),
                params: None,
            })
            .await;

        assert!(response.result.is_some());
        assert!(matches!(rx.recv().await, Some(IpcEvent::KillSwitchTriggered)));
    }

    #[tokio::test]
    async fn test_unknown_method() {
        let (handler, _rx) = IpcHandler::new();
        let response = handler
            .handle_request(JsonRpcRequest {
                jsonrpc: "2.0".to_string(),
                id: RequestId::Number(1),
                method: "unknown.method".to_string(),
                params: None,
            })
            .await;

        assert!(response.error.is_some());
        assert_eq!(response.error.unwrap().code, -32601);
    }
}
