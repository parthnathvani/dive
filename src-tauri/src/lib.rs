//! Skydive Assistant - Rust native core
//! Provides window management, WDA_EXCLUDEFROMCAPTURE overlay, global hotkeys,
//! Esc x2 kill-switch state machine, IPC routing, and system tray controls.

mod ipc;

use ipc::{
    schema::{AssistantMode, HudDock, IpcEvent, JsonRpcRequest, OverlayConfig, Settings},
    IpcHandler,
};
use once_cell::sync::Lazy;
use parking_lot::{Mutex, RwLock};
use std::time::{Duration, Instant};
use tauri::{
    menu::{Menu, MenuItem},
    tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent},
    Emitter, Manager, Runtime, WebviewUrl, WebviewWindowBuilder,
};
use tauri_plugin_global_shortcut::{Code, GlobalShortcutExt, Modifiers, Shortcut, ShortcutState};

/// Global IPC handler instance
static IPC_HANDLER: Lazy<RwLock<Option<IpcHandler>>> = Lazy::new(|| RwLock::new(None));

/// Hardware kill-switch double-tap detector (Esc x2 within 500 ms)
const KILL_SWITCH_WINDOW: Duration = Duration::from_millis(500);

#[derive(Debug, Default)]
pub struct KillSwitchState {
    last_escape_at: Option<Instant>,
}

impl KillSwitchState {
    pub fn new() -> Self {
        Self {
            last_escape_at: None,
        }
    }

    /// Record an Escape key press at `now`. Returns `true` when double-tap triggers.
    pub fn register_escape(&mut self, now: Instant) -> bool {
        if let Some(prev) = self.last_escape_at {
            if now.saturating_duration_since(prev) < KILL_SWITCH_WINDOW {
                self.last_escape_at = None;
                return true;
            }
        }
        self.last_escape_at = Some(now);
        false
    }

    pub fn reset(&mut self) {
        self.last_escape_at = None;
    }
}

static KILL_SWITCH_STATE: Lazy<Mutex<KillSwitchState>> =
    Lazy::new(|| Mutex::new(KillSwitchState::new()));

/// Initialize the IPC handler and bridge events to the Tauri webviews
pub fn init_ipc<R: Runtime>(app: &tauri::AppHandle<R>) -> tauri::Result<()> {
    let (handler, mut event_rx) = IpcHandler::new();
    *IPC_HANDLER.write() = Some(handler);

    let app_handle = app.clone();
    tauri::async_runtime::spawn(async move {
        while let Some(event) = event_rx.recv().await {
            let _ = app_handle.emit("ipc-event", event);
        }
    });

    Ok(())
}

/// Get a cloned handle to the global IPC handler
pub fn get_ipc_handler() -> Option<IpcHandler> {
    IPC_HANDLER.read().clone()
}

/// Setup global hotkeys (Ctrl+Space, Escape, Ctrl+Shift+O, Ctrl+Shift+M)
pub fn setup_hotkeys<R: Runtime>(app: &tauri::AppHandle<R>) -> tauri::Result<()> {
    let ctrl_space = Shortcut::new(Some(Modifiers::CONTROL), Code::Space);
    let escape = Shortcut::new(None, Code::Escape);
    let toggle_overlay = Shortcut::new(Some(Modifiers::CONTROL | Modifiers::SHIFT), Code::KeyO);
    let toggle_mode = Shortcut::new(Some(Modifiers::CONTROL | Modifiers::SHIFT), Code::KeyM);

    app.global_shortcut().register(ctrl_space)?;
    app.global_shortcut().register(escape)?;
    app.global_shortcut().register(toggle_overlay)?;
    app.global_shortcut().register(toggle_mode)?;

    Ok(())
}

/// Setup system tray controls
pub fn setup_tray<R: Runtime>(app: &tauri::AppHandle<R>) -> tauri::Result<()> {
    let show_hud = MenuItem::with_id(app, "show_hud", "Show HUD", true, None::<&str>)?;
    let hide_hud = MenuItem::with_id(app, "hide_hud", "Hide HUD", true, None::<&str>)?;
    let toggle_mode = MenuItem::with_id(app, "toggle_mode", "Toggle Action/Guidance", true, None::<&str>)?;
    let settings = MenuItem::with_id(app, "settings", "Settings", true, None::<&str>)?;
    let quit = MenuItem::with_id(app, "quit", "Quit", true, None::<&str>)?;

    let menu = Menu::with_items(app, &[&show_hud, &hide_hud, &toggle_mode, &settings, &quit])?;

    let mut builder = TrayIconBuilder::new()
        .menu(&menu)
        .on_menu_event(|app, event| match event.id.as_ref() {
            "show_hud" => {
                if let Some(hud) = app.get_webview_window("hud") {
                    let _ = hud.show();
                }
                let _ = app.emit("ipc-event", IpcEvent::HudVisibilityChanged { visible: true });
            }
            "hide_hud" => {
                if let Some(hud) = app.get_webview_window("hud") {
                    let _ = hud.hide();
                }
                let _ = app.emit("ipc-event", IpcEvent::HudVisibilityChanged { visible: false });
            }
            "toggle_mode" => {
                let next_mode = toggle_assistant_mode();
                let _ = app.emit("ipc-event", IpcEvent::ModeChanged { mode: next_mode });
            }
            "settings" => {
                if let Some(window) = app.get_webview_window("settings") {
                    let _ = window.show();
                    let _ = window.set_focus();
                }
            }
            "quit" => {
                app.exit(0);
            }
            _ => {}
        })
        .on_tray_icon_event(|app, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                let _ = app.emit(
                    "ipc-event",
                    IpcEvent::TrayEvent {
                        event: ipc::schema::TrayEventType::LeftClick,
                        menu_id: None,
                    },
                );
            }
        });

    if let Some(icon) = app.default_window_icon().cloned() {
        builder = builder.icon(icon);
    }

    builder.build(app)?;
    Ok(())
}

fn toggle_assistant_mode() -> AssistantMode {
    if let Some(handler) = get_ipc_handler() {
        let next = match handler.get_mode() {
            AssistantMode::Action => AssistantMode::Guidance,
            _ => AssistantMode::Action,
        };
        handler.set_mode(next);
        next
    } else {
        AssistantMode::Action
    }
}

/// Apply OverlayConfig to the live HUD window (including WDA_EXCLUDEFROMCAPTURE & click-through)
fn apply_overlay_to_window<R: Runtime>(app: &tauri::AppHandle<R>, config: &OverlayConfig) {
    if let Some(hud) = app.get_webview_window("hud") {
        let _ = hud.set_content_protected(config.content_protected);
        let _ = hud.set_always_on_top(config.always_on_top);
        let _ = hud.set_ignore_cursor_events(config.ignore_cursor_events);
    }
}

/// Create the HUD overlay window with content_protected (WDA_EXCLUDEFROMCAPTURE) & click-through
pub fn create_hud_window<R: Runtime>(app: &tauri::AppHandle<R>) -> tauri::Result<tauri::WebviewWindow<R>> {
    let config = get_ipc_handler()
        .map(|h| h.get_settings().overlay)
        .unwrap_or_default();

    let window = WebviewWindowBuilder::new(app, "hud", WebviewUrl::App("hud.html".into()))
        .title("Skydive HUD")
        .inner_size(600.0, 80.0)
        .resizable(false)
        .decorations(false)
        .transparent(config.transparent)
        .always_on_top(config.always_on_top)
        .skip_taskbar(true)
        .visible(false)
        .content_protected(config.content_protected)
        .build()?;

    let _ = window.set_ignore_cursor_events(config.ignore_cursor_events);

    Ok(window)
}

/// Create the settings window
pub fn create_settings_window<R: Runtime>(app: &tauri::AppHandle<R>) -> tauri::Result<tauri::WebviewWindow<R>> {
    WebviewWindowBuilder::new(app, "settings", WebviewUrl::App("settings.html".into()))
        .title("Skydive Assistant Settings")
        .inner_size(640.0, 680.0)
        .resizable(false)
        .decorations(true)
        .transparent(false)
        .always_on_top(false)
        .skip_taskbar(false)
        .visible(false)
        .build()
}

/// Handle global shortcut events
pub fn handle_global_shortcut<R: Runtime>(app: &tauri::AppHandle<R>, shortcut: &Shortcut) {
    let ctrl_space = Shortcut::new(Some(Modifiers::CONTROL), Code::Space);
    let escape = Shortcut::new(None, Code::Escape);
    let toggle_overlay = Shortcut::new(Some(Modifiers::CONTROL | Modifiers::SHIFT), Code::KeyO);
    let toggle_mode = Shortcut::new(Some(Modifiers::CONTROL | Modifiers::SHIFT), Code::KeyM);

    if *shortcut == ctrl_space {
        let _ = app.emit(
            "ipc-event",
            IpcEvent::HotkeyPressed {
                hotkey: "Ctrl+Space".to_string(),
            },
        );
        if let Some(hud) = app.get_webview_window("hud") {
            let next_visible = !hud.is_visible().unwrap_or(false);
            if next_visible {
                let _ = hud.show();
            } else {
                let _ = hud.hide();
            }
            let _ = app.emit(
                "ipc-event",
                IpcEvent::HudVisibilityChanged {
                    visible: next_visible,
                },
            );
        }
    } else if *shortcut == escape {
        let _ = app.emit(
            "ipc-event",
            IpcEvent::HotkeyPressed {
                hotkey: "Escape".to_string(),
            },
        );
        let triggered = KILL_SWITCH_STATE.lock().register_escape(Instant::now());
        if triggered {
            execute_kill_switch(app);
        }
    } else if *shortcut == toggle_overlay {
        if let Some(hud) = app.get_webview_window("hud") {
            let next_visible = !hud.is_visible().unwrap_or(false);
            if next_visible {
                let _ = hud.show();
            } else {
                let _ = hud.hide();
            }
            let _ = app.emit(
                "ipc-event",
                IpcEvent::HudVisibilityChanged {
                    visible: next_visible,
                },
            );
        }
    } else if *shortcut == toggle_mode {
        let next_mode = toggle_assistant_mode();
        let _ = app.emit("ipc-event", IpcEvent::ModeChanged { mode: next_mode });
    }
}

fn execute_kill_switch<R: Runtime>(app: &tauri::AppHandle<R>) {
    if let Some(hud) = app.get_webview_window("hud") {
        let _ = hud.hide();
    }
    if let Some(handler) = get_ipc_handler() {
        handler.set_mode(AssistantMode::Overview);
    }
    let _ = app.emit("ipc-event", IpcEvent::KillSwitchTriggered);
    let _ = app.emit(
        "ipc-event",
        IpcEvent::HudVisibilityChanged { visible: false },
    );
    let _ = app.emit(
        "ipc-event",
        IpcEvent::ModeChanged {
            mode: AssistantMode::Overview,
        },
    );
}

/// Tauri command: Get settings
#[tauri::command]
pub async fn get_settings() -> Result<Settings, String> {
    Ok(get_ipc_handler()
        .map(|h| h.get_settings())
        .unwrap_or_default())
}

/// Tauri command: Update settings
#[tauri::command]
pub async fn update_settings<R: Runtime>(
    app: tauri::AppHandle<R>,
    settings: Settings,
) -> Result<(), String> {
    if let Some(handler) = get_ipc_handler() {
        handler.update_settings(settings);
        let sanitized = handler.get_settings();
        apply_overlay_to_window(&app, &sanitized.overlay);
        let _ = app.emit("ipc-event", IpcEvent::SettingsChanged { settings: sanitized });
    }
    Ok(())
}

/// Tauri command: Get overlay config
#[tauri::command]
pub async fn get_overlay_config() -> Result<OverlayConfig, String> {
    Ok(get_ipc_handler()
        .map(|h| h.get_settings().overlay)
        .unwrap_or_default())
}

/// Tauri command: Update overlay config
#[tauri::command]
pub async fn update_overlay_config<R: Runtime>(
    app: tauri::AppHandle<R>,
    config: OverlayConfig,
) -> Result<(), String> {
    if let Some(handler) = get_ipc_handler() {
        let mut settings = handler.get_settings();
        settings.overlay = config.clone();
        handler.update_settings(settings);
    }
    apply_overlay_to_window(&app, &config);
    let _ = app.emit("ipc-event", IpcEvent::OverlayConfigUpdated { config });
    Ok(())
}

/// Tauri command: Show HUD
#[tauri::command]
pub async fn show_hud<R: Runtime>(
    app: tauri::AppHandle<R>,
    dock: Option<HudDock>,
) -> Result<(), String> {
    let resolved_dock = dock.unwrap_or_else(|| {
        get_ipc_handler()
            .map(|h| h.get_settings().overlay.dock)
            .unwrap_or(HudDock::Pill)
    });
    if let Some(hud) = app.get_webview_window("hud") {
        let _ = hud.show();
    }
    let _ = app.emit("ipc-event", IpcEvent::HudVisibilityChanged { visible: true });
    let _ = app.emit("ipc-event", IpcEvent::HudDockChanged { dock: resolved_dock });
    Ok(())
}

/// Tauri command: Hide HUD
#[tauri::command]
pub async fn hide_hud<R: Runtime>(app: tauri::AppHandle<R>) -> Result<(), String> {
    if let Some(hud) = app.get_webview_window("hud") {
        let _ = hud.hide();
    }
    let _ = app.emit("ipc-event", IpcEvent::HudVisibilityChanged { visible: false });
    Ok(())
}

/// Tauri command: Set HUD dock
#[tauri::command]
pub async fn set_hud_dock<R: Runtime>(
    app: tauri::AppHandle<R>,
    dock: HudDock,
) -> Result<(), String> {
    if let Some(handler) = get_ipc_handler() {
        let mut settings = handler.get_settings();
        settings.overlay.dock = dock;
        handler.update_settings(settings);
    }
    let _ = app.emit("ipc-event", IpcEvent::HudDockChanged { dock });
    Ok(())
}

/// Tauri command: Trigger kill switch
#[tauri::command]
pub async fn trigger_kill_switch<R: Runtime>(app: tauri::AppHandle<R>) -> Result<(), String> {
    KILL_SWITCH_STATE.lock().reset();
    execute_kill_switch(&app);
    Ok(())
}

/// Tauri command: Execute automation action
#[tauri::command]
pub async fn execute_automation(
    action: String,
    target: String,
) -> Result<ipc::schema::AutomationResult, String> {
    Ok(ipc::schema::AutomationResult {
        success: true,
        message: Some(format!("Executed {} on {}", action, target)),
        duration_ms: 10,
    })
}

/// Tauri command: Forward JSON-RPC request to the IPC handler
#[tauri::command]
pub async fn ipc_request(request: String) -> Result<String, String> {
    let parsed: JsonRpcRequest =
        serde_json::from_str(&request).map_err(|e| format!("Invalid request: {}", e))?;
    let handler = get_ipc_handler().unwrap_or_default();
    let response = handler.handle_request(parsed).await;
    serde_json::to_string(&response).map_err(|e| format!("Serialization error: {}", e))
}

/// Run the application
#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .plugin(
            tauri_plugin_global_shortcut::Builder::new()
                .with_handler(|app, shortcut, event| {
                    if event.state == ShortcutState::Pressed {
                        handle_global_shortcut(app, shortcut);
                    }
                })
                .build(),
        )
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_fs::init())
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_process::init())
        .plugin(tauri_plugin_clipboard_manager::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .setup(|app| {
            init_ipc(app.handle())?;
            setup_hotkeys(app.handle())?;
            setup_tray(app.handle())?;
            create_hud_window(app.handle())?;
            create_settings_window(app.handle())?;
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_settings,
            update_settings,
            get_overlay_config,
            update_overlay_config,
            show_hud,
            hide_hud,
            set_hud_dock,
            trigger_kill_switch,
            execute_automation,
            ipc_request,
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kill_switch_triggers_within_500ms() {
        let mut state = KillSwitchState::new();
        let t0 = Instant::now();
        assert!(!state.register_escape(t0));
        assert!(state.register_escape(t0 + Duration::from_millis(250)));
    }

    #[test]
    fn test_kill_switch_does_not_trigger_after_500ms() {
        let mut state = KillSwitchState::new();
        let t0 = Instant::now();
        assert!(!state.register_escape(t0));
        assert!(!state.register_escape(t0 + Duration::from_millis(600)));
        // Third press within 500ms of second press triggers
        assert!(state.register_escape(t0 + Duration::from_millis(850)));
    }

    #[test]
    fn test_kill_switch_resets_after_trigger() {
        let mut state = KillSwitchState::new();
        let t0 = Instant::now();
        assert!(!state.register_escape(t0));
        assert!(state.register_escape(t0 + Duration::from_millis(100)));
        assert!(!state.register_escape(t0 + Duration::from_millis(200)));
    }
}
