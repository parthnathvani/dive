// Shared TypeScript JSON-RPC / IPC schema across UI, capture/control, voice, and agent modules.
// Mirrors src-tauri/src/ipc/schema.rs and sidecar/ipc/schema.py.

export type RequestId = string | number | null;

export interface JsonRpcRequest {
  jsonrpc: '2.0';
  id: RequestId;
  method: string;
  params?: Record<string, unknown>;
}

export interface JsonRpcError {
  code: number;
  message: string;
  data?: unknown;
}

export interface JsonRpcResponse {
  jsonrpc: '2.0';
  id: RequestId;
  result?: unknown;
  error?: JsonRpcError;
}

export interface JsonRpcNotification {
  jsonrpc: '2.0';
  method: string;
  params?: Record<string, unknown>;
}

export type IpcMessage =
  | { type: 'request'; payload: JsonRpcRequest }
  | { type: 'response'; payload: JsonRpcResponse }
  | { type: 'notification'; payload: JsonRpcNotification }
  | { type: 'event'; payload: IpcEvent };

export const IPC_METHODS = {
  SETTINGS_GET: 'settings.get',
  SETTINGS_SET: 'settings.set',
  OVERLAY_GET_CONFIG: 'overlay.get_config',
  OVERLAY_SET_CONFIG: 'overlay.set_config',
  HUD_SHOW: 'hud.show',
  HUD_HIDE: 'hud.hide',
  HUD_SET_DOCK: 'hud.set_dock',
  MODE_SET: 'mode.set',
  VOICE_VAD: 'voice.vad',
  VOICE_VAD_CONFIG: 'voice.vad_config',
  VOICE_STT: 'voice.stt',
  VOICE_TTS: 'voice.tts',
  VOICE_START: 'voice.start',
  VOICE_STOP: 'voice.stop',
  VOICE_STATUS: 'voice.status',
  VOICE_BARGE_IN: 'voice.barge_in',
  VISION_CAPTURE: 'vision.capture',
  VISION_DIFF: 'vision.diff',
  AUTOMATION_EXECUTE: 'automation.execute',
  AUTOMATION_UIA_FIND: 'automation.uia.find',
  AUTOMATION_CDP_EXECUTE: 'automation.cdp.execute',
  AUTOMATION_INPUT_EXECUTE: 'automation.input.execute',
  AGENT_PROMPT: 'agent.prompt',
  AGENT_CANCEL: 'agent.cancel',
  AGENT_CONFIRM: 'agent.confirm',
  KILL_SWITCH_TRIGGER: 'kill_switch.trigger',
} as const;

export type HudDock = 'pill' | 'rail';

export type AssistantMode = 'action' | 'guidance' | 'voice' | 'confirm' | 'overview';

export type AgentState =
  | 'idle'
  | 'listening'
  | 'thinking'
  | 'acting'
  | 'guiding'
  | 'awaiting_confirmation'
  | 'aborted';

export type AgentPlanStepStatus = 'pending' | 'active' | 'done' | 'blocked';

export type AiEngine = 'hybrid-cloud' | 'cloud-realtime' | 'local-first';

export type DesktopStack = 'tauri-python' | 'tauri-rust' | 'electron-ts';

export type SafetyMode = 'balanced-gates' | 'guidance-first' | 'fast-autopilot';

export type AutomationActionType =
  | 'click'
  | 'double_click'
  | 'right_click'
  | 'type'
  | 'key_press'
  | 'key_combination'
  | 'scroll'
  | 'drag'
  | 'wait';

export type TrayEventType = 'left_click' | 'right_click' | 'double_click' | 'menu_item_click';

export type SidecarStatus = 'starting' | 'ready' | 'busy' | 'error' | 'stopped';

export interface OverlayBounds {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface OverlayConfig {
  enabled: boolean;
  contentProtected: boolean;
  transparent: boolean;
  alwaysOnTop: boolean;
  ignoreCursorEvents: boolean;
  bounds?: OverlayBounds;
  dock: HudDock;
}

export interface HotkeySettings {
  invoke: string;
  killSwitch: string;
  toggleOverlay: string;
  toggleMode: string;
}

export interface ProviderSettings {
  openaiApiKey?: string;
  geminiApiKey?: string;
  openaiBaseUrl?: string;
  localVlmEndpoint?: string;
  sidecarEndpoint?: string;
  openaiRealtimeModel: string;
  geminiLiveModel: string;
  localWhisperModel: string;
  localTtsModel: string;
}

export interface VoiceSettings {
  vadThreshold: number;
  vadMinSpeechDurationMs: number;
  vadMinSilenceDurationMs: number;
  bargeInEnabled: boolean;
  sampleRate: number;
  channels: number;
}

export interface Settings {
  aiEngine: AiEngine;
  desktopStack: DesktopStack;
  safetyMode: SafetyMode;
  hotkeys: HotkeySettings;
  overlay: OverlayConfig;
  providers: ProviderSettings;
  voice: VoiceSettings;
}

export interface AutomationResult {
  success: boolean;
  message?: string;
  durationMs: number;
}

export interface IpcEvent {
  event: string;
  data: Record<string, unknown>;
}

export function createDefaultOverlayConfig(dock: HudDock = 'pill'): OverlayConfig {
  return {
    enabled: true,
    contentProtected: true,
    transparent: true,
    alwaysOnTop: true,
    ignoreCursorEvents: true,
    dock,
  };
}

export function createDefaultProviderSettings(): ProviderSettings {
  return {
    openaiApiKey: '',
    geminiApiKey: '',
    openaiBaseUrl: 'https://api.openai.com/v1',
    localVlmEndpoint: 'http://127.0.0.1:8080/v1',
    sidecarEndpoint: '127.0.0.1:8765',
    openaiRealtimeModel: 'gpt-realtime',
    geminiLiveModel: 'gemini-live',
    localWhisperModel: 'faster-whisper-base',
    localTtsModel: 'kokoro-82m',
  };
}

export function createDefaultSettings(): Settings {
  return {
    aiEngine: 'hybrid-cloud',
    desktopStack: 'tauri-python',
    safetyMode: 'balanced-gates',
    hotkeys: {
      invoke: 'Ctrl+Space',
      killSwitch: 'Esc x2',
      toggleOverlay: 'Ctrl+Shift+O',
      toggleMode: 'Ctrl+Shift+M',
    },
    overlay: createDefaultOverlayConfig('pill'),
    providers: createDefaultProviderSettings(),
    voice: {
      vadThreshold: 0.5,
      vadMinSpeechDurationMs: 250,
      vadMinSilenceDurationMs: 500,
      bargeInEnabled: true,
      sampleRate: 16000,
      channels: 1,
    },
  };
}

export function createJsonRpcRequest(
  id: RequestId,
  method: string,
  params?: Record<string, unknown>,
): JsonRpcRequest {
  return params !== undefined
    ? { jsonrpc: '2.0', id, method, params }
    : { jsonrpc: '2.0', id, method };
}

export function createJsonRpcResponse(
  id: RequestId,
  result?: unknown,
  error?: JsonRpcError,
): JsonRpcResponse {
  if (error !== undefined) {
    return { jsonrpc: '2.0', id, error };
  }
  return { jsonrpc: '2.0', id, result };
}

export function isJsonRpcRequest(value: unknown): value is JsonRpcRequest {
  if (typeof value !== 'object' || value === null) return false;
  const candidate = value as Record<string, unknown>;
  return (
    candidate.jsonrpc === '2.0' &&
    typeof candidate.method === 'string' &&
    candidate.method.length > 0 &&
    'id' in candidate
  );
}

export function isJsonRpcResponse(value: unknown): value is JsonRpcResponse {
  if (typeof value !== 'object' || value === null) return false;
  const candidate = value as Record<string, unknown>;
  return (
    candidate.jsonrpc === '2.0' &&
    'id' in candidate &&
    ('result' in candidate || 'error' in candidate)
  );
}

export function isIpcEvent(value: unknown): value is IpcEvent {
  if (typeof value !== 'object' || value === null) return false;
  const candidate = value as Record<string, unknown>;
  return (
    typeof candidate.event === 'string' &&
    candidate.event.length > 0 &&
    typeof candidate.data === 'object' &&
    candidate.data !== null
  );
}

// Event type guards
export function isHudVisibilityChanged(event: IpcEvent): event is IpcEvent & { data: { visible: boolean } } {
  return event.event === 'hud_visibility_changed';
}

export function isHudDockChanged(event: IpcEvent): event is IpcEvent & { data: { dock: HudDock } } {
  return event.event === 'hud_dock_changed';
}

export function isHotkeyPressed(event: IpcEvent): event is IpcEvent & { data: { hotkey: string } } {
  return event.event === 'hotkey_pressed';
}

export function isKillSwitchTriggered(event: IpcEvent): boolean {
  return event.event === 'kill_switch_triggered';
}

export function isVoiceActivity(event: IpcEvent): event is IpcEvent & { data: { active: boolean; confidence: number } } {
  return event.event === 'voice_activity';
}

export function isVoiceBargeIn(
  event: IpcEvent,
): event is IpcEvent & {
  data: {
    transcript: string;
    turnId?: string;
    latencyMs?: number;
    interruptedSpeaking?: boolean;
    interruptedActing?: boolean;
  };
} {
  return event.event === 'voice_barge_in';
}

export interface VoiceTelemetryData {
  rms: number;
  peak: number;
  dbfs?: number;
  bands: number[];
  vadConfidence: number;
  speechActive: boolean;
  assistantSpeaking?: boolean;
  adapter?: string;
  latencyMs?: number;
}

export function isVoiceTelemetry(
  event: IpcEvent,
): event is IpcEvent & { data: VoiceTelemetryData } {
  return event.event === 'voice_telemetry';
}

export interface VoiceTranscriptData {
  text: string;
  isFinal: boolean;
  source: 'user' | 'assistant' | 'system';
  adapter?: string;
}

export function isVoiceTranscript(
  event: IpcEvent,
): event is IpcEvent & { data: VoiceTranscriptData } {
  return event.event === 'voice_transcript';
}

export function isOverlayConfigUpdated(event: IpcEvent): event is IpcEvent & { data: { config: OverlayConfig } } {
  return event.event === 'overlay_config_updated';
}

export function isSettingsChanged(event: IpcEvent): event is IpcEvent & { data: { settings: Settings } } {
  return event.event === 'settings_changed';
}

export function isModeChanged(event: IpcEvent): event is IpcEvent & { data: { mode: AssistantMode } } {
  return event.event === 'mode_changed';
}

export function isCursorPosition(event: IpcEvent): event is IpcEvent & { data: { x: number; y: number } } {
  return event.event === 'cursor_position';
}

export function isAutomationAction(event: IpcEvent): event is IpcEvent & {
  data: { action: AutomationActionType; target: string; result: AutomationResult };
} {
  return event.event === 'automation_action';
}

export function isSafetyGateTriggered(event: IpcEvent): event is IpcEvent & {
  data: { action: string; requiresConfirmation: boolean; requestId?: string; reason?: string };
} {
  return event.event === 'safety_gate_triggered';
}

export function isSafetyGateDecision(event: IpcEvent): event is IpcEvent & {
  data: { requestId: string; action: string; approved: boolean };
} {
  return event.event === 'safety_gate_decision';
}

export function isAgentStatusChanged(event: IpcEvent): event is IpcEvent & {
  data: { state: AgentState; summary?: string };
} {
  return event.event === 'agent_status_changed';
}

export function isAgentPlanStep(event: IpcEvent): event is IpcEvent & {
  data: { stepIndex: number; totalSteps: number; label: string; status: AgentPlanStepStatus };
} {
  return event.event === 'agent_plan_step';
}

export function isGuidanceAnnotation(event: IpcEvent): event is IpcEvent & {
  data: { step: number; label: string; bounds: OverlayBounds };
} {
  return event.event === 'guidance_annotation';
}

export function isTrayEvent(event: IpcEvent): event is IpcEvent & {
  data: { event: TrayEventType; menuId?: string };
} {
  return event.event === 'tray_event';
}

export function isSidecarStatus(event: IpcEvent): event is IpcEvent & {
  data: { status: SidecarStatus; message?: string };
} {
  return event.event === 'sidecar_status';
}

export function isFrameReady(event: IpcEvent): event is IpcEvent & {
  data: { frameId: string; timestamp: string; width: number; height: number };
} {
  return event.event === 'frame_ready';
}

export function isError(event: IpcEvent): event is IpcEvent & { data: { message: string; code: string } } {
  return event.event === 'error';
}
