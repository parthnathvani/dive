import { describe, it, expect } from 'vitest';
import {
  HudDock,
  AssistantMode,
  AiEngine,
  DesktopStack,
  SafetyMode,
  IPC_METHODS,
  createDefaultOverlayConfig,
  createDefaultProviderSettings,
  createDefaultSettings,
  createJsonRpcRequest,
  createJsonRpcResponse,
  isJsonRpcRequest,
  isJsonRpcResponse,
  isIpcEvent,
  IpcEvent,
  isHudVisibilityChanged,
  isHudDockChanged,
  isHotkeyPressed,
  isKillSwitchTriggered,
  isVoiceActivity,
  isVoiceBargeIn,
  isVoiceTelemetry,
  isVoiceTranscript,
  isOverlayConfigUpdated,
  isSettingsChanged,
  isModeChanged,
  isCursorPosition,
  isAutomationAction,
  isSafetyGateTriggered,
  isSafetyGateDecision,
  isAgentStatusChanged,
  isAgentPlanStep,
  isGuidanceAnnotation,
  isTrayEvent,
  isSidecarStatus,
  isFrameReady,
  isError,
} from './ipc';

describe('IPC Type Definitions and Builders', () => {
  it('supports all dock, mode, engine, stack, and safety enums', () => {
    const docks: HudDock[] = ['pill', 'rail'];
    const modes: AssistantMode[] = ['action', 'guidance', 'voice', 'confirm', 'overview'];
    const engines: AiEngine[] = ['hybrid-cloud', 'cloud-realtime', 'local-first'];
    const stacks: DesktopStack[] = ['tauri-python', 'tauri-rust', 'electron-ts'];
    const safety: SafetyMode[] = ['balanced-gates', 'guidance-first', 'fast-autopilot'];

    expect(docks).toHaveLength(2);
    expect(modes).toHaveLength(5);
    expect(engines).toHaveLength(3);
    expect(stacks).toHaveLength(3);
    expect(safety).toHaveLength(3);
  });

  it('builds default overlay config with WDA_EXCLUDEFROMCAPTURE and click-through', () => {
    const config = createDefaultOverlayConfig();
    expect(config.contentProtected).toBe(true);
    expect(config.ignoreCursorEvents).toBe(true);
    expect(config.transparent).toBe(true);
    expect(config.alwaysOnTop).toBe(true);
    expect(config.dock).toBe('pill');
  });

  it('builds default provider settings including local and sidecar endpoints', () => {
    const providers = createDefaultProviderSettings();
    expect(providers.openaiBaseUrl).toBe('https://api.openai.com/v1');
    expect(providers.localVlmEndpoint).toBe('http://127.0.0.1:8080/v1');
    expect(providers.sidecarEndpoint).toBe('127.0.0.1:8765');
    expect(providers.localWhisperModel).toBe('faster-whisper-base');
    expect(providers.localTtsModel).toBe('kokoro-82m');
  });

  it('builds default settings matching approved SKA-3 defaults', () => {
    const settings = createDefaultSettings();
    expect(settings.aiEngine).toBe('hybrid-cloud');
    expect(settings.desktopStack).toBe('tauri-python');
    expect(settings.safetyMode).toBe('balanced-gates');
    expect(settings.hotkeys.invoke).toBe('Ctrl+Space');
    expect(settings.hotkeys.killSwitch).toBe('Esc x2');
    expect(settings.voice.sampleRate).toBe(16000);
    expect(settings.voice.bargeInEnabled).toBe(true);
  });

  it('defines JSON-RPC methods across UI, capture/control, voice, and agent modules', () => {
    expect(IPC_METHODS.HUD_SHOW).toBe('hud.show');
    expect(IPC_METHODS.VISION_CAPTURE).toBe('vision.capture');
    expect(IPC_METHODS.VOICE_VAD_CONFIG).toBe('voice.vad_config');
    expect(IPC_METHODS.AUTOMATION_EXECUTE).toBe('automation.execute');
    expect(IPC_METHODS.AGENT_PROMPT).toBe('agent.prompt');
    expect(IPC_METHODS.AGENT_CONFIRM).toBe('agent.confirm');
    expect(IPC_METHODS.KILL_SWITCH_TRIGGER).toBe('kill_switch.trigger');
  });
});

describe('JSON-RPC Message Builders and Validators', () => {
  it('validates JSON-RPC requests and rejects malformed objects', () => {
    const req = createJsonRpcRequest(1, IPC_METHODS.HUD_SHOW, { dock: 'pill' });
    expect(isJsonRpcRequest(req)).toBe(true);
    expect(isJsonRpcRequest({ jsonrpc: '1.0', id: 1, method: 'hud.show' })).toBe(false);
    expect(isJsonRpcRequest({ jsonrpc: '2.0', id: 1, method: '' })).toBe(false);
    expect(isJsonRpcRequest(null)).toBe(false);
  });

  it('validates JSON-RPC success and error responses', () => {
    const ok = createJsonRpcResponse(1, { success: true });
    const err = createJsonRpcResponse(1, undefined, { code: -32601, message: 'Method not found' });
    expect(isJsonRpcResponse(ok)).toBe(true);
    expect(isJsonRpcResponse(err)).toBe(true);
    expect(isJsonRpcResponse({ jsonrpc: '2.0', id: 1 })).toBe(false);
  });

  it('validates IpcEvent envelopes', () => {
    expect(isIpcEvent({ event: 'kill_switch_triggered', data: {} })).toBe(true);
    expect(isIpcEvent({ event: '', data: {} })).toBe(false);
    expect(isIpcEvent({ event: 'kill_switch_triggered' })).toBe(false);
  });
});

describe('IPC Event Type Guards', () => {
  const createEvent = (event: string, data: Record<string, unknown>): IpcEvent => ({
    event,
    data,
  });

  it('matches UI events', () => {
    const vis = createEvent('hud_visibility_changed', { visible: true });
    expect(isHudVisibilityChanged(vis)).toBe(true);
    expect(isHudDockChanged(vis)).toBe(false);

    const dock = createEvent('hud_dock_changed', { dock: 'rail' });
    expect(isHudDockChanged(dock)).toBe(true);

    const hk = createEvent('hotkey_pressed', { hotkey: 'Ctrl+Space' });
    expect(isHotkeyPressed(hk)).toBe(true);

    const ks = createEvent('kill_switch_triggered', {});
    expect(isKillSwitchTriggered(ks)).toBe(true);

    const overlay = createEvent('overlay_config_updated', { config: createDefaultOverlayConfig() });
    expect(isOverlayConfigUpdated(overlay)).toBe(true);

    const settingsEvt = createEvent('settings_changed', { settings: createDefaultSettings() });
    expect(isSettingsChanged(settingsEvt)).toBe(true);

    const mode = createEvent('mode_changed', { mode: 'guidance' });
    expect(isModeChanged(mode)).toBe(true);

    const tray = createEvent('tray_event', { event: 'menu_item_click', menuId: 'settings' });
    expect(isTrayEvent(tray)).toBe(true);
  });

  it('matches voice events', () => {
    const vad = createEvent('voice_activity', { active: true, confidence: 0.91 });
    expect(isVoiceActivity(vad)).toBe(true);

    const barge = createEvent('voice_barge_in', {
      transcript: 'Wait, save PDF first',
      turnId: 'turn-1',
      latencyMs: 0.4,
    });
    expect(isVoiceBargeIn(barge)).toBe(true);

    const telemetry = createEvent('voice_telemetry', {
      rms: 0.25,
      peak: 0.6,
      bands: [0.2, 0.5, 0.4, 0.1],
      vadConfidence: 0.91,
      speechActive: true,
      adapter: 'gemini-live',
    });
    expect(isVoiceTelemetry(telemetry)).toBe(true);

    const tx = createEvent('voice_transcript', {
      text: 'Export Q4',
      isFinal: false,
      source: 'user',
      adapter: 'gemini-live',
    });
    expect(isVoiceTranscript(tx)).toBe(true);
  });

  it('matches capture and control events', () => {
    const frame = createEvent('frame_ready', {
      frameId: 'frame-1',
      timestamp: '2026-12-20T03:00:00Z',
      width: 1920,
      height: 1080,
    });
    expect(isFrameReady(frame)).toBe(true);

    const cursor = createEvent('cursor_position', { x: 420, y: 210 });
    expect(isCursorPosition(cursor)).toBe(true);

    const action = createEvent('automation_action', {
      action: 'click',
      target: 'Export CSV',
      result: { success: true, durationMs: 9 },
    });
    expect(isAutomationAction(action)).toBe(true);
  });

  it('matches agent and safety gate events', () => {
    const status = createEvent('agent_status_changed', {
      state: 'acting',
      summary: 'Clicking Export CSV',
    });
    expect(isAgentStatusChanged(status)).toBe(true);

    const planStep = createEvent('agent_plan_step', {
      stepIndex: 1,
      totalSteps: 3,
      label: '2. Click Export CSV',
      status: 'active',
    });
    expect(isAgentPlanStep(planStep)).toBe(true);

    const guide = createEvent('guidance_annotation', {
      step: 2,
      label: 'Click Send Mail',
      bounds: { x: 800, y: 120, width: 96, height: 32 },
    });
    expect(isGuidanceAnnotation(guide)).toBe(true);

    const gate = createEvent('safety_gate_triggered', {
      action: 'send_email',
      requiresConfirmation: true,
      requestId: 'gate-42',
    });
    expect(isSafetyGateTriggered(gate)).toBe(true);

    const decision = createEvent('safety_gate_decision', {
      requestId: 'gate-42',
      action: 'send_email',
      approved: true,
    });
    expect(isSafetyGateDecision(decision)).toBe(true);
  });

  it('matches sidecar status and error events', () => {
    expect(isSidecarStatus(createEvent('sidecar_status', { status: 'ready' }))).toBe(true);
    expect(isError(createEvent('error', { message: 'Failed', code: 'ERR_IPC' }))).toBe(true);
  });
});
