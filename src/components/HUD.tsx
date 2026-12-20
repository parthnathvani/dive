import React, { useState, useEffect, useRef } from 'react';
import { invoke, isTauri } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import {
  HudDock,
  AssistantMode,
  AgentPlanStepStatus,
  IpcEvent,
  IPC_METHODS,
  createJsonRpcRequest,
  isHudVisibilityChanged,
  isHudDockChanged,
  isHotkeyPressed,
  isKillSwitchTriggered,
  isVoiceActivity,
  isVoiceBargeIn,
  isVoiceTelemetry,
  isVoiceTranscript,
  isModeChanged,
  isCursorPosition,
  isAutomationAction,
  isSafetyGateTriggered,
  isAgentStatusChanged,
  isAgentPlanStep,
  isGuidanceAnnotation,
} from '../types/ipc';
import {
  createKillSwitchState,
  handleEscapePress,
  resetKillSwitch,
} from '../lib/killSwitch';

interface HUDProps {
  visible: boolean;
  dock: HudDock;
  mode: AssistantMode;
  onClose: () => void;
  onDockChange: (dock: HudDock) => void;
  onModeChange: (mode: AssistantMode) => void;
}

interface RailStepItem {
  label: string;
  status: AgentPlanStepStatus;
}

interface ConfirmPromptState {
  requestId: string;
  action: string;
  target: string;
}

const DEFAULT_RAIL_STEPS: RailStepItem[] = [
  { label: '1. Read table via UIA', status: 'done' },
  { label: '2. Click Export CSV', status: 'active' },
  { label: '3. Gate email send', status: 'pending' },
];

const DEFAULT_VOICE_BANDS = [0.15, 0.25, 0.2, 0.18];

const HUD: React.FC<HUDProps> = ({
  visible,
  dock,
  mode,
  onClose,
  onModeChange,
}) => {
  const [hudText, setHudText] = useState('Ready');
  const [isListening, setIsListening] = useState(false);
  const [voiceBands, setVoiceBands] = useState<number[]>(DEFAULT_VOICE_BANDS);
  const [voiceRms, setVoiceRms] = useState(0);
  const [partialTranscript, setPartialTranscript] = useState('');
  const [transcriptIsFinal, setTranscriptIsFinal] = useState(false);
  const [bargeInText, setBargeInText] = useState('');
  const [showBargeIn, setShowBargeIn] = useState(false);
  const [guidanceStep, setGuidanceStep] = useState<string | null>(null);
  const [railSteps, setRailSteps] = useState<RailStepItem[]>(DEFAULT_RAIL_STEPS);
  const [confirmAction, setConfirmAction] = useState<ConfirmPromptState | null>(null);
  const pillRef = useRef<HTMLDivElement>(null);
  const killSwitchRef = useRef(createKillSwitchState());

  // Listen for IPC events from Rust core
  useEffect(() => {
    if (!isTauri()) return;

    const unlisten = listen<IpcEvent>('ipc-event', (event) => {
      const payload = event.payload;

      if (isHudVisibilityChanged(payload)) {
        // Visibility handled by parent
      } else if (isHudDockChanged(payload)) {
        // Dock handled by parent
      } else if (isHotkeyPressed(payload)) {
        if (payload.data.hotkey === 'Ctrl+Space') {
          // Toggle handled by parent
        }
      } else if (isKillSwitchTriggered(payload)) {
        setConfirmAction(null);
        setShowBargeIn(false);
        setPartialTranscript('');
        setVoiceRms(0);
        setVoiceBands(DEFAULT_VOICE_BANDS);
        onClose();
      } else if (isVoiceActivity(payload)) {
        setIsListening(payload.data.active);
      } else if (isVoiceTelemetry(payload)) {
        setIsListening(payload.data.speechActive);
        setVoiceRms(payload.data.rms);
        if (Array.isArray(payload.data.bands) && payload.data.bands.length > 0) {
          setVoiceBands(payload.data.bands.slice(0, 4));
        }
      } else if (isVoiceTranscript(payload)) {
        setPartialTranscript(payload.data.text);
        setTranscriptIsFinal(payload.data.isFinal);
        if (payload.data.text) {
          setHudText(payload.data.text);
        }
      } else if (isVoiceBargeIn(payload)) {
        setBargeInText(payload.data.transcript);
        setShowBargeIn(true);
        setTimeout(() => setShowBargeIn(false), 3000);
      } else if (isModeChanged(payload)) {
        onModeChange(payload.data.mode);
      } else if (isCursorPosition(payload)) {
        // AI cursor coordinates consumed by action overlay
      } else if (isAutomationAction(payload)) {
        setHudText(`Action: ${payload.data.action} on ${payload.data.target}`);
      } else if (isAgentStatusChanged(payload)) {
        if (payload.data.summary) {
          setHudText(payload.data.summary);
        }
      } else if (isAgentPlanStep(payload)) {
        const { stepIndex, label, status } = payload.data;
        setRailSteps((prev) => {
          const next = [...prev];
          next[stepIndex] = { label, status };
          return next;
        });
      } else if (isGuidanceAnnotation(payload)) {
        setGuidanceStep(`Guidance · Step ${payload.data.step}: ${payload.data.label}`);
      } else if (isSafetyGateTriggered(payload)) {
        setConfirmAction({
          requestId: payload.data.requestId ?? 'pending',
          action: payload.data.action,
          target: payload.data.requiresConfirmation ? 'Confirm required' : 'Auto-approved',
        });
      }
    });

    return () => {
      unlisten.then((fn) => fn());
    };
  }, [onClose, onModeChange]);

  // Handle kill switch (Esc x2)
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        const transition = handleEscapePress(killSwitchRef.current, Date.now());
        killSwitchRef.current = transition.state;
        if (transition.triggered) {
          killSwitchRef.current = resetKillSwitch(killSwitchRef.current);
          if (isTauri()) {
            void invoke('trigger_kill_switch');
          }
          onClose();
        }
      }
    };

    if (visible) {
      document.addEventListener('keydown', handleKeyDown);
    } else {
      killSwitchRef.current = resetKillSwitch(killSwitchRef.current);
    }
    return () => document.removeEventListener('keydown', handleKeyDown);
  }, [visible, onClose]);

  // Position the HUD based on dock mode
  useEffect(() => {
    if (pillRef.current && dock === 'pill') {
      pillRef.current.style.left = '50%';
      pillRef.current.style.transform = 'translateX(-50%)';
      pillRef.current.style.top = '16px';
    }
  }, [dock]);

  const handleConfirmDecision = async (approved: boolean) => {
    if (!confirmAction) return;
    const current = confirmAction;
    setConfirmAction(null);
    try {
      const request = createJsonRpcRequest(Date.now(), IPC_METHODS.AGENT_CONFIRM, {
        requestId: current.requestId,
        action: current.action,
        approved,
      });
      if (isTauri()) {
        await invoke('ipc_request', { request: JSON.stringify(request) });
      }
    } catch (error) {
      console.error('Failed to submit safety gate decision:', error);
    }
  };

  if (!visible) return null;

  return (
    <div className="skydive-hud-container" data-dock={dock} data-mode={mode}>
      {/* Floating Pill HUD */}
      <div
        ref={pillRef}
        className="skydive-hud-pill"
        role="status"
        aria-live="polite"
        aria-label="Skydive Assistant HUD"
      >
        <div className="hud-left">
          <span className={`mic-indicator ${isListening ? 'active' : ''}`} />
          <div
            className={`hud-voice-meter ${isListening ? 'active' : ''}`}
            aria-label="Audio amplitude meter"
            data-rms={voiceRms.toFixed(3)}
          >
            {voiceBands.map((level, idx) => (
              <span
                key={idx}
                style={{ height: `${Math.max(20, Math.min(100, Math.round(level * 100)))}%` }}
              />
            ))}
          </div>
          <span className="hud-text" data-transcript-final={transcriptIsFinal ? 'true' : 'false'}>
            {hudText}
          </span>
        </div>
        <div className="hud-center">
          <span className="mode-badge">{mode.toUpperCase()}</span>
        </div>
        <div className="hud-right">
          <kbd className="hud-shortcut">Ctrl+Space</kbd>
          <kbd className="hud-shortcut kill-switch">Esc×2</kbd>
        </div>
      </div>

      {/* Side Rail HUD (alternative layout) */}
      {dock === 'rail' && (
        <div className="skydive-hud-rail" role="complementary" aria-label="Skydive Assistant">
          <div className="rail-header">
            <span className={`mic-indicator ${isListening ? 'active' : ''}`} />
            <span className="rail-title">Skydive Copilot</span>
          </div>
          <div className="rail-content">
            {railSteps.map((step, index) => (
              <div key={`${index}-${step.label}`} className="rail-step" data-status={step.status}>
                {step.label}
              </div>
            ))}
          </div>
          <div className="rail-footer">
            <kbd>Ctrl+Space</kbd>
            <kbd className="kill-switch">Esc×2</kbd>
          </div>
        </div>
      )}

      {/* Overlay Layers - Action Mode */}
      {mode === 'action' && (
        <div className="overlay-layer action-layer" aria-label="Action mode cursor" role="img" aria-roledescription="AI cursor">
          <div className="ai-cursor" role="presentation" />
          <span className="action-tag">Action · UIA click</span>
        </div>
      )}

      {/* Overlay Layers - Guidance Mode */}
      {mode === 'guidance' && (
        <div className="overlay-layer guidance-layer" aria-label="Guidance mode">
          <div className="guide-ring" />
          <div className="guide-callout">
            {guidanceStep || 'Guidance · Step 2: click Send Mail'}
          </div>
        </div>
      )}

      {/* Overlay Layers - Voice Barge-in / Live Transcript */}
      {(showBargeIn || (mode === 'voice' && partialTranscript)) && (
        <div className="overlay-layer voice-layer" aria-label="Voice barge-in">
          <div className="voice-bars">
            {voiceBands.map((level, idx) => (
              <span
                key={idx}
                style={{ height: `${Math.max(25, Math.min(100, Math.round(level * 100)))}%` }}
              />
            ))}
          </div>
          <span>
            {showBargeIn
              ? `Barge-in: "${bargeInText}"`
              : `${transcriptIsFinal ? 'Transcript' : 'Listening'}: "${partialTranscript}"`}
          </span>
        </div>
      )}

      {/* Overlay Layers - Safety Confirmation */}
      {confirmAction && (
        <div className="overlay-layer confirm-layer" aria-label="Safety confirmation" role="alertdialog">
          <strong>Safety gate · Confirm {confirmAction.action}</strong>
          <div className="confirm-details">
            <span>Target: {confirmAction.target}</span>
            <div className="confirm-buttons">
              <button onClick={() => void handleConfirmDecision(true)} className="btn-approve">Approve</button>
              <button onClick={() => void handleConfirmDecision(false)} className="btn-cancel">Cancel</button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

export default HUD;
