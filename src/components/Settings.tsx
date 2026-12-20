import React, { useState, useEffect } from 'react';
import { invoke, isTauri } from '@tauri-apps/api/core';
import {
  Settings,
  OverlayConfig,
  HudDock,
  HotkeySettings,
  ProviderSettings,
  VoiceSettings,
  createDefaultSettings,
} from '../types/ipc';
import { validateOverlayConfig } from '../lib/overlayConfig';
import { enforceKillSwitchHotkey } from '../lib/killSwitch';
import './Settings.css';

interface SettingsProps {
  isOpen: boolean;
  onClose: () => void;
  onSettingsChange: (settings: Settings) => void;
}

const SettingsPanel: React.FC<SettingsProps> = ({ isOpen, onClose, onSettingsChange }) => {
  const [settings, setSettings] = useState<Settings>(() => createDefaultSettings());
  const [activeTab, setActiveTab] = useState<'general' | 'providers' | 'voice' | 'overlay' | 'hotkeys'>('general');
  const [saveStatus, setSaveStatus] = useState<'idle' | 'saving' | 'saved' | 'error'>('idle');

  // Load settings on mount
  useEffect(() => {
    if (isTauri()) {
      loadSettings();
    }
  }, []);

  const loadSettings = async () => {
    try {
      const loaded = await invoke<Settings>('get_settings');
      if (loaded) {
        setSettings({
          ...createDefaultSettings(),
          ...loaded,
          hotkeys: enforceKillSwitchHotkey(loaded.hotkeys),
        });
      }
    } catch (error) {
      console.error('Failed to load settings:', error);
    }
  };

  const handleSave = async () => {
    const safeSettings: Settings = {
      ...settings,
      hotkeys: enforceKillSwitchHotkey(settings.hotkeys),
    };
    setSaveStatus('saving');
    try {
      if (isTauri()) {
        await invoke('update_settings', { settings: safeSettings });
        await invoke('update_overlay_config', { config: safeSettings.overlay });
      }
      onSettingsChange(safeSettings);
      setSaveStatus('saved');
      setTimeout(() => setSaveStatus('idle'), 2000);
    } catch (error) {
      console.error('Failed to save settings:', error);
      setSaveStatus('error');
      setTimeout(() => setSaveStatus('idle'), 2000);
    }
  };

  const updateSetting = <K extends keyof Settings>(key: K, value: Settings[K]) => {
    setSettings(prev => ({ ...prev, [key]: value }));
  };

  const updateNestedSetting = <K extends 'providers' | 'voice' | 'overlay' | 'hotkeys'>(
    parent: K,
    key: keyof Settings[K],
    value: Settings[K][keyof Settings[K]],
  ) => {
    setSettings((prev) => ({
      ...prev,
      [parent]: { ...prev[parent], [key]: value },
    }));
  };

  if (!isOpen) return null;

  return (
    <div className="settings-overlay" onClick={onClose}>
      <div className="settings-window" onClick={e => e.stopPropagation()}>
        <header className="settings-header">
          <h1>Skydive Assistant Settings</h1>
          <button className="close-btn" onClick={onClose} aria-label="Close settings">×</button>
        </header>

        <nav className="settings-tabs" role="tablist">
          <button 
            role="tab" 
            aria-selected={activeTab === 'general'}
            onClick={() => setActiveTab('general')}
            className={activeTab === 'general' ? 'active' : ''}
          >General</button>
          <button 
            role="tab" 
            aria-selected={activeTab === 'providers'}
            onClick={() => setActiveTab('providers')}
            className={activeTab === 'providers' ? 'active' : ''}
          >Providers</button>
          <button 
            role="tab" 
            aria-selected={activeTab === 'voice'}
            onClick={() => setActiveTab('voice')}
            className={activeTab === 'voice' ? 'active' : ''}
          >Voice</button>
          <button 
            role="tab" 
            aria-selected={activeTab === 'overlay'}
            onClick={() => setActiveTab('overlay')}
            className={activeTab === 'overlay' ? 'active' : ''}
          >Overlay</button>
          <button 
            role="tab" 
            aria-selected={activeTab === 'hotkeys'}
            onClick={() => setActiveTab('hotkeys')}
            className={activeTab === 'hotkeys' ? 'active' : ''}
          >Hotkeys</button>
        </nav>

        <div className="settings-content" role="tabpanel">
          {activeTab === 'general' && (
            <GeneralSettings 
              settings={settings} 
              onChange={(key, value) => updateSetting(key, value)} 
            />
          )}
          {activeTab === 'providers' && (
            <ProviderSettingsPanel 
              providers={settings.providers} 
              onChange={(key, value) => updateNestedSetting('providers', key, value)} 
            />
          )}
          {activeTab === 'voice' && (
            <VoiceSettingsPanel 
              voice={settings.voice} 
              onChange={(key, value) => updateNestedSetting('voice', key, value)} 
            />
          )}
          {activeTab === 'overlay' && (
            <OverlaySettingsPanel 
              overlay={settings.overlay} 
              onChange={(key, value) => updateNestedSetting('overlay', key, value)} 
            />
          )}
          {activeTab === 'hotkeys' && (
            <HotkeySettingsPanel 
              hotkeys={settings.hotkeys} 
              onChange={(key, value) => updateNestedSetting('hotkeys', key, value)} 
            />
          )}
        </div>

        <footer className="settings-footer">
          <div className="save-status">
            {saveStatus === 'saving' && <span className="saving">Saving…</span>}
            {saveStatus === 'saved' && <span className="saved">Saved</span>}
            {saveStatus === 'error' && <span className="error">Failed to save</span>}
          </div>
          <div className="footer-actions">
            <button className="btn-secondary" onClick={onClose}>Cancel</button>
            <button className="btn-primary" onClick={handleSave} disabled={saveStatus === 'saving'}>
              {saveStatus === 'saving' ? 'Saving…' : 'Save Changes'}
            </button>
          </div>
        </footer>
      </div>
    </div>
  );
};

// General Settings Tab
const GeneralSettings: React.FC<{ 
  settings: Settings; 
  onChange: (key: keyof Settings, value: Settings[keyof Settings]) => void 
}> = ({ settings, onChange }) => (
  <div className="settings-section">
    <h2>AI Intelligence Engine</h2>
    <p className="setting-description">Choose how the assistant processes your requests</p>
    <div className="setting-group">
      <label className="radio-option">
        <input 
          type="radio" 
          name="aiEngine" 
          value="hybrid-cloud"
          checked={settings.aiEngine === 'hybrid-cloud'}
          onChange={() => onChange('aiEngine', 'hybrid-cloud')}
        />
        <span className="radio-label">
          <strong>Hybrid Edge + Cloud (Recommended)</strong>
          <small>Local VAD + UIA for speed, cloud S2S for intelligence</small>
        </span>
      </label>
      <label className="radio-option">
        <input 
          type="radio" 
          name="aiEngine" 
          value="cloud-realtime"
          checked={settings.aiEngine === 'cloud-realtime'}
          onChange={() => onChange('aiEngine', 'cloud-realtime')}
        />
        <span className="radio-label">
          <strong>Cloud Realtime Streaming</strong>
          <small>OpenAI Realtime / Gemini Live for lowest latency</small>
        </span>
      </label>
      <label className="radio-option">
        <input 
          type="radio" 
          name="aiEngine" 
          value="local-first"
          checked={settings.aiEngine === 'local-first'}
          onChange={() => onChange('aiEngine', 'local-first')}
        />
        <span className="radio-label">
          <strong>Local-Only Edge Models</strong>
          <small>faster-whisper + Kokoro, 100% on-device</small>
        </span>
      </label>
    </div>

    <h2>Desktop Automation Stack</h2>
    <p className="setting-description">Choose the underlying technology stack</p>
    <div className="setting-group">
      <label className="radio-option">
        <input 
          type="radio" 
          name="desktopStack" 
          value="tauri-python"
          checked={settings.desktopStack === 'tauri-python'}
          onChange={() => onChange('desktopStack', 'tauri-python')}
        />
        <span className="radio-label">
          <strong>Tauri v2 + Rust + Python (Recommended)</strong>
          <small>~110 MB, best Windows automation support</small>
        </span>
      </label>
      <label className="radio-option">
        <input 
          type="radio" 
          name="desktopStack" 
          value="tauri-rust"
          checked={settings.desktopStack === 'tauri-rust'}
          onChange={() => onChange('desktopStack', 'tauri-rust')}
        />
        <span className="radio-label">
          <strong>Pure Tauri + Rust</strong>
          <small>~35 MB, single binary, manual UIA</small>
        </span>
      </label>
      <label className="radio-option">
        <input 
          type="radio" 
          name="desktopStack" 
          value="electron-ts"
          checked={settings.desktopStack === 'electron-ts'}
          onChange={() => onChange('desktopStack', 'electron-ts')}
        />
        <span className="radio-label">
          <strong>Electron + TypeScript</strong>
          <small>250+ MB, unified JS/TS stack</small>
        </span>
      </label>
    </div>

    <h2>Safety Policy</h2>
    <p className="setting-description">How the assistant handles risky actions</p>
    <div className="setting-group">
      <label className="radio-option">
        <input 
          type="radio" 
          name="safetyMode" 
          value="balanced-gates"
          checked={settings.safetyMode === 'balanced-gates'}
          onChange={() => onChange('safetyMode', 'balanced-gates')}
        />
        <span className="radio-label">
          <strong>Balanced Gates (Recommended)</strong>
          <small>Auto-run safe clicks, confirm sends/deletes/forms</small>
        </span>
      </label>
      <label className="radio-option">
        <input 
          type="radio" 
          name="safetyMode" 
          value="guidance-first"
          checked={settings.safetyMode === 'guidance-first'}
          onChange={() => onChange('safetyMode', 'guidance-first')}
        />
        <span className="radio-label">
          <strong>Guidance First</strong>
          <small>Zero unasked clicks, user confirms every step</small>
        </span>
      </label>
      <label className="radio-option">
        <input 
          type="radio" 
          name="safetyMode" 
          value="fast-autopilot"
          checked={settings.safetyMode === 'fast-autopilot'}
          onChange={() => onChange('safetyMode', 'fast-autopilot')}
        />
        <span className="radio-label">
          <strong>Fast Autopilot</strong>
          <small>Kill-switch only, maximum automation</small>
        </span>
      </label>
    </div>
  </div>
);

// Provider Settings Tab
const ProviderSettingsPanel: React.FC<{ 
  providers: ProviderSettings; 
  onChange: (key: keyof ProviderSettings, value: ProviderSettings[keyof ProviderSettings]) => void 
}> = ({ providers, onChange }) => (
  <div className="settings-section">
    <h2>Cloud API Keys</h2>
    <p className="setting-description">Enter API keys for cloud AI providers (stored locally)</p>
    
    <div className="field-group">
      <label htmlFor="openai-key">OpenAI API Key</label>
      <input
        id="openai-key"
        type="password"
        value={providers.openaiApiKey || ''}
        onChange={e => onChange('openaiApiKey', e.target.value)}
        placeholder="sk-…"
        autoComplete="off"
      />
      <small>Used for GPT-Realtime and Whisper API</small>
    </div>

    <div className="field-group">
      <label htmlFor="gemini-key">Gemini API Key</label>
      <input
        id="gemini-key"
        type="password"
        value={providers.geminiApiKey || ''}
        onChange={e => onChange('geminiApiKey', e.target.value)}
        placeholder="AIza…"
        autoComplete="off"
      />
      <small>Used for Gemini Live multimodal streaming</small>
    </div>

    <h2>Local &amp; Custom Endpoints</h2>
    <p className="setting-description">Configure self-hosted or local sidecar endpoints</p>

    <div className="field-group">
      <label htmlFor="openai-base-url">OpenAI-Compatible Base URL</label>
      <input
        id="openai-base-url"
        type="url"
        value={providers.openaiBaseUrl || ''}
        onChange={e => onChange('openaiBaseUrl', e.target.value)}
        placeholder="https://api.openai.com/v1"
        autoComplete="off"
      />
      <small>Supports OpenAI cloud or local OpenAI-compatible proxies</small>
    </div>

    <div className="field-group">
      <label htmlFor="local-vlm-endpoint">Local VLM / LLM Endpoint</label>
      <input
        id="local-vlm-endpoint"
        type="url"
        value={providers.localVlmEndpoint || ''}
        onChange={e => onChange('localVlmEndpoint', e.target.value)}
        placeholder="http://127.0.0.1:8080/v1"
        autoComplete="off"
      />
      <small>Used by Local-Only and hybrid fallback vision grounding</small>
    </div>

    <div className="field-group">
      <label htmlFor="sidecar-endpoint">Python Sidecar IPC Endpoint</label>
      <input
        id="sidecar-endpoint"
        type="text"
        value={providers.sidecarEndpoint || ''}
        onChange={e => onChange('sidecarEndpoint', e.target.value)}
        placeholder="127.0.0.1:8765"
        autoComplete="off"
      />
      <small>Host:port for JSON-RPC bridge between Rust core and Python sidecar</small>
    </div>

    <h2>Model Selection</h2>
    <div className="field-group">
      <label htmlFor="openai-model">OpenAI Realtime Model</label>
      <select
        id="openai-model"
        value={providers.openaiRealtimeModel}
        onChange={e => onChange('openaiRealtimeModel', e.target.value)}
      >
        <option value="gpt-realtime">GPT-Realtime (Full)</option>
        <option value="gpt-realtime-mini">GPT-Realtime Mini</option>
      </select>
    </div>

    <div className="field-group">
      <label htmlFor="gemini-model">Gemini Live Model</label>
      <select
        id="gemini-model"
        value={providers.geminiLiveModel}
        onChange={e => onChange('geminiLiveModel', e.target.value)}
      >
        <option value="gemini-live">Gemini Live 1.5 Pro</option>
        <option value="gemini-live-flash">Gemini Live 1.5 Flash</option>
      </select>
    </div>

    <h2>Local Models</h2>
    <div className="field-group">
      <label htmlFor="whisper-model">Whisper Model (STT)</label>
      <select
        id="whisper-model"
        value={providers.localWhisperModel}
        onChange={e => onChange('localWhisperModel', e.target.value)}
      >
        <option value="faster-whisper-tiny">Tiny (fastest)</option>
        <option value="faster-whisper-base">Base (recommended)</option>
        <option value="faster-whisper-small">Small</option>
        <option value="faster-whisper-medium">Medium</option>
        <option value="faster-whisper-large-v3">Large v3 (best quality)</option>
      </select>
    </div>

    <div className="field-group">
      <label htmlFor="tts-model">TTS Model</label>
      <select
        id="tts-model"
        value={providers.localTtsModel}
        onChange={e => onChange('localTtsModel', e.target.value)}
      >
        <option value="kokoro-82m">Kokoro 82M (default)</option>
        <option value="kokoro-82m-v1.1">Kokoro 82M v1.1</option>
      </select>
    </div>
  </div>
);

// Voice Settings Tab
const VoiceSettingsPanel: React.FC<{ 
  voice: VoiceSettings; 
  onChange: (key: keyof VoiceSettings, value: VoiceSettings[keyof VoiceSettings]) => void 
}> = ({ voice, onChange }) => (
  <div className="settings-section">
    <h2>Voice Activity Detection</h2>
    <p className="setting-description">Configure Silero VAD sensitivity</p>
    
    <div className="field-group">
      <label htmlFor="vad-threshold">VAD Threshold</label>
      <input
        id="vad-threshold"
        type="range"
        min="0.1"
        max="0.9"
        step="0.05"
        value={voice.vadThreshold}
        onChange={e => onChange('vadThreshold', parseFloat(e.target.value))}
      />
      <span className="range-value">{voice.vadThreshold.toFixed(2)}</span>
      <small>Higher = less sensitive, lower = more sensitive</small>
    </div>

    <div className="field-group">
      <label htmlFor="min-speech">Min Speech Duration (ms)</label>
      <input
        id="min-speech"
        type="number"
        min="50"
        max="2000"
        step="50"
        value={voice.vadMinSpeechDurationMs}
        onChange={e => onChange('vadMinSpeechDurationMs', parseInt(e.target.value))}
      />
      <small>Minimum continuous speech to trigger</small>
    </div>

    <div className="field-group">
      <label htmlFor="min-silence">Min Silence Duration (ms)</label>
      <input
        id="min-silence"
        type="number"
        min="100"
        max="3000"
        step="50"
        value={voice.vadMinSilenceDurationMs}
        onChange={e => onChange('vadMinSilenceDurationMs', parseInt(e.target.value))}
      />
      <small>Silence required before ending turn</small>
    </div>

    <div className="field-group checkbox-group">
      <label>
        <input
          type="checkbox"
          checked={voice.bargeInEnabled}
          onChange={e => onChange('bargeInEnabled', e.target.checked)}
        />
        <span>Enable Voice Barge-in</span>
      </label>
      <small>Interrupt assistant mid-speech with new voice command</small>
    </div>

    <h2>Audio Format</h2>
    <div className="field-group">
      <label htmlFor="sample-rate">Sample Rate</label>
      <select
        id="sample-rate"
        value={voice.sampleRate}
        onChange={e => onChange('sampleRate', parseInt(e.target.value))}
      >
        <option value="16000">16 kHz (recommended for VAD)</option>
        <option value="24000">24 kHz</option>
        <option value="48000">48 kHz</option>
      </select>
    </div>

    <div className="field-group">
      <label htmlFor="channels">Channels</label>
      <select
        id="channels"
        value={voice.channels}
        onChange={e => onChange('channels', parseInt(e.target.value))}
      >
        <option value="1">Mono</option>
        <option value="2">Stereo</option>
      </select>
    </div>
  </div>
);

// Overlay Settings Tab
const OverlaySettingsPanel: React.FC<{ 
  overlay: OverlayConfig; 
  onChange: (key: keyof OverlayConfig, value: OverlayConfig[keyof OverlayConfig]) => void 
}> = ({ overlay, onChange }) => {
  const validation = validateOverlayConfig(overlay);
  return (
  <div className="settings-section">
    <h2>HUD Appearance</h2>
    <p className="setting-description">Configure the floating HUD overlay</p>
    {!validation.valid && (
      <div className="hotkey-notice" role="alert">
        {validation.errors.map((err) => (
          <div key={err}>{err}</div>
        ))}
      </div>
    )}
    
    <div className="field-group">
      <label htmlFor="dock">HUD Layout</label>
      <select
        id="dock"
        value={overlay.dock}
        onChange={e => onChange('dock', e.target.value as HudDock)}
      >
        <option value="pill">Floating Pill (top center)</option>
        <option value="rail">Side Rail (right side)</option>
      </select>
    </div>

    <div className="field-group checkbox-group">
      <label>
        <input
          type="checkbox"
          checked={overlay.enabled}
          onChange={e => onChange('enabled', e.target.checked)}
        />
        <span>Enable Overlay</span>
      </label>
    </div>

    <div className="field-group checkbox-group">
      <label>
        <input
          type="checkbox"
          checked={overlay.contentProtected}
          onChange={e => onChange('contentProtected', e.target.checked)}
        />
        <span>Content Protected (WDA_EXCLUDEFROMCAPTURE)</span>
      </label>
      <small>Hides HUD from screen capture - required for vision</small>
    </div>

    <div className="field-group checkbox-group">
      <label>
        <input
          type="checkbox"
          checked={overlay.transparent}
          onChange={e => onChange('transparent', e.target.checked)}
        />
        <span>Transparent Background</span>
      </label>
    </div>

    <div className="field-group checkbox-group">
      <label>
        <input
          type="checkbox"
          checked={overlay.alwaysOnTop}
          onChange={e => onChange('alwaysOnTop', e.target.checked)}
        />
        <span>Always on Top</span>
      </label>
    </div>

    <div className="field-group checkbox-group">
      <label>
        <input
          type="checkbox"
          checked={overlay.ignoreCursorEvents}
          onChange={e => onChange('ignoreCursorEvents', e.target.checked)}
        />
        <span>Click-through (Ignore Cursor Events)</span>
      </label>
      <small>Allows clicks to pass through to windows behind HUD</small>
    </div>
  </div>
  );
};

// Hotkey Settings Tab
const HotkeySettingsPanel: React.FC<{ 
  hotkeys: HotkeySettings; 
  onChange: (key: keyof HotkeySettings, value: HotkeySettings[keyof HotkeySettings]) => void 
}> = ({ hotkeys, onChange }) => (
  <div className="settings-section">
    <h2>Global Hotkeys</h2>
    <p className="setting-description">Configure keyboard shortcuts (require restart to apply)</p>
    
    <div className="field-group">
      <label htmlFor="hk-invoke">Invoke HUD</label>
      <input
        id="hk-invoke"
        type="text"
        value={hotkeys.invoke}
        onChange={e => onChange('invoke', e.target.value)}
        placeholder="Ctrl+Space"
        readOnly
      />
      <small>Default: Ctrl+Space</small>
    </div>

    <div className="field-group">
      <label htmlFor="hk-kill">Kill Switch</label>
      <input
        id="hk-kill"
        type="text"
        value={hotkeys.killSwitch}
        onChange={e => onChange('killSwitch', e.target.value)}
        placeholder="Esc x2"
        readOnly
      />
      <small>Default: Esc x2 (double tap)</small>
    </div>

    <div className="field-group">
      <label htmlFor="hk-toggle">Toggle Overlay</label>
      <input
        id="hk-toggle"
        type="text"
        value={hotkeys.toggleOverlay}
        onChange={e => onChange('toggleOverlay', e.target.value)}
        placeholder="Ctrl+Shift+O"
      />
    </div>

    <div className="field-group">
      <label htmlFor="hk-mode">Toggle Mode</label>
      <input
        id="hk-mode"
        type="text"
        value={hotkeys.toggleMode}
        onChange={e => onChange('toggleMode', e.target.value)}
        placeholder="Ctrl+Shift+M"
      />
    </div>

    <div className="hotkey-notice">
      <strong>Note:</strong> Hotkey changes require restarting the application to take effect.
      The kill switch (Esc x2) is hardcoded for safety and cannot be changed.
    </div>
  </div>
);

export default SettingsPanel;