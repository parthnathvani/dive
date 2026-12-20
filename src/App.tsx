import React, { useState, useEffect, useCallback, useRef } from 'react';
import { invoke, isTauri } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import {
  createKillSwitchState,
  handleEscapePress,
  resetKillSwitch,
} from './lib/killSwitch';
import { 
  HudDock, 
  AssistantMode, 
  Settings, 
  OverlayConfig,
  IpcEvent,
  isHudVisibilityChanged,
  isHudDockChanged,
  isHotkeyPressed,
  isKillSwitchTriggered,
  isModeChanged,
} from './types/ipc';
import HUD from './components/HUD';
import './components/HUD.css';
import SettingsPanel from './components/Settings';
import './components/Settings.css';
import './App.css';

function App() {
  const isNativeApp = isTauri();
  const [hudVisible, setHudVisible] = useState(false);
  const [hudDock, setHudDock] = useState<HudDock>('pill');
  const [assistantMode, setAssistantMode] = useState<AssistantMode>('overview');
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [settings, setSettings] = useState<Settings | null>(null);
  const [overlayConfig, setOverlayConfig] = useState<OverlayConfig | null>(null);
  const [sidecarStatus, setSidecarStatus] = useState<'disconnected' | 'connecting' | 'ready' | 'error'>('disconnected');

  const killSwitchRef = useRef(createKillSwitchState());

  // Load initial settings
  useEffect(() => {
    if (!isNativeApp) return;

    loadSettings();
    loadOverlayConfig();
    return setupEventListeners();
  }, [isNativeApp]);

  const loadSettings = async () => {
    try {
      const loaded = await invoke<Settings>('get_settings');
      setSettings(loaded);
      if (loaded.overlay.dock) {
        setHudDock(loaded.overlay.dock);
      }
    } catch (error) {
      console.error('Failed to load settings:', error);
    }
  };

  const loadOverlayConfig = async () => {
    try {
      const config = await invoke<OverlayConfig>('get_overlay_config');
      setOverlayConfig(config);
    } catch (error) {
      console.error('Failed to load overlay config:', error);
    }
  };

  const setupEventListeners = () => {
    // Listen for IPC events from Rust core
    const unlisten = listen<IpcEvent>('ipc-event', (event) => {
      const payload = event.payload;
      
      if (isHudVisibilityChanged(payload)) {
        setHudVisible(payload.data.visible);
      } else if (isHudDockChanged(payload)) {
        setHudDock(payload.data.dock);
      } else if (isHotkeyPressed(payload)) {
        if (payload.data.hotkey === 'Ctrl+Space') {
          toggleHud();
        }
      } else if (isKillSwitchTriggered(payload)) {
        handleKillSwitch();
      } else if (isModeChanged(payload)) {
        setAssistantMode(payload.data.mode);
      }
    });

    // Listen for sidecar status
    const unlistenSidecar = listen<{ status: string; message?: string }>('sidecar-status', (event) => {
      setSidecarStatus(event.payload.status as 'disconnected' | 'connecting' | 'ready' | 'error');
    });

    return () => {
      unlisten.then(fn => fn());
      unlistenSidecar.then(fn => fn());
    };
  };

  const toggleHud = useCallback(async () => {
    const newVisible = !hudVisible;
    setHudVisible(newVisible);
    if (!isNativeApp) return;

    try {
      if (newVisible) {
        await invoke('show_hud', { dock: hudDock });
      } else {
        await invoke('hide_hud');
      }
    } catch (error) {
      console.error('Failed to toggle HUD:', error);
      setHudVisible(hudVisible); // Revert on error
    }
  }, [hudVisible, hudDock, isNativeApp]);

  const handleDockChange = useCallback(async (dock: HudDock) => {
    setHudDock(dock);
    if (!isNativeApp) {
      if (settings) {
        setSettings(prev => prev ? { ...prev, overlay: { ...prev.overlay, dock } } : null);
      }
      return;
    }

    try {
      await invoke('set_hud_dock', { dock });
      if (settings) {
        setSettings(prev => prev ? { ...prev, overlay: { ...prev.overlay, dock } } : null);
      }
    } catch (error) {
      console.error('Failed to change dock:', error);
    }
  }, [isNativeApp, settings]);

  const handleModeChange = useCallback((mode: AssistantMode) => {
    setAssistantMode(mode);
  }, []);

  const handleKillSwitch = useCallback(async () => {
    if (!isNativeApp) {
      setHudVisible(false);
      setAssistantMode('overview');
      return;
    }

    try {
      await invoke('trigger_kill_switch');
      setHudVisible(false);
      setAssistantMode('overview');
    } catch (error) {
      console.error('Failed to trigger kill switch:', error);
    }
  }, [isNativeApp]);

  const handleSettingsChange = useCallback((newSettings: Settings) => {
    setSettings(newSettings);
    if (newSettings.overlay.dock !== hudDock) {
      setHudDock(newSettings.overlay.dock);
    }
  }, [hudDock]);

  // Global hotkey listener for Ctrl+Space (fallback)
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.ctrlKey && e.code === 'Space') {
        e.preventDefault();
        toggleHud();
      }
      
      // Settings: Ctrl+,
      if (e.ctrlKey && e.code === 'Comma') {
        e.preventDefault();
        setSettingsOpen(true);
      }
      
      // Esc x2 kill switch, or single Esc to close settings when open
      if (e.key === 'Escape') {
        const transition = handleEscapePress(killSwitchRef.current, Date.now());
        killSwitchRef.current = transition.state;
        if (transition.triggered) {
          killSwitchRef.current = resetKillSwitch(killSwitchRef.current);
          setSettingsOpen(false);
          void handleKillSwitch();
          return;
        }
        if (settingsOpen) {
          setSettingsOpen(false);
        }
      }
    };

    document.addEventListener('keydown', handleKeyDown);
    return () => document.removeEventListener('keydown', handleKeyDown);
  }, [toggleHud, settingsOpen]);

  return (
    <div className="skydive-app">
      {/* Main window content (hidden in production, shown for debugging) */}
      <main className="main-content" hidden={isNativeApp}>
        <div className="container">
          <header>
            <h1>Skydive Assistant</h1>
            <div className="status-indicators">
              <span className={`status-dot ${sidecarStatus === 'ready' ? 'connected' : ''}`} />
              <span className="status-text">
                {sidecarStatus === 'ready' ? 'Sidecar Connected' : 
                 sidecarStatus === 'connecting' ? 'Connecting…' : 
                 sidecarStatus === 'error' ? 'Connection Error' : 'Disconnected'}
              </span>
            </div>
          </header>

          <section className="controls">
            <h2>Controls</h2>
            <div className="button-group">
              <button onClick={toggleHud} className="btn-primary">
                {hudVisible ? 'Hide HUD' : 'Show HUD'}
              </button>
              <button onClick={() => handleDockChange(hudDock === 'pill' ? 'rail' : 'pill')} className="btn-secondary">
                Switch to {hudDock === 'pill' ? 'Rail' : 'Pill'}
              </button>
              <button onClick={() => setSettingsOpen(true)} className="btn-secondary">
                Settings
              </button>
              <button onClick={handleKillSwitch} className="btn-danger">
                Kill Switch (Esc×2)
              </button>
            </div>
          </section>

          <section className="mode-selector">
            <h2>Assistant Mode</h2>
            <div className="mode-buttons">
              {(['overview', 'action', 'guidance', 'voice', 'confirm'] as AssistantMode[]).map(mode => (
                <button
                  key={mode}
                  onClick={() => setAssistantMode(mode)}
                  className={`mode-btn ${assistantMode === mode ? 'active' : ''}`}
                >
                  {mode.charAt(0).toUpperCase() + mode.slice(1)}
                </button>
              ))}
            </div>
          </section>

          <section className="info">
            <h2>Global Hotkeys</h2>
            <ul>
              <li><kbd>Ctrl+Space</kbd> - Toggle HUD</li>
              <li><kbd>Esc</kbd> ×2 - Kill Switch</li>
              <li><kbd>Ctrl+Shift+O</kbd> - Toggle Overlay</li>
              <li><kbd>Ctrl+Shift+M</kbd> - Toggle Mode</li>
              <li><kbd>Ctrl+,</kbd> - Open Settings</li>
            </ul>
          </section>

          {settings && (
            <section className="current-settings">
              <h2>Current Configuration</h2>
              <div className="settings-grid">
                <div><strong>AI Engine:</strong> {settings.aiEngine}</div>
                <div><strong>Stack:</strong> {settings.desktopStack}</div>
                <div><strong>Safety:</strong> {settings.safetyMode}</div>
                <div><strong>HUD Dock:</strong> {settings.overlay.dock}</div>
                <div><strong>Content Protected:</strong> {settings.overlay.contentProtected ? 'Yes' : 'No'}</div>
                <div><strong>Click-through:</strong> {settings.overlay.ignoreCursorEvents ? 'Yes' : 'No'}</div>
              </div>
            </section>
          )}
        </div>
      </main>

      {/* HUD Overlay */}
      <HUD
        visible={hudVisible}
        dock={hudDock}
        mode={assistantMode}
        onClose={() => setHudVisible(false)}
        onDockChange={handleDockChange}
        onModeChange={handleModeChange}
      />

      {/* Settings Panel */}
      <SettingsPanel
        isOpen={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        onSettingsChange={handleSettingsChange}
      />
    </div>
  );
}

export default App;