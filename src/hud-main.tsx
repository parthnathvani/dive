import React from 'react';
import ReactDOM from 'react-dom/client';
import { invoke, isTauri } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import {
  HudDock,
  AssistantMode,
  IpcEvent,
  isHudVisibilityChanged,
  isHudDockChanged,
  isHotkeyPressed,
  isKillSwitchTriggered,
  isModeChanged,
} from './types/ipc';
import {
  createKillSwitchState,
  handleEscapePress,
  resetKillSwitch,
} from './lib/killSwitch';
import HUD from './components/HUD';
import './components/HUD.css';

interface HudState {
  visible: boolean;
  dock: HudDock;
  mode: AssistantMode;
}

function HudApp() {
  const [state, setState] = React.useState<HudState>({
    visible: false,
    dock: 'pill',
    mode: 'overview',
  });
  const killSwitchRef = React.useRef(createKillSwitchState());

  React.useEffect(() => {
    if (!isTauri()) {
      setState((prev) => ({ ...prev, visible: true }));
      return;
    }

    const unlisten = listen<IpcEvent>('ipc-event', (event) => {
      const payload = event.payload;

      setState((prev) => {
        const newState = { ...prev };
        let changed = false;

        if (isHudVisibilityChanged(payload)) {
          newState.visible = payload.data.visible;
          changed = true;
        } else if (isHudDockChanged(payload)) {
          newState.dock = payload.data.dock;
          changed = true;
        } else if (isHotkeyPressed(payload)) {
          if (payload.data.hotkey === 'Ctrl+Space') {
            newState.visible = !prev.visible;
            changed = true;
          }
        } else if (isKillSwitchTriggered(payload)) {
          newState.visible = false;
          newState.mode = 'overview';
          changed = true;
        } else if (isModeChanged(payload)) {
          newState.mode = payload.data.mode;
          changed = true;
        }

        return changed ? newState : prev;
      });
    });

    return () => {
      unlisten.then((fn) => fn());
    };
  }, []);

  React.useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        const transition = handleEscapePress(killSwitchRef.current, Date.now());
        killSwitchRef.current = transition.state;
        if (transition.triggered) {
          killSwitchRef.current = resetKillSwitch(killSwitchRef.current);
          if (isTauri()) {
            void invoke('trigger_kill_switch');
          }
          setState((prev) => ({ ...prev, visible: false, mode: 'overview' }));
        }
      }
    };

    if (state.visible) {
      document.addEventListener('keydown', handleKeyDown);
    } else {
      killSwitchRef.current = resetKillSwitch(killSwitchRef.current);
    }
    return () => document.removeEventListener('keydown', handleKeyDown);
  }, [state.visible]);

  if (!state.visible) {
    return <div id="hud-root" style={{ width: '100%', height: '100%' }} />;
  }

  return (
    <HUD
      visible={state.visible}
      dock={state.dock}
      mode={state.mode}
      onClose={() => setState((prev) => ({ ...prev, visible: false }))}
      onDockChange={(dock) => setState((prev) => ({ ...prev, dock }))}
      onModeChange={(mode) => setState((prev) => ({ ...prev, mode }))}
    />
  );
}

ReactDOM.createRoot(document.getElementById('hud-root') as HTMLElement).render(
  <React.StrictMode>
    <HudApp />
  </React.StrictMode>,
);
