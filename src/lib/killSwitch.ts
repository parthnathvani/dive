import type { HotkeySettings } from '../types/ipc';

export const KILL_SWITCH_HOTKEY = 'Esc x2';
export const DEFAULT_KILL_SWITCH_WINDOW_MS = 500;

export type KillSwitchPhase = 'idle' | 'armed' | 'triggered';

export interface KillSwitchState {
  phase: KillSwitchPhase;
  lastPressMs: number | null;
  triggerCount: number;
}

export interface KillSwitchTransition {
  state: KillSwitchState;
  triggered: boolean;
}

/**
 * Create the initial kill-switch state.
 */
export function createKillSwitchState(): KillSwitchState {
  return {
    phase: 'idle',
    lastPressMs: null,
    triggerCount: 0,
  };
}

/**
 * Advance the Esc x2 kill-switch state machine for an Escape key press at timestampMs.
 * Triggers when two Escape presses occur strictly within windowMs (default 500 ms).
 */
export function handleEscapePress(
  state: KillSwitchState,
  timestampMs: number,
  windowMs: number = DEFAULT_KILL_SWITCH_WINDOW_MS,
): KillSwitchTransition {
  if (
    state.phase === 'armed' &&
    state.lastPressMs !== null &&
    timestampMs >= state.lastPressMs &&
    timestampMs - state.lastPressMs < windowMs
  ) {
    return {
      state: {
        phase: 'triggered',
        lastPressMs: null,
        triggerCount: state.triggerCount + 1,
      },
      triggered: true,
    };
  }

  return {
    state: {
      phase: 'armed',
      lastPressMs: timestampMs,
      triggerCount: state.triggerCount,
    },
    triggered: false,
  };
}

/**
 * Reset a triggered or armed kill-switch back to idle while preserving triggerCount.
 */
export function resetKillSwitch(state: KillSwitchState): KillSwitchState {
  return {
    phase: 'idle',
    lastPressMs: null,
    triggerCount: state.triggerCount,
  };
}

/**
 * Enforce that the hardware kill-switch hotkey stays locked to "Esc x2".
 */
export function enforceKillSwitchHotkey(hotkeys: HotkeySettings): HotkeySettings {
  if (hotkeys.killSwitch === KILL_SWITCH_HOTKEY) {
    return hotkeys;
  }
  return {
    ...hotkeys,
    killSwitch: KILL_SWITCH_HOTKEY,
  };
}
