import { describe, it, expect } from 'vitest';
import {
  createKillSwitchState,
  handleEscapePress,
  resetKillSwitch,
  enforceKillSwitchHotkey,
  KILL_SWITCH_HOTKEY,
  DEFAULT_KILL_SWITCH_WINDOW_MS,
} from '../lib/killSwitch';
import { createDefaultSettings, HotkeySettings } from '../types/ipc';

describe('Kill Switch (Esc x2) State Machine', () => {
  it('defaults to idle phase with zero triggers and 500ms window', () => {
    const state = createKillSwitchState();
    expect(state.phase).toBe('idle');
    expect(state.lastPressMs).toBeNull();
    expect(state.triggerCount).toBe(0);
    expect(DEFAULT_KILL_SWITCH_WINDOW_MS).toBe(500);
    expect(KILL_SWITCH_HOTKEY).toBe('Esc x2');
  });

  it('arms on first Escape press without triggering', () => {
    const initial = createKillSwitchState();
    const first = handleEscapePress(initial, 1000);
    expect(first.triggered).toBe(false);
    expect(first.state.phase).toBe('armed');
    expect(first.state.lastPressMs).toBe(1000);
    expect(first.state.triggerCount).toBe(0);
  });

  it('triggers on two Escape presses within 500ms', () => {
    const s0 = createKillSwitchState();
    const s1 = handleEscapePress(s0, 1000);
    const s2 = handleEscapePress(s1.state, 1300);

    expect(s2.triggered).toBe(true);
    expect(s2.state.phase).toBe('triggered');
    expect(s2.state.lastPressMs).toBeNull();
    expect(s2.state.triggerCount).toBe(1);
  });

  it('does not trigger when second Escape press is at or over 500ms', () => {
    const s0 = createKillSwitchState();
    const s1 = handleEscapePress(s0, 1000);
    const s2 = handleEscapePress(s1.state, 1500);

    expect(s2.triggered).toBe(false);
    expect(s2.state.phase).toBe('armed');
    expect(s2.state.lastPressMs).toBe(1500);
    expect(s2.state.triggerCount).toBe(0);
  });

  it('triggers on a rapid second pair after a slow initial pair', () => {
    const s0 = createKillSwitchState();
    const s1 = handleEscapePress(s0, 1000);
    const s2 = handleEscapePress(s1.state, 1650);
    expect(s2.triggered).toBe(false);

    const s3 = handleEscapePress(s2.state, 1900);
    expect(s3.triggered).toBe(true);
    expect(s3.state.triggerCount).toBe(1);
  });

  it('requires two fresh presses after trigger and reset', () => {
    const s0 = createKillSwitchState();
    const s1 = handleEscapePress(s0, 1000);
    const s2 = handleEscapePress(s1.state, 1200);
    expect(s2.triggered).toBe(true);

    const reset = resetKillSwitch(s2.state);
    expect(reset.phase).toBe('idle');
    expect(reset.lastPressMs).toBeNull();
    expect(reset.triggerCount).toBe(1);

    const afterReset1 = handleEscapePress(reset, 2000);
    expect(afterReset1.triggered).toBe(false);
    expect(afterReset1.state.phase).toBe('armed');

    const afterReset2 = handleEscapePress(afterReset1.state, 2250);
    expect(afterReset2.triggered).toBe(true);
    expect(afterReset2.state.triggerCount).toBe(2);
  });

  it('does not trigger on out-of-order negative timestamp delta', () => {
    const s0 = createKillSwitchState();
    const s1 = handleEscapePress(s0, 1000);
    const s2 = handleEscapePress(s1.state, 900);
    expect(s2.triggered).toBe(false);
    expect(s2.state.phase).toBe('armed');
    expect(s2.state.lastPressMs).toBe(900);
  });
});

describe('Kill Switch Hotkey Enforcement', () => {
  it('defaults to Esc x2 in Settings', () => {
    const settings = createDefaultSettings();
    expect(settings.hotkeys.invoke).toBe('Ctrl+Space');
    expect(settings.hotkeys.killSwitch).toBe('Esc x2');
  });

  it('overrides any attempted customization of killSwitch back to Esc x2', () => {
    const tampered: HotkeySettings = {
      invoke: 'Alt+Space',
      killSwitch: 'Ctrl+Q',
      toggleOverlay: 'Ctrl+Shift+O',
      toggleMode: 'Ctrl+Shift+M',
    };

    const enforced = enforceKillSwitchHotkey(tampered);
    expect(enforced.killSwitch).toBe('Esc x2');
    expect(enforced.invoke).toBe('Alt+Space');
  });
});
