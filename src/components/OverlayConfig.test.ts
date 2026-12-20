import { describe, it, expect } from 'vitest';
import { createDefaultOverlayConfig } from '../types/ipc';
import {
  validateOverlayConfig,
  buildOverlayWindowSpec,
  getDefaultOverlayBounds,
} from '../lib/overlayConfig';

describe('Overlay Configuration', () => {
  describe('Defaults and WDA_EXCLUDEFROMCAPTURE', () => {
    it('enables contentProtected, transparent, alwaysOnTop, and ignoreCursorEvents by default', () => {
      const config = createDefaultOverlayConfig();
      expect(config.enabled).toBe(true);
      expect(config.contentProtected).toBe(true);
      expect(config.transparent).toBe(true);
      expect(config.alwaysOnTop).toBe(true);
      expect(config.ignoreCursorEvents).toBe(true);
      expect(config.dock).toBe('pill');
    });

    it('supports creating rail layout defaults', () => {
      const config = createDefaultOverlayConfig('rail');
      expect(config.dock).toBe('rail');
      expect(config.contentProtected).toBe(true);
      expect(config.ignoreCursorEvents).toBe(true);
    });
  });

  describe('validateOverlayConfig', () => {
    it('accepts a valid default overlay configuration', () => {
      const result = validateOverlayConfig(createDefaultOverlayConfig('pill'));
      expect(result.valid).toBe(true);
      expect(result.errors).toEqual([]);
      expect(result.warnings).toEqual([]);
    });

    it('rejects configuration when contentProtected (WDA_EXCLUDEFROMCAPTURE) is disabled', () => {
      const result = validateOverlayConfig({
        ...createDefaultOverlayConfig(),
        contentProtected: false,
      });
      expect(result.valid).toBe(false);
      expect(result.errors.some((e) => e.includes('WDA_EXCLUDEFROMCAPTURE'))).toBe(true);
    });

    it('rejects configuration when ignoreCursorEvents (click-through) is disabled', () => {
      const result = validateOverlayConfig({
        ...createDefaultOverlayConfig(),
        ignoreCursorEvents: false,
      });
      expect(result.valid).toBe(false);
      expect(result.errors.some((e) => e.includes('click-through'))).toBe(true);
    });

    it('rejects non-positive overlay bounds', () => {
      const result = validateOverlayConfig({
        ...createDefaultOverlayConfig(),
        bounds: { x: 0, y: 0, width: 0, height: 80 },
      });
      expect(result.valid).toBe(false);
      expect(result.errors.some((e) => e.includes('positive'))).toBe(true);
    });

    it('warns when transparent or alwaysOnTop is disabled', () => {
      const result = validateOverlayConfig({
        ...createDefaultOverlayConfig(),
        transparent: false,
        alwaysOnTop: false,
      });
      expect(result.valid).toBe(true);
      expect(result.warnings).toHaveLength(2);
    });
  });

  describe('buildOverlayWindowSpec', () => {
    it('builds floating pill window spec with WDA_EXCLUDEFROMCAPTURE and click-through', () => {
      const spec = buildOverlayWindowSpec(createDefaultOverlayConfig('pill'));
      expect(spec.label).toBe('hud');
      expect(spec.decorations).toBe(false);
      expect(spec.skipTaskbar).toBe(true);
      expect(spec.contentProtected).toBe(true);
      expect(spec.ignoreCursorEvents).toBe(true);
      expect(spec.dock).toBe('pill');
      expect(spec.bounds).toEqual(getDefaultOverlayBounds('pill'));
      expect(spec.bounds.width).toBeGreaterThan(spec.bounds.height);
    });

    it('builds vertical side rail window spec when dock is rail', () => {
      const spec = buildOverlayWindowSpec(createDefaultOverlayConfig('rail'));
      expect(spec.dock).toBe('rail');
      expect(spec.bounds).toEqual(getDefaultOverlayBounds('rail'));
      expect(spec.bounds.height).toBeGreaterThan(spec.bounds.width);
    });

    it('preserves custom bounds when provided', () => {
      const customBounds = { x: 40, y: 24, width: 520, height: 72 };
      const spec = buildOverlayWindowSpec({
        ...createDefaultOverlayConfig('pill'),
        bounds: customBounds,
      });
      expect(spec.bounds).toEqual(customBounds);
    });
  });
});
