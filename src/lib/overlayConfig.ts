import type { HudDock, OverlayBounds, OverlayConfig } from '../types/ipc';

export interface OverlayValidationResult {
  valid: boolean;
  errors: string[];
  warnings: string[];
}

export interface OverlayWindowSpec {
  label: 'hud';
  transparent: boolean;
  decorations: false;
  alwaysOnTop: boolean;
  skipTaskbar: true;
  contentProtected: boolean;
  ignoreCursorEvents: boolean;
  dock: HudDock;
  bounds: OverlayBounds;
}

const DEFAULT_PILL_BOUNDS: OverlayBounds = { x: 0, y: 16, width: 600, height: 80 };
const DEFAULT_RAIL_BOUNDS: OverlayBounds = { x: 0, y: 16, width: 220, height: 720 };

/**
 * Return default window geometry for a given HUD dock layout.
 */
export function getDefaultOverlayBounds(dock: HudDock): OverlayBounds {
  return dock === 'rail' ? { ...DEFAULT_RAIL_BOUNDS } : { ...DEFAULT_PILL_BOUNDS };
}

/**
 * Validate overlay window configuration for WDA_EXCLUDEFROMCAPTURE and click-through safety.
 */
export function validateOverlayConfig(config: OverlayConfig): OverlayValidationResult {
  const errors: string[] = [];
  const warnings: string[] = [];

  if (!config.contentProtected) {
    errors.push('contentProtected (WDA_EXCLUDEFROMCAPTURE) must be enabled to exclude HUD from screen capture.');
  }
  if (!config.ignoreCursorEvents) {
    errors.push('ignoreCursorEvents must be enabled so overlay annotations stay click-through.');
  }
  if (!config.transparent) {
    warnings.push('transparent should remain enabled for the glassmorphic HUD.');
  }
  if (!config.alwaysOnTop) {
    warnings.push('alwaysOnTop should remain enabled so guidance and safety gates stay visible.');
  }
  if (config.bounds && (config.bounds.width <= 0 || config.bounds.height <= 0)) {
    errors.push('overlay bounds width and height must be positive.');
  }

  return {
    valid: errors.length === 0,
    errors,
    warnings,
  };
}

/**
 * Build the native Tauri overlay window specification from an OverlayConfig.
 */
export function buildOverlayWindowSpec(config: OverlayConfig): OverlayWindowSpec {
  return {
    label: 'hud',
    transparent: config.transparent,
    decorations: false,
    alwaysOnTop: config.alwaysOnTop,
    skipTaskbar: true,
    contentProtected: config.contentProtected,
    ignoreCursorEvents: config.ignoreCursorEvents,
    dock: config.dock,
    bounds: config.bounds ? { ...config.bounds } : getDefaultOverlayBounds(config.dock),
  };
}
