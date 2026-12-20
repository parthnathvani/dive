import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent, act } from '@testing-library/react';
import { invoke, isTauri } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import { HudDock, AssistantMode, IpcEvent } from '../types/ipc';
import HUD from './HUD';

describe('HUD Component', () => {
  const defaultProps = {
    visible: true,
    dock: 'pill' as HudDock,
    mode: 'overview' as AssistantMode,
    onClose: vi.fn(),
    onDockChange: vi.fn(),
    onModeChange: vi.fn(),
  };

  let eventCallback: ((event: { payload: IpcEvent }) => void) | null = null;

  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(isTauri).mockReturnValue(true);
    vi.useFakeTimers();
    eventCallback = null;
    vi.mocked(listen).mockImplementation(async (_name, cb) => {
      eventCallback = cb as (event: { payload: IpcEvent }) => void;
      return () => {};
    });
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  describe('Rendering', () => {
    it('should not render when visible is false', () => {
      render(<HUD {...defaultProps} visible={false} />);
      expect(screen.queryByText('Ready')).not.toBeInTheDocument();
      expect(screen.queryByRole('status')).not.toBeInTheDocument();
    });

    it('should render pill HUD when visible and dock is pill', () => {
      render(<HUD {...defaultProps} />);
      expect(screen.getByRole('status')).toBeInTheDocument();
      expect(screen.getByText('Ready')).toBeInTheDocument();
      expect(screen.getByText('Ctrl+Space')).toBeInTheDocument();
      expect(screen.getByText('Esc×2')).toBeInTheDocument();
    });

    it('should render rail HUD when dock is rail', () => {
      render(<HUD {...defaultProps} dock="rail" />);
      expect(screen.getByText('Skydive Copilot')).toBeInTheDocument();
      expect(screen.getByText('1. Read table via UIA')).toBeInTheDocument();
      expect(screen.getByText('2. Click Export CSV')).toBeInTheDocument();
      expect(screen.getByText('3. Gate email send')).toBeInTheDocument();
    });

    it('should show mode badges across all modes', () => {
      const { rerender } = render(<HUD {...defaultProps} mode="overview" />);
      expect(screen.getByText('OVERVIEW')).toBeInTheDocument();

      rerender(<HUD {...defaultProps} mode="action" />);
      expect(screen.getByText('ACTION')).toBeInTheDocument();

      rerender(<HUD {...defaultProps} mode="guidance" />);
      expect(screen.getByText('GUIDANCE')).toBeInTheDocument();

      rerender(<HUD {...defaultProps} mode="voice" />);
      expect(screen.getByText('VOICE')).toBeInTheDocument();

      rerender(<HUD {...defaultProps} mode="confirm" />);
      expect(screen.getByText('CONFIRM')).toBeInTheDocument();
    });
  });

  describe('Microphone Indicator', () => {
    it('should show inactive mic indicator by default and activate on voice_activity', () => {
      render(<HUD {...defaultProps} />);
      const hud = screen.getByRole('status');
      const micIndicator = hud.querySelector('.mic-indicator');
      expect(micIndicator).toBeInTheDocument();
      expect(micIndicator).not.toHaveClass('active');

      act(() => {
        eventCallback?.({
          payload: { event: 'voice_activity', data: { active: true, confidence: 0.92 } },
        });
      });

      expect(micIndicator).toHaveClass('active');
    });

    it('should stream audio amplitude telemetry and partial transcripts to the HUD', () => {
      render(<HUD {...defaultProps} mode="voice" />);
      const hud = screen.getByRole('status');
      const meter = hud.querySelector('.hud-voice-meter');
      expect(meter).toBeInTheDocument();

      act(() => {
        eventCallback?.({
          payload: {
            event: 'voice_telemetry',
            data: {
              rms: 0.34,
              peak: 0.72,
              bands: [0.3, 0.8, 0.6, 0.4],
              vadConfidence: 0.95,
              speechActive: true,
              adapter: 'gemini-live',
            },
          },
        });
      });

      expect(meter).toHaveClass('active');
      expect(meter).toHaveAttribute('data-rms', '0.340');
      const bars = meter?.querySelectorAll('span') ?? [];
      expect(bars).toHaveLength(4);
      expect(bars[1]).toHaveStyle({ height: '80%' });

      act(() => {
        eventCallback?.({
          payload: {
            event: 'voice_transcript',
            data: {
              text: 'Export Q4 summary',
              isFinal: false,
              source: 'user',
              adapter: 'gemini-live',
            },
          },
        });
      });

      expect(screen.getByText('Export Q4 summary')).toBeInTheDocument();
      expect(screen.getByText('Listening: "Export Q4 summary"')).toBeInTheDocument();
    });
  });

  describe('Overlay Layers and Safety Gate', () => {
    it('should not show action layer in overview mode', () => {
      render(<HUD {...defaultProps} mode="overview" />);
      expect(screen.queryByText('Action · UIA click')).not.toBeInTheDocument();
    });

    it('should show action layer in action mode', () => {
      render(<HUD {...defaultProps} mode="action" />);
      expect(screen.getByText('Action · UIA click')).toBeInTheDocument();
    });

    it('should show guidance layer in guidance mode', () => {
      render(<HUD {...defaultProps} mode="guidance" />);
      expect(screen.getByText('Guidance · Step 2: click Send Mail')).toBeInTheDocument();
    });

    it('should show confirm layer on safety_gate_triggered and submit agent.confirm on Approve', async () => {
      render(<HUD {...defaultProps} />);

      act(() => {
        eventCallback?.({
          payload: {
            event: 'safety_gate_triggered',
            data: { action: 'send_email', requiresConfirmation: true, requestId: 'gate-7' },
          },
        });
      });

      expect(screen.getByRole('alertdialog')).toBeInTheDocument();
      expect(screen.getByText('Safety gate · Confirm send_email')).toBeInTheDocument();

      await act(async () => {
        fireEvent.click(screen.getByText('Approve'));
      });

      expect(invoke).toHaveBeenCalledWith(
        'ipc_request',
        expect.objectContaining({
          request: expect.stringContaining('"method":"agent.confirm"'),
        }),
      );
      expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument();
    });
  });

  describe('Kill Switch', () => {
    it('should call onClose and invoke trigger_kill_switch on double Escape press within 500ms', () => {
      render(<HUD {...defaultProps} />);

      fireEvent.keyDown(document, { key: 'Escape' });
      fireEvent.keyDown(document, { key: 'Escape' });

      expect(invoke).toHaveBeenCalledWith('trigger_kill_switch');
      expect(defaultProps.onClose).toHaveBeenCalled();
    });

    it('should not trigger on two Escape presses over 500ms apart', () => {
      render(<HUD {...defaultProps} />);

      fireEvent.keyDown(document, { key: 'Escape' });
      vi.advanceTimersByTime(600);
      fireEvent.keyDown(document, { key: 'Escape' });

      expect(defaultProps.onClose).not.toHaveBeenCalled();
    });
  });

  describe('Hotkeys & Accessibility', () => {
    it('should display Ctrl+Space and Esc×2 shortcuts with kill-switch styling', () => {
      render(<HUD {...defaultProps} />);
      expect(screen.getByText('Ctrl+Space')).toBeInTheDocument();
      const killSwitch = screen.getByText('Esc×2');
      expect(killSwitch).toHaveClass('kill-switch');
    });

    it('should have proper ARIA attributes for pill and rail', () => {
      const { rerender } = render(<HUD {...defaultProps} />);
      const hud = screen.getByRole('status');
      expect(hud).toHaveAttribute('aria-live', 'polite');
      expect(hud).toHaveAttribute('aria-label', 'Skydive Assistant HUD');

      rerender(<HUD {...defaultProps} dock="rail" />);
      const rail = screen.getByRole('complementary');
      expect(rail).toHaveAttribute('aria-label', 'Skydive Assistant');
    });
  });
});
