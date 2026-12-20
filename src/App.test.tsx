import { beforeEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { invoke, isTauri } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import App from './App';

describe('App browser preview', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(isTauri).mockReturnValue(false);
  });

  it('shows controls and opens the HUD without requiring the Tauri runtime', () => {
    render(<App />);

    expect(screen.getByRole('heading', { name: 'Skydive Assistant' })).toBeVisible();
    expect(invoke).not.toHaveBeenCalled();
    expect(listen).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole('button', { name: 'Show HUD' }));

    expect(screen.getByRole('status')).toBeVisible();
    expect(invoke).not.toHaveBeenCalled();
    expect(listen).not.toHaveBeenCalled();
  });
});
