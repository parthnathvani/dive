import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { invoke } from '@tauri-apps/api/core';
import { createDefaultSettings } from '../types/ipc';
import SettingsPanel from './Settings';

describe('SettingsPanel', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(invoke).mockResolvedValue(createDefaultSettings());
  });

  it('renders provider API keys and local endpoints and saves updates', async () => {
    const onSettingsChange = vi.fn();
    render(
      <SettingsPanel
        isOpen={true}
        onClose={vi.fn()}
        onSettingsChange={onSettingsChange}
      />,
    );

    fireEvent.click(screen.getByRole('tab', { name: 'Providers' }));

    const openaiKeyInput = await screen.findByLabelText('OpenAI API Key');
    const baseUrlInput = screen.getByLabelText('OpenAI-Compatible Base URL');
    const localVlmInput = screen.getByLabelText('Local VLM / LLM Endpoint');
    const sidecarInput = screen.getByLabelText('Python Sidecar IPC Endpoint');

    fireEvent.change(openaiKeyInput, { target: { value: 'sk-test-123' } });
    fireEvent.change(baseUrlInput, { target: { value: 'http://127.0.0.1:11434/v1' } });
    fireEvent.change(localVlmInput, { target: { value: 'http://127.0.0.1:9090/v1' } });
    fireEvent.change(sidecarInput, { target: { value: '127.0.0.1:8777' } });

    fireEvent.click(screen.getByRole('button', { name: 'Save Changes' }));

    await waitFor(() => {
      expect(onSettingsChange).toHaveBeenCalledWith(
        expect.objectContaining({
          providers: expect.objectContaining({
            openaiApiKey: 'sk-test-123',
            openaiBaseUrl: 'http://127.0.0.1:11434/v1',
            localVlmEndpoint: 'http://127.0.0.1:9090/v1',
            sidecarEndpoint: '127.0.0.1:8777',
          }),
        }),
      );
    });
  });

  it('shows WDA_EXCLUDEFROMCAPTURE validation warning when contentProtected is unchecked', async () => {
    render(
      <SettingsPanel
        isOpen={true}
        onClose={vi.fn()}
        onSettingsChange={vi.fn()}
      />,
    );

    fireEvent.click(screen.getByRole('tab', { name: 'Overlay' }));

    const contentProtectedCheckbox = await screen.findByLabelText(
      'Content Protected (WDA_EXCLUDEFROMCAPTURE)',
    );
    fireEvent.click(contentProtectedCheckbox);

    expect(screen.getByRole('alert')).toHaveTextContent('WDA_EXCLUDEFROMCAPTURE');
  });
});
