import React from 'react';
import ReactDOM from 'react-dom/client';
import { invoke } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import { Settings } from './types/ipc';
import SettingsPanel from './components/Settings';
import './components/Settings.css';

function SettingsApp() {
  const [settings, setSettings] = React.useState<Settings | null>(null);
  const [isOpen, setIsOpen] = React.useState(true);

  React.useEffect(() => {
    loadSettings();
    
    // Listen for close event
    const unlisten = listen('close-settings', () => {
      setIsOpen(false);
    });
    
    return () => {
      unlisten.then((fn) => fn());
    };
  }, []);

  const loadSettings = async () => {
    try {
      const loaded = await invoke<Settings>('get_settings');
      setSettings(loaded);
    } catch (error) {
      console.error('Failed to load settings:', error);
    }
  };

  const handleSettingsChange = async (newSettings: Settings) => {
    setSettings(newSettings);
    try {
      await invoke('update_settings', { settings: newSettings });
      await invoke('update_overlay_config', { config: newSettings.overlay });
    } catch (error) {
      console.error('Failed to save settings:', error);
    }
  };

  if (!isOpen || !settings) {
    return <div id="settings-root" />;
  }

  return (
    <SettingsPanel
      isOpen={isOpen}
      onClose={() => setIsOpen(false)}
      onSettingsChange={handleSettingsChange}
    />
  );
}

ReactDOM.createRoot(document.getElementById('settings-root') as HTMLElement).render(
  <React.StrictMode>
    <SettingsApp />
  </React.StrictMode>
);