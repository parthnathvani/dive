/// <reference types="vite/client" />

interface TauriGlobalBridge {
  invoke?: <T = unknown>(cmd: string, args?: Record<string, unknown>) => Promise<T>;
  event?: {
    listen: (event: string, cb: (payload: unknown) => void) => Promise<() => void>;
    emit: (event: string, payload?: unknown) => Promise<void>;
  };
}

declare global {
  interface Window {
    __TAURI__?: TauriGlobalBridge;
  }
}

export {};
