import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import path from "node:path";
// @ts-expect-error type error without @types/node package
import process from "node:process";

const host = process.env.TAURI_DEV_HOST;

// https://vite.dev/config/
export default defineConfig(() => ({
  plugins: [react()],

  // Vite options tailored for Tauri development
  clearScreen: false,
  server: {
    port: 1420,
    strictPort: true,
    host: host || false,
    hmr: host
      ? {
          protocol: "ws",
          host,
          port: 1421,
        }
      : undefined,
    watch: {
      ignored: ["**/src-tauri/**"],
    },
  },

  resolve: {
    alias: {
      "@": path.resolve(__dirname, "./src"),
    },
  },

  // Multiple entry points for Tauri windows
  build: {
    rollupOptions: {
      input: {
        main: path.resolve(__dirname, "index.html"),
        hud: path.resolve(__dirname, "hud.html"),
        settings: path.resolve(__dirname, "settings.html"),
      },
    },
  },
}));