import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In Docker the dev server proxies to the msmf service; MSMF_API points at it.
const api = process.env.MSMF_API ?? "http://127.0.0.1:8740";

export default defineConfig({
  plugins: [react()],
  server: {
    host: process.env.VITE_HOST ?? "127.0.0.1",
    port: 5173,
    // Bind mounts from Windows do not deliver file events, so poll in Docker.
    watch: process.env.VITE_POLL ? { usePolling: true, interval: 300 } : undefined,
    proxy: {
      "/api": api,
      "/ws": { target: api.replace(/^http/, "ws"), ws: true },
    },
  },
});
