import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { defineConfig } from "vitest/config";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  // The phone detector worker (src/demo/detector.worker.ts) must be a classic script: MediaPipe
  // loads its WASM glue with importScripts.
  worker: { format: "iife" },
  server: {
    port: 5173,
    // Dev proxy to the real backend (wave 2). WS proxying covers both the
    // session event socket and the browser-camera ingest socket.
    proxy: {
      "/api": "http://localhost:8000",
      "/ws": { target: "http://localhost:8000", ws: true },
      "/healthz": "http://localhost:8000",
      "/readyz": "http://localhost:8000",
    },
  },
  preview: {
    port: 4173,
    proxy: {
      "/api": "http://localhost:8000",
      "/ws": { target: "http://localhost:8000", ws: true },
      "/healthz": "http://localhost:8000",
      "/readyz": "http://localhost:8000",
    },
  },
  test: {
    // Playwright specs live in e2e/ and run via `npm run e2e`, not Vitest.
    exclude: ["**/node_modules/**", "**/dist/**", "**/e2e/**"],
    environment: "jsdom",
    globals: true,
    setupFiles: ["./src/test/setup.ts"],
    coverage: {
      provider: "v8",
      reporter: ["text", "html"],
      include: ["src/**/*.{ts,tsx}"],
      exclude: [
        "src/main.tsx",
        "src/demo/detector.worker.ts", // two-line entry point; serveDetector is tested
        "src/mocks/browser.ts",
        "src/types/openapi.d.ts",
        "src/vite-env.d.ts",
        "src/**/*.test.{ts,tsx}",
        "src/test/**",
      ],
      // Brief C mandates >=80% line coverage; branches are also gated. Function
      // coverage is reported in the stream report but not gated (JSX prop
      // callbacks dominate that metric in this codebase).
      thresholds: { lines: 80, branches: 70, statements: 80 },
    },
  },
});
