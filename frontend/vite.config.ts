import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { defineConfig } from "vitest/config";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: { port: 5173 },
  test: {
    environment: "jsdom",
    globals: true,
    setupFiles: ["./src/test/setup.ts"],
    coverage: {
      provider: "v8",
      reporter: ["text", "html"],
      include: ["src/**/*.{ts,tsx}"],
      exclude: [
        "src/main.tsx",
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
