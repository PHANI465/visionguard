import "@testing-library/jest-dom/vitest";
import { configure } from "@testing-library/react";
import { afterAll, afterEach, beforeAll } from "vitest";

// Routes are lazy-loaded; a cold transform of a route chunk can exceed the 1 s default under load.
configure({ asyncUtilTimeout: 5000 });
import { server } from "../mocks/server";
import { resetDb } from "../mocks/data";

beforeAll(() => server.listen({ onUnhandledRequest: "error" }));
afterEach(() => {
  server.resetHandlers();
  resetDb();
  localStorage.clear();
});
afterAll(() => server.close());

globalThis.ResizeObserver = class {
  observe() { return undefined; }
  unobserve() { return undefined; }
  disconnect() { return undefined; }
} as never;

// jsdom lacks object URLs (used by SnapshotImage blob fetches).
URL.createObjectURL = () => "blob:mock-snapshot";
URL.revokeObjectURL = () => undefined;

// jsdom lacks canvas contexts and media devices; individual tests stub what they need.
HTMLCanvasElement.prototype.getContext = (() => null) as never;
if (!window.matchMedia) {
  window.matchMedia = ((query: string) => ({
    matches: false,
    media: query,
    onchange: null,
    addListener: () => undefined,
    removeListener: () => undefined,
    addEventListener: () => undefined,
    removeEventListener: () => undefined,
    dispatchEvent: () => false,
  })) as never;
}
