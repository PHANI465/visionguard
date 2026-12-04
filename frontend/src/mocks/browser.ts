import { ws } from "msw";
import { setupWorker } from "msw/browser";
import { handlers } from "./handlers";
import { liveMessage } from "./live";

function liveWsHandlers() {
  const base = (import.meta.env.VITE_WS_BASE as string | undefined) ?? `ws://${window.location.host}`;
  const clean = base.replace(/\/$/, "");
  const link = ws.link(`${clean}/ws/session/:sessionId`);
  const ingest = ws.link(`${clean}/ws/ingest/:sessionId`);
  return [
    link.addEventListener("connection", ({ client }) => {
      const id = window.location.pathname;
      void id;
      let tick = 0;
      // Session id is the last path segment the client connected with; MSW does not
      // expose params here, so the mock uses a stable placeholder matched by dispatch.
      const sessionId = "mock-live";
      const timer = setInterval(() => {
        for (const msg of liveMessage(sessionId, tick)) client.send(JSON.stringify(msg));
        tick += 1;
      }, 200);
      client.addEventListener("close", () => clearInterval(timer));
    }),
    ingest.addEventListener("connection", ({ client }) => {
      client.addEventListener("message", (event) => {
        if (typeof event.data === "string") {
          try {
            const msg = JSON.parse(event.data) as { type?: string };
            if (msg.type === "hello") client.send(JSON.stringify({ type: "ack", accepted: true }));
          } catch {
            // Binary JPEG frames need no response.
          }
        }
      });
    }),
  ];
}

export async function startMocks(): Promise<void> {
  const worker = setupWorker(...handlers, ...liveWsHandlers());
  await worker.start({ onUnhandledRequest: "bypass", serviceWorker: { url: "/mockServiceWorker.js" } });
}
