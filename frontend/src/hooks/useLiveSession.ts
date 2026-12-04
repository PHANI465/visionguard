import { useEffect, useRef, useState } from "react";
import { useAuthStore } from "../store/auth";
import { liveStoreFor } from "../store/live";
import { wsMessageSchema, type WsMessage } from "../types/api";

export type LiveConnection = "connecting" | "open" | "closed" | "unauthorized" | "forbidden" | "not-found";

const CLOSE_CODES: Record<number, LiveConnection> = { 4401: "unauthorized", 4403: "forbidden", 4404: "not-found" };

export function backoffDelay(attempt: number, random = Math.random): number {
  const base = Math.min(10_000, 500 * 2 ** attempt);
  return base + random() * 250;
}

export function wsUrlFor(sessionId: string, token: string | null, providedUrl?: string | null): string {
  // Prefer the API-returned websocket_url; otherwise derive from the page
  // origin so the Vite proxy / nginx deployment works without config.
  const fallback = `${window.location.protocol === "https:" ? "wss" : "ws"}://${window.location.host}/ws/session/${sessionId}`;
  const base = providedUrl ?? fallback;
  const sep = base.includes("?") ? "&" : "?";
  return `${base}${sep}token=${encodeURIComponent(token ?? "")}`;
}

/** Parse + dispatch one raw WS frame. Exported for unit tests. Returns true if accepted. */
export function dispatchRaw(store: ReturnType<typeof liveStoreFor>, raw: string): boolean {
  let json: unknown;
  try {
    json = JSON.parse(raw);
  } catch {
    return false;
  }
  const parsed = wsMessageSchema.safeParse(json);
  if (!parsed.success) return false;
  const msg: WsMessage = parsed.data;
  if (msg.type === "pong") return true;
  store.getState().apply(msg as never);
  return true;
}

export function useLiveSession(sessionId: string | null, enabled = true, providedUrl?: string | null) {
  const store = liveStoreFor(sessionId ?? "__none__");
  const token = useAuthStore((s) => s.accessToken);
  const [connection, setConnection] = useState<LiveConnection>("closed");
  const socketRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    if (!sessionId || !enabled) return;
    let closed = false;
    let attempt = 0;
    let reconnect: ReturnType<typeof setTimeout> | undefined;
    let ping: ReturnType<typeof setInterval> | undefined;

    const connect = () => {
      setConnection("connecting");
      const ws = new WebSocket(wsUrlFor(sessionId, useAuthStore.getState().accessToken, providedUrl));
      socketRef.current = ws;
      ws.onopen = () => {
        attempt = 0;
        setConnection("open");
        ping = setInterval(() => {
          if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "ping" }));
        }, 20_000);
      };
      ws.onmessage = (ev) => {
        if (typeof ev.data === "string") dispatchRaw(store, ev.data);
      };
      ws.onclose = (ev) => {
        if (ping) clearInterval(ping);
        const mapped = CLOSE_CODES[ev.code];
        if (mapped) {
          setConnection(mapped);
          return;
        }
        setConnection("closed");
        if (!closed) {
          reconnect = setTimeout(connect, backoffDelay(attempt));
          attempt += 1;
        }
      };
      ws.onerror = () => ws.close();
    };
    connect();
    return () => {
      closed = true;
      if (reconnect) clearTimeout(reconnect);
      if (ping) clearInterval(ping);
      socketRef.current?.close();
    };
  }, [sessionId, enabled, store, token, providedUrl]);

  return { store, connection, tokenPresent: Boolean(token) };
}
