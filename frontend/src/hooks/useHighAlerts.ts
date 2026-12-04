import { useCallback, useEffect, useRef, useState } from "react";
import type { SessionListItem, SeverityLevel } from "../types/api";
import { levelOf } from "../utils/ranking";

export function newHighSessions(
  previous: Record<string, SeverityLevel>,
  sessions: readonly SessionListItem[],
): string[] {
  return sessions.filter((s) => levelOf(s) === "high" && previous[s.id] !== "high").map((s) => s.id);
}

function levelSnapshot(sessions: readonly SessionListItem[]): Record<string, SeverityLevel> {
  const out: Record<string, SeverityLevel> = {};
  for (const s of sessions) out[s.id] = levelOf(s);
  return out;
}

const BASE_TITLE = "VisionGuard";

export function useHighAlerts(sessions: readonly SessionListItem[], soundEnabled: boolean) {
  const levels = useRef<Record<string, SeverityLevel>>({});
  const sound = useRef(soundEnabled);
  sound.current = soundEnabled;
  const [alerts, setAlerts] = useState<Record<string, number>>({});
  const [flashing, setFlashing] = useState<Set<string>>(new Set());

  useEffect(() => {
    const fresh = newHighSessions(levels.current, sessions);
    levels.current = levelSnapshot(sessions);
    if (fresh.length === 0) return;
    const now = Date.now();
    setAlerts((prev) => {
      const next = { ...prev };
      for (const id of fresh) next[id] = now;
      return next;
    });
    setFlashing((prev) => new Set([...prev, ...fresh]));
    const timer = window.setTimeout(
      () =>
        setFlashing((prev) => {
          const next = new Set(prev);
          for (const id of fresh) next.delete(id);
          return next;
        }),
      6_000,
    );
    return () => window.clearTimeout(timer);
  }, [sessions]);

  const count = Object.keys(alerts).length;
  useEffect(() => {
    document.title = count > 0 ? `(${count}) ${BASE_TITLE}` : BASE_TITLE;
    return () => {
      document.title = BASE_TITLE;
    };
  }, [count]);

  const acknowledge = useCallback((sessionId: string) => {
    setAlerts((prev) => {
      if (!(sessionId in prev)) return prev;
      const next = { ...prev };
      delete next[sessionId];
      return next;
    });
  }, []);
  const acknowledgeAll = useCallback(() => setAlerts({}), []);

  return { alerts, flashing, count, acknowledge, acknowledgeAll };
}