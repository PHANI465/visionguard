import type { SessionListItem, SeverityLevel } from "../types/api";

export const LEVEL_RANK: Record<SeverityLevel, number> = { none: 0, low: 1, medium: 2, high: 3 };

export function levelOf(session: SessionListItem): SeverityLevel {
  return session.live?.level ?? "none";
}

/** Server-side live fields first (02-CONTRACTS Session.live), then stored session stats. */
export function compareSessions(a: SessionListItem, b: SessionListItem): number {
  const va = [
    LEVEL_RANK[levelOf(a)],
    a.live?.severity ?? 0,
    a.anomaly_count,
    a.max_severity,
  ];
  const vb = [
    LEVEL_RANK[levelOf(b)],
    b.live?.severity ?? 0,
    b.anomaly_count,
    b.max_severity,
  ];
  for (let i = 0; i < va.length; i += 1) {
    if (vb[i]! !== va[i]!) return vb[i]! - va[i]!;
  }
  return a.id.localeCompare(b.id);
}

export function rankedSessions(sessions: readonly SessionListItem[]): SessionListItem[] {
  return [...sessions].sort(compareSessions);
}