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

export function rankedIds(sessions: readonly SessionListItem[]): string[] {
  return rankedSessions(sessions).map((s) => s.id);
}

/** How long a new rank must hold before a tile moves (brief C3 deliverable 2). */
export const ORDER_HOLD_MS = 5_000;

export interface OrderState {
  order: string[];
  pending: Record<string, { index: number; since: number }>;
  levels: Record<string, SeverityLevel>;
}

export function emptyOrderState(): OrderState {
  return { order: [], pending: {}, levels: {} };
}

export interface AdvanceResult {
  state: OrderState;
  order: string[];
  promoted: string[];
  changed: boolean;
}

export function advanceOrder(
  state: OrderState,
  sessions: readonly SessionListItem[],
  opts: { now: number; pinned?: readonly string[]; holdMs?: number },
): AdvanceResult {
  const holdMs = opts.holdMs ?? ORDER_HOLD_MS;
  const pinned = new Set(opts.pinned ?? []);
  const ranked = rankedIds(sessions);
  const freshIndex = new Map(ranked.map((id, i) => [id, i]));
  const prevIndex = new Map(state.order.filter((id) => freshIndex.has(id)).map((id, i) => [id, i]));

  const pending: OrderState["pending"] = {};
  const promoted: string[] = [];
  const movable = new Set<string>();
  for (const session of sessions) {
    const id = session.id;
    const index = freshIndex.get(id)!;
    const waited = state.pending[id];
    const since = waited && waited.index === index ? waited.since : opts.now;
    pending[id] = { index, since };
    const isNew = !prevIndex.has(id);
    const enteredHigh = levelOf(session) === "high" && state.levels[id] !== "high";
    if (enteredHigh && !isNew) promoted.push(id);
    if (isNew || enteredHigh || opts.now - since >= holdMs) movable.add(id);
  }

  const highJump = new Set(promoted);
  const sortKey = (id: string) => (highJump.has(id) ? -1 : movable.has(id) ? freshIndex.get(id)! : (prevIndex.get(id) ?? freshIndex.get(id)!));
  const tieBreak = (id: string) => prevIndex.get(id) ?? freshIndex.get(id)! + ranked.length;
  const order = [...ranked].sort((a, b) => sortKey(a) - sortKey(b) || tieBreak(a) - tieBreak(b) || a.localeCompare(b));

  for (const id of state.order) {
    if (!pinned.has(id) || !freshIndex.has(id)) continue;
    const slot = prevIndex.get(id)!;
    const at = order.indexOf(id);
    if (at === slot) continue;
    order.splice(at, 1);
    order.splice(Math.min(slot, order.length), 0, id);
  }

  const levels: OrderState["levels"] = {};
  for (const session of sessions) levels[session.id] = levelOf(session);
  const changed = order.length !== state.order.length || order.some((id, i) => state.order[i] !== id);
  return { state: { order, pending, levels }, order, promoted, changed };
}

export function applyOrder(sessions: readonly SessionListItem[], order: readonly string[]): SessionListItem[] {
  const byId = new Map(sessions.map((s) => [s.id, s]));
  const out: SessionListItem[] = [];
  for (const id of order) {
    const s = byId.get(id);
    if (s) {
      out.push(s);
      byId.delete(id);
    }
  }
  return [...out, ...byId.values()];
}