import {
  ACTIVITY_LABELS,
  type AnomalyEventOut,
  type FeedbackOut,
  type PeopleOut,
  type PhoneEpisode,
  type RuleProfile,
  type SessionListItem,
  type SessionSummary,
  type User,
  type Webhook,
} from "../types/api";
import type { components } from "../types/openapi";

/** The page's own WebSocket origin, so the MSW socket handlers match wherever the mock build
 * is served (Vite dev, preview, or the public demo over https). */
export function mockWsOrigin(): string {
  if (typeof window === "undefined") return "ws://localhost:5173";
  return `${window.location.protocol === "https:" ? "wss" : "ws"}://${window.location.host}`;
}

/** Raw timeline exactly as the API sends it (ISO datetimes). */
export type RawTimeline = components["schemas"]["TimelineOut"];

// Deterministic PRNG (mulberry32) so mocks and tests are stable.
export function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
export function uuid(seed: number): string {
  const r = rng(seed);
  const hex = (n: number) => Array.from({ length: n }, () => Math.floor(r() * 16).toString(16)).join("");
  return `${hex(8)}-${hex(4)}-4${hex(3)}-a${hex(3)}-${hex(12)}`;
}
const iso = (d: Date) => d.toISOString().replace(/\.\d{3}Z$/, "Z");

export const mockUsers: User[] = [
  { id: uuid(11), username: "admin", email: "admin@visionguard.local", role: "admin", is_active: true, created_at: "2026-11-01T09:00:00Z" },
  { id: uuid(12), username: "monitor1", email: "monitor1@visionguard.local", role: "monitor", is_active: true, created_at: "2026-11-02T09:00:00Z" },
  { id: uuid(13), username: "viewer1", email: "viewer1@visionguard.local", role: "viewer", is_active: true, created_at: "2026-11-03T09:00:00Z" },
  { id: uuid(14), username: "proctor2", email: "proctor2@visionguard.local", role: "monitor", is_active: false, created_at: "2026-11-04T09:00:00Z" },
];
export const PASSWORDS: Record<string, string> = {
  admin: "admin-password-123",
  monitor1: "monitor-password-123",
  viewer1: "viewer-password-123",
  proctor2: "proctor-password-123",
};

const PROFILES = ["exam_strict", "workspace_balanced", "self_track"];
const SOURCES = ["webcam", "browser", "file", "rtsp"] as const;
const FLAGS = ["phone_detected", "looking_away_long", "multiple_people", "absent_long", "gaze_off_screen"];

function summaryFor(seed: number, sessionId: string, durationS: number, started: Date): SessionSummary {
  const r = rng(seed * 7 + 3);
  const breakdown: Record<string, number> = {};
  let rest = 1;
  ACTIVITY_LABELS.forEach((label, i) => {
    if (i === ACTIVITY_LABELS.length - 1) breakdown[label] = Number(rest.toFixed(3));
    else {
      const v = Number((r() * rest * 0.6).toFixed(3));
      breakdown[label] = v;
      rest -= v;
    }
  });
  // Normalise focused-heavy distribution for plausible focus scores.
  breakdown.focused_work = 0.42; breakdown.reading = 0.14; breakdown.writing = 0.1;
  breakdown.phone_use = 0.05; breakdown.looking_away = 0.08; breakdown.talking = 0.04;
  breakdown.reaching = 0.02; breakdown.idle = 0.07; breakdown.absent = 0.05; breakdown.multiple_people = 0.03;
  const seconds: Record<string, number> = {};
  for (const [k, v] of Object.entries(breakdown)) seconds[k] = Math.round(v * durationS);
  const high = Math.floor(r() * 3);
  const medium = Math.floor(r() * 5);
  const low = Math.floor(r() * 8);
  const focus = Math.round(
    (100 * ((seconds.focused_work ?? 0) + (seconds.reading ?? 0) + (seconds.writing ?? 0))) /
      Math.max(1, durationS - (seconds.absent ?? 0)),
  );
  return {
    session_id: sessionId,
    total_duration_s: durationS,
    activity_breakdown: breakdown,
    activity_seconds: seconds,
    anomaly_count: low + medium + high,
    anomaly_count_by_level: { low, medium, high },
    max_severity: high ? 0.95 : medium ? 0.75 : 0.45,
    avg_severity: 0.32,
    focus_score: Math.min(100, focus),
    top_flags: FLAGS.slice(0, 3).map((flag, i) => ({ flag, count: Math.max(0, 6 - i * 2) })),
    people_count: 1,
    phone_seconds: 0,
    phone_episode_count: 0,
    generated_at: iso(started),
  };
}

export interface MockDb {
  sessions: SessionListItem[];
  eventsBySession: Map<string, AnomalyEventOut[]>;
  timelines: Map<string, RawTimeline>;
  peopleBySession: Map<string, PeopleOut>;
  phoneEpisodesBySession: Map<string, PhoneEpisode[]>;
  feedbackBySession: Map<string, FeedbackOut[]>;
  users: User[];
  webhooks: Webhook[];
  profiles: RuleProfile[];
  retention: { retention_days: number; save_flagged_frames: boolean; blur_faces: boolean };
  retentionStatus: { last_purge_at: string | null; last_purged_sessions: number | null };
  /** What the next clean-up would delete. */
  expired: { sessions: number; uploads: number; snapshot_bytes: number; recording_bytes: number; upload_bytes: number };
}

function atOffset(started: Date, seconds: number): string {
  return iso(new Date(started.getTime() + seconds * 1000));
}

function multiPersonPeople(sessionId: string, started: Date, durationS: number): PeopleOut {
  return {
    session_id: sessionId,
    people: [
      {
        person_id: 1,
        label: "P1",
        seat: 1,
        is_primary: true,
        first_seen: atOffset(started, 0),
        last_seen: atOffset(started, durationS),
        present_s: durationS - 80,
        away_s: 10,
        absent_s: 0,
        departures: 0,
        phone_s: 40,
        phone_episodes: 2,
      },
      {
        person_id: 2,
        label: "P2",
        seat: 2,
        is_primary: false,
        first_seen: atOffset(started, 24),
        last_seen: atOffset(started, durationS - 45),
        present_s: durationS - 200,
        away_s: 35,
        absent_s: 45,
        departures: 1,
        phone_s: 0,
        phone_episodes: 0,
      },
    ],
    intervals: [
      { person_id: 1, state: "present", start: atOffset(started, 0), end: atOffset(started, durationS) },
      { person_id: 2, state: "absent", start: atOffset(started, 0), end: atOffset(started, 24) },
      { person_id: 2, state: "present", start: atOffset(started, 24), end: atOffset(started, 300) },
      { person_id: 2, state: "away", start: atOffset(started, 300), end: atOffset(started, 335) },
      { person_id: 2, state: "present", start: atOffset(started, 335), end: atOffset(started, durationS - 45) },
      { person_id: 2, state: "absent", start: atOffset(started, durationS - 45), end: atOffset(started, durationS) },
    ],
  };
}

function multiPersonPhoneEpisodes(sessionId: string, started: Date): PhoneEpisode[] {
  return [
    {
      id: uuid(88001),
      session_id: sessionId,
      person_id: 1,
      started_at: atOffset(started, 100),
      ended_at: atOffset(started, 140),
      duration_s: 40,
      interaction: "texting",
      interaction_seconds: { texting: 30, holding: 10 },
    },
    {
      id: uuid(88002),
      session_id: sessionId,
      person_id: 1,
      started_at: atOffset(started, 220),
      ended_at: null,
      duration_s: 18,
      interaction: "holding",
      interaction_seconds: { holding: 18 },
    },
  ];
}

function buildDb(): MockDb {
  const sessions: SessionListItem[] = [];
  const eventsBySession = new Map<string, AnomalyEventOut[]>();
  const timelines = new Map<string, RawTimeline>();
  const peopleBySession = new Map<string, PeopleOut>();
  const phoneEpisodesBySession = new Map<string, PhoneEpisode[]>();
  const now = Date.now();
  const r = rng(42);
  for (let i = 0; i < 40; i++) {
    const id = uuid(1000 + i);
    const started = new Date(now - Math.floor(r() * 30) * 86_400_000 - Math.floor(r() * 20_000_000));
    const durationS = 600 + Math.floor(r() * 5400);
    const ended = new Date(started.getTime() + durationS * 1000);
    const active = i < 2;
    let status: SessionListItem["status"] = active ? "active" : r() > 0.92 ? "error" : "completed";
    if (i === 2 || i === 5) status = "completed";
    let summary = status === "completed" ? summaryFor(i + 1, id, durationS, started) : null;
    if (summary && i === 2) {
      summary = {
        ...summary,
        people_count: 2,
        phone_seconds: 58,
        phone_episode_count: 2,
      };
    }
    if (summary && i === 5) {
      summary = { ...summary, people_count: 0, phone_seconds: 0, phone_episode_count: 0 };
    }
    const session: SessionListItem = {
      id,
      user_id: mockUsers[i % mockUsers.length]!.id,
      source_type: active ? "browser" : SOURCES[i % SOURCES.length]!,
      source_id: "browser",
      rules_profile: PROFILES[i % PROFILES.length]!,
      target_fps: 5,
      status,
      started_at: iso(started),
      ended_at: status === "active" ? null : iso(ended),
      total_frames: durationS * 5,
      notes: i % 7 === 0 ? "Reviewed by proctor." : null,
      error_message: status === "error" ? "Camera disconnected" : null,
      metadata: { exam_name: `CS30${i % 5} Midterm`, student_id: `stu_${10000 + i}` },
      websocket_url: `${mockWsOrigin()}/ws/session/${id}`,
      ingest_url: (active ? "browser" : SOURCES[i % SOURCES.length]!) === "browser" ? `${mockWsOrigin()}/ws/ingest/${id}` : null,
      summary,
      duration_s: durationS,
      focus_score: summary?.focus_score ?? 72,
      anomaly_count: summary?.anomaly_count ?? 3,
      max_severity: summary?.max_severity ?? 0.4,
      record: i === 2,
      audio: false,
      recording:
        i === 2
          ? {
              url: `/api/v1/sessions/${id}/recording.mp4`,
              started_at: iso(started),
              duration_s: durationS,
              fps: 5,
              width: 640,
              height: 480,
              codec: "avc1",
              gaps: [],
            }
          : null,
      live: active
        ? {
            state: "running",
            level: i === 0 ? "medium" : "low",
            severity: i === 0 ? 0.55 : 0.2,
            activity: "focused_work",
            people: 1,
            fps: 4.9,
          }
        : null,
    };
    sessions.push(session);

    const er = rng(5000 + i);
    const events: AnomalyEventOut[] = [];
    const count = session.anomaly_count;
    for (let e = 0; e < count; e++) {
      const t = new Date(started.getTime() + Math.floor(er() * durationS) * 1000);
      const sev = Number((0.35 + er() * 0.6).toFixed(2));
      events.push({
        id: uuid(9000 + i * 100 + e),
        session_id: id,
        timestamp: iso(t),
        severity: sev,
        level: sev >= 0.8 ? "high" : sev >= 0.6 ? "medium" : "low",
        flags: [FLAGS[Math.floor(er() * FLAGS.length)]!],
        rule_score: sev,
        deviation_score: Number((er() * 0.4).toFixed(2)),
        activity_label: ACTIVITY_LABELS[Math.floor(er() * 6)]!,
        frame_number: Math.floor(er() * durationS * 5),
        snapshot_url: `/api/v1/events/${uuid(9000 + i * 100 + e)}/snapshot`,
        metadata: {},
      });
    }
    events.sort((a, b) => a.timestamp.localeCompare(b.timestamp));
    eventsBySession.set(id, events);

    // Timeline as the real API sends it: ISO datetimes (the API layer in
    // endpoints.timeline converts them to seconds-since-start for the UI).
    const tr = rng(7000 + i);
    const segments: RawTimeline["segments"] = [];
    let cursor = 0;
    while (cursor < durationS) {
      const len = 120 + Math.floor(tr() * 600);
      const end = Math.min(durationS, cursor + len);
      segments.push({
        start: iso(new Date(started.getTime() + cursor * 1000)),
        end: iso(new Date(started.getTime() + end * 1000)),
        label: ACTIVITY_LABELS[Math.floor(tr() * ACTIVITY_LABELS.length)]!,
        confidence: Number((0.6 + tr() * 0.39).toFixed(2)),
      });
      cursor = end;
    }
    if (status === "completed" && i === 2) {
      peopleBySession.set(id, multiPersonPeople(id, started, durationS));
      phoneEpisodesBySession.set(id, multiPersonPhoneEpisodes(id, started));
    } else if (status === "completed" && i === 5) {
      peopleBySession.set(id, { session_id: id, people: [], intervals: [] });
      phoneEpisodesBySession.set(id, []);
    }

    timelines.set(id, {
      session_id: id,
      started_at: session.started_at,
      ended_at: session.ended_at,
      segments,
      anomalies: events.map((ev) => ({
        id: ev.id,
        timestamp: ev.timestamp,
        severity: ev.severity,
        level: ev.level,
        flags: ev.flags,
      })),
    });
  }
  sessions.sort((a, b) => b.started_at.localeCompare(a.started_at));
  return {
    sessions,
    eventsBySession,
    timelines,
    users: [...mockUsers],
    webhooks: [
      { id: uuid(21), url: "https://hooks.example.com/visionguard", event_types: ["anomaly"], min_level: "medium", is_active: true, created_at: "2026-11-10T10:00:00Z", failure_count: 0, last_status: 200, last_delivery_at: null },
    ],
    profiles: PROFILES.map((name, idx) => defaultProfile(name, idx)),
    retention: { retention_days: 30, save_flagged_frames: true, blur_faces: true },
    retentionStatus: { last_purge_at: null, last_purged_sessions: null },
    expired: { sessions: 2, uploads: 1, snapshot_bytes: 3_000_000, recording_bytes: 40_000_000, upload_bytes: 7_000_000 },
    peopleBySession,
    phoneEpisodesBySession,
    feedbackBySession: new Map<string, FeedbackOut[]>(),
  };
}

/** Completed session with two people, one departure/return, and phone episodes (mock-only until B3). */
export function multiPersonSessionId(): string {
  for (const [id, people] of db.peopleBySession) {
    if (people.people.length >= 2) return id;
  }
  throw new Error("multi-person mock session missing from db");
}

export function defaultProfile(name: string, idx = 0): RuleProfile {
  return {
    name,
    description:
      name === "exam_strict" ? "Strict exam proctoring" : name === "workspace_balanced" ? "Balanced workspace monitoring" : "Self tracking",
    rules: [
      { id: "phone_detected", description: "Phone visible", signal: "phone_visible", op: "==", value: true, min_duration_s: 0.5, severity: 0.8, cooldown_s: 10, enabled: true },
      { id: "looking_away_long", description: "Looking away too long", signal: "gaze_off_screen", op: "==", value: true, min_duration_s: 3, severity: 0.6, cooldown_s: 10, enabled: true },
      { id: "multiple_people", description: "More than one person", signal: "person_count", op: ">", value: 1, min_duration_s: 1, severity: 0.9, cooldown_s: 15, enabled: idx !== 2 },
      { id: "absent_long", description: "Absent from frame", signal: "face_present", op: "==", value: false, min_duration_s: 5, severity: 0.5, cooldown_s: 20, enabled: true },
    ],
    thresholds: { low: 0.3, medium: 0.6, high: 0.8 },
    baseline_enabled: true,
    baseline_window_s: 60,
    ema_alpha: 0.4,
    alerts_enabled: true,
    severity_enabled: true,
    event_cooldown_s: 10,
  };
}

export const SIGNALS = [
  { name: "phone_visible", type: "bool" },
  { name: "gaze_off_screen", type: "bool" },
  { name: "face_present", type: "bool" },
  { name: "person_count", type: "number" },
  { name: "head_yaw_deg", type: "number" },
  { name: "posture", type: "string" },
];

export const db: MockDb = buildDb();
export function resetDb(): void {
  const fresh = buildDb();
  db.sessions = fresh.sessions;
  db.eventsBySession = fresh.eventsBySession;
  db.timelines = fresh.timelines;
  db.users = fresh.users;
  db.webhooks = fresh.webhooks;
  db.profiles = fresh.profiles;
  db.retention = fresh.retention;
  db.retentionStatus = fresh.retentionStatus;
  db.expired = fresh.expired;
  db.peopleBySession = fresh.peopleBySession;
  db.phoneEpisodesBySession = fresh.phoneEpisodesBySession;
  db.feedbackBySession = fresh.feedbackBySession;
}
