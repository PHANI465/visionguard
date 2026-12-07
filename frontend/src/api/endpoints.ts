import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api, API_BASE } from "./client";
import type {
  ActivityLabel,
  AnomalyEventOut,
  AnalyticsSummary,
  AuthConfig,
  CompareItem,
  FeedbackIn,
  FeedbackOut,
  FeedbackSummary,
  Paginated,
  PeopleOut,
  PhoneEpisode,
  ProfileInfo,
  PurgeReport,
  Retention,
  RetentionInfo,
  RuleProfile,
  Session,
  SessionListItem,
  SessionSummary,
  Timeline,
  TokenResponse,
  UploadResult,
  User,
  UserDirectoryItem,
  Webhook,
  WebhookCreated,
} from "../types/api";
import type { components } from "../types/openapi";

export const keys = {
  sessions: (p: Record<string, unknown> = {}) => ["sessions", p] as const,
  activeRoster: ["sessions", "active-roster"] as const,
  session: (id: string) => ["session", id] as const,
  timeline: (id: string) => ["timeline", id] as const,
  people: (id: string) => ["people", id] as const,
  phoneEpisodes: (id: string, p: Record<string, unknown> = {}) => ["phone-episodes", id, p] as const,
  feedback: (id: string) => ["feedback", id] as const,
  report: (id: string, live = false) => ["report", id, live] as const,
  events: (id: string, p: Record<string, unknown> = {}) => ["events", id, p] as const,
  event: (id: string) => ["event", id] as const,
  me: ["me"] as const,
  authConfig: ["auth-config"] as const,
  users: (p: Record<string, unknown> = {}) => ["users", p] as const,
  userDirectory: ["user-directory"] as const,
  profiles: ["profiles"] as const,
  rules: (name: string) => ["rules", name] as const,
  signals: ["signals"] as const,
  retention: ["retention"] as const,
  webhooks: ["webhooks"] as const,
  analytics: (kind: string, p: Record<string, unknown> = {}) => ["analytics", kind, p] as const,
};

async function get<T>(url: string, params?: Record<string, unknown>): Promise<T> {
  return (await api.get<T>(url, { params })).data;
}
async function send<T>(method: "post" | "put" | "patch" | "delete", url: string, body?: unknown): Promise<T> {
  return (await api.request<T>({ method, url, data: body })).data;
}

export const authApi = {
  config: () => get<AuthConfig>("/auth/config"),
  login: (username: string, password: string) => send<TokenResponse>("post", "/auth/login", { username, password }),
  register: (b: { username: string; email: string; password: string }) => send<User>("post", "/auth/register", b),
  logout: (refresh_token: string) => send<void>("post", "/auth/logout", { refresh_token }),
  me: () => get<User>("/auth/me"),
};
export const sessionsApi = {
  list: (p: Record<string, unknown>) => get<Paginated<SessionListItem>>("/sessions", p),
  get: (id: string) => get<Session>(`/sessions/${id}`),
  create: (b: Record<string, unknown>) => send<Session>("post", "/sessions", b),
  patch: (id: string, b: Record<string, unknown>) => send<Session>("patch", `/sessions/${id}`, b),
  remove: (id: string) => send<void>("delete", `/sessions/${id}`),
  timeline: async (id: string): Promise<Timeline> => {
    // The API sends ISO datetimes; the UI works in seconds since session start.
    const raw = await get<components["schemas"]["TimelineOut"]>(`/sessions/${id}/timeline`);
    const t0 = Date.parse(raw.started_at);
    const secs = (iso: string) => Math.max(0, (Date.parse(iso) - t0) / 1000);
    return {
      session_id: raw.session_id,
      started_at: raw.started_at,
      ended_at: raw.ended_at,
      segments: raw.segments.map((s) => ({
        start: secs(s.start),
        end: secs(s.end),
        label: s.label as ActivityLabel,
        confidence: s.confidence,
        startAt: s.start,
        endAt: s.end,
        frame: s.frame_number ?? null,
      })),
      anomalies: raw.anomalies.map((a) => ({
        id: a.id,
        timestamp: secs(a.timestamp),
        severity: a.severity,
        level: a.level as Timeline["anomalies"][number]["level"],
        flags: a.flags,
        at: a.timestamp,
        frame: a.frame_number ?? null,
      })),
    };
  },
  report: (id: string, live = false) => get<SessionSummary>(`/sessions/${id}/report`, live ? { live: true } : undefined),
  people: (id: string) => get<PeopleOut>(`/sessions/${id}/people`),
  phoneEpisodes: (id: string, p: Record<string, unknown> = {}) =>
    get<Paginated<PhoneEpisode>>(`/sessions/${id}/phone-episodes`, p),
  events: (id: string, p: Record<string, unknown>) => get<Paginated<AnomalyEventOut>>(`/sessions/${id}/events`, p),
};
/** Grid tiles use a low preview rate; the focused tile uses the session target_fps. */
export const GRID_PREVIEW_FPS = 2;

export function previewUrl(sessionId: string, token: string | null, fps?: number): string {
  const params = new URLSearchParams({ token: token ?? "" });
  if (fps != null) params.set("fps", String(fps));
  return `${API_BASE}/sessions/${sessionId}/preview.mjpg?${params.toString()}`;
}

/** The finished session recording; the token rides in the query because <video> can't send headers. */
export function recordingUrl(sessionId: string, token: string | null): string {
  return `${API_BASE}/sessions/${sessionId}/recording.mp4?${new URLSearchParams({ token: token ?? "" }).toString()}`;
}

export const feedbackApi = {
  get: (id: string) => get<FeedbackSummary>(`/sessions/${id}/feedback`),
  put: (id: string, b: FeedbackIn) => send<FeedbackOut>("put", `/sessions/${id}/feedback`, b),
  remove: (id: string, itemKey: string) =>
    send<void>("delete", `/sessions/${id}/feedback/${encodeURIComponent(itemKey)}`),
};

export const eventsApi = { get: (id: string) => get<AnomalyEventOut>(`/events/${id}`) };
export const uploadsApi = {
  upload: async (file: File, onProgress?: (pct: number) => void): Promise<UploadResult> => {
    const form = new FormData();
    form.append("file", file);
    return (
      await api.post<UploadResult>("/uploads", form, {
        onUploadProgress: (e) => {
          if (onProgress && e.total) onProgress(Math.round((e.loaded / e.total) * 100));
        },
      })
    ).data;
  },
};
export const analyticsApi = {
  summary: (p: Record<string, unknown>) => get<AnalyticsSummary>("/analytics/summary", p),
  breakdown: (p: Record<string, unknown>) =>
    get<{ seconds: Record<string, number>; fractions: Record<string, number> }>("/analytics/activity-breakdown", p),
  anomalyTrend: (p: Record<string, unknown>) =>
    get<{ buckets: { bucket_start: string; low: number; medium: number; high: number }[] }>("/analytics/anomaly-trend", p),
  focusTrend: (p: Record<string, unknown>) =>
    get<{ points: { bucket_start: string; avg_focus_score: number | null; sessions: number }[] }>("/analytics/focus-trend", p),
  heatmap: (p: Record<string, unknown>) =>
    get<{ cells: { weekday: number; hour: number; count: number }[] }>("/analytics/distraction-heatmap", p),
  compare: (p: Record<string, unknown>) => get<{ items: CompareItem[] }>("/analytics/compare", p),
};
export const configApi = {
  profiles: () => get<ProfileInfo[]>("/config/profiles"),
  createProfile: (b: RuleProfile) => send<RuleProfile>("post", "/config/profiles", b),
  rules: (profile: string) => get<RuleProfile>("/config/rules", { profile }),
  saveRules: (profile: string, b: RuleProfile) => send<RuleProfile>("put", `/config/rules?profile=${encodeURIComponent(profile)}`, b),
  resetProfile: (name: string) => send<RuleProfile>("post", `/config/profiles/${encodeURIComponent(name)}/reset`),
  deleteProfile: (name: string) => send<void>("delete", `/config/profiles/${encodeURIComponent(name)}`),
  retention: () => get<RetentionInfo>("/config/retention"),
  /** With ``dryRun`` the server only reports what the clean-up would delete. */
  purge: (dryRun: boolean) => send<PurgeReport>("post", `/config/retention/purge?dry_run=${dryRun}`),
  saveRetention: (b: Retention) => send<Retention>("put", "/config/retention", b),
  signals: () => get<{ signals: { name: string; type: string }[]; activity_labels: string[] }>("/config/signals"),
};
export const usersApi = {
  directory: () => get<UserDirectoryItem[]>("/users/directory"),
  list: (p: Record<string, unknown>) => get<Paginated<User>>("/users", p),
  create: (b: Record<string, unknown>) => send<User>("post", "/users", b),
  patch: (id: string, b: Record<string, unknown>) => send<User>("patch", `/users/${id}`, b),
  remove: (id: string) => send<void>("delete", `/users/${id}`),
};
export const webhooksApi = {
  list: () => get<Webhook[]>("/webhooks"),
  create: (b: Record<string, unknown>) => send<WebhookCreated>("post", "/webhooks", b),
  patch: (id: string, b: Record<string, unknown>) => send<Webhook>("patch", `/webhooks/${id}`, b),
  remove: (id: string) => send<void>("delete", `/webhooks/${id}`),
  test: (id: string) => send<{ delivered: boolean; status_code: number | null; latency_ms: number; error: string | null }>("post", `/webhooks/${id}/test`),
};

// ---- React Query hooks ----
export function useMe(enabled = true) {
  return useQuery({ queryKey: keys.me, queryFn: authApi.me, enabled, retry: false });
}
export function useAuthConfig(enabled = true) {
  return useQuery({ queryKey: keys.authConfig, queryFn: authApi.config, enabled, retry: false });
}
export function useUserDirectory(enabled = true) {
  return useQuery({ queryKey: keys.userDirectory, queryFn: usersApi.directory, enabled, retry: false });
}
export function useSessions(params: Record<string, unknown>) {
  return useQuery({ queryKey: keys.sessions(params), queryFn: () => sessionsApi.list(params) });
}

export const ROSTER_PAGE_SIZE = 100;
export const ROSTER_POLL_MS = 2500;
const ROSTER_MAX_PAGES = 20;

export async function fetchActiveSessions(): Promise<SessionListItem[]> {
  const out: SessionListItem[] = [];
  for (let page = 1; page <= ROSTER_MAX_PAGES; page += 1) {
    const res = await sessionsApi.list({ status: "active", page, page_size: ROSTER_PAGE_SIZE });
    out.push(...res.items);
    if (res.items.length === 0 || out.length >= res.total) break;
  }
  return out;
}

export function useActiveSessions(enabled = true) {
  return useQuery({
    queryKey: keys.activeRoster,
    queryFn: fetchActiveSessions,
    enabled,
    refetchInterval: ROSTER_POLL_MS,
  });
}
export function useSession(id: string) {
  return useQuery({ queryKey: keys.session(id), queryFn: () => sessionsApi.get(id), enabled: Boolean(id) });
}
export function useTimeline(id: string) {
  return useQuery({ queryKey: keys.timeline(id), queryFn: () => sessionsApi.timeline(id), enabled: Boolean(id) });
}
export function usePeople(id: string) {
  return useQuery({ queryKey: keys.people(id), queryFn: () => sessionsApi.people(id), enabled: Boolean(id) });
}
export function usePhoneEpisodes(id: string, params: Record<string, unknown> = { page: 1, page_size: 50 }) {
  return useQuery({
    queryKey: keys.phoneEpisodes(id, params),
    queryFn: () => sessionsApi.phoneEpisodes(id, params),
    enabled: Boolean(id),
  });
}
export function useFeedback(id: string) {
  return useQuery({ queryKey: keys.feedback(id), queryFn: () => feedbackApi.get(id), enabled: Boolean(id) });
}
export function useReport(id: string, live = false) {
  return useQuery({ queryKey: keys.report(id, live), queryFn: () => sessionsApi.report(id, live), enabled: Boolean(id), retry: false });
}
export function useEvents(id: string, params: Record<string, unknown>) {
  return useQuery({ queryKey: keys.events(id, params), queryFn: () => sessionsApi.events(id, params), enabled: Boolean(id) });
}
export function useProfiles() {
  return useQuery({ queryKey: keys.profiles, queryFn: configApi.profiles });
}
export function useRules(name: string) {
  return useQuery({ queryKey: keys.rules(name), queryFn: () => configApi.rules(name), enabled: Boolean(name) });
}
export function useSignals() {
  return useQuery({ queryKey: keys.signals, queryFn: configApi.signals });
}
export function useUsers(params: Record<string, unknown> = { page: 1, page_size: 50 }) {
  return useQuery({ queryKey: keys.users(params), queryFn: () => usersApi.list(params) });
}
export function useWebhooks(enabled = true) {
  return useQuery({ queryKey: keys.webhooks, queryFn: webhooksApi.list, enabled });
}
export function useRetention(enabled = true) {
  return useQuery({ queryKey: keys.retention, queryFn: configApi.retention, enabled });
}
export function useInvalidate() {
  const qc = useQueryClient();
  return (key: readonly unknown[]) => void qc.invalidateQueries({ queryKey: key as string[] });
}
export function useStopSession() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => sessionsApi.patch(id, { status: "completed" }),
    onSuccess: (_d, id) => {
      void qc.invalidateQueries({ queryKey: ["sessions"] });
      void qc.invalidateQueries({ queryKey: keys.session(id) });
    },
  });
}
