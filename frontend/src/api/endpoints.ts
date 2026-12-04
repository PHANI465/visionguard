import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "./client";
import type {
  AnomalyEventOut,
  AnalyticsSummary,
  CompareItem,
  Paginated,
  ProfileInfo,
  Retention,
  RuleProfile,
  Session,
  SessionListItem,
  SessionSummary,
  Timeline,
  TokenResponse,
  UploadResult,
  User,
  Webhook,
} from "../types/api";

export const keys = {
  sessions: (p: Record<string, unknown> = {}) => ["sessions", p] as const,
  session: (id: string) => ["session", id] as const,
  timeline: (id: string) => ["timeline", id] as const,
  report: (id: string, live = false) => ["report", id, live] as const,
  events: (id: string, p: Record<string, unknown> = {}) => ["events", id, p] as const,
  event: (id: string) => ["event", id] as const,
  me: ["me"] as const,
  users: (p: Record<string, unknown> = {}) => ["users", p] as const,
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
  timeline: (id: string) => get<Timeline>(`/sessions/${id}/timeline`),
  report: (id: string, live = false) => get<SessionSummary>(`/sessions/${id}/report`, live ? { live: true } : undefined),
  events: (id: string, p: Record<string, unknown>) => get<Paginated<AnomalyEventOut>>(`/sessions/${id}/events`, p),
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
    get<{ points: { bucket_start: string; avg_focus_score: number; sessions: number }[] }>("/analytics/focus-trend", p),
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
  retention: () => get<Retention>("/config/retention"),
  saveRetention: (b: Retention) => send<Retention>("put", "/config/retention", b),
  signals: () => get<{ signals: { name: string; type: string }[]; activity_labels: string[] }>("/config/signals"),
};
export const usersApi = {
  list: (p: Record<string, unknown>) => get<Paginated<User>>("/users", p),
  create: (b: Record<string, unknown>) => send<User>("post", "/users", b),
  patch: (id: string, b: Record<string, unknown>) => send<User>("patch", `/users/${id}`, b),
  remove: (id: string) => send<void>("delete", `/users/${id}`),
};
export const webhooksApi = {
  list: () => get<Webhook[]>("/webhooks"),
  create: (b: Record<string, unknown>) => send<Webhook>("post", "/webhooks", b),
  patch: (id: string, b: Record<string, unknown>) => send<Webhook>("patch", `/webhooks/${id}`, b),
  remove: (id: string) => send<void>("delete", `/webhooks/${id}`),
  test: (id: string) => send<{ delivered: boolean; status_code: number | null; latency_ms: number; error: string | null }>("post", `/webhooks/${id}/test`),
};

// ---- React Query hooks ----
export function useMe(enabled = true) {
  return useQuery({ queryKey: keys.me, queryFn: authApi.me, enabled, retry: false });
}
export function useSessions(params: Record<string, unknown>) {
  return useQuery({ queryKey: keys.sessions(params), queryFn: () => sessionsApi.list(params) });
}
export function useSession(id: string) {
  return useQuery({ queryKey: keys.session(id), queryFn: () => sessionsApi.get(id), enabled: Boolean(id) });
}
export function useTimeline(id: string) {
  return useQuery({ queryKey: keys.timeline(id), queryFn: () => sessionsApi.timeline(id), enabled: Boolean(id) });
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
