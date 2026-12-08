import { http, HttpResponse } from "msw";
import { ACTIVITY_LABELS, type ActivityLabel, type FeedbackIn, type FeedbackOut, type FeedbackSummary } from "../types/api";
import { PASSWORDS, SIGNALS, db, defaultProfile, mockWsOrigin, uuid } from "./data";

const B = "*/api/v1";
const err = (status: number, detail: string, code = "error") =>
  HttpResponse.json({ detail, code }, { status });

function page<T>(items: T[], params: URLSearchParams) {
  const pageNum = Math.max(1, Number(params.get("page") ?? 1));
  const size = Math.min(100, Math.max(1, Number(params.get("page_size") ?? 20)));
  return { items: items.slice((pageNum - 1) * size, pageNum * size), total: items.length, page: pageNum, page_size: size };
}
function userFrom(req: Request) {
  const auth = req.headers.get("authorization") ?? "";
  const name = auth.replace("Bearer access-", "").split("-refresh")[0]?.split("-")[0];
  return db.users.find((u) => u.username === name) ?? null;
}
function requireUser(req: Request) {
  const u = userFrom(req);
  return u ?? null;
}
function filteredSessions(params: URLSearchParams) {
  let out = [...db.sessions];
  const status = params.get("status");
  if (status) out = out.filter((s) => s.status === status);
  const q = params.get("q")?.toLowerCase();
  if (q) out = out.filter((s) => Object.values(s.metadata).join(" ").toLowerCase().includes(q));
  const min = params.get("min_anomalies");
  if (min) out = out.filter((s) => s.anomaly_count >= Number(min));
  const from = params.get("from");
  if (from) out = out.filter((s) => s.started_at >= from);
  const to = params.get("to");
  if (to) out = out.filter((s) => s.started_at <= `${to}T23:59:59Z`);
  const userId = params.get("user_id");
  if (userId) out = out.filter((s) => s.user_id === userId);
  const profile = params.get("rules_profile");
  if (profile) out = out.filter((s) => s.rules_profile === profile);
  const sort = params.get("sort") ?? "-started_at";
  out.sort((a, b) => {
    if (sort === "started_at") return a.started_at.localeCompare(b.started_at);
    if (sort === "-focus_score") return (b.focus_score ?? 0) - (a.focus_score ?? 0);
    if (sort === "-anomaly_count") return b.anomaly_count - a.anomaly_count;
    return b.started_at.localeCompare(a.started_at);
  });
  return out;
}
/** Same shape and maths as backend/api/routers/feedback.py summarize(). */
function feedbackSummary(sessionId: string): FeedbackSummary {
  const items = [...(db.feedbackBySession.get(sessionId) ?? [])].sort((a, b) =>
    a.start_at === b.start_at ? a.item_key.localeCompare(b.item_key) : a.start_at.localeCompare(b.start_at),
  );
  const groups = new Map<string, { kind: FeedbackOut["kind"]; predicted: string; correct: number; wrong: number }>();
  const confusion = new Map<string, number>();
  for (const f of items) {
    const k = `${f.kind}\u0000${f.predicted}`;
    const g = groups.get(k) ?? { kind: f.kind, predicted: f.predicted, correct: 0, wrong: 0 };
    g[f.verdict] += 1;
    groups.set(k, g);
    if (f.kind === "activity" && f.corrected_label) {
      const c = `${f.predicted}\u0000${f.corrected_label}`;
      confusion.set(c, (confusion.get(c) ?? 0) + 1);
    }
  }
  const correct = items.filter((f) => f.verdict === "correct").length;
  const round4 = (x: number) => Math.round(x * 10_000) / 10_000;
  return {
    session_id: sessionId,
    total: items.length,
    correct,
    wrong: items.length - correct,
    accuracy: items.length ? round4(correct / items.length) : null,
    by_prediction: [...groups.entries()]
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([, g]) => ({ ...g, accuracy: round4(g.correct / (g.correct + g.wrong)) })),
    confusion: [...confusion.entries()]
      .map(([k, count]) => {
        const [predicted, actual] = k.split("\u0000") as [string, ActivityLabel];
        return { predicted, actual, count };
      })
      .sort((a, b) => b.count - a.count || a.predicted.localeCompare(b.predicted)),
    items,
  };
}
function analyticsFilter(params: URLSearchParams) {
  let out = filteredSessions(params);
  const ids = params.get("session_ids");
  if (ids) out = out.filter((s) => ids.split(",").includes(s.id));
  return out;
}

export const handlers = [
  http.get("*/healthz", () => HttpResponse.json({ status: "ok" })),
  http.post(`${B}/auth/login`, async ({ request }) => {
    const body = (await request.json()) as { username: string; password: string };
    const user = db.users.find((u) => u.username === body.username || u.email === body.username);
    if (!user || PASSWORDS[user.username] !== body.password || !user.is_active) return err(401, "Invalid credentials", "invalid_credentials");
    return HttpResponse.json({
      access_token: `access-${user.username}-token`,
      refresh_token: `refresh-${user.username}-token`,
      token_type: "bearer",
      expires_in: 3600,
    });
  }),
  http.post(`${B}/auth/register`, async ({ request }) => {
    const body = (await request.json()) as { username: string; email: string; password: string };
    if (body.password.length < 10) return err(422, "Password too short", "validation");
    if (db.users.some((u) => u.username === body.username)) return err(409, "Username taken", "conflict");
    const first = db.users.length === 0;
    const user = { id: uuid(db.users.length + 50), username: body.username, email: body.email, role: (first ? "admin" : "viewer") as "admin" | "viewer", is_active: true, created_at: new Date().toISOString() };
    db.users.push(user);
    PASSWORDS[user.username] = body.password;
    return HttpResponse.json(user, { status: 201 });
  }),
  http.post(`${B}/auth/refresh`, async ({ request }) => {
    const body = (await request.json()) as { refresh_token: string };
    const name = body.refresh_token.replace("refresh-", "").split("-")[0];
    const user = db.users.find((u) => u.username === name);
    if (!user) return err(401, "Invalid refresh token", "invalid_refresh");
    return HttpResponse.json({ access_token: `access-${user.username}-token2`, refresh_token: `refresh-${user.username}-token2`, token_type: "bearer", expires_in: 3600 });
  }),
  http.post(`${B}/auth/logout`, () => new HttpResponse(null, { status: 204 })),
  http.get(`${B}/auth/config`, () =>
    HttpResponse.json({ allow_registration: db.users.length === 0, needs_admin: db.users.length === 0 }),
  ),
  http.get(`${B}/auth/me`, ({ request }) => {
    const u = requireUser(request);
    return u ? HttpResponse.json(u) : err(401, "Unauthorized", "unauthorized");
  }),

  http.get(`${B}/users/directory`, ({ request }) => {
    const u = requireUser(request);
    if (!u) return err(401, "Unauthorized");
    return HttpResponse.json(db.users.filter((x) => x.is_active).map((x) => ({ id: x.id, username: x.username })));
  }),
  http.get(`${B}/users`, ({ request }) => {
    const u = requireUser(request);
    if (!u) return err(401, "Unauthorized");
    if (u.role !== "admin") return err(403, "Admin only", "forbidden");
    return HttpResponse.json(page(db.users, new URL(request.url).searchParams));
  }),
  http.post(`${B}/users`, async ({ request }) => {
    const body = (await request.json()) as { username: string; email: string; password: string; role: string };
    const user = { id: uuid(200 + db.users.length), username: body.username, email: body.email, role: body.role as never, is_active: true, created_at: new Date().toISOString() };
    db.users.push(user);
    PASSWORDS[body.username] = body.password;
    return HttpResponse.json(user, { status: 201 });
  }),
  http.patch(`${B}/users/:id`, async ({ params, request }) => {
    const user = db.users.find((u) => u.id === params.id);
    if (!user) return err(404, "User not found", "not_found");
    Object.assign(user, (await request.json()) as object);
    return HttpResponse.json(user);
  }),
  http.delete(`${B}/users/:id`, ({ params, request }) => {
    const me = userFrom(request);
    if (me?.id === params.id) return err(400, "An admin can't delete themself", "bad_request");
    db.users = db.users.filter((u) => u.id !== params.id);
    return new HttpResponse(null, { status: 204 });
  }),

  http.get(`${B}/sessions`, ({ request }) => HttpResponse.json(page(filteredSessions(new URL(request.url).searchParams), new URL(request.url).searchParams))),
  http.post(`${B}/sessions`, async ({ request }) => {
    const u = requireUser(request);
    if (!u) return err(401, "Unauthorized");
    if (u.role === "viewer") return err(403, "Monitors and admins only", "forbidden");
    const body = (await request.json()) as Record<string, unknown>;
    if (!db.profiles.some((p) => p.name === body.rules_profile)) return err(422, "Profile does not exist", "validation");
    const active = db.sessions.filter((s) => s.status === "active").length;
    if (active >= 12) return err(409, "Max concurrent sessions reached", "conflict");
    const id = uuid(3000 + db.sessions.length);
    const now = new Date().toISOString();
    const session = {
      id, user_id: u.id,
      source_type: body.source_type as never, source_id: String(body.source_id ?? "0"),
      rules_profile: String(body.rules_profile), target_fps: Number(body.target_fps ?? 5),
      status: "active" as const, started_at: now, ended_at: null, total_frames: 0, notes: null,
      error_message: null, metadata: (body.metadata as Record<string, string>) ?? {},
      websocket_url: `${mockWsOrigin()}/ws/session/${id}`,
      ingest_url: body.source_type === "browser" ? `${mockWsOrigin()}/ws/ingest/${id}` : null,
      summary: null, duration_s: 0, focus_score: 0, anomaly_count: 0, max_severity: 0,
      record: body.record === true, audio: body.audio === true, recording: null,
      live: {
        state: "starting",
        level: "none",
        severity: 0,
        activity: null,
        people: 0,
        fps: 0,
      },
    };
    db.sessions.unshift(session as never);
    db.eventsBySession.set(id, []);
    db.timelines.set(id, { session_id: id, started_at: now, ended_at: null, segments: [], anomalies: [] });
    return HttpResponse.json(session, { status: 201 });
  }),
  http.get(`${B}/sessions/:id`, ({ params }) => {
    const s = db.sessions.find((x) => x.id === params.id);
    return s ? HttpResponse.json(s) : err(404, "Session not found", "not_found");
  }),
  http.patch(`${B}/sessions/:id`, async ({ params, request }) => {
    const s = db.sessions.find((x) => x.id === params.id);
    if (!s) return err(404, "Session not found", "not_found");
    const body = (await request.json()) as { status?: string; notes?: string; metadata?: Record<string, string> };
    if (body.status === "completed") { s.status = "completed"; s.ended_at = new Date().toISOString(); }
    if (body.notes !== undefined) s.notes = body.notes;
    if (body.metadata) s.metadata = body.metadata;
    return HttpResponse.json(s);
  }),
  http.delete(`${B}/sessions/:id`, ({ params }) => {
    db.sessions = db.sessions.filter((s) => s.id !== params.id);
    return new HttpResponse(null, { status: 204 });
  }),
  http.get(`${B}/sessions/:id/timeline`, ({ params }) => {
    const t = db.timelines.get(String(params.id));
    return t ? HttpResponse.json(t) : err(404, "Session not found", "not_found");
  }),
  http.get(`${B}/sessions/:id/report`, ({ params, request }) => {
    const s = db.sessions.find((x) => x.id === params.id);
    if (!s) return err(404, "Session not found", "not_found");
    if (s.status === "active" && !new URL(request.url).searchParams.get("live")) return err(404, "Report not ready", "not_found");
    if (s.summary) return HttpResponse.json(s.summary);
    return HttpResponse.json({
      session_id: s.id, total_duration_s: s.duration_s, activity_breakdown: { focused_work: 1 },
      activity_seconds: { focused_work: s.duration_s }, anomaly_count: s.anomaly_count,
      anomaly_count_by_level: { low: 0, medium: 0, high: 0 }, max_severity: s.max_severity,
      avg_severity: 0, focus_score: s.focus_score, top_flags: [], generated_at: new Date().toISOString(),
    });
  }),
  http.get(`${B}/sessions/:id/people`, ({ params }) => {
    const id = String(params.id);
    const s = db.sessions.find((x) => x.id === id);
    if (!s) return err(404, "Session not found", "not_found");
    const data = db.peopleBySession.get(id);
    return HttpResponse.json(data ?? { session_id: id, people: [], intervals: [] });
  }),
  http.get(`${B}/sessions/:id/feedback`, ({ params }) => {
    const id = String(params.id);
    if (!db.sessions.some((x) => x.id === id)) return err(404, "Session not found", "not_found");
    return HttpResponse.json(feedbackSummary(id));
  }),
  http.put(`${B}/sessions/:id/feedback`, async ({ params, request }) => {
    const id = String(params.id);
    if (!db.sessions.some((x) => x.id === id)) return err(404, "Session not found", "not_found");
    const me = userFrom(request);
    if (!me || me.role === "viewer") return err(403, "Requires role monitor", "forbidden");
    const body = (await request.json()) as FeedbackIn;
    const items = db.feedbackBySession.get(id) ?? [];
    const prior = items.find((f) => f.item_key === body.item_key);
    const row: FeedbackOut = {
      id: prior?.id ?? uuid(items.length + 1000),
      session_id: id,
      item_key: body.item_key,
      kind: body.kind,
      predicted: body.predicted,
      verdict: body.verdict,
      corrected_label: body.corrected_label ?? null,
      start_at: body.start_at,
      end_at: body.end_at ?? null,
      frame_number: body.frame_number ?? null,
      updated_at: new Date().toISOString(),
    };
    db.feedbackBySession.set(id, [...items.filter((f) => f.item_key !== body.item_key), row]);
    return HttpResponse.json(row);
  }),
  http.delete(`${B}/sessions/:id/feedback/:key`, ({ params }) => {
    const id = String(params.id);
    const items = db.feedbackBySession.get(id) ?? [];
    const key = decodeURIComponent(String(params.key));
    if (!items.some((f) => f.item_key === key)) return err(404, "Feedback not found", "not_found");
    db.feedbackBySession.set(id, items.filter((f) => f.item_key !== key));
    return new HttpResponse(null, { status: 204 });
  }),
  http.get(`${B}/sessions/:id/phone-episodes`, ({ params, request }) => {
    const id = String(params.id);
    const s = db.sessions.find((x) => x.id === id);
    if (!s) return err(404, "Session not found", "not_found");
    const p = new URL(request.url).searchParams;
    let out = [...(db.phoneEpisodesBySession.get(id) ?? [])];
    const personFilter = p.get("person_id");
    if (personFilter) out = out.filter((e) => e.person_id === Number(personFilter));
    return HttpResponse.json(page(out, p));
  }),
  http.get(`${B}/sessions/:id/events`, ({ params, request }) => {
    const p = new URL(request.url).searchParams;
    let out = [...(db.eventsBySession.get(String(params.id)) ?? [])];
    const levels = p.getAll("level");
    if (levels.length) out = out.filter((e) => levels.includes(e.level));
    const flag = p.get("flag");
    if (flag) out = out.filter((e) => e.flags.includes(flag));
    if (p.get("sort") === "-severity") out.sort((a, b) => b.severity - a.severity);
    return HttpResponse.json(page(out, p));
  }),
  http.get(`${B}/sessions/:id/preview.mjpg`, () => new HttpResponse("--frame\r\nContent-Type: image/jpeg\r\n\r\nmock", { headers: { "Content-Type": "multipart/x-mixed-replace; boundary=frame" } })),
  http.get(`${B}/events/:id`, ({ params }) => {
    for (const list of db.eventsBySession.values()) {
      const ev = list.find((e) => e.id === params.id);
      if (ev) return HttpResponse.json(ev);
    }
    return err(404, "Event not found", "not_found");
  }),
  http.get(`${B}/events/:id/snapshot`, () => new HttpResponse(new Uint8Array([0xff, 0xd8, 0xff, 0xd9]), { headers: { "Content-Type": "image/jpeg" } })),

  http.post(`${B}/uploads`, async ({ request }) => {
    const form = await request.formData();
    const file = form.get("file") as File | null;
    if (!file) return err(422, "No file", "validation");
    if (!file.type.startsWith("video/") && file.type !== "") return err(422, "Video files only", "validation");
    return HttpResponse.json({ upload_id: `upload-${file.name}`, filename: file.name, size_bytes: file.size, duration_s: 600, fps: 25, width: 1280, height: 720 }, { status: 201 });
  }),
  http.get(`${B}/uploads/:id/video`, () => new HttpResponse("mock-video", { headers: { "Content-Type": "video/mp4" } })),

  http.get(`${B}/analytics/summary`, ({ request }) => {
    const out = analyticsFilter(new URL(request.url).searchParams);
    const completed = out.filter((s) => s.summary);
    return HttpResponse.json({
      sessions: out.length,
      total_duration_s: out.reduce((a, s) => a + s.duration_s, 0),
      avg_focus_score: completed.length ? Math.round(completed.reduce((a, s) => a + (s.focus_score ?? 0), 0) / completed.length) : 0,
      anomaly_count: out.reduce((a, s) => a + s.anomaly_count, 0),
      high_severity_count: out.reduce((a, s) => a + (s.summary?.anomaly_count_by_level.high ?? 0), 0),
      most_common_activity: "focused_work",
    });
  }),
  http.get(`${B}/analytics/activity-breakdown`, ({ request }) => {
    const out = analyticsFilter(new URL(request.url).searchParams);
    const seconds: Record<string, number> = {};
    for (const s of out) for (const [k, v] of Object.entries(s.summary?.activity_seconds ?? {})) seconds[k] = (seconds[k] ?? 0) + v;
    const total = Object.values(seconds).reduce((a, b) => a + b, 0) || 1;
    const fractions: Record<string, number> = {};
    for (const [k, v] of Object.entries(seconds)) fractions[k] = Number((v / total).toFixed(3));
    return HttpResponse.json({ seconds, fractions });
  }),
  http.get(`${B}/analytics/anomaly-trend`, ({ request }) => {
    const out = analyticsFilter(new URL(request.url).searchParams);
    const byDay = new Map<string, { low: number; medium: number; high: number }>();
    for (const s of out) {
      const day = s.started_at.slice(0, 10);
      const cur = byDay.get(day) ?? { low: 0, medium: 0, high: 0 };
      cur.low += s.summary?.anomaly_count_by_level.low ?? 0;
      cur.medium += s.summary?.anomaly_count_by_level.medium ?? 0;
      cur.high += s.summary?.anomaly_count_by_level.high ?? 0;
      byDay.set(day, cur);
    }
    return HttpResponse.json({ buckets: [...byDay.entries()].sort().map(([bucket_start, v]) => ({ bucket_start, ...v })) });
  }),
  http.get(`${B}/analytics/focus-trend`, ({ request }) => {
    const out = analyticsFilter(new URL(request.url).searchParams);
    const byDay = new Map<string, number[]>();
    for (const s of out) {
      const day = s.started_at.slice(0, 10);
      byDay.set(day, [...(byDay.get(day) ?? []), s.focus_score ?? 0]);
    }
    return HttpResponse.json({ points: [...byDay.entries()].sort().map(([bucket_start, v]) => ({ bucket_start, avg_focus_score: Math.round(v.reduce((a, b) => a + b, 0) / v.length), sessions: v.length })) });
  }),
  http.get(`${B}/analytics/distraction-heatmap`, ({ request }) => {
    const out = analyticsFilter(new URL(request.url).searchParams);
    const cells = [];
    for (let weekday = 0; weekday < 7; weekday++) {
      for (let hour = 0; hour < 24; hour++) {
        const count = out.filter((s) => {
          const d = new Date(s.started_at);
          return (d.getUTCDay() + 6) % 7 === weekday && d.getUTCHours() === hour;
        }).length;
        cells.push({ weekday, hour, count: count * 2 });
      }
    }
    return HttpResponse.json({ cells });
  }),
  http.get(`${B}/analytics/compare`, ({ request }) => {
    const p = new URL(request.url).searchParams;
    const sessionIds = p.get("session_ids")?.split(",").filter(Boolean) ?? [];
    const userIds = p.get("user_ids")?.split(",").filter(Boolean) ?? [];
    let items;
    if (sessionIds.length) {
      items = sessionIds.map((id) => db.sessions.find((s) => s.id === id)).filter(Boolean).map((s) => ({
        id: s!.id, name: `${s!.metadata.exam_name ?? "Session"} (${s!.started_at.slice(0, 10)})`,
        focus_score: s!.focus_score, activity_breakdown: s!.summary?.activity_breakdown ?? {},
        anomaly_count: s!.anomaly_count, max_severity: s!.max_severity, total_duration_s: s!.duration_s,
      }));
    } else {
      items = userIds.map((id) => {
        const mine = db.sessions.filter((s) => s.user_id === id);
        const user = db.users.find((u) => u.id === id);
        return {
          id, name: user?.username ?? id,
          focus_score: mine.length ? Math.round(mine.reduce((a, s) => a + (s.focus_score ?? 0), 0) / mine.length) : 0,
          activity_breakdown: {}, anomaly_count: mine.reduce((a, s) => a + s.anomaly_count, 0),
          max_severity: Math.max(0, ...mine.map((s) => s.max_severity)), total_duration_s: mine.reduce((a, s) => a + s.duration_s, 0),
        };
      });
    }
    return HttpResponse.json({ items });
  }),

  http.get(`${B}/config/profiles`, () => HttpResponse.json(db.profiles.map((p) => ({ name: p.name, description: p.description, is_builtin: ["exam_strict", "workspace_balanced", "self_track"].includes(p.name), rule_count: p.rules.length })))),
  http.post(`${B}/config/profiles`, async ({ request }) => {
    const body = (await request.json()) as typeof db.profiles[number];
    if (db.profiles.some((p) => p.name === body.name)) {
      return HttpResponse.json(
        { detail: [{ loc: ["body", "name"], msg: "Profile name already exists", type: "value_error" }] },
        { status: 422 },
      );
    }
    db.profiles.push(body);
    return HttpResponse.json(body, { status: 201 });
  }),
  http.get(`${B}/config/rules`, ({ request }) => {
    const name = new URL(request.url).searchParams.get("profile") ?? "exam_strict";
    const p = db.profiles.find((x) => x.name === name);
    return p ? HttpResponse.json(p) : err(404, "Profile not found", "not_found");
  }),
  http.put(`${B}/config/rules`, async ({ request }) => {
    const name = new URL(request.url).searchParams.get("profile") ?? "";
    const body = (await request.json()) as typeof db.profiles[number];
    const i = db.profiles.findIndex((x) => x.name === name);
    if (i < 0) return err(404, "Profile not found", "not_found");
    db.profiles[i] = body;
    return HttpResponse.json(body);
  }),
  http.post(`${B}/config/profiles/:name/reset`, ({ params }) => {
    const i = db.profiles.findIndex((x) => x.name === params.name);
    if (i < 0) return err(404, "Profile not found", "not_found");
    db.profiles[i] = defaultProfile(String(params.name), i);
    return HttpResponse.json(db.profiles[i]);
  }),
  http.delete(`${B}/config/profiles/:name`, ({ params }) => {
    if (["exam_strict", "workspace_balanced", "self_track"].includes(String(params.name))) return err(400, "Built-in profiles cannot be deleted", "bad_request");
    db.profiles = db.profiles.filter((p) => p.name !== params.name);
    return new HttpResponse(null, { status: 204 });
  }),
  http.get(`${B}/config/retention`, () => HttpResponse.json({ ...db.retention, ...db.retentionStatus })),
  http.post(`${B}/config/retention/purge`, ({ request }) => {
    const dryRun = new URL(request.url).searchParams.get("dry_run") !== "false";
    const now = new Date();
    const cutoff = new Date(now.getTime() - db.retention.retention_days * 86_400_000);
    const report = { dry_run: dryRun, ran_at: now.toISOString(), cutoff: cutoff.toISOString(), ...db.expired };
    if (!dryRun) {
      db.retentionStatus = { last_purge_at: report.ran_at, last_purged_sessions: db.expired.sessions };
      db.expired = { sessions: 0, uploads: 0, snapshot_bytes: 0, recording_bytes: 0, upload_bytes: 0 };
    }
    return HttpResponse.json(report);
  }),
  http.put(`${B}/config/retention`, async ({ request }) => {
    db.retention = (await request.json()) as typeof db.retention;
    return HttpResponse.json(db.retention);
  }),
  http.get(`${B}/config/signals`, () => HttpResponse.json({ signals: SIGNALS, activity_labels: [...ACTIVITY_LABELS] })),

  http.get(`${B}/webhooks`, () => HttpResponse.json(db.webhooks)),
  http.post(`${B}/webhooks`, async ({ request }) => {
    const body = (await request.json()) as { url: string; event_types: string[]; min_level?: string };
    const hook = { id: uuid(400 + db.webhooks.length), url: body.url, event_types: body.event_types, min_level: body.min_level ?? "low", is_active: true, created_at: new Date().toISOString(), failure_count: 0, last_status: null, last_delivery_at: null, secret: `whsec_${uuid(999).replace(/-/g, "")}` };
    db.webhooks.push(hook);
    return HttpResponse.json(hook, { status: 201 });
  }),
  http.patch(`${B}/webhooks/:id`, async ({ params, request }) => {
    const hook = db.webhooks.find((w) => w.id === params.id);
    if (!hook) return err(404, "Webhook not found", "not_found");
    Object.assign(hook, (await request.json()) as object);
    const { secret: _secret, ...safe } = hook as typeof hook & { secret?: string };
    void _secret;
    return HttpResponse.json(safe);
  }),
  http.delete(`${B}/webhooks/:id`, ({ params }) => {
    db.webhooks = db.webhooks.filter((w) => w.id !== params.id);
    return new HttpResponse(null, { status: 204 });
  }),
  http.post(`${B}/webhooks/:id/test`, () => HttpResponse.json({ delivered: true, status_code: 200, latency_ms: 42, error: null })),
];
