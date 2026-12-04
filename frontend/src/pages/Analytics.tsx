import { useQuery } from "@tanstack/react-query";
import { Fragment, useMemo, useState } from "react";
import {
  Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, Pie, PieChart,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { analyticsApi, keys, useProfiles, useSessions, useUserDirectory } from "../api/endpoints";
import { Empty, ErrorState, HiddenVisual, Loading, Stat } from "../components/ui";
import { errorMessage } from "../api/client";
import { fmtDuration, LABEL_COLORS, labelText } from "../utils/format";

const WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];

export function Heatmap({ cells }: { cells: { weekday: number; hour: number; count: number }[] }) {
  const max = Math.max(1, ...cells.map((c) => c.count));
  const byKey = new Map(cells.map((c) => [`${c.weekday}-${c.hour}`, c.count]));
  return (
    <div>
      <div aria-hidden="true" className="overflow-x-auto">
        <div className="grid min-w-[720px]" style={{ gridTemplateColumns: `48px repeat(24, 1fr)` }} role="presentation">
          <span />
          {Array.from({ length: 24 }, (_, h) => (
            <span key={h} className="tnum text-center text-xs">{h}</span>
          ))}
          {WEEKDAYS.map((day, weekday) => (
            <Fragment key={day}>
              <span className="text-xs font-medium">{day}</span>
              {Array.from({ length: 24 }, (_, hour) => {
                const count = byKey.get(`${weekday}-${hour}`) ?? 0;
                return (
                  <span
                    key={`${weekday}-${hour}`}
                    title={`${day} ${hour}:00 — ${count} distractions`}
                    className="m-px h-5 rounded-sm"
                    style={{ backgroundColor: `rgba(220,38,38,${count === 0 ? 0.06 : 0.15 + (count / max) * 0.85}` }}
                  />
                );
              })}
            </Fragment>
          ))}
        </div>
      </div>
      <table className="mt-3 w-full text-left text-sm">
        <caption>Distraction heatmap data (accessible table)</caption>
        <thead>
          <tr><th scope="col">Weekday</th><th scope="col">Peak hour</th><th scope="col">Peak count</th><th scope="col">Total</th></tr>
        </thead>
        <tbody>
          {WEEKDAYS.map((day, weekday) => {
            const row = cells.filter((c) => c.weekday === weekday);
            const peak = row.reduce((a, b) => (b.count > a.count ? b : a), { hour: 0, count: 0 });
            return (
              <tr key={day}>
                <td>{day}</td>
                <td className="tnum">{peak.hour}:00</td>
                <td className="tnum">{peak.count}</td>
                <td className="tnum">{row.reduce((a, c) => a + c.count, 0)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export default function Analytics() {
  const [from, setFrom] = useState("");
  const [to, setTo] = useState("");
  const [userId, setUserId] = useState("");
  const [profile, setProfile] = useState("");
  const [compareMode, setCompareMode] = useState<"sessions" | "users">("sessions");
  const [pickA, setPickA] = useState("");
  const [pickB, setPickB] = useState("");
  const profiles = useProfiles();
  const users = useUserDirectory();
  const sessionsList = useSessions({ page: 1, page_size: 50 });

  const params: Record<string, unknown> = {};
  if (from) params.from = from;
  if (to) params.to = to;
  if (userId) params.user_id = userId;
  if (profile) params.rules_profile = profile;

  const summary = useQuery({ queryKey: keys.analytics("summary", params), queryFn: () => analyticsApi.summary(params) });
  const breakdown = useQuery({ queryKey: keys.analytics("breakdown", params), queryFn: () => analyticsApi.breakdown(params) });
  const anomalyTrend = useQuery({ queryKey: keys.analytics("anomaly-trend", params), queryFn: () => analyticsApi.anomalyTrend({ ...params, granularity: "day" }) });
  const focusTrend = useQuery({ queryKey: keys.analytics("focus-trend", params), queryFn: () => analyticsApi.focusTrend({ ...params, granularity: "day" }) });
  const heatmap = useQuery({ queryKey: keys.analytics("heatmap", params), queryFn: () => analyticsApi.heatmap(params) });

  const compareParams: Record<string, unknown> =
    compareMode === "sessions" ? { session_ids: [pickA, pickB].filter(Boolean).join(",") } : { user_ids: [pickA, pickB].filter(Boolean).join(",") };
  const compareReady = Boolean(pickA && pickB && pickA !== pickB);
  const compare = useQuery({
    queryKey: keys.analytics("compare", compareParams),
    queryFn: () => analyticsApi.compare(compareParams),
    enabled: compareReady,
  });

  const pieData = useMemo(
    () => Object.entries(breakdown.data?.fractions ?? {}).map(([k, v]) => ({ name: labelText(k), value: v, key: k })),
    [breakdown.data],
  );
  const anyError = summary.error ?? breakdown.error ?? anomalyTrend.error ?? focusTrend.error ?? heatmap.error;
  const anyLoading = summary.isLoading || breakdown.isLoading || anomalyTrend.isLoading || focusTrend.isLoading || heatmap.isLoading;

  return (
    <div className="space-y-5">
      <h1 className="text-2xl font-bold">Analytics</h1>
      <form className="card grid gap-3 p-4 md:grid-cols-4" aria-label="Analytics filters" onSubmit={(e) => e.preventDefault()}>
        <div>
          <label className="label" htmlFor="a-from">From</label>
          <input id="a-from" type="date" className="input" value={from} onChange={(e) => setFrom(e.target.value)} />
        </div>
        <div>
          <label className="label" htmlFor="a-to">To</label>
          <input id="a-to" type="date" className="input" value={to} onChange={(e) => setTo(e.target.value)} />
        </div>
        <div>
          <label className="label" htmlFor="a-user">User</label>
          <select id="a-user" className="input" value={userId} onChange={(e) => setUserId(e.target.value)}>
            <option value="">All users</option>
            {(users.data ?? []).map((u) => <option key={u.id} value={u.id}>{u.username}</option>)}
          </select>
        </div>
        <div>
          <label className="label" htmlFor="a-profile">Rules profile</label>
          <select id="a-profile" className="input" value={profile} onChange={(e) => setProfile(e.target.value)}>
            <option value="">All profiles</option>
            {(profiles.data ?? []).map((p) => <option key={p.name} value={p.name}>{p.name}</option>)}
          </select>
        </div>
      </form>

      {anyLoading && <Loading label="Loading analytics" />}
      {anyError && <ErrorState message={errorMessage(anyError)} onRetry={() => void summary.refetch()} />}
      {!anyLoading && !anyError && summary.data && (
        <>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <Stat label="Sessions" value={summary.data.sessions} />
            <Stat label="Total duration" value={fmtDuration(summary.data.total_duration_s)} />
            <Stat label="Avg focus score" value={summary.data.avg_focus_score === null ? "—" : `${Math.round(summary.data.avg_focus_score)}%`} />
            <Stat label="Anomalies (high)" value={`${summary.data.anomaly_count} (${summary.data.high_severity_count})`} />
          </div>

          <div className="grid gap-4 lg:grid-cols-2">
            <section className="card p-4" aria-label="Activity breakdown chart">
              <h2 className="font-semibold">Activity breakdown</h2>
              {pieData.length === 0 ? <Empty title="No activity in this range" /> : (
                <>
                  <HiddenVisual>
                    <ResponsiveContainer width="100%" height={260}>
                      <PieChart>
                        <Pie data={pieData} dataKey="value" nameKey="name" outerRadius={90} label>
                          {pieData.map((d) => <Cell key={d.key} fill={LABEL_COLORS[d.key as keyof typeof LABEL_COLORS] ?? "#64748b"} />)}
                        </Pie>
                        <Tooltip />
                      </PieChart>
                    </ResponsiveContainer>
                  </HiddenVisual>
                  <ul className="text-sm">
                    {pieData.map((d) => <li key={d.key}>{d.name}: <span className="tnum">{Math.round(d.value * 100)}%</span></li>)}
                  </ul>
                </>
              )}
            </section>

            <section className="card p-4" aria-label="Focus trend chart">
              <h2 className="font-semibold">Focus trend</h2>
              {(focusTrend.data?.points.length ?? 0) === 0 ? <Empty title="No focus data in this range" /> : (
                <>
                  <HiddenVisual>
                    <ResponsiveContainer width="100%" height={260}>
                      <LineChart data={focusTrend.data!.points}>
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis dataKey="bucket_start" />
                        <YAxis domain={[0, 100]} />
                        <Tooltip />
                        <Line type="monotone" dataKey="avg_focus_score" name="Avg focus" stroke="#16a34a" />
                      </LineChart>
                    </ResponsiveContainer>
                  </HiddenVisual>
                  <table className="w-full text-left text-sm">
                    <caption className="sr-only">Focus trend data</caption>
                    <thead><tr><th scope="col">Day</th><th scope="col">Avg focus</th><th scope="col">Sessions</th></tr></thead>
                    <tbody>
                      {focusTrend.data!.points.slice(0, 7).map((p) => (
                        <tr key={p.bucket_start}><td>{p.bucket_start}</td><td className="tnum">{p.avg_focus_score}%</td><td className="tnum">{p.sessions}</td></tr>
                      ))}
                    </tbody>
                  </table>
                </>
              )}
            </section>
          </div>

          <section className="card p-4" aria-label="Anomaly frequency chart">
            <h2 className="font-semibold">Anomaly frequency by severity</h2>
            {(anomalyTrend.data?.buckets.length ?? 0) === 0 ? <Empty title="No anomalies in this range" /> : (
              <>
                <HiddenVisual>
                  <ResponsiveContainer width="100%" height={260}>
                    <BarChart data={anomalyTrend.data!.buckets}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="bucket_start" />
                      <YAxis />
                      <Tooltip />
                      <Legend />
                      <Bar dataKey="low" stackId="a" fill="#eab308" name="Low" />
                      <Bar dataKey="medium" stackId="a" fill="#f97316" name="Medium" />
                      <Bar dataKey="high" stackId="a" fill="#dc2626" name="High" />
                    </BarChart>
                  </ResponsiveContainer>
                </HiddenVisual>
                <table className="w-full text-left text-sm">
                  <caption className="sr-only">Anomaly frequency data</caption>
                  <thead><tr><th scope="col">Day</th><th scope="col">Low</th><th scope="col">Medium</th><th scope="col">High</th></tr></thead>
                  <tbody>
                    {anomalyTrend.data!.buckets.slice(0, 7).map((b) => (
                      <tr key={b.bucket_start}><td>{b.bucket_start}</td><td className="tnum">{b.low}</td><td className="tnum">{b.medium}</td><td className="tnum">{b.high}</td></tr>
                    ))}
                  </tbody>
                </table>
              </>
            )}
          </section>

          <section className="card p-4" aria-label="Distraction heatmap">
            <h2 className="font-semibold">Distraction heatmap (hour × weekday)</h2>
            <Heatmap cells={heatmap.data?.cells ?? []} />
          </section>

          <section className="card p-4" aria-label="Compare">
            <h2 className="font-semibold">Compare mode</h2>
            <div className="mt-3 grid gap-3 md:grid-cols-3">
              <div>
                <label className="label" htmlFor="c-mode">Compare</label>
                <select id="c-mode" className="input" value={compareMode} onChange={(e) => { setCompareMode(e.target.value as never); setPickA(""); setPickB(""); }}>
                  <option value="sessions">Two sessions</option>
                  <option value="users">Two users</option>
                </select>
              </div>
              {compareMode === "sessions" ? (
                <>
                  <div>
                    <label className="label" htmlFor="c-a">First session</label>
                    <select id="c-a" className="input" value={pickA} onChange={(e) => setPickA(e.target.value)}>
                      <option value="">Select…</option>
                      {(sessionsList.data?.items ?? []).map((s) => <option key={s.id} value={s.id}>{String(s.metadata.exam_name ?? "Session")} · {s.started_at.slice(0, 10)}</option>)}
                    </select>
                  </div>
                  <div>
                    <label className="label" htmlFor="c-b">Second session</label>
                    <select id="c-b" className="input" value={pickB} onChange={(e) => setPickB(e.target.value)}>
                      <option value="">Select…</option>
                      {(sessionsList.data?.items ?? []).map((s) => <option key={s.id} value={s.id}>{String(s.metadata.exam_name ?? "Session")} · {s.started_at.slice(0, 10)}</option>)}
                    </select>
                  </div>
                </>
              ) : (
                <>
                  <div>
                    <label className="label" htmlFor="c-a">First user</label>
                    <select id="c-a" className="input" value={pickA} onChange={(e) => setPickA(e.target.value)}>
                      <option value="">Select…</option>
                      {(users.data ?? []).map((u) => <option key={u.id} value={u.id}>{u.username}</option>)}
                    </select>
                  </div>
                  <div>
                    <label className="label" htmlFor="c-b">Second user</label>
                    <select id="c-b" className="input" value={pickB} onChange={(e) => setPickB(e.target.value)}>
                      <option value="">Select…</option>
                      {(users.data ?? []).map((u) => <option key={u.id} value={u.id}>{u.username}</option>)}
                    </select>
                  </div>
                </>
              )}
            </div>
            {!compareReady && <p className="mt-3 text-sm">Pick two different {compareMode} to compare them side by side.</p>}
            {compare.isLoading && <Loading label="Loading comparison" />}
            {compare.isError && <ErrorState message={errorMessage(compare.error)} onRetry={() => void compare.refetch()} />}
            {compare.data && (
              <>
                <div className="mt-3 grid gap-3 md:grid-cols-2">
                  {compare.data.items.map((item) => (
                    <div key={item.id} className="rounded border p-3">
                      <h3 className="font-semibold">{item.name}</h3>
                      <p className="tnum text-sm">Focus {item.focus_score === null ? "—" : `${Math.round(item.focus_score)}%`} · Anomalies {item.anomaly_count} · Max severity {Math.round(item.max_severity * 100)} · {fmtDuration(item.total_duration_s)}</p>
                    </div>
                  ))}
                </div>
                <HiddenVisual className="mt-3">
                  <ResponsiveContainer width="100%" height={220}>
                    <BarChart data={compare.data.items}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="name" />
                      <YAxis />
                      <Tooltip />
                      <Legend />
                      <Bar dataKey="focus_score" name="Focus score" fill="#16a34a" />
                      <Bar dataKey="anomaly_count" name="Anomalies" fill="#dc2626" />
                    </BarChart>
                  </ResponsiveContainer>
                </HiddenVisual>
                <table className="mt-2 w-full text-left text-sm">
                  <caption className="sr-only">Comparison data</caption>
                  <thead><tr><th scope="col">Name</th><th scope="col">Focus</th><th scope="col">Anomalies</th><th scope="col">Duration</th></tr></thead>
                  <tbody>
                    {compare.data.items.map((item) => (
                      <tr key={item.id}><td>{item.name}</td><td className="tnum">{item.focus_score === null ? "—" : `${Math.round(item.focus_score)}%`}</td><td className="tnum">{item.anomaly_count}</td><td className="tnum">{fmtDuration(item.total_duration_s)}</td></tr>
                    ))}
                  </tbody>
                </table>
              </>
            )}
          </section>
        </>
      )}
    </div>
  );
}
