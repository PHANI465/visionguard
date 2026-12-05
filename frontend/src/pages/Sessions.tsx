import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { useSessions } from "../api/endpoints";
import { Empty, ErrorState, Loading } from "../components/ui";
import { fmtDate, fmtDuration } from "../utils/format";
import { errorMessage } from "../api/client";
import type { SessionListItem } from "../types/api";

function peopleCount(s: SessionListItem): number {
  return s.summary?.people_count ?? s.live?.people ?? 0;
}
function phoneSeconds(s: SessionListItem): number {
  return s.summary?.phone_seconds ?? 0;
}
type ClientSortKey = "people" | "phone";

function useDebounced(value: string, ms = 300): string {
  const [v, setV] = useState(value);
  useEffect(() => {
    const t = setTimeout(() => setV(value), ms);
    return () => clearTimeout(t);
  }, [value, ms]);
  return v;
}

export default function Sessions() {
  const [params, setParams] = useSearchParams();
  const page = Number(params.get("page") ?? 1);
  const status = params.get("status") ?? "";
  const from = params.get("from") ?? "";
  const to = params.get("to") ?? "";
  const minAnomalies = params.get("min_anomalies") ?? "";
  const sort = params.get("sort") ?? "-started_at";
  const [searchInput, setSearchInput] = useState(params.get("q") ?? "");
  const q = useDebounced(searchInput);
  useEffect(() => {
    if (q !== (params.get("q") ?? "")) {
      const next = new URLSearchParams(params);
      if (q) next.set("q", q); else next.delete("q");
      next.set("page", "1");
      setParams(next, { replace: true });
    }
  }, [q, params, setParams]);

  const set = (key: string, value: string) => {
    const next = new URLSearchParams(params);
    if (value) next.set(key, value); else next.delete(key);
    if (key !== "page") next.set("page", "1");
    setParams(next);
  };

  const queryParams: Record<string, unknown> = { page, page_size: 10, sort };
  if (status) queryParams.status = status;
  if (from) queryParams.from = from;
  if (to) queryParams.to = to;
  if (q) queryParams.q = q;
  if (minAnomalies) queryParams.min_anomalies = Number(minAnomalies);
  const { data, isLoading, isError, error, refetch } = useSessions(queryParams);
  const totalPages = data ? Math.max(1, Math.ceil(data.total / data.page_size)) : 1;
  const [clientSort, setClientSort] = useState<{ key: ClientSortKey; dir: "asc" | "desc" } | null>(null);
  const toggleClientSort = (key: ClientSortKey) => {
    setClientSort((prev) => {
      if (prev?.key !== key) return { key, dir: "desc" };
      return { key, dir: prev.dir === "desc" ? "asc" : "desc" };
    });
  };
  const rows = useMemo(() => {
    const items = [...(data?.items ?? [])];
    if (!clientSort) return items;
    const pick = clientSort.key === "people" ? peopleCount : phoneSeconds;
    items.sort((a, b) => (clientSort.dir === "asc" ? pick(a) - pick(b) : pick(b) - pick(a)));
    return items;
  }, [data?.items, clientSort]);

  return (
    <div className="space-y-4">
      <h1 className="text-2xl font-bold">Session History</h1>
      <form className="card grid gap-3 p-4 md:grid-cols-5" aria-label="Filter sessions" onSubmit={(e) => e.preventDefault()}>
        <div>
          <label className="label" htmlFor="f-status">Status</label>
          <select id="f-status" className="input" value={status} onChange={(e) => set("status", e.target.value)}>
            <option value="">All</option>
            <option value="active">Active</option>
            <option value="completed">Completed</option>
            <option value="error">Error</option>
          </select>
        </div>
        <div>
          <label className="label" htmlFor="f-from">From</label>
          <input id="f-from" type="date" className="input" value={from} onChange={(e) => set("from", e.target.value)} />
        </div>
        <div>
          <label className="label" htmlFor="f-to">To</label>
          <input id="f-to" type="date" className="input" value={to} onChange={(e) => set("to", e.target.value)} />
        </div>
        <div>
          <label className="label" htmlFor="f-min">Min anomalies</label>
          <input id="f-min" type="number" min={0} className="input" value={minAnomalies} onChange={(e) => set("min_anomalies", e.target.value)} />
        </div>
        <div>
          <label className="label" htmlFor="f-q">Search metadata</label>
          <input id="f-q" className="input" placeholder="exam or student id" value={searchInput} onChange={(e) => setSearchInput(e.target.value)} />
        </div>
        <div>
          <label className="label" htmlFor="f-sort">Sort</label>
          <select id="f-sort" className="input" value={sort} onChange={(e) => set("sort", e.target.value)}>
            <option value="-started_at">Newest first</option>
            <option value="started_at">Oldest first</option>
            <option value="-focus_score">Focus score</option>
            <option value="-anomaly_count">Anomaly count</option>
          </select>
        </div>
      </form>

      {isLoading && <Loading label="Loading sessions" />}
      {isError && <ErrorState message={errorMessage(error)} onRetry={() => void refetch()} />}
      {!isLoading && !isError && data?.items.length === 0 && <Empty title="No sessions match these filters" />}
      {!isLoading && !isError && data && data.items.length > 0 && (
        <>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[720px] border-collapse text-left text-sm">
              <caption className="sr-only">Past and active monitoring sessions</caption>
              <thead>
                <tr className="border-b">
                  <th scope="col" className="p-2">Date</th>
                  <th scope="col" className="p-2">Duration</th>
                  <th scope="col" className="p-2">Profile</th>
                  <th scope="col" className="p-2">Focus score</th>
                  <th scope="col" className="p-2">Anomalies</th>
                  <th
                    scope="col"
                    className="p-2"
                    aria-sort={clientSort?.key === "people" ? (clientSort.dir === "asc" ? "ascending" : "descending") : "none"}
                  >
                    <button type="button" className="font-inherit underline" onClick={() => toggleClientSort("people")}>
                      People
                    </button>
                  </th>
                  <th
                    scope="col"
                    className="p-2"
                    aria-sort={clientSort?.key === "phone" ? (clientSort.dir === "asc" ? "ascending" : "descending") : "none"}
                  >
                    <button type="button" className="font-inherit underline" onClick={() => toggleClientSort("phone")}>
                      Phone time
                    </button>
                  </th>
                  <th scope="col" className="p-2">Status</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((s) => (
                  <tr key={s.id} className="border-b hover:bg-slate-100 dark:hover:bg-slate-900">
                    <td className="p-2"><Link className="underline" to={`/sessions/${s.id}`}>{fmtDate(s.started_at)}</Link></td>
                    <td className="tnum p-2">{fmtDuration(s.duration_s)}</td>
                    <td className="p-2">{s.rules_profile}</td>
                    <td className="tnum p-2">{s.focus_score === null ? "—" : Math.round(s.focus_score)}</td>
                    <td className="tnum p-2">{s.anomaly_count}</td>
                    <td className="tnum p-2">{peopleCount(s)}</td>
                    <td className="tnum p-2">{fmtDuration(phoneSeconds(s))}</td>
                    <td className="p-2">{s.status}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <nav aria-label="Pagination" className="flex items-center gap-3">
            <button type="button" className="btn-secondary" disabled={page <= 1} onClick={() => set("page", String(page - 1))}>Previous</button>
            <span className="tnum text-sm">Page {page} of {totalPages} ({data.total} sessions)</span>
            <button type="button" className="btn-secondary" disabled={page >= totalPages} onClick={() => set("page", String(page + 1))}>Next</button>
          </nav>
        </>
      )}
    </div>
  );
}
