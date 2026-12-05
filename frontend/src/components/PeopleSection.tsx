import type { PeopleOut, PhoneEpisode } from "../types/api";
import { fmtDuration, fmtTime } from "../utils/format";

function sessionOffsetIso(startedAt: string, offsetS: number): string {
  return new Date(Date.parse(startedAt) + offsetS * 1000).toISOString();
}
import { personColor } from "../utils/peopleVisual";
import {
  departuresAndAwayRows,
  formatIntervalTime,
  peopleIntervalsSeconds,
  PRESENCE_FILL,
} from "../utils/peopleTimeline";
import { Empty, Loading } from "./ui";

export function PresenceSwimlane({
  people,
  startedAt,
  durationS,
}: {
  people: PeopleOut;
  startedAt: string;
  durationS: number;
}) {
  const personIds = [...new Set(people.people.map((p) => p.person_id))].sort((a, b) => a - b);
  const intervals = peopleIntervalsSeconds(people, startedAt);
  const span = Math.max(1, durationS);

  return (
    <svg viewBox={`0 0 1000 ${personIds.length * 28 + 16}`} className="mt-2 w-full rounded border" role="img" aria-label="Per-person presence swimlane">
      {personIds.map((pid, row) => {
        const y = 12 + row * 28;
        const label = people.people.find((p) => p.person_id === pid)?.label ?? `P${pid}`;
        return (
          <g key={pid}>
            <text x={4} y={y + 12} className="fill-current text-[10px] font-medium">{label}</text>
            {intervals
              .filter((iv) => iv.person_id === pid)
              .map((iv, idx) => {
                const x = 80 + (iv.startS / span) * 900;
                const w = Math.max(2, ((iv.endS - iv.startS) / span) * 900);
                const fill = PRESENCE_FILL[iv.state];
                return (
                  <rect
                    key={`${pid}-${idx}`}
                    x={x}
                    y={y}
                    width={w}
                    height={18}
                    fill={fill}
                    stroke={iv.state === "away" ? personColor(pid) : "none"}
                    strokeDasharray={iv.state === "away" ? "4 3" : undefined}
                    opacity={iv.state === "absent" ? 0.55 : 0.85}
                  >
                    <title>{`${label} ${iv.state} ${formatIntervalTime(iv.startS)}–${formatIntervalTime(iv.endS)}`}</title>
                  </rect>
                );
              })}
          </g>
        );
      })}
    </svg>
  );
}

export function PeopleSection({
  people,
  phoneEpisodes,
  startedAt,
  durationS,
  loading,
}: {
  people: PeopleOut | undefined;
  phoneEpisodes: PhoneEpisode[] | undefined;
  startedAt: string;
  durationS: number;
  loading?: boolean;
}) {
  if (loading) return <Loading label="Loading people data" />;
  if (!people || (people.people.length === 0 && people.intervals.length === 0)) {
    return <p className="text-sm text-slate-600 dark:text-slate-300">Not tracked</p>;
  }

  const awayRows = departuresAndAwayRows(people, startedAt);
  const episodes = phoneEpisodes ?? [];

  return (
    <div className="space-y-5">
      <div>
        <h3 className="font-semibold">Presence swimlane</h3>
        <p className="text-sm text-slate-600 dark:text-slate-300">Aligned on the same time axis as the activity timeline (0–{fmtDuration(durationS)}).</p>
        <PresenceSwimlane people={people} startedAt={startedAt} durationS={durationS} />
        <ul className="mt-2 flex flex-wrap gap-3 text-xs" aria-label="Presence legend">
          {(["present", "away", "absent"] as const).map((state) => (
            <li key={state} className="flex items-center gap-1">
              <span className="inline-block h-3 w-5 rounded-sm" style={{ backgroundColor: PRESENCE_FILL[state] }} aria-hidden="true" />
              {state}
            </li>
          ))}
        </ul>
      </div>

      <div>
        <h3 className="font-semibold">Departures, returns, and away</h3>
        {awayRows.length === 0 ? (
          <Empty title="No departures or away intervals" />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[560px] border-collapse text-left text-sm">
              <caption className="sr-only">Departures returns and out-of-seat away intervals</caption>
              <thead>
                <tr className="border-b">
                  <th scope="col" className="p-2">Person</th>
                  <th scope="col" className="p-2">Kind</th>
                  <th scope="col" className="p-2">Start</th>
                  <th scope="col" className="p-2">End</th>
                  <th scope="col" className="p-2">Duration</th>
                </tr>
              </thead>
              <tbody>
                {awayRows.map((row, i) => (
                  <tr key={`${row.personId}-${row.startS}-${i}`} className="border-b">
                    <td className="p-2">{row.label}</td>
                    <td className="p-2">{row.state === "absent" ? "Departure" : "Away (in frame)"}</td>
                    <td className="tnum p-2">{fmtTime(sessionOffsetIso(startedAt, row.startS))}</td>
                    <td className="tnum p-2">{fmtTime(sessionOffsetIso(startedAt, row.endS))}</td>
                    <td className="tnum p-2">{fmtDuration(row.durationS)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <div>
        <h3 className="font-semibold">Phone episodes</h3>
        {episodes.length === 0 ? (
          <Empty title="No phone episodes" />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[720px] border-collapse text-left text-sm">
              <caption className="sr-only">Phone use episodes by person</caption>
              <thead>
                <tr className="border-b">
                  <th scope="col" className="p-2">Person</th>
                  <th scope="col" className="p-2">Start</th>
                  <th scope="col" className="p-2">End</th>
                  <th scope="col" className="p-2">Duration</th>
                  <th scope="col" className="p-2">Dominant</th>
                  <th scope="col" className="p-2">Breakdown (s)</th>
                </tr>
              </thead>
              <tbody>
                {episodes.map((ep) => {
                  const label = people.people.find((p) => p.person_id === ep.person_id)?.label ?? `P${ep.person_id}`;
                  const breakdown = Object.entries(ep.interaction_seconds)
                    .filter(([, v]) => v > 0)
                    .map(([k, v]) => `${k}: ${v}`)
                    .join(", ");
                  return (
                    <tr key={ep.id} className="border-b">
                      <td className="p-2">{label}</td>
                      <td className="tnum p-2">{fmtTime(ep.started_at)}</td>
                      <td className="tnum p-2">{ep.ended_at ? fmtTime(ep.ended_at) : "Open"}</td>
                      <td className="tnum p-2">{fmtDuration(ep.duration_s)}</td>
                      <td className="p-2">{ep.interaction}</td>
                      <td className="tnum p-2">{breakdown || "—"}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <div>
        <h3 className="font-semibold">Per-person totals</h3>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[640px] border-collapse text-left text-sm">
            <caption className="sr-only">Per-person presence and phone totals</caption>
            <thead>
              <tr className="border-b">
                <th scope="col" className="p-2">Person</th>
                <th scope="col" className="p-2">Present</th>
                <th scope="col" className="p-2">Away</th>
                <th scope="col" className="p-2">Absent</th>
                <th scope="col" className="p-2">Departures</th>
                <th scope="col" className="p-2">Phone</th>
              </tr>
            </thead>
            <tbody>
              {people.people.map((p) => (
                <tr key={p.person_id} className="border-b">
                  <td className="p-2">{p.label}{p.seat != null && p.seat > 1 ? ` · seat ${p.seat}` : ""}</td>
                  <td className="tnum p-2">{fmtDuration(p.present_s)}</td>
                  <td className="tnum p-2">{fmtDuration(p.away_s)}</td>
                  <td className="tnum p-2">{fmtDuration(p.absent_s)}</td>
                  <td className="tnum p-2">{p.departures}</td>
                  <td className="tnum p-2">{fmtDuration(p.phone_s)} ({p.phone_episodes} episodes)</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}