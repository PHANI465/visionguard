import { Link } from "react-router-dom";
import { Github } from "lucide-react";
import { PublicHeader } from "../components/PublicHeader";
import { REPO_URL } from "../demo/mode";

export const CASE_STUDY_URL = `${REPO_URL}/blob/main/docs/model-release/case-study.md`;
const EVIDENCE_URL = `${REPO_URL}/tree/main/docs/model-release/evidence`;

type Mode = "fixture" | "measured" | "staging drill";

const MODES: { mode: Mode; meaning: string }[] = [
  { mode: "fixture", meaning: "Authored test data. It proves the control flow, never the model's quality." },
  { mode: "measured", meaning: "Real held-out hand landmarks, with both releases run on the same inputs." },
  { mode: "staging drill", meaning: "The server's real session path on an isolated staging environment, sometimes with an injected fault." },
];

function ModeTag({ mode }: { mode: Mode }) {
  const tone =
    mode === "measured"
      ? "border-brand-300 text-brand-700 dark:border-brand-700 dark:text-brand-200"
      : mode === "staging drill"
        ? "border-cue/60 text-ink dark:text-slate-100"
        : "border-slate-300 text-slate-700 dark:border-slate-600 dark:text-slate-300";
  return <span className={`inline-block rounded-full border px-2 py-0.5 text-xs font-semibold ${tone}`}>{mode}</span>;
}

const STEPS = [
  {
    name: "Compare",
    text: "The candidate and the active release score the same inputs: 233,291 held-out hands from 4,105 people (HaGRIDv2 test split), or 120 authored hands in CI.",
  },
  {
    name: "Gate",
    text: "A pinned policy re-scores that evidence. Macro F1 may drop at most 0.01, rude-gesture precision 0.01 and recall 0.02, and latency may grow at most 1.10×. The evidence must name the release that is active right now.",
  },
  {
    name: "Activate",
    text: "The artifact is re-verified, then the release pointer and its audit event commit in one SQLite transaction, guarded by a generation check. Each new session records the release it bound.",
  },
  {
    name: "Watch",
    text: "A shadow replay feeds the other release the same landmarks without touching what the session emits. An alarm needs two consecutive 5-second windows over the limits, with at least 20 samples each.",
  },
  {
    name: "Roll back",
    text: "One transaction moves the pointer back and, when the operator cites an alarm, records it. New sessions get the previous release; a running session keeps the one it started with.",
  },
] as const;

const DRILL = [
  ["0.0 s", "Fixture releases, gate evidence and the baseline are set up."],
  ["0.3 s", "Shadow check before activation: the baseline drives a session, the candidate is shadowed. Healthy."],
  ["48.4 s", "The candidate passes the gate and is activated. The incident window opens."],
  ["48.5 s", "A new session runs the candidate, which carries an injected fault: +25 ms per call, and every 4th call fails."],
  ["90.1 s", "The alarm stands (it was raised 10 s into the replay). The operator rolls back, citing it."],
  ["110.7 s", "A new session after the rollback runs the baseline and is healthy again. Recovered."],
] as const;

const RESULTS: { value: string; label: string; detail: string; mode: Mode }[] = [
  { value: "Blocked", label: "A broken candidate", detail: "peace and middle finger swapped: macro F1 1.000 → 0.750, activation refused, pointer unchanged", mode: "fixture" },
  { value: "0.990", label: "Gesture accuracy", detail: "the 8 gestures in use, 233,291 held-out hands, re-measured three times", mode: "measured" },
  { value: "Pass", label: "A threshold candidate", detail: "macro F1 0.98327 → 0.98330, rude-gesture recall 0.9684 → 0.9692, same model weights", mode: "measured" },
  { value: "24.7 %", label: "Error rate the alarm saw", detail: "25 % injected; p95 latency +25.8 ms against +25 ms injected", mode: "staging drill" },
  { value: "62.3 s", label: "Activation to verified recovery", detail: "two 300-frame replay sessions on one laptop; a drill, not a response-time target", mode: "staging drill" },
];

const LIMITS = [
  "One staging host, no production traffic, and every activation so far was on fixture releases.",
  "The measured candidates change per-class thresholds on the same weights, so the gate has never compared two trained models on real data.",
  "Rollback reaches new sessions only. A session that is already running is not rescued.",
  "The model in the Try live page is a separate browser file; this workflow does not touch it.",
];

export default function Release() {
  return (
    <div className="min-h-screen">
      <PublicHeader />

      <main id="main" className="mx-auto max-w-7xl px-4 pb-16 sm:px-6">
        <section className="max-w-4xl pt-4 lg:pt-8">
          <h1 className="display text-4xl sm:text-5xl lg:text-6xl">
            <span className="sm:block">Ship a model update.</span> <span className="sm:block">Take it back in one step.</span>
          </h1>
          <p className="mt-4 max-w-2xl text-lg text-slate-700 dark:text-slate-300">
            VisionGuard's rude-gesture alert depends on a small gesture classifier that runs on the server's CPU. This is
            the release workflow around it, run on an isolated staging environment: a candidate is activated only if a
            pinned gate passes on paired evidence, every session records which release it ran, and rollback is one
            audited step.
          </p>
          <div className="mt-6 flex flex-wrap gap-2">
            <a href={CASE_STUDY_URL} className="btn px-5 py-3 text-base" target="_blank" rel="noreferrer">
              Read the case study
            </a>
            <a href={EVIDENCE_URL} className="btn-secondary px-5 py-3 text-base" target="_blank" rel="noreferrer">
              See the evidence logs
            </a>
          </div>
        </section>

        <section aria-labelledby="modes" className="mt-12 max-w-3xl">
          <h2 id="modes" className="text-lg font-semibold">Every number says how it was measured</h2>
          <dl className="mt-3 space-y-2 text-sm">
            {MODES.map(({ mode, meaning }) => (
              <div key={mode} className="grid gap-1 sm:grid-cols-[7.5rem_minmax(0,1fr)] sm:items-baseline sm:gap-3">
                <dt><ModeTag mode={mode} /></dt>
                <dd className="text-slate-700 dark:text-slate-300">{meaning}</dd>
              </div>
            ))}
          </dl>
        </section>

        <section aria-labelledby="path" className="mt-16 grid gap-10 lg:grid-cols-2 lg:gap-12">
          <div>
            <h2 id="path" className="display text-2xl sm:text-3xl">The path a release takes</h2>
            <ol className="mt-6 space-y-5">
              {STEPS.map((step, i) => (
                <li key={step.name} className="grid grid-cols-[2rem_minmax(0,1fr)] gap-3">
                  <span aria-hidden="true" className="display tnum text-xl text-brand-600 dark:text-brand-300">{i + 1}</span>
                  <div>
                    <h3 className="font-semibold">{step.name}</h3>
                    <p className="mt-1 text-sm text-slate-700 dark:text-slate-300">{step.text}</p>
                  </div>
                </li>
              ))}
            </ol>
          </div>

          <div>
            <h2 id="drill" className="display text-2xl sm:text-3xl">The rollback drill</h2>
            <p className="mt-3 text-sm text-slate-700 dark:text-slate-300">
              One run of the scripted drill, times from its start. <ModeTag mode="staging drill" />
            </p>
            <ol aria-labelledby="drill" className="mt-5 border-l-2 border-slate-200 dark:border-slate-800">
              {DRILL.map(([time, text]) => (
                <li key={time} className="relative pb-4 pl-5 last:pb-0">
                  <span aria-hidden="true" className="absolute -left-[5px] top-1.5 h-2 w-2 rounded-full bg-track" />
                  <p className="text-sm">
                    <span className="tnum font-semibold">{time}</span>{" "}
                    <span className="text-slate-700 dark:text-slate-300">{text}</span>
                  </p>
                </li>
              ))}
            </ol>
          </div>
        </section>

        <section aria-labelledby="results" className="mt-16 max-w-4xl">
          <h2 id="results" className="display text-2xl sm:text-3xl">Measured, not claimed</h2>
          <dl className="mt-6 divide-y divide-slate-200 border-y border-slate-200 dark:divide-slate-800 dark:border-slate-800">
            {RESULTS.map(({ value, label, detail, mode }) => (
              <div key={label} className="grid gap-1 py-3 sm:grid-cols-[10rem_minmax(0,1fr)] sm:items-baseline sm:gap-4">
                <dt className="row-start-2 text-sm sm:col-start-2 sm:row-start-1">
                  <span className="font-semibold">{label}</span> <ModeTag mode={mode} />
                  <span className="mt-0.5 block text-slate-600 dark:text-slate-400">{detail}</span>
                </dt>
                <dd className="display tnum row-start-1 text-2xl sm:col-start-1 sm:text-3xl">{value}</dd>
              </div>
            ))}
          </dl>
        </section>

        <section aria-labelledby="limits" className="mt-16 max-w-3xl">
          <h2 id="limits" className="display text-2xl sm:text-3xl">What it does not show</h2>
          <ul className="mt-4 list-disc space-y-2 pl-5 text-slate-700 dark:text-slate-300">
            {LIMITS.map((limit) => (
              <li key={limit}>{limit}</li>
            ))}
          </ul>
          <div className="mt-8 flex flex-wrap gap-2">
            <Link to="/try" className="btn">Try the models on your camera</Link>
            <a href={REPO_URL} className="btn-secondary" target="_blank" rel="noreferrer">
              <Github size={16} aria-hidden="true" /> Read the source
            </a>
          </div>
        </section>
      </main>

      <footer className="border-t border-slate-200 dark:border-slate-800">
        <p className="mx-auto max-w-7xl px-4 py-6 text-xs text-slate-600 sm:px-6 dark:text-slate-400">
          Figures from the project's evidence logs (phases VG-01 to VG-06). Held-out landmarks from HaGRIDv2 (CC BY-SA 4.0);
          no camera footage, faces or subject identifiers were used.
        </p>
      </footer>
    </div>
  );
}
