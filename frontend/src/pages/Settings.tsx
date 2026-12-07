import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { errorMessage, validationMessages } from "../api/client";
import {
  configApi, keys, usersApi, useProfiles, useRetention, useRules, useSignals, useUsers, useWebhooks, webhooksApi,
} from "../api/endpoints";
import { Empty, ErrorState, Loading } from "../components/ui";
import { useAuthStore } from "../store/auth";
import { useCameraDefaults, useUiStore } from "../store/ui";
import type { PurgeReport, Retention, RetentionInfo, Role, Rule, RuleProfile } from "../types/api";
import { ruleProfileSchema, zodFieldMessages } from "../types/api";
import { fmtDate } from "../utils/format";
import { downloadProfileJson, readJsonFile } from "../utils/rulesProfileIo";

type Tab = "rules" | "webhooks" | "camera" | "users" | "retention";

function RulesTab() {
  const profiles = useProfiles();
  const [name, setName] = useState("exam_strict");
  const rulesQuery = useRules(name);
  const signals = useSignals();
  const [draft, setDraft] = useState<RuleProfile | null>(null);
  const [importErrors, setImportErrors] = useState<string[]>([]);
  const [importMode, setImportMode] = useState<"new" | "current">("new");
  const fileRef = useRef<HTMLInputElement>(null);
  const toast = useUiStore((s) => s.toast);
  const qc = useQueryClient();
  useEffect(() => { if (rulesQuery.data) setDraft(structuredClone(rulesQuery.data)); }, [rulesQuery.data]);

  const save = useMutation({
    mutationFn: () => configApi.saveRules(name, draft!),
    onSuccess: () => { setImportErrors([]); toast("Rules saved"); void qc.invalidateQueries({ queryKey: ["rules", name] }); },
    onError: (e) => {
      const msgs = validationMessages(e);
      if (msgs.length) setImportErrors(msgs);
      toast(errorMessage(e), "error");
    },
  });
  const reset = useMutation({
    mutationFn: () => configApi.resetProfile(name),
    onSuccess: (p) => { setDraft(p); toast("Profile reset to built-in defaults"); },
    onError: (e) => toast(errorMessage(e), "error"),
  });
  const createCustom = useMutation({
    mutationFn: () => {
      const base = draft!;
      return configApi.createProfile({ ...base, name: `${name}_copy`, description: `Copy of ${name}` });
    },
    onSuccess: (p) => { toast(`Created ${p.name}`); void qc.invalidateQueries({ queryKey: ["profiles"] }); setName(p.name); },
    onError: (e) => toast(errorMessage(e), "error"),
  });
  const removeProfile = useMutation({
    mutationFn: () => configApi.deleteProfile(name),
    onSuccess: () => { toast("Profile deleted"); void qc.invalidateQueries({ queryKey: ["profiles"] }); setName("exam_strict"); },
    onError: (e) => toast(errorMessage(e), "error"),
  });
  const downloadJson = useMutation({
    mutationFn: () => configApi.rules(name),
    onSuccess: (profile) => { downloadProfileJson(profile); toast("Downloaded rules JSON"); },
    onError: (e) => toast(errorMessage(e), "error"),
  });
  const importJson = useMutation({
    mutationFn: async (file: File) => {
      setImportErrors([]);
      let raw: unknown;
      try {
        raw = await readJsonFile(file);
      } catch {
        const msg = "File is not valid JSON";
        setImportErrors([msg]);
        throw new Error(msg);
      }
      const parsed = ruleProfileSchema.safeParse(raw);
      if (!parsed.success) {
        const msgs = zodFieldMessages(parsed.error);
        setImportErrors(msgs);
        throw new Error("Import validation failed");
      }
      if (importMode === "new") return configApi.createProfile(parsed.data);
      const body = { ...parsed.data, name };
      return configApi.saveRules(name, body);
    },
    onSuccess: (profile) => {
      setImportErrors([]);
      setDraft(structuredClone(profile));
      setName(profile.name);
      toast(importMode === "new" ? `Imported profile ${profile.name}` : `Replaced rules for ${profile.name}`);
      void qc.invalidateQueries({ queryKey: ["profiles"] });
      void qc.invalidateQueries({ queryKey: ["rules", profile.name] });
    },
    onError: (e) => {
      const msgs = validationMessages(e);
      if (msgs.length) setImportErrors(msgs);
    },
  });

  const onImportFile = (file: File | undefined) => {
    if (!file) return;
    importJson.mutate(file);
    if (fileRef.current) fileRef.current.value = "";
  };

  const patchRule = (id: string, patch: Partial<Rule>) =>
    setDraft((d) => (d ? { ...d, rules: d.rules.map((r) => (r.id === id ? { ...r, ...patch } : r)) } : d));
  const addRule = () =>
    setDraft((d) =>
      d ? { ...d, rules: [...d.rules, { id: `rule_${d.rules.length + 1}`, description: "New rule", signal: signals.data?.signals[0]?.name ?? "phone_visible", op: "==", value: true, min_duration_s: 1, severity: 0.5, cooldown_s: 10, enabled: true }] } : d,
    );

  if (profiles.isLoading || rulesQuery.isLoading) return <Loading label="Loading rules" />;
  if (profiles.isError || rulesQuery.isError) return <ErrorState message={errorMessage(profiles.error ?? rulesQuery.error)} onRetry={() => void rulesQuery.refetch()} />;
  if (!draft) return <Empty title="No profile selected" />;
  const signalType = (signal: string) => signals.data?.signals.find((s) => s.name === signal)?.type ?? "bool";

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end gap-3">
        <div>
          <label className="label" htmlFor="rule-profile">Profile</label>
          <select id="rule-profile" className="input" value={name} onChange={(e) => setName(e.target.value)}>
            {(profiles.data ?? []).map((p) => <option key={p.name} value={p.name}>{p.name} ({p.rule_count} rules)</option>)}
          </select>
        </div>
        <button type="button" className="btn" onClick={() => save.mutate()} disabled={save.isPending}>Save rules</button>
        <button type="button" className="btn-secondary" onClick={() => reset.mutate()}>Reset built-in</button>
        <button type="button" className="btn-secondary" onClick={() => createCustom.mutate()}>Create custom copy</button>
        <button type="button" className="btn-danger" onClick={() => removeProfile.mutate()}>Delete custom</button>
        <button type="button" className="btn-secondary" onClick={() => downloadJson.mutate()} disabled={downloadJson.isPending}>
          Download JSON
        </button>
        <input
          ref={fileRef}
          type="file"
          accept="application/json,.json"
          className="sr-only"
          id="rules-import-file"
          aria-label="Import rules JSON file"
          onChange={(e) => onImportFile(e.target.files?.[0])}
        />
        <button
          type="button"
          className="btn-secondary"
          disabled={importJson.isPending}
          onClick={() => fileRef.current?.click()}
        >
          Import JSON
        </button>
        <fieldset className="flex flex-wrap items-center gap-3 text-sm">
          <legend className="sr-only">Import target</legend>
          <label className="flex items-center gap-2">
            <input
              type="radio"
              name="import-mode"
              checked={importMode === "new"}
              onChange={() => setImportMode("new")}
            />
            New profile (POST)
          </label>
          <label className="flex items-center gap-2">
            <input
              type="radio"
              name="import-mode"
              checked={importMode === "current"}
              onChange={() => setImportMode("current")}
            />
            Replace current profile (PUT)
          </label>
        </fieldset>
      </div>

      {importErrors.length > 0 && (
        <ul role="alert" className="card list-disc space-y-1 border-red-600 bg-red-950/20 p-4 text-sm text-red-200">
          {importErrors.map((msg) => <li key={msg}>{msg}</li>)}
        </ul>
      )}

      <fieldset className="card space-y-2 p-4">
        <legend className="font-semibold">Profile flags</legend>
        {([
          ["baseline_enabled", "Baseline enabled"],
          ["alerts_enabled", "Alerts enabled"],
          ["severity_enabled", "Severity enabled"],
        ] as const).map(([key, label]) => (
          <label key={key} className="flex items-center gap-2 text-sm">
            <input type="checkbox" checked={draft[key]} onChange={(e) => setDraft({ ...draft, [key]: e.target.checked })} /> {label}
          </label>
        ))}
        <div className="grid gap-3 md:grid-cols-3">
          <div>
            <label className="label" htmlFor="thr-low">Low threshold <span className="tnum">{draft.thresholds.low}</span></label>
            <input id="thr-low" type="range" min={0} max={1} step={0.05} className="w-full" value={draft.thresholds.low}
              onChange={(e) => setDraft({ ...draft, thresholds: { ...draft.thresholds, low: Number(e.target.value) } })} />
          </div>
          <div>
            <label className="label" htmlFor="thr-med">Medium threshold <span className="tnum">{draft.thresholds.medium}</span></label>
            <input id="thr-med" type="range" min={0} max={1} step={0.05} className="w-full" value={draft.thresholds.medium}
              onChange={(e) => setDraft({ ...draft, thresholds: { ...draft.thresholds, medium: Number(e.target.value) } })} />
          </div>
          <div>
            <label className="label" htmlFor="thr-high">High threshold <span className="tnum">{draft.thresholds.high}</span></label>
            <input id="thr-high" type="range" min={0} max={1} step={0.05} className="w-full" value={draft.thresholds.high}
              onChange={(e) => setDraft({ ...draft, thresholds: { ...draft.thresholds, high: Number(e.target.value) } })} />
          </div>
        </div>
      </fieldset>

      <ul className="space-y-3">
        {draft.rules.map((rule) => (
          <li key={rule.id} className="card p-4">
            <div className="flex flex-wrap items-center gap-3">
              <label className="flex items-center gap-2 font-medium">
                <input type="checkbox" checked={rule.enabled} onChange={(e) => patchRule(rule.id, { enabled: e.target.checked })} />
                {rule.id}
              </label>
              <span className="text-sm">{rule.description}</span>
              <button type="button" className="btn-danger ml-auto" onClick={() => setDraft({ ...draft, rules: draft.rules.filter((r) => r.id !== rule.id) })}>
                Remove rule
              </button>
            </div>
            <div className="mt-3 grid gap-3 md:grid-cols-4">
              <div>
                <label className="label" htmlFor={`signal-${rule.id}`}>Signal</label>
                <select id={`signal-${rule.id}`} className="input" value={rule.signal} onChange={(e) => patchRule(rule.id, { signal: e.target.value })}>
                  {(signals.data?.signals ?? []).map((s) => <option key={s.name} value={s.name}>{s.name} ({s.type})</option>)}
                </select>
              </div>
              <div>
                <label className="label" htmlFor={`value-${rule.id}`}>Value</label>
                {signalType(rule.signal) === "bool" ? (
                  <select id={`value-${rule.id}`} className="input" value={String(rule.value)} onChange={(e) => patchRule(rule.id, { value: e.target.value === "true" })}>
                    <option value="true">true</option>
                    <option value="false">false</option>
                  </select>
                ) : signalType(rule.signal) === "number" ? (
                  <input id={`value-${rule.id}`} type="number" className="input" value={Number(rule.value)} onChange={(e) => patchRule(rule.id, { value: Number(e.target.value) })} />
                ) : (
                  <input id={`value-${rule.id}`} className="input" value={String(rule.value)} onChange={(e) => patchRule(rule.id, { value: e.target.value })} />
                )}
              </div>
              <div>
                <label className="label" htmlFor={`sev-${rule.id}`}>Severity <span className="tnum">{rule.severity}</span></label>
                <input id={`sev-${rule.id}`} type="range" min={0} max={1} step={0.05} className="w-full" value={rule.severity} onChange={(e) => patchRule(rule.id, { severity: Number(e.target.value) })} />
              </div>
              <div>
                <label className="label" htmlFor={`dur-${rule.id}`}>Min duration (s) <span className="tnum">{rule.min_duration_s}</span></label>
                <input id={`dur-${rule.id}`} type="range" min={0} max={10} step={0.5} className="w-full" value={rule.min_duration_s} onChange={(e) => patchRule(rule.id, { min_duration_s: Number(e.target.value) })} />
              </div>
            </div>
          </li>
        ))}
      </ul>
      <button type="button" className="btn-secondary" onClick={addRule}>Add rule</button>
    </div>
  );
}

function WebhooksTab() {
  const hooks = useWebhooks();
  const [url, setUrl] = useState("https://hooks.example.com/alerts");
  const [secret, setSecret] = useState<string | null>(null);
  const [testResult, setTestResult] = useState<string | null>(null);
  const toast = useUiStore((s) => s.toast);
  const qc = useQueryClient();
  const refresh = () => void qc.invalidateQueries({ queryKey: ["webhooks"] });
  const create = useMutation({
    mutationFn: () => webhooksApi.create({ url, event_types: ["anomaly"], min_level: "medium" }),
    onSuccess: (h) => { setSecret(h.secret ?? null); toast("Webhook created — copy the secret now, it is shown once"); refresh(); },
    onError: (e) => toast(errorMessage(e), "error"),
  });
  const test = useMutation({
    mutationFn: (id: string) => webhooksApi.test(id),
    onSuccess: (r) => setTestResult(`Delivered: ${r.delivered} · status ${r.status_code ?? "—"} · ${r.latency_ms} ms${r.error ? ` · ${r.error}` : ""}`),
    onError: (e) => setTestResult(errorMessage(e)),
  });
  if (hooks.isLoading) return <Loading label="Loading webhooks" />;
  if (hooks.isError) return <ErrorState message={errorMessage(hooks.error)} onRetry={() => void hooks.refetch()} />;
  return (
    <div className="space-y-4">
      <form className="flex flex-wrap items-end gap-2" onSubmit={(e) => { e.preventDefault(); create.mutate(); }}>
        <div className="min-w-64 flex-1">
          <label className="label" htmlFor="wh-url">Webhook URL</label>
          <input id="wh-url" type="url" className="input" value={url} onChange={(e) => setUrl(e.target.value)} required />
        </div>
        <button type="submit" className="btn" disabled={create.isPending}>Add webhook</button>
      </form>
      {secret && (
        <div role="alert" className="card p-3">
          <p className="font-medium">Secret (shown once)</p>
          <code className="break-all">{secret}</code>{" "}
          <button type="button" className="btn-secondary" onClick={() => { void navigator.clipboard?.writeText(secret); toast("Secret copied"); }}>Copy secret</button>
        </div>
      )}
      {testResult && <p role="status" className="text-sm">{testResult}</p>}
      {hooks.data?.length === 0 && <Empty title="No webhooks yet" />}
      <ul className="space-y-2">
        {(hooks.data ?? []).map((h) => (
          <li key={h.id} className="card flex flex-wrap items-center gap-3 p-3">
            <span className="font-medium">{h.url}</span>
            <span className="text-sm">{h.event_types.join(", ")} · min {h.min_level ?? "any"}</span>
            <label className="flex items-center gap-1 text-sm">
              <input type="checkbox" checked={h.is_active} onChange={(e) => void webhooksApi.patch(h.id, { is_active: e.target.checked }).then(refresh)} /> Active
            </label>
            <button type="button" className="btn-secondary" onClick={() => test.mutate(h.id)}>Test</button>
            <button type="button" className="btn-danger" onClick={() => void webhooksApi.remove(h.id).then(() => { toast("Webhook deleted"); refresh(); })}>Delete</button>
          </li>
        ))}
      </ul>
    </div>
  );
}

function CameraTab() {
  const defaults = useCameraDefaults();
  return (
    <form className="card max-w-lg space-y-4 p-4" onSubmit={(e) => e.preventDefault()}>
      <p className="text-sm">Stored locally in your browser and used as New Session defaults.</p>
      <div>
        <label className="label" htmlFor="cam-source">Default source</label>
        <select id="cam-source" className="input" value={defaults.sourceType} onChange={(e) => defaults.set({ sourceType: e.target.value })}>
          <option value="browser">Browser camera</option>
          <option value="webcam">Server webcam</option>
          <option value="rtsp">RTSP</option>
          <option value="file">File</option>
        </select>
      </div>
      <div>
        <label className="label" htmlFor="cam-fps">Default target FPS</label>
        <input id="cam-fps" type="number" min={1} max={30} className="input" value={defaults.targetFps} onChange={(e) => defaults.set({ targetFps: Number(e.target.value) })} />
      </div>
      <div>
        <label className="label" htmlFor="cam-profile">Default rules profile</label>
        <input id="cam-profile" className="input" value={defaults.rulesProfile} onChange={(e) => defaults.set({ rulesProfile: e.target.value })} />
      </div>
    </form>
  );
}

function UsersTab() {
  const users = useUsers();
  const [username, setUsername] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [role, setRole] = useState<Role>("viewer");
  const toast = useUiStore((s) => s.toast);
  const qc = useQueryClient();
  const refresh = () => void qc.invalidateQueries({ queryKey: ["users"] });
  const create = useMutation({
    mutationFn: () => usersApi.create({ username, email, password, role }),
    onSuccess: () => { toast("User created"); setUsername(""); setEmail(""); setPassword(""); refresh(); },
    onError: (e) => toast(errorMessage(e), "error"),
  });
  if (users.isLoading) return <Loading label="Loading users" />;
  if (users.isError) return <ErrorState message={errorMessage(users.error)} onRetry={() => void users.refetch()} />;
  return (
    <div className="space-y-4">
      <form className="card grid gap-3 p-4 md:grid-cols-5" onSubmit={(e) => { e.preventDefault(); create.mutate(); }}>
        <div><label className="label" htmlFor="u-name">Username</label><input id="u-name" className="input" value={username} onChange={(e) => setUsername(e.target.value)} required /></div>
        <div><label className="label" htmlFor="u-email">Email</label><input id="u-email" type="email" className="input" value={email} onChange={(e) => setEmail(e.target.value)} required /></div>
        <div><label className="label" htmlFor="u-pass">Password</label><input id="u-pass" type="password" className="input" value={password} onChange={(e) => setPassword(e.target.value)} required minLength={10} /></div>
        <div>
          <label className="label" htmlFor="u-role">Role</label>
          <select id="u-role" className="input" value={role} onChange={(e) => setRole(e.target.value as Role)}>
            <option value="viewer">Viewer</option><option value="monitor">Monitor</option><option value="admin">Admin</option>
          </select>
        </div>
        <button type="submit" className="btn self-end" disabled={create.isPending}>Create user</button>
      </form>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[640px] border-collapse text-left text-sm">
          <caption className="sr-only">Users</caption>
          <thead><tr className="border-b"><th scope="col" className="p-2">Username</th><th scope="col" className="p-2">Email</th><th scope="col" className="p-2">Role</th><th scope="col" className="p-2">Active</th><th scope="col" className="p-2">Actions</th></tr></thead>
          <tbody>
            {(users.data?.items ?? []).map((u) => (
              <tr key={u.id} className="border-b">
                <td className="p-2">{u.username}</td>
                <td className="p-2">{u.email}</td>
                <td className="p-2">
                  <label className="sr-only" htmlFor={`role-${u.id}`}>Role for {u.username}</label>
                  <select id={`role-${u.id}`} className="input w-auto" value={u.role} onChange={(e) => void usersApi.patch(u.id, { role: e.target.value }).then(refresh)}>
                    <option value="viewer">Viewer</option><option value="monitor">Monitor</option><option value="admin">Admin</option>
                  </select>
                </td>
                <td className="p-2">{u.is_active ? "Yes" : "No"}</td>
                <td className="p-2">
                  <button type="button" className="btn-secondary" onClick={() => void usersApi.patch(u.id, { is_active: !u.is_active }).then(refresh)}>
                    {u.is_active ? "Deactivate" : "Activate"}
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function megabytes(bytes: number): string {
  const mb = bytes / 1_000_000;
  return mb >= 10 ? `${Math.round(mb)} MB` : `${mb.toFixed(1)} MB`;
}

function plural(n: number, word: string): string {
  return `${n} ${word}${n === 1 ? "" : "s"}`;
}

/** Shows the daily clean-up, previews what it would delete now, and runs it on request. */
function CleanupPanel({ info }: { info: RetentionInfo }) {
  const toast = useUiStore((s) => s.toast);
  const queryClient = useQueryClient();
  const [preview, setPreview] = useState<PurgeReport | null>(null);
  const check = useMutation({
    mutationFn: () => configApi.purge(true),
    onSuccess: setPreview,
    onError: (e) => toast(errorMessage(e), "error"),
  });
  const run = useMutation({
    mutationFn: () => configApi.purge(false),
    onSuccess: (r) => {
      setPreview(null);
      toast(`Deleted ${plural(r.sessions, "session")} and ${plural(r.uploads, "upload")}`);
      void queryClient.invalidateQueries({ queryKey: keys.retention });
      void queryClient.invalidateQueries({ queryKey: ["sessions"] });
    },
    onError: (e) => toast(errorMessage(e), "error"),
  });
  const empty = preview !== null && preview.sessions === 0 && preview.uploads === 0;
  const bytes = preview ? preview.snapshot_bytes + preview.recording_bytes + preview.upload_bytes : 0;
  return (
    <section className="card max-w-lg space-y-3 p-4" aria-labelledby="cleanup-title">
      <h3 id="cleanup-title" className="font-semibold">Clean-up</h3>
      <p className="text-sm">
        Every day at 03:15 UTC, finished sessions older than {plural(info.retention_days, "day")} are deleted with their
        snapshots and recordings, along with uploaded videos of the same age.
      </p>
      <p className="text-sm">
        {info.last_purge_at
          ? `Last clean-up: ${fmtDate(info.last_purge_at)}, ${plural(info.last_purged_sessions ?? 0, "session")} deleted.`
          : "No clean-up has run yet."}
      </p>
      <button type="button" className="btn-secondary" onClick={() => check.mutate()} disabled={check.isPending || run.isPending}>
        Check what would be deleted
      </button>
      {preview && (
        <div role="status" className="space-y-2 text-sm">
          {empty ? (
            <p>Nothing is older than {fmtDate(preview.cutoff)}. There is nothing to delete.</p>
          ) : (
            <>
              <p>
                {plural(preview.sessions, "session")} and {plural(preview.uploads, "upload")} from before{" "}
                {fmtDate(preview.cutoff)} would be deleted, freeing {megabytes(bytes)}.
              </p>
              <button type="button" className="btn-danger" onClick={() => run.mutate()} disabled={run.isPending}>
                Delete them now
              </button>
            </>
          )}
        </div>
      )}
    </section>
  );
}

function RetentionTab() {
  const query = useRetention();
  const [draft, setDraft] = useState<Retention | null>(null);
  const toast = useUiStore((s) => s.toast);
  useEffect(() => {
    if (query.data) {
      const { retention_days, save_flagged_frames, blur_faces } = query.data;
      setDraft({ retention_days, save_flagged_frames, blur_faces });
    }
  }, [query.data]);
  const queryClient = useQueryClient();
  const save = useMutation({
    mutationFn: () => configApi.saveRetention(draft!),
    onSuccess: () => {
      toast("Retention saved");
      void queryClient.invalidateQueries({ queryKey: keys.retention });
    },
    onError: (e) => toast(errorMessage(e), "error"),
  });
  if (query.isLoading) return <Loading label="Loading retention" />;
  if (query.isError) return <ErrorState message={errorMessage(query.error)} onRetry={() => void query.refetch()} />;
  if (!draft || !query.data) return <Empty title="No retention settings" />;
  return (
    <div className="space-y-4">
    <form className="card max-w-lg space-y-4 p-4" onSubmit={(e) => { e.preventDefault(); save.mutate(); }}>
      <div>
        <label className="label" htmlFor="ret-days">Retention days (1–3650)</label>
        <input id="ret-days" type="number" min={1} max={3650} className="input" value={draft.retention_days} onChange={(e) => setDraft({ ...draft, retention_days: Number(e.target.value) })} />
      </div>
      <label className="flex items-center gap-2 text-sm">
        <input type="checkbox" checked={draft.save_flagged_frames} onChange={(e) => setDraft({ ...draft, save_flagged_frames: e.target.checked })} /> Save flagged frames (snapshots)
      </label>
      <label className="flex items-center gap-2 text-sm">
        <input type="checkbox" checked={draft.blur_faces} onChange={(e) => setDraft({ ...draft, blur_faces: e.target.checked })} /> Blur faces in snapshots
      </label>
      <button type="submit" className="btn" disabled={save.isPending}>Save retention</button>
    </form>
    <CleanupPanel info={query.data} />
    </div>
  );
}

export default function Settings() {
  const isAdmin = useAuthStore((s) => s.hasRole("admin"));
  const [tab, setTab] = useState<Tab>("rules");
  const tabs: { id: Tab; label: string; adminOnly?: boolean }[] = [
    { id: "rules", label: "Rules profiles", adminOnly: true },
    { id: "webhooks", label: "Webhooks", adminOnly: true },
    { id: "camera", label: "Camera defaults" },
    { id: "users", label: "Users", adminOnly: true },
    { id: "retention", label: "Retention", adminOnly: true },
  ];
  const visible = tabs.filter((t) => !t.adminOnly || isAdmin);
  const active = visible.some((t) => t.id === tab) ? tab : "camera";
  return (
    <div className="space-y-4">
      <h1 className="text-2xl font-bold">Settings</h1>
      <div role="tablist" aria-label="Settings sections" className="flex flex-wrap gap-2">
        {visible.map((t) => (
          <button key={t.id} role="tab" aria-selected={active === t.id} type="button"
            className={active === t.id ? "btn" : "btn-secondary"} onClick={() => setTab(t.id)}>
            {t.label}
          </button>
        ))}
      </div>
      {!isAdmin && <p className="text-sm">Admin-only sections (rules, webhooks, users, retention) are hidden for your role.</p>}
      {active === "rules" && <RulesTab />}
      {active === "webhooks" && <WebhooksTab />}
      {active === "camera" && <CameraTab />}
      {active === "users" && <UsersTab />}
      {active === "retention" && <RetentionTab />}
    </div>
  );
}
