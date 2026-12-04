# Rule profiles

A rule profile is the whole configuration of "what counts as a problem" for a
session: the rules, the severity bands, the baseline window, the smoothing, and
whether alerts are raised at all. Each session picks one profile when it starts
and keeps it for its lifetime.

Profiles are JSON. The five built-ins ship in `data/rules/*.json` and are seeded
into the `rules_profiles` table at startup. You can edit them in the dashboard
(**Settings → Rules**), and reset a built-in back to the shipped version with
`POST /api/v1/config/profiles/{name}/reset`. Custom profiles can be created and
deleted; built-ins can be edited and reset, but not deleted.

!!! info "Everything on this page is generated"
    The signal table, the profile summary and every rule table below are produced
    from `backend/core/types.py`, `backend/core/rules.py` and `data/rules/*.json`
    at documentation build time by `docs/hooks.py`. They cannot go stale.

## The file format

```json
{
  "name": "exam_strict",
  "description": "Exam monitoring with sustained gaze, presence and object rules.",
  "rules": [
    {
      "id": "phone_detected",
      "description": "phone detected",
      "signal": "phone_visible",
      "op": "==",
      "value": true,
      "min_duration_s": 2.0,
      "severity": 0.85,
      "cooldown_s": 10,
      "enabled": true
    }
  ],
  "thresholds": { "low": 0.3, "medium": 0.6, "high": 0.8 },
  "baseline_enabled": true,
  "baseline_window_s": 60,
  "ema_alpha": 0.4,
  "alerts_enabled": true,
  "severity_enabled": true,
  "event_cooldown_s": 10
}
```

### Profile fields

| Field | Type | Meaning |
|---|---|---|
| `name` | lowercase slug | Identifier. Must match the filename and the `?profile=` query parameter; renaming is not supported. |
| `description` | string | Shown in the profile picker. |
| `rules` | array | The rules. Ids must be unique within the profile. |
| `thresholds` | object | `low`, `medium`, `high`, each 0..1 and strictly increasing. The severity bands. |
| `baseline_enabled` | bool | Whether to fit a per-session statistical baseline at all. |
| `baseline_window_s` | 10..600 | Seconds of session time the baseline calibrates over. It extends up to 3× if clean samples are short. |
| `ema_alpha` | 0 < α ≤ 1 | Smoothing weight per nominal frame. Higher reacts faster and is noisier. |
| `alerts_enabled` | bool | `false` logs flags and scores but emits no events, no WebSocket alerts and no webhooks. |
| `severity_enabled` | bool | `false` forces the score to 0 while still recording which rules were active. |
| `event_cooldown_s` | seconds | Minimum gap between events at the same severity level. |

### Rule fields

| Field | Type | Meaning |
|---|---|---|
| `id` | lowercase slug, 2–50 chars | Appears in `flags` and `new_flags`, so it ends up in the UI, the database and your webhooks. Make it readable. |
| `description` | string | Free text for the editor. |
| `signal` | signal name | Any field in the table below, or the pseudo-signal `activity`. |
| `op` | `==` `!=` `>` `>=` `<` `<=` | Ordering operators apply to numeric signals only. |
| `value` | bool, number or string | Must be type-compatible with the signal. For `activity`, a valid activity label with `==` or `!=`. |
| `min_duration_s` | 0..3600 | The condition must hold **continuously** for this long. Any failing frame resets the clock. |
| `severity` | 0..1 | Contribution to the frame's rule score, which is the maximum over active rules. |
| `cooldown_s` | 0..3600 | Minimum gap before this rule can appear in `new_flags` again. |
| `enabled` | bool | `false` skips evaluation entirely. |

### Choosing `min_duration_s`

This is the single most useful dial, and the reason is worth stating plainly: a
detector that is right 98 % of the time is wrong every fiftieth frame, which at
5 FPS is every ten seconds. Requiring a condition to persist converts per-frame
accuracy into per-event accuracy.

- **0 to 0.5 s** — for conditions that are already certain and urgent: a phone
  physically in the subject's hand, an unauthorised device in a secure area.
- **1 to 3 s** — the default range for object and presence rules. The exam
  profile's 2 s on `phone_detected` is tuned against a specific false positive
  (a chest logo read as a phone for about 1.5 s).
- **5 to 30 s** — for behaviour rules: looking away, absence, hand at the face.
  Glancing away is normal; staring away for 15 s is not.
- **minutes** — for workplace and call-centre profiles, where only sustained
  patterns are anyone's business.

### Choosing `severity` and `ema_alpha`

Severity sets the ceiling a rule can reach, and the EMA decides how fast it gets
there. Because the EMA approaches its input from below and never arrives, **a
rule whose severity equals a threshold never crosses it.** If you want a rule to
reach `high` at 0.8, give it 0.85. With `ema_alpha = 0.4` a lone rule reaches
about 0.8 in roughly 2.5 s at 5 FPS.

Lower `ema_alpha` for a calmer dashboard and slower alerts; raise it toward 1.0
to score almost unsmoothed. See [Anomaly scoring](pipeline/anomaly.md) for the
exact arithmetic.

## Signal reference

Every field below is a valid `signal`. `number` signals accept the ordering
operators; `bool` and `string` signals accept `==` and `!=`. A signal that is
null for a frame — head angles with no face, for instance — never matches.

<!-- generated: signals -->

Plus the pseudo-signal **`activity`**, compared with `==` or `!=` against the
current activity label:

<!-- generated: activity-labels -->

The dashboard's rule editor gets exactly this catalog from
`GET /api/v1/config/signals`.

## Built-in profiles

<!-- generated: profiles -->

### How they differ in practice

`exam_strict` treats anything that looks like outside help as an incident, and
reaches `high` quickly. `workspace_balanced` and `self_track` only fire after
minutes, because a glance at a phone during your own working day is not an
incident. `self_track` additionally sets `alerts_enabled: false`: it records a
timeline for you to look at later and never raises anything. `security_strict`
drops gaze rules and the baseline entirely — an empty room has no normal posture
to learn — and escalates people and devices in 0.4 s. `call_center` removes the
talking and phone-near-face rules, since talking is the job.

## Every built-in rule

<!-- generated: profile-rules -->

## Editing profiles

=== "In the dashboard"

    **Settings → Rules**, pick a profile, edit, save. The editor validates against
    the same schema the backend uses, and offers only the signals above. Admin
    role required. "Reset" restores a built-in from `data/rules/`.

=== "Over the API"

    ```bash
    # Read
    curl -H "Authorization: Bearer $TOKEN" \
      "http://localhost:8080/api/v1/config/rules?profile=exam_strict"

    # Write the whole profile back (admin). The body's name must match ?profile=
    curl -X PUT -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
      --data @exam_strict.json \
      "http://localhost:8080/api/v1/config/rules?profile=exam_strict"

    # Create a new profile
    curl -X POST -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
      --data @my_profile.json "http://localhost:8080/api/v1/config/profiles"

    # Restore a built-in
    curl -X POST -H "Authorization: Bearer $TOKEN" \
      "http://localhost:8080/api/v1/config/profiles/exam_strict/reset"
    ```

=== "In a file"

    Editing `data/rules/*.json` changes what a **fresh** database is seeded with
    and what "reset" restores. It does not change profiles already in the
    database — use the API or the dashboard, then reset if you want the file
    version back. In Docker these files live read-only in the image at
    `/opt/visionguard/rules`, so a new image always ships the current defaults.

Changes apply to **newly started sessions**. A running session keeps the profile
it was started with, because changing the rules mid-session would make its
timeline impossible to interpret.
