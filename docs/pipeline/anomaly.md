# Anomaly scoring

Anomaly scoring answers "is anything wrong?" with two independent opinions that
are deliberately **not** averaged.

- **Rules** say what you decided is wrong. They are explicit, auditable and
  editable from the dashboard: a phone is a phone.
- **A per-session baseline** says what is unusual *for this person in this
  session*, without anyone having to describe it in advance.

Rules carry severity; the baseline alone can only ever support a low alert.

## Rules

`backend/anomaly/rules.py`, schema in `backend/core/rules.py`.

A rule is a single comparison:

```json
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
```

It is **active** while `signals[signal] <op> value` has held *continuously* for at
least `min_duration_s`. Any frame that fails the comparison resets the clock —
there is no tolerance for gaps, which is exactly why the perception layer has an
[evidence hold](perception.md#the-evidence-hold) for objects that blink out.

The frame's rule score is the **maximum** severity among active rules, never a
sum. Two medium problems are not one high problem.

```python
result.score = max(result.score, rule.severity)
```

`min_duration_s` and `cooldown_s` are measured on **frame timestamps**, so a file
replay produces identical timing to a live session.

### Signals, durations and cooldowns

- `signal` is any field of `Signals` (see the
  [signal reference](../rules.md#signal-reference)) plus the pseudo-signal
  `activity`, which compares against the current activity label.
- `min_duration_s` is the main tool for suppressing noise. The exam profile
  requires a phone to be visible for **2 s** rather than 0.5 s, because a chest
  logo that CLIP misreads lasts about 1.5 s while a real phone stays far longer.
- `cooldown_s` is per rule, and controls how often *that rule* can appear in
  `new_flags`. It does not suppress the rule's contribution to the score: a rule
  that is still active still carries its severity.
- A rule with `enabled: false` is not evaluated at all.

### The validation you get for free

The schema (`backend/core/rules.py`) rejects, at load and at `PUT` time: unknown
signal names, rule ids that are not lowercase slugs, duplicate ids within a
profile, `activity` rules with an operator other than `==`/`!=` or a value that
is not a real activity label, severities outside 0..1, and thresholds that are not
strictly `low < medium < high`. A malformed profile cannot reach the engine.

## The baseline

`backend/anomaly/baseline.py`.

### What it models

A multivariate Gaussian over a **27-dimensional** robust subset of the feature
vector (`BASELINE_SLOTS` in `backend/core/features.py`): the x and y of 11
upper-body landmarks — nose, both eyes, both ears, shoulders, elbows, wrists —
plus head yaw, pitch, roll and the two iris offsets. Legs are excluded because
they are normally out of frame.

The full 114 dimensions are not used, for a concrete reason: 300 samples over 100+
dimensions gives a singular covariance matrix. Even 27 dimensions over 150
samples needs help, which is why the fit uses **Ledoit–Wolf shrinkage**
(`sklearn.covariance.LedoitWolf`) rather than a raw sample covariance.

### Collecting clean samples

A frame is collected only if:

- a person **and** a face are present, and
- **no rule is currently active** on that frame.

The second condition is the important one. A subject who spends the first minute
of an exam looking at their phone would otherwise teach the baseline that looking
at a phone is normal. Excluding rule-firing frames means the baseline learns only
uncontested behaviour.

Fitting needs `min_samples = 150` clean samples **and** `baseline_window_s` of
elapsed session time. If samples are still short when the window closes, the
window extends up to `max_extend_factor = 3` times its length. Past that the
baseline gives up: it sets a reason string, stops scoring, and the session's
status message becomes e.g. `Baseline collected 83 of 150 required clean frames`.
The pipeline moves to `running` rather than staying stuck in `calibrating`, and
rules keep working.

`baseline_progress` on the `status` WebSocket message is
`min(1, elapsed/window, samples/min_samples)`, so the dashboard's calibration bar
reflects whichever requirement is furthest behind.

### Scoring a frame

Once fitted:

1. Take the squared Mahalanobis distance of the frame against the fitted mean,
   using a precision matrix built by eigendecomposition with a variance floor of
   `1e-10` (so a near-zero-variance direction cannot produce an infinite
   distance).
2. Map it through the **chi-square survival function** with 27 degrees of freedom
   (`scipy.special.gammaincc(k/2, d²/2)`). This is a real tail probability, not an
   ad-hoc sigmoid: 0.01 means "a frame this unusual happens 1 % of the time if the
   subject is behaving normally".
3. Convert to a 0..1 score as `clip(1 − tail / tail_mass, 0, 1)` with
   `tail_mass = 0.01`. So anything in the normal 99 % scores 0, and the score
   rises to 1 as the frame becomes far more extreme than the 1 % tail.

Frames where the subject is not fully present score 0 rather than "very unusual" —
absence is a rule's job, not the baseline's.

A profile can disable the baseline entirely with `baseline_enabled: false`
(`security_strict` does: an unattended area has no normal posture to learn).

## Combining, smoothing and levels

`backend/anomaly/scorer.py`.

### The deviation cap

```python
cap = low + 0.5 * (medium - low)
raw = max(rule_score, min(deviation, cap))
```

The baseline alone can raise a **low** alert at most — specifically, at most the
midpoint of the low band (`ScoringThresholds.deviation_low_band_fraction = 0.5`).
Medium and high require rule evidence.

This exists because of a real failure: a subject resting a hand on their chin
produced a HIGH alert with `flags: []` — nothing anyone could act on, and nothing
anyone could argue with. An alert a human cannot explain is worse than no alert.
Statistical unusualness now draws attention; it does not accuse.

### Frame-rate-corrected EMA

```python
ticks = (ts - last_ts) * nominal_fps
alpha = 1 - (1 - profile.ema_alpha) ** ticks
score += alpha * (raw - score)
```

A plain EMA assumes evenly spaced updates. Frames are not evenly spaced: the
pipeline drops frames under load, and a file replay runs faster than real time.
Raising `(1 − α)` to the number of *nominal* frame intervals that actually elapsed
makes the smoothing behave identically at 5 FPS, at 3 FPS and in a 2× replay.
`nominal_fps` is the session's `target_fps`.

!!! note "Why severity 0.85, not 0.8"
    An EMA approaches a constant input from below and never reaches it. A lone
    rule with severity 0.80 therefore never quite crosses a `high` threshold of
    0.80. The exam profile uses 0.85 for `phone_detected` so a visible phone
    actually reaches high — in 2.6 s on the test clip.

### Levels with hysteresis

Levels are `none`, `low`, `medium`, `high`, from the profile's `thresholds`. Going
*up* requires crossing the threshold; coming *down* requires falling
`release_margin = 0.05` below it. A score oscillating around 0.6 does not flip the
badge colour several times a second.

### When an event is emitted

An `AnomalyEvent` is emitted — written to `anomaly_events`, pushed on the
WebSocket, delivered to webhooks — when all of these hold:

- the profile has `alerts_enabled: true`;
- the current level is above `none`;
- **and** either the level rose, or a rule became newly active;
- **and** either this is an escalation from an existing level, or
  `event_cooldown_s` has passed since the last event at this level.

So a sustained problem produces one event when it starts, one more if it gets
worse, and at most one per cooldown window otherwise — not one per frame.

`severity_enabled: false` forces the score to 0 while still logging flags, and
`alerts_enabled: false` logs everything but raises nothing. `self_track` uses the
latter: you get a timeline of your own day without being nagged.

## What the result carries

`AnomalyResult` (and the `anomaly` WebSocket message) keeps every input visible,
not just the verdict:

| Field | Meaning |
|---|---|
| `score` | The smoothed score that drives the level. |
| `raw_score` | `max(rule_score, capped deviation)` before smoothing. |
| `rule_score` | Maximum severity among active rules. |
| `deviation_score` | Baseline score, before the cap. |
| `level` | `none` / `low` / `medium` / `high`. |
| `flags` | Ids of every currently active rule. |
| `new_flags` | Rules that became active on this update. |
| `baseline_ready`, `baseline_progress` | Calibration state. |

That is what makes an alert explainable: "medium, because `looking_away_long` has
been active for 15 seconds", not "medium, trust me".

## Measured behaviour

From the clip regression suite (`docs/plan/reports/B2-intelligence-quality.md`),
with `exam_strict`:

| Check | Result |
|---|---|
| Maximum level during genuine focused work, every clip | none or low |
| Phone appears at 27 s → high | 29.6 s (2.6 s later) |
| Second person enters → medium | 25.2 s |
| Sustained looking away → event | low at 9.0 s, medium at 19.0 s (`looking_away_long`) |
| Subject leaves → `absent` event | low at 22.1 s, medium at 22.5 s (target ≤ 23 s) |
| Subject returns → focused work again | 34.7 s (target ≤ 39 s) |
