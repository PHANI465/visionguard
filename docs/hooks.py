"""MkDocs hook: generate this site's reference tables from the code.

Every table that restates something the code already defines -- the rule-engine
signal catalog, the activity labels, the built-in rule profiles, the environment
variables, the feature-vector layout -- is produced here instead of being typed
into a page. A page asks for one by placing a marker on its own line::

    <!-- generated: signals -->

The prose around each table is still hand-written: only names, types, defaults
and counts come from the code. If a field is added to ``Signals`` or ``Settings``
without a description below, this hook logs a warning, which fails
``mkdocs build --strict``. That is the point: the tables cannot drift silently.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import logging
import re
from collections.abc import Callable
from pathlib import Path
from types import UnionType
from typing import Any, Literal, Union, get_args, get_origin

from pydantic import SecretStr
from pydantic.fields import FieldInfo

from backend.config import ROOT_DIR, Settings
from backend.core.features import BASELINE_SLOTS, FEATURE_DIM, FEATURE_SCHEMA_VERSION
from backend.core.rules import RuleProfile
from backend.core.types import POSE_NUM_LANDMARKS, ActivityLabel, Signals

# MkDocs counts warnings logged under the "mkdocs" hierarchy, and --strict turns
# that count into a non-zero exit.
log = logging.getLogger("mkdocs.hooks.visionguard")

MARKER = re.compile(r"^<!-- generated: (?P<name>[a-z-]+) -->$", re.MULTILINE)
RULES_DIR = ROOT_DIR / "data" / "rules"


# --------------------------------------------------------------------------- signals


# Same mapping the rule editor gets from GET /api/v1/config/signals
# (backend/api/routers/config.py: _signal_type).
def _signal_type(annotation: object) -> str:
    text = str(annotation)
    if text == "bool":
        return "bool"
    if text == "str":
        return "string"
    return "number"


SIGNAL_DOCS: dict[str, str] = {
    "person_count": (
        "People in frame. Each pose with both shoulders visible is a person. A YOLO person box adds one "
        "only if it is not a person already counted and is at least 60 % confident, 40 % of the frame "
        "tall, and less than 80 % inside the first person's box (so a page someone holds up is not a "
        "person). A face or box alone gives 1, never 2."
    ),
    "pose_present": "True while `person_count` is above zero.",
    "face_present": "The face landmarker found a face this frame.",
    "face_count": (
        "Faces the landmarker returned, capped by `FACE_MAX_FACES` and by `person_count`: a face with no "
        "person behind it does not count. Snapshot blurring still blurs every face."
    ),
    "head_yaw_deg": (
        "Head rotation left/right, degrees, positive toward the image's right. Null without a face."
    ),
    "head_pitch_deg": "Head rotation up/down, degrees, positive looking up. Null without a face.",
    "head_roll_deg": "Head tilt, degrees, positive clockwise in the image. Null without a face.",
    "gaze_region": (
        "Gaze cell on a 3x3 grid, row-major, `4` = centre. Relative to the session's gaze baseline."
    ),
    "gaze_off_screen": (
        "Gaze left the screen: an absolute yaw/pitch guard, or a large deviation from the baseline."
    ),
    "gaze_stability": "0..1 over the last 10 face frames, 1 = perfectly steady. Null without a face.",
    "eyes_closed": "Eye aspect ratio below 0.2, or the landmarker's own blink score above 0.5.",
    "ear": "Eye aspect ratio, mean of both eyes. Roughly 0.3 open, near 0 closed.",
    "mar": (
        "Mouth aspect ratio. Rises when the mouth opens; talking shows as variance, not a single high value."
    ),
    "mouth_open": "`mar` above 0.5.",
    "posture": (
        "`upright`, `slouching`, `turning` or `unknown`, from shoulder line, torso lean and nose height. "
        "`standing` when the tracker sees the legs extended under the hips. Standing is labelled, never "
        "flagged."
    ),
    "hand_near_face": "A wrist or index finger is within 0.8 shoulder widths of the nose.",
    "hand_near_ear": (
        "A wrist is within 0.6 shoulder widths of an ear and above the shoulder (the phone-call pose)."
    ),
    "reaching": "An arm is nearly straight and the wrist is well outside the shoulder span.",
    "phone_visible": (
        "A phone was detected, or CLIP recognised one in the subject's near field. Held 1 s after a "
        "confirmed sighting."
    ),
    "phone_near_hand": "A phone box overlaps a wrist, index or thumb landmark (box padded by 25 %).",
    "phone_near_face": "A phone box is within one face height of the face box.",
    "book_visible": "A book or open page was detected or recognised. Same 1 s evidence hold as the phone.",
    "cheat_sheet_visible": (
        "Reserved for a custom class: no COCO class matches, so it stays false until a fine-tuned detector "
        "ships."
    ),
    "second_screen_visible": (
        "A monitor, TV or laptop wider than 20 % of the frame, i.e. near the desk rather than far behind the "
        "subject."
    ),
    "earbuds_visible": "Reserved for a custom class, like `cheat_sheet_visible`.",
    "unauthorized_device_visible": "Reserved for a custom class, like `cheat_sheet_visible`.",
    "subject_mismatch": (
        "Someone other than the person enrolled at calibration sits in the primary seat. Appearance-based "
        "(clothing colour and body shape, kept in memory only), never face recognition. False when people "
        "tracking is off."
    ),
    "phone_interaction": (
        "How the primary person uses a phone: `calling`, `texting`, `browsing`, `holding`, or `none`. "
        "Rules compare it with `eq`. `calling` needs a phone beside the face within ear range of a visible "
        "ear (not covering the face, not larger than a phone at head depth), or a held phone while the "
        "mouth moves as in speech for 3 s."
    ),
    "presence": (
        "Where the enrolled subject is: `present` (in their seat), `away` (visible, out of their seat) or "
        "`absent` (out of frame). Without people tracking: `present` or `absent` from pose and face."
    ),
    "down_glances": (
        "Head-down looks of at least 2 s (pitch at or below -20 degrees) in the last 60 s, not counting "
        "looks with writing-like wrist motion. Never phone use by itself."
    ),
    "hands_visible": "The primary person's hands the hand landmarker sees this frame: 0, 1 or 2.",
    "hand_gesture": (
        "The most notable gesture of the primary's hands: `open_palm`, `fist`, `point`, `peace`, `thumb`, "
        "`middle_finger`, `pinch`, `other`, or `none` with no hand in view. Classified by the "
        "HaGRIDv2-trained model, or by joint-angle rules without it."
    ),
    "rude_gesture": "A middle finger (with the gesture model, only at 80 % confidence or more).",
    "hand_activity": (
        "What the primary's hands did over the last couple of seconds: `writing` (pen grip, moving), "
        "`scrolling` (the thumb moves while the hand stays put), `moving`, `still`, or `none`."
    ),
    "hands_hidden_down": (
        "The head is down and neither hand is in view, once hands have been seen this session: hands "
        "below the desk edge, where a phone would be."
    ),
    "ear_grip": "A curled hand held at the ear: a phone held edge-on, or an earpiece.",
    "camera_moved": (
        "Live sources: the camera itself moved. Monitoring pauses until the view settles; see the "
        "`framing` field of `status` messages."
    ),
    "framing_off": (
        "Live sources: the person has been outside the session's framing range (face position or size, "
        "shoulders) for 3 s and was asked to readjust. Monitoring continues."
    ),
    "audio_active": (
        "Sound arrived in the last 3 s. False for sessions that do not listen, and every other sound "
        "signal is then false or empty."
    ),
    "sound_db": "Loudness of the latest second of sound in dBFS (0 is full scale), or empty.",
    "sound_label": (
        "What the latest second sounds like: `speech`, `whispering`, a ringtone or noise class from YAMNet, "
        "`quiet`, or `none` without sound."
    ),
    "speech": "Someone spoke in the last 1.5 s.",
    "whispering": "Whispering in the last 1.5 s.",
    "phone_ring": "A ringtone or phone ring in the last 3 s.",
    "background_noise": (
        "At least 60 % of the last 10 s held sound that is neither speech nor desk work (the quiet-room "
        "rule)."
    ),
    "second_voice": (
        "Speech for 2 s while the subject's face is in view and their mouth stays still: someone else "
        "talking, a call on speaker, or a recording."
    ),
}

ACTIVITY_DOCS: dict[str, str] = {
    "focused_work": (
        "Nothing else applies: the subject is present and facing the screen. This is the fallback label."
    ),
    "reading": "A book or page is visible, or the head is steadily down with both hands near the same page.",
    "writing": "Wrists at desk level, or writing-range wrist motion with the head down.",
    "talking": "Mouth aspect ratio varies around a raised mean across the evidence window.",
    "phone_use": (
        "A phone linked to a hand or the face, a hand held at the ear with a phone seen in the window, or a "
        "phone visible on most of the window (unless the wrists show a writing pattern). Looking down alone "
        "is never phone use."
    ),
    "looking_away": (
        "Head yaw or pitch past the away thresholds, a profile view, or gaze off-screen while not reading or "
        "writing."
    ),
    "reaching": "An arm extended well outside the shoulder span.",
    "idle": "Eyes closed, or almost no body motion while slouching with unsteady gaze.",
    "absent": "No person at all: no YOLO person box, no face and no pose. Derived, never learned.",
    "multiple_people": "Two or more people or faces. Derived, never learned.",
}


def _signals_table() -> str:
    rows = ["| Signal | Type | Meaning |", "|---|---|---|"]
    for field in dataclasses.fields(Signals):
        description = SIGNAL_DOCS.get(field.name)
        if description is None:
            log.warning("docs/hooks.py: Signals.%s has no entry in SIGNAL_DOCS", field.name)
            description = ""
        rows.append(f"| `{field.name}` | {_signal_type(field.type)} | {description} |")
    missing = SIGNAL_DOCS.keys() - Signals.field_names()
    if missing:
        log.warning("docs/hooks.py: SIGNAL_DOCS describes unknown signals %s", sorted(missing))
    return "\n".join(rows)


def _activity_labels_table() -> str:
    rows = ["| Label | How it is decided |", "|---|---|"]
    for label in ActivityLabel:
        description = ACTIVITY_DOCS.get(label.value)
        if description is None:
            log.warning("docs/hooks.py: ActivityLabel.%s has no entry in ACTIVITY_DOCS", label.value)
            description = ""
        rows.append(f"| `{label.value}` | {description} |")
    return "\n".join(rows)


# --------------------------------------------------------------------------- rule profiles

PROFILE_INTENT: dict[str, str] = {
    "exam_strict": (
        "Proctoring. Everything that looks like outside help is an alert, and phones are the highest "
        "severity."
    ),
    "workspace_balanced": (
        "Voluntary workplace monitoring. Long distractions only, so a glance at a phone is not an incident."
    ),
    "self_track": (
        "Personal focus tracking. `alerts_enabled` is false: flags are logged for the timeline, but nothing "
        "is raised."
    ),
    "security_strict": (
        "Unattended-area watch. People and devices matter, gaze does not, and there is no baseline to "
        "calibrate."
    ),
    "call_center": (
        "Agent monitoring. Talking is the job, so only absence, bystanders and long idleness are flagged."
    ),
}


def _profiles() -> list[RuleProfile]:
    return [
        RuleProfile.model_validate(json.loads(path.read_text(encoding="utf-8")))
        for path in sorted(RULES_DIR.glob("*.json"))
    ]


def _profiles_table() -> str:
    rows = [
        "| Profile | Rules | Alerts | Severity | Baseline | EMA α | Intent |",
        "|---|---:|---|---|---|---:|---|",
    ]
    for profile in _profiles():
        intent = PROFILE_INTENT.get(profile.name)
        if intent is None:
            log.warning("docs/hooks.py: built-in profile %r has no entry in PROFILE_INTENT", profile.name)
            intent = profile.description
        baseline = f"{profile.baseline_window_s:g} s" if profile.baseline_enabled else "off"
        rows.append(
            f"| `{profile.name}` | {len(profile.rules)} "
            f"| {'on' if profile.alerts_enabled else 'off'} "
            f"| {'on' if profile.severity_enabled else 'off'} "
            f"| {baseline} | {profile.ema_alpha:g} | {intent} |"
        )
    return "\n".join(rows)


def _profile_rules() -> str:
    blocks = []
    for profile in _profiles():
        rows = [
            f"### `{profile.name}`",
            "",
            profile.description,
            "",
            f"Thresholds: low {profile.thresholds.low:g}, medium {profile.thresholds.medium:g}, "
            f"high {profile.thresholds.high:g}. Event cooldown {profile.event_cooldown_s:g} s.",
            "",
            "| Rule id | Condition | Min duration | Severity | Cooldown |",
            "|---|---|---:|---:|---:|",
        ]
        for rule in profile.rules:
            value = json.dumps(rule.value)
            state = "" if rule.enabled else " *(disabled)*"
            rows.append(
                f"| `{rule.id}`{state} | `{rule.signal} {rule.op.value} {value}` "
                f"| {rule.min_duration_s:g} s | {rule.severity:g} | {rule.cooldown_s:g} s |"
            )
        blocks.append("\n".join(rows))
    return "\n\n".join(blocks)


# --------------------------------------------------------------------------- settings

_SCALARS: dict[Any, str] = {
    bool: "bool",
    int: "int",
    float: "float",
    str: "string",
    SecretStr: "secret",
    Path: "path",
}


def _type_name(annotation: Any) -> str:
    origin = get_origin(annotation)
    if origin is Literal:
        return " \\| ".join(f"`{arg}`" for arg in get_args(annotation))
    if origin in (Union, UnionType):
        args = get_args(annotation)
        inner = [arg for arg in args if arg is not type(None)]
        optional = ", optional" if len(inner) != len(args) else ""
        return " \\| ".join(_type_name(arg) for arg in inner) + optional
    if origin is list:
        args = get_args(annotation)
        return f"JSON array of {_type_name(args[0]) if args else 'string'}"
    return _SCALARS.get(annotation, getattr(annotation, "__name__", str(annotation)))


def _default(field: FieldInfo) -> str:
    value = field.get_default(call_default_factory=True)
    if isinstance(value, SecretStr):
        return "**must be set**"
    if isinstance(value, Path):
        try:
            return f"`{value.relative_to(ROOT_DIR).as_posix()}`"
        except ValueError:
            return f"`{value.as_posix()}`"
    if value is None:
        return "unset"
    if isinstance(value, bool):
        return f"`{str(value).lower()}`"
    if isinstance(value, list):
        return f"`{json.dumps(value)}`"
    return f"`{value}`"


SECTION_TITLES: dict[str, str] = {
    "app": "Application",
    "database / redis": "Database and Redis",
    "auth": "Authentication",
    "storage": "Storage paths and limits",
    "pipeline (streams A/B)": "Pipeline",
    "privacy / retention": "Privacy and retention",
    "webhooks": "Webhooks",
}

SETTING_DOCS: dict[str, str] = {
    "env": "Deployment mode. Reported in the startup log; the Docker image sets `prod`.",
    "log_level": "Minimum structlog level: `DEBUG`, `INFO`, `WARNING`, `ERROR`.",
    "log_json": (
        "Emit one JSON object per log line instead of the coloured console renderer. The image sets this."
    ),
    "cors_origins": (
        "Browser origins allowed to call the API. Behind nginx the dashboard is same-origin and this is "
        "unused; it matters when the frontend is hosted separately. Must be valid JSON."
    ),
    "public_base_url": (
        "The URL users reach VisionGuard on. The API builds each session's `websocket_url` and `ingest_url` "
        "from it, so behind nginx this must be the nginx URL (`http://localhost:8080`), not the API port."
    ),
    "database_url": "Postgres DSN. Must use the `postgresql+asyncpg://` driver.",
    "redis_url": "Redis URL. Used for WebSocket fan-out, the rate-limit counters and the Celery broker.",
    "jwt_secret": (
        "Signing key for access and refresh tokens. Rotating it invalidates every issued token. At least 32 "
        "random characters."
    ),
    "jwt_algorithm": "JWT signature algorithm.",
    "access_token_expire_minutes": (
        "Access-token lifetime. The dashboard refreshes transparently when one expires."
    ),
    "refresh_token_expire_days": (
        "Refresh-token lifetime. Refresh tokens rotate on use, and reusing a rotated one revokes the whole "
        "family."
    ),
    "allow_public_registration": (
        "Allow `POST /auth/register` for anyone (new users get the `viewer` role). The first user is always "
        "allowed, and becomes admin."
    ),
    "rate_limit_per_minute": (
        "Requests per minute per client IP. Auth endpoints have a stricter built-in limit. Needs "
        "`--proxy-headers` behind a reverse proxy, or every request looks like it comes from the proxy."
    ),
    "data_dir": "Base directory the snapshot, upload and rules paths default under.",
    "models_dir": "Model weights: the MediaPipe `.task` files, the exported YOLO IR and `clip/`.",
    "snapshot_dir": (
        "Saved anomaly snapshots, one directory per session. Deleted with the session and by the retention "
        "purge."
    ),
    "upload_dir": "Uploaded videos, named by upload id.",
    "recording_dir": (
        "Session recordings for sessions started with recording on. Deleted with the session and by the "
        "retention purge."
    ),
    "rules_dir": (
        "Built-in rule-profile JSON. Read at startup to seed the database and by `POST "
        "/config/profiles/{name}/reset`."
    ),
    "max_upload_mb": (
        "Largest accepted upload. Enforced while streaming to disk, so an oversized file never lands. Keep "
        "nginx's `client_max_body_size` at least as large."
    ),
    "target_fps": (
        "Default frame rate for new sessions (`POST /sessions` can override it) and the nominal rate the "
        "anomaly EMA is calibrated against."
    ),
    "max_concurrent_sessions": (
        "Pipelines one API process will run at once. Session creation returns 409 `capacity` beyond it."
    ),
    "frame_max_side": "Frames are downscaled so their longest side is at most this before inference.",
    "pose_model": "MediaPipe pose landmarker variant: `lite`, `full` or `heavy`.",
    "pose_max_persons": "Pose skeletons per frame.",
    "face_max_faces": "Face landmarker results per frame. Above 1 so a bystander is counted and blurred.",
    "people_tracking_enabled": (
        "Track every person with a session-scoped ID, seat and presence state, and emit `person` and "
        "`phone_episode` events. Off gives the single-subject pipeline of earlier releases."
    ),
    "max_tracked_people": "Most people tracked at once per session; anyone beyond it is ignored.",
    "hands_enabled": (
        "Run the MediaPipe hand landmarker (`hand_landmarker.task`) beside pose, face and objects. It feeds "
        "the gesture signals and the phone-hold check. About 30-60 ms a frame on CPU."
    ),
    "hand_max_hands": "Hands detected per frame: two people's hands at most with the default.",
    "hand_gesture_model": (
        "Classify gestures with the HaGRIDv2-trained model (`hand_gestures.npz`). Off, or without the file, "
        "joint-angle rules classify them."
    ),
    "audio_enabled": (
        "Allow sound monitoring for sessions created with `audio: true` (YAMNet, `yamnet.tflite`). Off, no "
        "session listens, whatever it asks for."
    ),
    "framing_gate_enabled": (
        "For live sources: hold monitoring until the camera is set up, ask to readjust when the person "
        "leaves the framing range, and pause when the camera moves."
    ),
    "object_model": "Base name under `models_dir`. The default is the INT8 OpenVINO IR exported at 480 px.",
    "object_backend": "`auto` prefers OpenVINO, then ONNX, then PyTorch. Pin it to force one runtime.",
    "object_confidence": "Minimum detection confidence for a class to count as visible.",
    "object_imgsz": (
        "Inference size. Must match the size the IR was exported at, or OpenVINO loads a mismatched graph."
    ),
    "activity_window_frames": "Frames in the classifier window (30 at 5 FPS = 6 s).",
    "activity_stride_frames": "Frames between classifications (5 at 5 FPS = 1 Hz).",
    "activity_confidence_threshold": (
        "Confidence the trained model must reach before it overrides the heuristic, and below which the "
        "previous label is held."
    ),
    "activity_model_path": (
        "Explicit GRU checkpoint. Unset means `models_dir/activity_gru_loco.pt` if present, otherwise the "
        "heuristic alone."
    ),
    "anomaly_threshold_low": (
        "Reference value only: the scorer reads the active profile's `thresholds`. Edit the profile to "
        "change severity bands."
    ),
    "anomaly_threshold_medium": "Reference value only, like `ANOMALY_THRESHOLD_LOW`.",
    "anomaly_threshold_high": "Reference value only, like `ANOMALY_THRESHOLD_LOW`.",
    "baseline_window_seconds": (
        "Window the gaze estimator calibrates its neutral head pose over. The anomaly baseline uses the "
        "profile's `baseline_window_s`."
    ),
    "source_reconnect_max_attempts": (
        "Reconnect attempts for a live source (webcam, RTSP) before the session fails."
    ),
    "event_queue_max_depth": (
        "Soft limit on the event bus queue. Past it, overlay messages are dropped; activity, anomaly, status "
        "and session events never are."
    ),
    "release_staging_dir": (
        "Opt-in staging release control: a staging state directory made by `scripts/model_release.py "
        "bootstrap`. Set, every new session loads that environment's active gesture release when it starts, "
        "records what it loaded, and fails with `503 release_not_ready` if the release cannot load; "
        "`/readyz` reports it. Unset, gestures are selected as `HAND_GESTURE_MODEL` describes."
    ),
    "save_flagged_frames": (
        "Store a JPEG snapshot with each anomaly event. Off by default: no raw frames are kept."
    ),
    "blur_faces_in_snapshots": (
        "Blur every detected face in stored snapshots. A snapshot is skipped rather than saved unblurred if "
        "a face has no box."
    ),
    "retention_days": (
        "Default retention. The live value lives in `app_settings` (`PUT /config/retention`); the nightly "
        "purge deletes sessions older than it."
    ),
    "retention_scheduler": (
        "Who runs the daily purge at 03:15 UTC: `in_process` (the API, for native and dev runs), `celery` "
        "(beat, which the production compose file sets) or `off` (only an admin's `POST "
        "/config/retention/purge`)."
    ),
    "webhook_timeout_seconds": "Per-attempt HTTP timeout for a webhook delivery.",
    "webhook_max_retries": (
        "Retries after the first attempt, with exponential backoff, on 5xx and network errors."
    ),
    "webhook_allow_private_targets": (
        "Disable the SSRF guard so webhooks may point at private, loopback or link-local addresses. Only for "
        "an isolated network."
    ),
}


def _sections() -> list[tuple[str, list[str]]]:
    """Group the settings exactly as backend/config.py does, from its section comments."""
    sections: list[tuple[str, list[str]]] = []
    for line in inspect.getsource(Settings).splitlines():
        heading = re.match(r"\s*# --- (.+)$", line)
        if heading is not None:
            sections.append((heading.group(1).strip(), []))
            continue
        field = re.match(r"    ([a-z][a-z0-9_]*)\s*:", line)
        if field is not None and field.group(1) in Settings.model_fields:
            if not sections:
                sections.append(("other", []))
            sections[-1][1].append(field.group(1))
    covered = {name for _, names in sections for name in names}
    forgotten = Settings.model_fields.keys() - covered
    if forgotten:
        log.warning("docs/hooks.py: could not place settings %s in a section", sorted(forgotten))
    return sections


def _settings_table() -> str:
    blocks = []
    for raw_title, names in _sections():
        rows = [
            f"#### {SECTION_TITLES.get(raw_title, raw_title.capitalize())}",
            "",
            "| Variable | Type | Default | Meaning |",
            "|---|---|---|---|",
        ]
        for name in names:
            field = Settings.model_fields[name]
            description = SETTING_DOCS.get(name)
            if description is None:
                log.warning("docs/hooks.py: Settings.%s has no entry in SETTING_DOCS", name)
                description = ""
            rows.append(
                f"| `{name.upper()}` | {_type_name(field.annotation)} | {_default(field)} | {description} |"
            )
        blocks.append("\n".join(rows))
    return "\n\n".join(blocks)


# --------------------------------------------------------------------------- features


def _feature_schema() -> str:
    pose_slots = POSE_NUM_LANDMARKS * 3
    return "\n".join(
        [
            "| Block | Floats | Contents |",
            "|---|---:|---|",
            f"| Pose | {pose_slots} | The {POSE_NUM_LANDMARKS} MediaPipe landmarks as `x, y, z`, "
            "centred on the shoulder midpoint and divided by shoulder width. All zero with no pose. |",
            "| Presence | 1 | `pose_present`. |",
            "| Face and gaze | 8 | `head_yaw`, `head_pitch`, `head_roll` (degrees / 90, clipped to ±1), "
            "`iris_dx`, `iris_dy`, `face_present`, `ear`, `mar`. Missing values are zero. |",
            "| Objects | 6 | Per-class best confidence for phone, book, cheat sheet, "
            "second screen and earbuds, "
            "plus `extra_persons` = min(people - 1, 3) / 3. |",
            f"| **Total** | **{FEATURE_DIM}** | Schema version {FEATURE_SCHEMA_VERSION}. "
            f"The anomaly baseline uses a {len(BASELINE_SLOTS)}-dimensional subset of it. |",
        ]
    )


# --------------------------------------------------------------------------- hook entry point

GENERATORS: dict[str, Callable[[], str]] = {
    "signals": _signals_table,
    "activity-labels": _activity_labels_table,
    "profiles": _profiles_table,
    "profile-rules": _profile_rules,
    "settings": _settings_table,
    "feature-schema": _feature_schema,
}


def on_page_markdown(markdown: str, **_: Any) -> str:
    def replace(match: re.Match[str]) -> str:
        name = match.group("name")
        generator = GENERATORS.get(name)
        if generator is None:
            log.warning("docs/hooks.py: unknown generated block %r", name)
            return match.group(0)
        return generator()

    return MARKER.sub(replace, markdown)
