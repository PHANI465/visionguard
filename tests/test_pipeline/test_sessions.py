from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from threading import Event
from typing import cast
from uuid import UUID, uuid4

import pytest

from backend.activity.hybrid import build_classifier
from backend.anomaly.profiles import load_builtin_profiles
from backend.anomaly.scorer import build_scorer
from backend.audio.monitor import AudioMonitor
from backend.config import Settings
from backend.core.events import (
    ActivityEvent,
    AnomalyEvent,
    OverlayEvent,
    PersonEvent,
    PhoneEpisodeEvent,
    SessionLifecycleEvent,
    StatusEvent,
    VGEvent,
    ts_to_dt,
)
from backend.core.protocols import AnomalyScorer, EventSink, SnapshotStore, SourceError
from backend.core.rules import RuleProfile
from backend.core.testing import make_frame, make_fused
from backend.core.types import (
    ActivityPrediction,
    AnomalyResult,
    BBox,
    Frame,
    FusedFeatures,
    ImageArray,
    PhoneInteraction,
    SeverityLevel,
    SourceType,
)
from backend.perception.framing import FramingGate, FramingPhase, FramingState
from backend.pipeline import worker
from backend.pipeline.manager import CapacityError, PipelineManager
from backend.pipeline.recording import SessionRecorder, load_recording
from backend.pipeline.runner import SessionRunner
from backend.tracking.association import Observation
from backend.tracking.people import PeopleTracker
from backend.tracking.phone import PhoneEpisodes

START = 1_700_000_000.0


class Source:
    source_id = "test"

    def __init__(self, items: Iterable[Frame | Exception | None], kind: SourceType = SourceType.FILE) -> None:
        self.items: Iterator[Frame | Exception | None] = iter(items)
        self.source_type = kind
        self.is_live = kind != SourceType.FILE
        self.exhausted = False
        self.closed = False
        self.opens = 0
        self.last_frame_age_s = 0.0
        self.frames_dropped = 2
        self.reading = Event()

    def open(self) -> None:
        self.opens += 1

    def close(self) -> None:
        self.closed = True

    def read(self, timeout_s: float = 1.0) -> Frame | None:
        self.reading.set()
        try:
            item = next(self.items)
        except StopIteration:
            self.exhausted = True
            return None
        if isinstance(item, Exception):
            raise item
        return item


class Browser(Source):
    def read(self, timeout_s: float = 1.0) -> Frame | None:
        self.reading.set()
        Event().wait(min(timeout_s, 0.005))
        return None

    def push_jpeg(self, data: bytes, received_ts: float) -> bool:
        self.last_frame_age_s = 0
        return bool(data)


class Perception:
    closed = False

    def process(self, frame: Frame) -> FusedFeatures:
        phone = 450 <= frame.sequence < 480
        return make_fused(
            frame.sequence,
            frame.timestamp,
            phone_visible=phone,
            phone_near_hand=phone,
            phone_interaction="calling" if phone else "none",
            face_count=2 if frame.sequence == 999 else 1,
            slots={"pose_15_x": 0.123456},
        )

    def close(self) -> None:
        self.closed = True


class Recorded:
    def __init__(self) -> None:
        self.events: list[VGEvent] = []

    def emit(self, event: VGEvent) -> None:
        self.events.append(event)


class Snapshots:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, Sequence[BBox]]] = []

    def save(self, session_id: str, event_id: str, image: ImageArray, face_boxes: Sequence[BBox]) -> str:
        self.calls.append((session_id, event_id, face_boxes))
        return f"{session_id}/{event_id}.jpg"


def overlay(sid: UUID, fused: FusedFeatures, severity: float, level: SeverityLevel) -> OverlayEvent:
    return OverlayEvent(
        session_id=sid,
        timestamp=ts_to_dt(fused.timestamp),
        sequence=fused.sequence,
        width=8,
        height=8,
        severity=severity,
        level=level,
    )


def frame(i: int) -> Frame:
    return make_frame(sequence=i, timestamp=START + i / 5, width=8, height=8)


def session(
    source: Source, profile: RuleProfile | None = None
) -> tuple[SessionRunner, Recorded, Snapshots, Perception]:
    settings = Settings()
    actual = profile or load_builtin_profiles(settings.rules_dir)["exam_strict"]
    sink, snapshots, perceptor = Recorded(), Snapshots(), Perception()
    runner = SessionRunner(
        uuid4(),
        source,
        perceptor,
        build_classifier(settings),
        build_scorer(actual, settings),
        sink,
        snapshots,
        settings,
        True,
        overlay_builder=overlay,
    )
    runner.start()
    runner.join(10)
    assert not runner.is_alive()
    return runner, sink, snapshots, perceptor


def test_golden_three_minute_file() -> None:
    source = Source(frame(i) for i in range(900))
    runner, sink, snapshots, perceptor = session(source)
    trace: list[tuple[object, ...]] = []
    for event in sink.events:
        if isinstance(event, OverlayEvent):
            trace.append(("overlay", event.sequence))
        elif isinstance(event, ActivityEvent):
            trace.append(("activity", event.frame_number, event.label.value, event.changed))
            assert event.feature_vector is not None
            assert event.feature_vector[45] == 0.1235
            assert event.timestamp == ts_to_dt(START + event.frame_number / 5)
        elif isinstance(event, AnomalyEvent):
            trace.append(("anomaly", event.frame_number, event.level.value, tuple(event.flags)))
            assert event.snapshot_path
        elif isinstance(event, StatusEvent):
            trace.append(("status", event.state, event.frames_processed))
        else:
            trace.append(("session", event.event, event.status))
    expected: list[tuple[object, ...]] = [("status", "starting", 0), ("session", "started", "active")]
    for i in range(900):
        expected.append(("overlay", i))
        if i % 5 == 4:
            # Raw phone_use runs 454-484. The 2.5 s dwell shows each switch on the fourth
            # consecutive prediction: 469 on, 504 off.
            expected.append(
                ("activity", i, "phone_use" if 469 <= i <= 499 else "focused_work", i in (469, 504))
            )
        if i in (451, 453, 456):
            # A phone in hand is medium (0.7) and climbs low -> medium. The call (high, 0.9) holds
            # its 1 s minimum from 455 and lifts the smoothed score to high at 456.
            level = {451: "low", 453: "medium", 456: "high"}[i]
            flags = ("phone_call", "phone_in_hand") if i == 456 else ("phone_in_hand",)
            expected.append(("anomaly", i, level, flags))
        if i % 10 == 0:
            expected.append(("status", "calibrating" if i < 300 else "running", i + 1))
    expected.extend([("status", "stopped", 900), ("session", "ended", "completed")])
    assert trace == expected
    assert len(snapshots.calls) == 3
    assert all(len(call[2]) == 1 for call in snapshots.calls)
    assert runner.stats.fps == pytest.approx(5)
    latest = runner.latest_frame()
    assert latest is not None
    assert latest[1].sequence == 899
    last = sink.events[-2]
    assert isinstance(last, StatusEvent)
    assert (last.latency_ms_p50, last.latency_ms_p95, last.baseline_progress, last.frames_dropped) == (
        50,
        50,
        1,
        2,
    )
    assert source.closed
    assert perceptor.closed
    assert source.opens == 1


@pytest.mark.parametrize("failure", [SourceError("camera lost"), ValueError("unexpected")])
def test_error_and_reconnect(failure: Exception) -> None:
    source = Source([None, frame(0), failure], SourceType.RTSP)
    runner, sink, _, perceptor = session(source)
    assert runner.error == str(failure)
    assert [e.state for e in sink.events if isinstance(e, StatusEvent)] == [
        "starting",
        "reconnecting",
        "calibrating",
        "error",
    ]
    ended = sink.events[-1]
    assert isinstance(ended, SessionLifecycleEvent)
    assert (ended.status, ended.message) == ("error", str(failure))
    assert source.closed
    assert perceptor.closed


def test_browser_idle_and_calibration_failure() -> None:
    source = Source([None], SourceType.BROWSER)
    source.last_frame_age_s = 61
    _, sink, _, _ = session(source)
    assert "idle" in str(sink.events[-1].model_dump()["message"])
    _, sink, _, _ = session(Source([frame(0), frame(900)]))
    statuses = [e for e in sink.events if isinstance(e, StatusEvent)]
    assert statuses[-2].state == "running"
    assert "required clean frames" in str(statuses[-2].message)


def test_capacity_ingest_stop_and_shutdown() -> None:
    settings = Settings(max_concurrent_sessions=1)
    source = Browser([], SourceType.BROWSER)
    perception = Perception()
    manager = PipelineManager(
        settings, Recorded(), None, lambda _: perception, lambda *_: source, overlay_builder=overlay
    )
    key = uuid4()
    profile = RuleProfile(name="test", rules=[], baseline_enabled=False)
    runner = manager.start(key, SourceType.BROWSER, "browser", 5, profile)
    try:
        assert source.reading.wait(1)
        assert manager.active_ids() == [key]
        assert manager.get(key) is runner
        assert manager.browser_source(key) is source
        with pytest.raises(CapacityError):
            manager.start(uuid4(), SourceType.FILE, "file", 5, profile)
        manager.stop(key)
        assert manager.active_ids() == []
        assert manager.browser_source(key) is None
        manager.start(uuid4(), SourceType.BROWSER, "browser", 5, profile)
    finally:
        manager.shutdown()
    assert source.closed
    assert perception.closed
    assert manager.active_ids() == []


def test_synchronous_open_failure() -> None:
    class BadSource(Source):
        def open(self) -> None:
            raise SourceError("unavailable")

    source = BadSource([])
    manager = PipelineManager(
        Settings(), Recorded(), None, lambda _: Perception(), lambda *_: source, overlay_builder=overlay
    )
    with pytest.raises(SourceError, match="unavailable"):
        manager.start(uuid4(), SourceType.FILE, "bad", 5, RuleProfile(name="test", rules=[]))
    assert source.closed
    assert manager.active_ids() == []


def test_headless_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    sink = Recorded()
    key = uuid4()
    source = Source([frame(i) for i in range(5)])

    def factory(settings: Settings, db: EventSink, snapshots: SnapshotStore | None) -> PipelineManager:
        return PipelineManager(
            settings, db, snapshots, lambda _: Perception(), lambda *_: source, overlay_builder=overlay
        )

    monkeypatch.setattr(worker, "PipelineManager", factory)
    monkeypatch.setattr(worker, "_resolve", None)
    with pytest.raises(RuntimeError, match="Configure"):
        worker.reprocess_file.run(str(key))
    worker.configure_reprocessing(
        lambda _: worker.FileReplay("clip", 5, RuleProfile(name="test", rules=[]), sink.emit)
    )
    assert worker.reprocess_file.run(str(key)) == 5
    assert [e.type for e in sink.events] == ["session", "activity", "session"]


def test_multiple_faces_preserve_event_without_partial_blur() -> None:
    profile = load_builtin_profiles(Settings().rules_dir)["exam_strict"]
    rule = next(r for r in profile.rules if r.id == "multiple_faces")
    profile = profile.model_copy(
        update={"rules": [rule.model_copy(update={"min_duration_s": 0})], "ema_alpha": 1}
    )
    runner, sink, snapshots, _ = session(Source([frame(999)]), profile)
    (anomaly,) = [e for e in sink.events if isinstance(e, AnomalyEvent)]
    assert anomaly.flags == ["multiple_faces"]
    assert anomaly.snapshot_path is None
    assert snapshots.calls == []
    assert runner.error is None


def test_snapshot_failure_still_emits_anomaly(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(
        self: Snapshots, session_id: str, event_id: str, image: ImageArray, face_boxes: Sequence[BBox]
    ) -> str:
        raise OSError("disk full")

    monkeypatch.setattr(Snapshots, "save", fail)
    # A phone in hand is medium (0.7): the first frame's smoothed score is below low, the second is low.
    runner, sink, _, _ = session(Source([frame(450), frame(451)]))
    (anomaly,) = [e for e in sink.events if isinstance(e, AnomalyEvent)]
    assert anomaly.flags == ["phone_in_hand"]
    assert anomaly.snapshot_url is None
    assert runner.error is None


def test_tracking_episodes_flush_before_lifecycle_without_synthetic_departure() -> None:
    class TrackingPerception(Perception):
        def __init__(self) -> None:
            self.people = PeopleTracker(1)
            self.episodes = PhoneEpisodes()
            self.events: list[PersonEvent | PhoneEpisodeEvent] = []
            self.last: Frame | None = None

        def bind_tracking(self, session_id: UUID) -> None:
            self.people.session_id = self.episodes.session_id = session_id

        def process(self, frame: Frame) -> FusedFeatures:
            self.last = frame
            fused = super().process(frame)
            fused.people = self.people.update(frame, [Observation(BBox(0.2, 0.1, 0.8, 0.9), 7)])
            self.events = [
                *self.people.events,
                *self.episodes.update(frame, {1: PhoneInteraction.CALLING}),
            ]
            return fused

        def take_tracking_events(self) -> list[PersonEvent | PhoneEpisodeEvent]:
            events, self.events = self.events, []
            return events

        def finish_tracking(self) -> list[PersonEvent | PhoneEpisodeEvent]:
            assert not self.closed
            return list(self.episodes.finish(self.last))

        def close(self) -> None:
            self.people.close()
            super().close()

    settings = Settings()
    profile = load_builtin_profiles(settings.rules_dir)["self_track"]
    sink, perception = Recorded(), TrackingPerception()
    session_id = uuid4()
    runner = SessionRunner(
        session_id,
        Source(frame(i) for i in range(15)),
        perception,
        build_classifier(settings),
        build_scorer(profile, settings),
        sink,
        None,
        settings,
        False,
    )
    runner.run()
    assert runner.error is None
    assert perception.closed
    person_events = [event for event in sink.events if isinstance(event, PersonEvent)]
    assert [e.event for e in person_events] == ["appeared", "state_changed", "seat_changed"]
    badges = [event for event in sink.events if isinstance(event, PhoneEpisodeEvent)]
    assert [e.event for e in badges] == ["started", "ended"]
    assert all(e.session_id == session_id for e in [*person_events, *badges])
    assert badges[0].episode_id == badges[1].episode_id
    terminal = sink.events[-1]
    assert isinstance(terminal, SessionLifecycleEvent)
    assert terminal.event == "ended"
    assert badges[-1].timestamp == terminal.timestamp == ts_to_dt(frame(14).timestamp)


class FailingRecorder(SessionRecorder):
    def write(self, frame: Frame) -> None:
        if frame.sequence == 3:
            raise OSError("disk full")
        super().write(frame)


def test_recording_runs_with_the_session_and_a_failure_only_stops_the_recording(tmp_path: Path) -> None:
    settings = Settings()
    profile = load_builtin_profiles(settings.rules_dir)["exam_strict"]

    def run(recorder: SessionRecorder) -> tuple[SessionRunner, Recorded]:
        sink = Recorded()
        runner = SessionRunner(
            uuid4(),
            Source(make_frame(sequence=i, timestamp=START + i / 5, width=64, height=48) for i in range(10)),
            Perception(),
            build_classifier(settings),
            build_scorer(profile, settings),
            sink,
            None,
            settings,
            False,
            overlay_builder=overlay,
            recorder=recorder,
        )
        runner.run()
        return runner, sink

    sid = uuid4()
    runner, _ = run(SessionRecorder(tmp_path, sid, fps=5))
    info = load_recording(tmp_path, sid)
    assert runner.error is None
    assert info is not None
    assert info.frames == 10

    broken = uuid4()
    runner, sink = run(FailingRecorder(tmp_path, broken, fps=5))
    assert runner.error is None
    assert runner.stats.frames == 10  # the session kept going
    ended = [e for e in sink.events if isinstance(e, SessionLifecycleEvent) and e.event == "ended"]
    assert ended[0].status == "completed"
    partial = load_recording(tmp_path, broken)
    assert partial is not None
    assert partial.frames == 3


class ScriptedFraming(FramingGate):
    """The gate's phase per frame sequence, with fixed guidance."""

    def __init__(self, phases: dict[range, FramingPhase]) -> None:
        super().__init__()
        self.phases = phases

    def update(self, frame: Frame, fused: FusedFeatures) -> FramingState:
        phase = next(p for span, p in self.phases.items() if frame.sequence in span)
        guidance = ("Move closer to the camera.",) if phase != FramingPhase.OK else ()
        if phase == FramingPhase.MOVED:
            guidance = ("The camera moved, so monitoring is paused.", *guidance)
        return FramingState(phase, guidance)


class CountingScorer:
    def __init__(self, inner: AnomalyScorer) -> None:
        self.inner = inner
        self.seen: list[tuple[int, bool]] = []

    def update(self, features: FusedFeatures, activity: ActivityPrediction | None) -> AnomalyResult:
        self.seen.append((features.sequence, features.signals.camera_moved))
        return self.inner.update(features, activity)

    def reset(self) -> None:
        self.inner.reset()


def test_the_framing_gate_holds_and_pauses_monitoring() -> None:
    settings = Settings()
    scorer = CountingScorer(build_scorer(load_builtin_profiles(settings.rules_dir)["exam_strict"], settings))
    sink = Recorded()
    gate = ScriptedFraming(
        {
            range(0, 10): FramingPhase.CHECKING,
            range(10, 40): FramingPhase.OK,
            range(40, 60): FramingPhase.MOVED,
            range(60, 80): FramingPhase.OK,
        }
    )
    runner = SessionRunner(
        uuid4(),
        Source([frame(i) for i in range(80)], SourceType.WEBCAM),
        Perception(),
        build_classifier(settings),
        scorer,
        sink,
        None,
        settings,
        False,
        overlay_builder=overlay,
        framing=gate,
    )
    runner.run()
    assert runner.error is None
    assert runner.stats.frames == 80
    scored = dict(scorer.seen)
    assert not any(i in scored for i in range(10))  # the start check scores nothing
    assert all(not scored[i] for i in range(10, 40))
    assert all(scored[i] for i in range(40, 60))  # the move reaches the rules, and only it
    assert all(not scored[i] for i in range(60, 80))
    status = [e for e in sink.events if isinstance(e, StatusEvent)]
    framing = [e for e in status if e.state == "framing"]
    assert framing[0].message == "Move closer to the camera."
    assert any(e.message is not None and e.message.startswith("The camera moved") for e in framing)
    assert framing[0].framing is not None
    assert framing[0].framing.phase == "checking"
    assert {e.framing.phase for e in framing if e.framing is not None} == {"checking", "moved"}
    running = [e for e in status if e.state in ("calibrating", "running")]
    assert running
    assert all(e.framing is not None and e.framing.phase == "ok" for e in running)
    assert status[-1].state == "stopped"
    moved = [e for e in sink.events if isinstance(e, AnomalyEvent) and "camera_moved" in e.flags]
    # exam_strict logs the move at medium (the score ramps through low first, like any rule).
    assert [e.level for e in moved] == [SeverityLevel.LOW, SeverityLevel.MEDIUM]
    assert all(40 <= e.frame_number < 60 for e in moved)
    overlays = [e for e in sink.events if isinstance(e, OverlayEvent)]
    assert len(overlays) == 80  # the overlay keeps updating while paused
    activities = [e for e in sink.events if isinstance(e, ActivityEvent)]
    assert all(not (0 <= e.frame_number < 10 or 40 <= e.frame_number < 60) for e in activities)


class ScriptedAudio:
    """Sets the audio signals like AudioMonitor; a second voice from frame 20 on."""

    def __init__(self, fail_at: int | None = None) -> None:
        self.fail_at = fail_at
        self.seen = 0
        self.closed = False

    def update(self, fused: FusedFeatures) -> None:
        self.seen += 1
        if self.fail_at is not None and self.seen >= self.fail_at:
            raise RuntimeError("microphone gone")
        s = fused.signals
        s.audio_active, s.sound_db, s.sound_label, s.speech = True, -30.0, "speech", True
        s.second_voice = self.seen > 20

    def close(self) -> None:
        self.closed = True


def audio_session(audio: ScriptedAudio) -> tuple[SessionRunner, Recorded]:
    settings = Settings()
    sink = Recorded()
    runner = SessionRunner(
        uuid4(),
        Source([frame(i) for i in range(80)], SourceType.WEBCAM),
        Perception(),
        build_classifier(settings),
        build_scorer(load_builtin_profiles(settings.rules_dir)["exam_strict"], settings),
        sink,
        None,
        settings,
        False,
        audio=cast(AudioMonitor, audio),
    )
    return runner, sink


def test_sound_reaches_the_rules_and_the_overlay() -> None:
    audio = ScriptedAudio()
    runner, sink = audio_session(audio)
    runner.run()
    assert runner.error is None
    assert audio.seen == 80
    assert audio.closed
    flags = {f for e in sink.events if isinstance(e, AnomalyEvent) for f in e.flags}
    assert "second_voice" in flags
    overlays = [e for e in sink.events if isinstance(e, OverlayEvent)]
    assert overlays[-1].audio is not None
    assert overlays[-1].audio.label == "speech"
    assert overlays[-1].audio.level_db == -30.0


def test_a_failing_audio_branch_is_switched_off_not_fatal() -> None:
    audio = ScriptedAudio(fail_at=10)
    runner, sink = audio_session(audio)
    runner.run()
    assert runner.error is None
    assert runner.stats.frames == 80
    assert audio.closed
    assert audio.seen == 10  # not called again
    overlays = [e for e in sink.events if isinstance(e, OverlayEvent)]
    assert overlays[5].audio is not None
    assert all(o.audio is None for o in overlays[9:])
