"""Shadow aggregation and health reports (VG-04): policy, windows, support, bounded memory,
labeled quality, slices, fault injection and what a report may contain."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from backend.core.types import HandGesture
from backend.hands.learned import GesturePrediction, Points
from backend.model_release.cohort import Cohort, load_fixture
from backend.model_release.fixture_models import install_fixture_models
from backend.model_release.metrics import label_metrics
from backend.model_release.replay import (
    InjectedFault,
    InjectedFaultError,
    Injection,
    build_report,
    case_tags,
    identity,
    replay_cohort,
    save_report,
)
from backend.model_release.shadow import (
    OTHER_VALUE,
    MonitorPolicy,
    Outcome,
    Reservoir,
    ShadowAggregator,
    ShadowTap,
    load_monitor_policy,
    timed_predict,
)
from backend.model_release.spec import load_spec
from backend.model_release.store import ReleaseStore

SPEC = load_spec()
POLICY = load_monitor_policy()
FIXTURE = load_fixture()
BASE, PASS, DEGRADED = (
    f"gesture-fixture@{v}" for v in ("baseline-1", "candidate-pass-1", "candidate-degraded-1")
)
MS = 1_000_000  # ns


def ok(gesture: HandGesture = HandGesture.PEACE, latency_ms: float = 0.1) -> Outcome:
    return Outcome(gesture, False, int(latency_ms * MS))


def failed(latency_ms: float = 0.1) -> Outcome:
    return Outcome.failed("Boom", int(latency_ms * MS))


def aggregator(
    policy: MonitorPolicy = POLICY, *, shadow: bool = True, subject: Any = "shadow"
) -> ShadowAggregator:
    return ShadowAggregator(
        policy, shadow=shadow, subject=subject, labels=SPEC.labels, critical=SPEC.critical
    )


def feed(agg: ShadowAggregator, start_s: float, n: int, active: Outcome, shadow: Outcome | None) -> None:
    """``n`` hands spread evenly over one 5 s window starting at ``start_s``."""
    for i in range(n):
        agg.record(start_s + i * (POLICY.window_s / n), active, shadow)


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> ReleaseStore:
    root = tmp_path_factory.mktemp("releases")
    releases = ReleaseStore(root / "store")
    install_fixture_models(releases, SPEC, root / "work")
    return releases


def model(store: ReleaseStore, ref: str) -> Any:
    return store.resolve(store.manifest(ref), SPEC)[1]


# --- policy ---------------------------------------------------------------------------------


def test_the_monitor_policy_is_pinned_and_validated(tmp_path: Path) -> None:
    assert POLICY.policy_id == "vg-gesture-shadow-monitor"
    assert POLICY.revision == 1
    assert (POLICY.window_s, POLICY.min_window_samples, POLICY.min_total_samples) == (5.0, 20, 60)
    assert (POLICY.max_error_rate, POLICY.max_disagreement, POLICY.latency_p95_ratio_max) == (0.02, 0.1, 1.5)
    assert POLICY.min_slice_support == SPEC.min_support == 20
    assert load_monitor_policy().digest == POLICY.digest  # canonical JSON digest, stable
    raw = json.loads(
        (Path(__file__).parents[2] / "backend/model_release/policies/monitor_v1.json").read_text()
    )
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(raw | {"schema_id": "other/1"}))
    with pytest.raises(ValueError, match="not a vg-monitor-policy/1"):
        load_monitor_policy(bad)
    raw["windows"]["min_window_samples"] = 0
    bad.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="must be positive"):
        load_monitor_policy(bad)


# --- offline replays ------------------------------------------------------------------------


def test_healthy_and_failing_offline_replays_are_distinguishable(store: ReleaseStore) -> None:
    healthy = replay_cohort(FIXTURE, model(store, BASE), model(store, PASS), POLICY, SPEC, subject="shadow")
    failing = replay_cohort(
        FIXTURE, model(store, BASE), model(store, DEGRADED), POLICY, SPEC, subject="shadow"
    )
    h, f = healthy.report(), failing.report()
    assert h["health"]["status"] == "healthy"
    assert h["totals"]["disagreement"]["rate"] == 0.0
    assert f["health"]["status"] == "watch"  # the swapped classes sit in one window of the cohort
    assert f["health"]["reasons"] == ["disagreement"]
    assert f["totals"]["disagreement"] == {"count": 24, "rate": 0.2, "denominator": 120}
    assert [w["status"] for w in f["windows"]] == ["ok", "breach", "ok"]
    crit_h, crit_f = h["quality"]["shadow"]["critical"], f["quality"]["shadow"]["critical"]
    assert (crit_h["precision"], crit_h["recall"]) == (1.0, 1.0)
    assert (crit_f["precision"], crit_f["recall"]) == (0.0, 0.0)
    assert f["quality"]["active"]["accuracy"] == 1.0
    assert f["slices"]["label"]["peace"]["disagreement"] == 1.0
    assert f["slices"]["label"]["peace"]["too_small"]  # 12 < min support 20
    assert not f["slices"]["side"]["left"]["too_small"]
    # Repeated passes keep the bad window isolated: the persistence rule needs consecutive ones.
    repeated = replay_cohort(
        FIXTURE, model(store, BASE), model(store, DEGRADED), POLICY, SPEC, subject="shadow", repeat=3
    ).report()
    assert repeated["health"]["status"] == "watch"


def test_offline_quality_matches_the_evaluation_scorer(store: ReleaseStore) -> None:
    degraded = model(store, DEGRADED)
    report = replay_cohort(FIXTURE, model(store, BASE), degraded, POLICY, SPEC, subject="shadow").report()
    predicted = [
        degraded.predict(FIXTURE.points[i], float(FIXTURE.aspects[i])).gesture for i in range(len(FIXTURE))
    ]
    expected = label_metrics(FIXTURE.labels, predicted, SPEC.labels)
    got = report["quality"]["shadow"]["per_label"]
    for label, row in expected.items():
        assert got[label]["support"] == row["support"]
        assert got[label]["precision"] == row["precision"]
        assert got[label]["recall"] == row["recall"]
        assert got[label]["f1"] == row["f1"]


def test_thin_evidence_is_labeled_insufficient(store: ReleaseStore) -> None:
    thin = replay_cohort(
        FIXTURE, model(store, BASE), model(store, PASS), POLICY, SPEC, subject="shadow", limit=45
    ).report()
    assert thin["health"]["status"] == "insufficient_evidence"
    assert "45 samples (min 60)" in thin["health"]["reasons"][0]
    assert [w["status"] for w in thin["windows"]] == ["ok"]  # 45 cases at 10/s: one 5 s window
    tiny = replay_cohort(
        FIXTURE, model(store, BASE), model(store, PASS), POLICY, SPEC, subject="shadow", limit=10
    ).report()
    assert [w["status"] for w in tiny["windows"]] == ["insufficient_support"]
    assert {c["status"] for c in tiny["checks"]} == {"insufficient_support"}


def test_case_tags_are_only_the_metadata_a_cohort_has() -> None:
    assert case_tags(FIXTURE, 0) == {
        "label": "open_palm",
        "side": "right",
        "rotation": "-25",
        "aspect": "4x3",
    }
    heldout_like = replace(FIXTURE, mode="heldout")
    assert case_tags(heldout_like, 0) == {"label": "open_palm"}


def test_reports_carry_no_inputs_case_ids_or_subjects(store: ReleaseStore) -> None:
    n = 30
    cohort = Cohort(
        cohort_id="private-test",
        mode="heldout",
        case_ids=tuple(f"case-secret-{i}" for i in range(n)),
        points=FIXTURE.points[:n],
        aspects=FIXTURE.aspects[:n],
        labels=FIXTURE.labels[:n],
        fine=FIXTURE.fine[:n],
        groups=tuple(f"subject-{i % 3}" for i in range(n)),
    )
    agg = replay_cohort(cohort, model(store, BASE), model(store, PASS), POLICY, SPEC, subject="shadow")
    report = build_report(
        agg,
        mode="offline",
        evidence_label="heldout",
        replay={"kind": "cohort", "cohort_id": cohort.cohort_id, "cases": n, "distinct_groups": 3},
        active=identity(BASE, "m", "a"),
        shadow=identity(PASS, "m", "a"),
        injection=None,
    )
    text = json.dumps(report)
    assert "case-secret" not in text
    assert "subject-" not in text
    assert str(round(float(FIXTURE.points[0, 0, 0]), 4)) not in text  # no landmark coordinates
    assert report["schema_id"] == "vg-shadow-report/1"
    assert report["policy"]["digest"] == POLICY.digest


# --- windows and the alarm rule -------------------------------------------------------------


def test_an_alarm_needs_consecutive_supported_breaching_windows() -> None:
    bad, good = (ok(), ok(HandGesture.FIST)), (ok(), ok())
    agg = aggregator()
    feed(agg, 0, 25, *bad)
    feed(agg, 5, 25, *good)
    feed(agg, 10, 25, *bad)
    report = agg.report()
    assert report["health"]["status"] == "watch"
    assert [w["status"] for w in report["windows"]] == ["breach", "ok", "breach"]

    agg = aggregator()
    feed(agg, 0, 25, *bad)
    feed(agg, 5, 10, *bad)  # too thin to count: breaks the run
    feed(agg, 10, 25, *bad)
    report = agg.report()
    assert [w["status"] for w in report["windows"]] == ["breach", "insufficient_support", "breach"]
    assert report["health"]["status"] == "watch"

    agg = aggregator()
    feed(agg, 0, 35, *bad)
    feed(agg, 15, 35, *bad)  # windows 1 and 2 have no hands at all: reported empty
    report = agg.report()
    assert [(w["window"], w["attempted"], w["status"]) for w in report["windows"]] == [
        (0, 35, "breach"),
        (1, 0, "insufficient_support"),
        (2, 0, "insufficient_support"),
        (3, 35, "breach"),
    ]
    assert report["health"]["status"] == "watch"

    agg = aggregator()
    feed(agg, 0, 25, *good)
    feed(agg, 5, 25, *bad)
    feed(agg, 10, 25, *bad)
    report = agg.report()
    assert report["health"]["status"] == "alarm"
    assert report["health"]["alarm"] == {
        "from_window": 1,
        "to_window": 2,
        "reasons": ["disagreement"],
        "raised_at_replay_s": 15.0,
    }


def test_errors_are_counted_and_never_hidden_as_missing_support() -> None:
    agg = aggregator(subject="active")
    feed(agg, 0, 25, failed(), ok())
    feed(agg, 5, 25, failed(), ok())
    report = agg.report()
    totals = report["totals"]
    assert totals["valid_pairs"] == 0
    assert totals["missing_pairs"] == {"active_failed": 50}
    assert totals["active"]["error_kinds"] == {"Boom": 50}
    assert report["health"]["status"] == "alarm"  # error checks count attempts, not pairs
    assert report["health"]["reasons"] == ["active_error_rate"]
    statuses = {c["check"]: c["status"] for c in report["checks"]}
    assert statuses == {
        "active_error_rate": "breach",
        "disagreement": "insufficient_support",
        "abstention_increase": "insufficient_support",
        "latency_p95": "ok",  # 0.1 ms on both sides
    }


def test_latency_breaches_need_both_the_ratio_and_the_absolute_delta() -> None:
    def run(active_ms: float, shadow_ms: float) -> str:
        agg = aggregator()
        for start in (0, 5):
            feed(agg, start, 25, ok(latency_ms=active_ms), ok(latency_ms=shadow_ms))
        return str({c["check"]: c["status"] for c in agg.report()["checks"]}["latency_p95"])

    assert run(1.0, 3.0) == "ok"  # 3x but only 2 ms slower: scheduler noise territory
    assert run(1.0, 7.0) == "breach"  # 7x and 6 ms slower
    assert run(20.0, 26.0) == "ok"  # 6 ms slower but only 1.3x


def test_abstention_is_counted_per_side() -> None:
    abstained = Outcome(HandGesture.OTHER, True, MS // 10)
    agg = aggregator()
    feed(agg, 0, 25, ok(HandGesture.OTHER), abstained)
    feed(agg, 5, 25, ok(HandGesture.OTHER), abstained)
    report = agg.report()
    assert report["totals"]["shadow"]["abstention_rate"] == 1.0
    assert report["health"]["reasons"] == ["abstention_increase"]


def test_without_a_shadow_only_the_active_release_is_judged() -> None:
    agg = aggregator(shadow=False, subject="active")
    for start in (0, 5, 10):
        feed(agg, start, 25, ok(), None)
    report = agg.report()
    assert report["health"]["status"] == "healthy"
    assert [c["check"] for c in report["checks"]] == ["active_error_rate", "latency_p95"]
    assert report["checks"][1]["status"] == "n/a"
    assert "valid_pairs" not in report["totals"]
    with pytest.raises(ValueError, match="exactly when"):
        agg.record(20, ok(), ok())
    with pytest.raises(ValueError, match="only be the subject"):
        aggregator(shadow=False, subject="shadow")


def test_memory_stays_bounded_on_a_long_replay() -> None:
    agg = aggregator()
    for i in range(20_000):
        kind = f"Error{i % 50}"
        agg.record(
            i * 0.05,
            Outcome.failed(kind, MS) if i % 7 == 0 else ok(latency_ms=0.1 + (i % 13) / 10),
            ok(),
            tags={"slice": f"value-{i % 500}"},
        )
    report = agg.report()
    assert len(agg.active.latency.values) == POLICY.latency_reservoir
    assert agg.active.latency.seen == 20_000
    assert len(agg.windows) == POLICY.max_windows
    assert report["windows_evicted"] == 200 - POLICY.max_windows
    assert len(agg.slices["slice"]) == POLICY.max_slice_values + 1
    assert OTHER_VALUE in agg.slices["slice"]
    assert len(agg.active.error_kinds) == POLICY.max_error_kinds + 1
    assert sum(agg.active.error_kinds.values()) == agg.active.errors


def test_reservoir_quantiles() -> None:
    import random

    r = Reservoir(10, random.Random(1))
    assert r.quantile(0.95) is None
    for v in range(1, 101):
        r.add(float(v))
    assert len(r.values) == 10
    assert r.seen == 100
    full = Reservoir(1000, random.Random(1))
    for v in range(1, 101):
        full.add(float(v))
    assert full.quantile(0.5) == 50.0
    assert full.quantile(0.95) == 95.0


def test_quality_is_reported_only_for_fully_labeled_replays() -> None:
    agg = aggregator()
    agg.record(0, ok(), ok())
    assert agg.report()["quality"] == {
        "reported": False,
        "reason": "unlabeled replay: no quality is reported",
    }
    agg = aggregator()
    agg.record(0, ok(), ok(), label=HandGesture.PEACE)
    agg.record(1, ok(), ok())
    assert "partially labeled (1 of 2)" in agg.report()["quality"]["reason"]
    agg = aggregator()
    agg.record(0, failed(), ok(), label=HandGesture.PEACE)
    quality = agg.report()["quality"]
    assert quality["active"]["per_label"]["peace"]["recall"] == 0.0  # a failed call is a miss
    assert quality["active"]["per_label"]["peace"]["predicted"] == 0
    assert quality["shadow"]["accuracy"] == 1.0


# --- outcomes, the tap, injection -------------------------------------------------------------


class Fixed:
    def __init__(self, prediction: GesturePrediction | None = None, error: Exception | None = None) -> None:
        self.prediction = prediction
        self.error = error
        self.calls = 0

    def predict(self, landmarks: Points, aspect: float) -> GesturePrediction:
        self.calls += 1
        if self.error is not None:
            raise self.error
        assert self.prediction is not None
        return self.prediction


POINTS = np.zeros((21, 2), dtype=np.float32)


def test_outcomes_from_predictions() -> None:
    assert Outcome.of(GesturePrediction("peace", 0.9, HandGesture.PEACE), 5).abstained is False
    low = Outcome.of(GesturePrediction("peace", 0.3, HandGesture.OTHER), 5)
    assert low.ok
    assert low.abstained
    assert not Outcome.of(GesturePrediction("no_gesture", 0.9, HandGesture.OTHER), 5).abstained
    nan = Outcome.of(GesturePrediction("peace", float("nan"), HandGesture.OTHER), 5)
    assert not nan.ok
    assert nan.error == "non_finite_output"
    out = timed_predict(Fixed(error=ValueError("x")), POINTS, 1.0, clock=iter([10, 25]).__next__)
    assert (out.ok, out.error, out.latency_ns) == (False, "ValueError", 15)


def test_the_tap_records_pairs_and_swallows_its_own_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    agg = aggregator(subject="shadow")
    shadow = Fixed(GesturePrediction("fist", 0.9, HandGesture.FIST))
    tap = ShadowTap(agg, shadow)
    tap.frame_ts = 100.0
    tap.observe(POINTS, 1.0, GesturePrediction("peace", 0.9, HandGesture.PEACE), 1000)
    tap.observe(POINTS, 1.0, None, 1000, "RuntimeError")
    assert agg.attempted == 2
    assert agg.disagreements == 1
    assert agg.missing == {"active_failed": 1}
    assert shadow.calls == 2  # the shadow still runs when the active call failed

    def broken(*_a: object, **_k: object) -> None:
        raise RuntimeError("aggregator bug")

    monkeypatch.setattr(agg, "record", broken)
    tap.observe(POINTS, 1.0, GesturePrediction("peace", 0.9, HandGesture.PEACE), 1000)
    assert tap.tap_failures == 1
    with pytest.raises(ValueError, match="disagree"):
        ShadowTap(aggregator(shadow=False, subject="active"), shadow)


def test_injection_parsing_and_the_fault() -> None:
    inj = Injection.parse(f"{PASS}:latency_ms=25,error_every=4")
    assert inj == Injection(PASS, 25.0, 4)
    assert inj.describe()["expected_error_rate"] == 0.25
    assert Injection.parse(f"{PASS}:error_every=2") == Injection(PASS, 0.0, 2)
    for bad, message in (
        ("no-colon", "expected REF"),
        (f"{PASS}:speed=3", "unknown"),
        (":latency_ms=1", "expected"),
    ):
        with pytest.raises(ValueError, match=message):
            Injection.parse(bad)
    with pytest.raises(ValueError, match="negative"):
        Injection(PASS, -1.0)
    slept: list[float] = []
    inner = Fixed(GesturePrediction("peace", 0.9, HandGesture.PEACE))
    fault = InjectedFault(inner, Injection(PASS, 25.0, 3), sleep=slept.append)
    results = []
    for _ in range(6):
        try:
            results.append(fault.predict(POINTS, 1.0).name)
        except InjectedFaultError:
            results.append("fail")
    assert results == ["peace", "peace", "fail", "peace", "peace", "fail"]
    assert slept == [0.025] * 6
    assert inner.calls == 4


def test_replay_and_report_names_are_validated(store: ReleaseStore, tmp_path: Path) -> None:
    for kw in ({"replay_hz": 0.0}, {"repeat": 0}):
        with pytest.raises(ValueError, match="replay_hz must be positive"):
            replay_cohort(FIXTURE, model(store, BASE), None, POLICY, SPEC, subject="active", **kw)
    with pytest.raises(ValueError, match="letters, digits"):
        save_report(tmp_path, "../escape", {})
    path, digest = save_report(tmp_path, "ok-name_1", {"a": 1})
    assert path == tmp_path / "monitoring" / "reports" / "ok-name_1.json"
    assert len(digest) == 64
