"""Staging state and operations (VG-03): the pointer moves only through checked, atomic,
audited transitions; every refusal leaves the pointer and the event log as they were."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from backend.model_release import staging
from backend.model_release.fixture_models import centroid_model
from backend.model_release.gate import load_policy
from backend.model_release.spec import load_spec
from backend.model_release.state import (
    NAMESPACES,
    STATE_FILE,
    Event,
    Planned,
    Pointer,
    RefusedError,
    ReleaseNotReadyError,
    ReleaseState,
    Request,
    StateError,
)
from backend.model_release.store import register_artifact, write_gesture_npz
from tests.test_model_release.staging_helpers import (
    BASE,
    DEGRADED,
    NS,
    PASS,
    Staging,
    make_staging,
    remove,
)


@pytest.fixture
def env(tmp_path: Path) -> Staging:
    return make_staging(tmp_path / "staging")


def snapshot(state: ReleaseState) -> tuple[object, ...]:
    return state.pointer(), state.events()


def activate(
    env: Staging, generation: int = 1, op: str = "act-1", ref: str = PASS, evidence: Path | None = None
) -> tuple[Event, bool]:
    return staging.activate(env.root, NS, ref, evidence or env.passing, generation, op)


def test_namespaces_are_what_the_pinned_policy_authorizes() -> None:
    assert set(NAMESPACES) == set(load_policy().authorizes.values())


def test_bootstrap_activate_rollback_one_event_each(env: Staging) -> None:
    state = env.state
    boot = state.events()[0]
    assert (boot.action, boot.generation_before, boot.generation_after, boot.to_ref) == (
        "bootstrap",
        0,
        1,
        BASE,
    )
    assert boot.from_ref is None
    assert boot.evidence["test_only"] is True

    event, repeated = activate(env)
    assert not repeated
    pointer = state.pointer()
    assert (pointer.generation, pointer.active_ref, pointer.previous_ref) == (2, PASS, BASE)
    assert pointer.active_manifest_sha256 == env.store.manifest(PASS).digest
    assert pointer.last_event_id == event.event_id
    decision = json.loads(env.passing.read_text(encoding="utf-8"))["decision"]
    assert event.evidence["report_sha256"] == decision["report_sha256"]
    assert event.evidence["policy_sha256"] == load_policy().digest
    assert event.evidence["authorizes"] == NS
    assert (event.from_ref, event.to_ref) == (BASE, PASS)

    back, _ = staging.rollback(env.root, NS, 2, "rb-1")
    pointer = state.pointer()
    assert (pointer.generation, pointer.active_ref, pointer.previous_ref) == (3, BASE, None)
    assert back.evidence == {
        "rolled_back": PASS,
        "rolled_back_manifest_sha256": env.store.manifest(PASS).digest,
    }
    assert [e.action for e in state.events()] == ["bootstrap", "activate", "rollback"]
    assert [e.generation_after for e in state.events()] == [1, 2, 3]
    # One step only: going forward again needs evidence, and nothing is left to roll back to.
    with pytest.raises(RefusedError, match="no previous release"):
        staging.rollback(env.root, NS, 3, "rb-2")


def test_the_failing_candidate_leaves_the_pointer_and_log_unchanged(env: Staging) -> None:
    before = snapshot(env.state)
    with pytest.raises(RefusedError, match=r"gate decision is fail \(macro_f1, critical_precision"):
        activate(env, ref=DEGRADED, evidence=env.failing, op="act-bad")
    assert snapshot(env.state) == before
    (refusal,) = env.state.refusals()
    assert (refusal.action, refusal.target_ref, refusal.operation_id) == ("activate", DEGRADED, "act-bad")
    assert (refusal.expected_generation, refusal.generation_seen) == (1, 1)


def test_stale_generations_and_repeated_operations(env: Staging) -> None:
    first, repeated = activate(env)
    assert not repeated
    before = snapshot(env.state)
    again, repeated = activate(env)  # a retry of the completed operation
    assert repeated
    assert again == first
    assert snapshot(env.state) == before
    with pytest.raises(RefusedError, match="already used by event 2 for a different request"):
        activate(env, generation=2)
    with pytest.raises(RefusedError, match="stale generation: expected 1, current is 2"):
        activate(env, op="act-2")
    with pytest.raises(RefusedError, match="stale generation"):
        staging.rollback(env.root, NS, 1, "rb-1")
    assert snapshot(env.state) == before
    assert len(env.state.refusals()) == 3
    assert (
        Request("rollback", "a", NS, None, 1, None).digest
        == Request("rollback", "b", NS, None, 1, None).digest
    )


def test_evidence_must_be_a_reproducible_pass_for_this_target(env: Staging, tmp_path: Path) -> None:
    before = snapshot(env.state)
    with pytest.raises(RefusedError, match=f"evidence is for {PASS}, not {DEGRADED}"):
        activate(env, ref=DEGRADED)
    with pytest.raises(RefusedError, match="this state is 'fixture-staging', not 'staging'"):
        staging.activate(env.root, "staging", PASS, env.passing, 1, "act-ns")
    forged = json.loads(env.failing.read_text(encoding="utf-8"))
    forged["decision"].update(decision="pass", authorizes=NS, reasons=[])
    forged_file = tmp_path / "forged.json"
    forged_file.write_text(json.dumps(forged), encoding="utf-8")
    with pytest.raises(RefusedError, match="does not follow from its report under the pinned policy"):
        activate(env, ref=DEGRADED, evidence=forged_file, op="act-forged")
    no_report = tmp_path / "no-report.json"
    no_report.write_text(json.dumps({"report": None, "decision": forged["decision"]}), encoding="utf-8")
    with pytest.raises(RefusedError, match="has no report"):
        activate(env, evidence=no_report, op="act-none")
    bad_report = tmp_path / "bad-report.json"
    bad_report.write_text(json.dumps({"report": {"x": 1}, "decision": forged["decision"]}), encoding="utf-8")
    with pytest.raises(RefusedError, match="does not match the report schema"):
        activate(env, evidence=bad_report, op="act-schema")
    garbage = tmp_path / "garbage.json"
    garbage.write_text("not json", encoding="utf-8")
    with pytest.raises(RefusedError, match="not a stored evaluate result"):
        activate(env, evidence=garbage, op="act-garbage")
    assert snapshot(env.state) == before


def test_evidence_must_be_measured_against_the_active_release(tmp_path: Path) -> None:
    env = make_staging(tmp_path / "staging", bootstrap=False)
    staging.bootstrap(env.root, NS, DEGRADED, "boot-degraded")
    with pytest.raises(
        RefusedError, match=f"measured against {BASE} .* but the active release is {DEGRADED}"
    ):
        activate(env)
    # And a candidate that is already active needs no activation.
    other = make_staging(tmp_path / "other", bootstrap=False)
    staging.bootstrap(other.root, NS, PASS, "boot-pass")
    with pytest.raises(RefusedError, match="is already active"):
        activate(other)


def test_wrong_gate_target_and_test_only_releases(tmp_path: Path) -> None:
    """A fixture pass authorizes fixture-staging only; real staging refuses test-only models."""
    env = make_staging(tmp_path / "staging", bootstrap=False)
    with pytest.raises(RefusedError, match="test-only and may only run in fixture-staging"):
        staging.bootstrap(env.root, "staging", BASE, "boot-1")
    # The refused bootstrap created an empty state: still generation 0, nothing active.
    assert env.state.pointer().generation == 0
    assert env.state.namespace == "staging"
    work = tmp_path / "real.npz"
    write_gesture_npz(centroid_model(), work)
    real = register_artifact(
        env.store, work, "gesture-mlp", "real-1", load_spec(), env.store.manifest(BASE).thresholds
    )
    staging.bootstrap(env.root, "staging", real.ref, "boot-2")
    before = snapshot(env.state)
    with pytest.raises(RefusedError, match="evidence authorizes fixture-staging, not staging"):
        staging.activate(env.root, "staging", PASS, env.passing, 1, "act-1")
    assert snapshot(env.state) == before
    with pytest.raises(RefusedError, match="this state is 'staging'"):
        staging.bootstrap(env.root, NS, BASE, "boot-3")


def test_missing_or_corrupt_artifacts_never_move_the_pointer(env: Staging) -> None:
    remove(env.artifact(PASS))
    before = snapshot(env.state)
    with pytest.raises(RefusedError, match=r"release not usable: .* is missing"):
        activate(env)
    assert snapshot(env.state) == before
    # Put it back (the store re-copies identical bytes), activate, then lose the previous one.
    other = make_staging(env.root.parent / "again", bootstrap=False)
    env.store.put_artifact(other.artifact(PASS))
    activate(env, op="act-2")
    remove(env.artifact(BASE))
    before = snapshot(env.state)
    with pytest.raises(RefusedError, match=r"release not usable: .* is missing"):
        staging.rollback(env.root, NS, 2, "rb-1")
    assert snapshot(env.state) == before


def test_a_broken_active_release_fails_readiness_and_binding(env: Staging) -> None:
    state, release = staging.bind_active(env.root)
    assert (release.ref, release.generation, release.namespace) == (BASE, 1, NS)
    assert state.load(release.load_id).status == "loaded"
    assert staging.readiness(env.root) == {"status": "ok", "namespace": NS, "generation": 1, "active": BASE}
    artifact = env.artifact(BASE)
    artifact.chmod(0o644)
    artifact.write_bytes(b"\0" * artifact.stat().st_size)
    before = env.state.pointer()
    with pytest.raises(ReleaseNotReadyError, match="do not match their digest"):
        staging.bind_active(env.root)
    failed = env.state.loads()[-1]
    assert (failed.status, failed.ref, failed.generation, failed.artifact_sha256) == ("failed", BASE, 1, None)
    assert "do not match their digest" in str(failed.detail)
    assert env.state.pointer() == before
    ready = staging.readiness(env.root)
    assert ready["status"] == "error"
    assert "do not match their digest" in ready["detail"]
    assert len(env.state.loads()) == 2  # readiness checks without recording


def test_nothing_active_or_no_state_is_not_ready(tmp_path: Path) -> None:
    with pytest.raises(ReleaseNotReadyError, match="staging state unavailable: no staging state"):
        staging.bind_active(tmp_path / "missing")
    assert staging.readiness(tmp_path / "missing")["status"] == "error"
    empty = ReleaseState.create(tmp_path / "empty", NS)
    with pytest.raises(ReleaseNotReadyError, match="no release is active"):
        staging.bind_active(empty.directory)
    assert empty.loads()[-1].status == "failed"
    assert staging.readiness(empty.directory)["detail"] == "no release is active (bootstrap first)"
    with pytest.raises(RefusedError, match=r"cannot read the evidence file missing\.json"):
        staging.activate(empty.directory, NS, PASS, tmp_path / "missing.json", 0, "act-0")
    unused = tmp_path / "unused.json"
    unused.write_text("{}", encoding="utf-8")
    with pytest.raises(RefusedError, match="nothing is active"):
        staging.activate(empty.directory, NS, PASS, unused, 0, "act-0")


def test_state_survives_a_restart(env: Staging) -> None:
    activate(env)
    pointer, events = env.state.pointer(), env.state.events()
    reopened = ReleaseState.open(env.root)  # a new process opens the same file
    assert (reopened.pointer(), reopened.events()) == (pointer, events)
    _, release = staging.bind_active(env.root)
    assert (release.ref, release.generation) == (PASS, 2)
    assert (env.root / ".gitignore").read_text(encoding="utf-8") == "*\n"


def test_state_errors(tmp_path: Path, env: Staging) -> None:
    with pytest.raises(StateError, match="namespace must be one of"):
        ReleaseState.create(tmp_path / "x", "production")
    with pytest.raises(StateError, match="already holds a staging state"):
        ReleaseState.create(env.root, NS)
    with pytest.raises(RefusedError, match="no staging state"):
        staging.rollback(tmp_path / "missing", NS, 0, "rb")
    with pytest.raises(RefusedError, match="bootstrap needs an empty state"):
        staging.bootstrap(env.root, NS, PASS, "boot-2")
    with pytest.raises(StateError, match="no load 99"):
        env.state.load(99)
    with sqlite3.connect(env.root / STATE_FILE) as con:
        con.execute("UPDATE meta SET value = 'vg-staging-state/0' WHERE key = 'schema_id'")
    con.close()
    with pytest.raises(StateError, match="expected vg-staging-state/1"):
        ReleaseState.open(env.root)
    junk = tmp_path / "junk"
    junk.mkdir()
    (junk / STATE_FILE).write_bytes(b"not a database, just bytes" * 40)
    with pytest.raises(StateError, match="not a readable staging state"):
        ReleaseState.open(junk)


def test_an_unexpected_error_rolls_the_transaction_back(env: Staging) -> None:
    before = snapshot(env.state)

    def broken(pointer: Pointer) -> Planned:
        raise ValueError("bug in a check")

    with pytest.raises(ValueError, match="bug in a check"):
        env.state.transition(Request("activate", "act-x", NS, PASS, 1, None), broken)
    assert snapshot(env.state) == before
    assert env.state.refusals() == []  # not a refusal: an error, and nothing was written


def test_a_manifest_edited_in_place_is_not_the_recorded_release(env: Staging) -> None:
    path = env.store.manifest_path(BASE)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["provenance"]["note"] = "edited after activation"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ReleaseNotReadyError, match="is not the recorded"):
        staging.bind_active(env.root)
    with pytest.raises(RefusedError, match="namespace must be one of"):
        staging.bootstrap(env.root.parent / "other", "production", BASE, "boot-x")


def test_observations_and_sessions_attach_to_their_load(env: Staging) -> None:
    state, release = staging.bind_active(env.root)
    state.attach_session(release.load_id, "session-a")
    state.record_observation(release.load_id, {"class": "fist", "confidence": 0.9, "gesture": "fist"})
    state.record_observation(release.load_id, {"class": "palm", "confidence": 0.5, "gesture": "open_palm"})
    load = state.load(release.load_id)
    assert load.session_id == "session-a"
    assert load.observed == {"class": "fist", "confidence": 0.9, "gesture": "fist"}  # the first one stays
    assert load.observed_utc is not None
