"""Staging release control (VG-03): bootstrap, activate and roll back one staging
environment, and bind its active release to a new session.

Nothing here runs unless ``RELEASE_STAGING_DIR`` (``Settings.release_staging_dir``) names a
staging directory or an operator calls ``scripts/model_release.py``; the default runtime
never imports it.

* **bootstrap**: empty state only. Activates an explicitly chosen, verified release with no
  gate evidence and records that as its own event.
* **activate**: needs a stored ``evaluate`` result whose decision recomputes identically under
  the pinned policy, passes, authorizes this namespace, names this release as candidate and
  was measured against the release that is active now. The candidate artifact must verify
  (bytes, validation, smoke inference) before the pointer moves.
* **rollback**: makes the previous release active again after verifying its artifact, and
  clears ``previous``. Going forward again is a new activation with evidence. An operator
  signal (VG-04 shadow monitoring) may be cited; it is recorded in the event's evidence.

Each runs inside ``ReleaseState.transition``: expected generation, operation id, one
transaction for the pointer and its event; any refusal leaves both unchanged.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import structlog
from pydantic import ValidationError

from backend.hands.learned import GestureModel
from backend.model_release.gate import decide, load_policy
from backend.model_release.schemas import EvaluationReport, GateDecision, Manifest, Policy
from backend.model_release.spec import EvalSpec, canonical_digest, load_spec
from backend.model_release.state import (
    Event,
    Planned,
    Pointer,
    RefusedError,
    ReleaseNotReadyError,
    ReleaseState,
    Request,
    StateError,
)
from backend.model_release.store import ArtifactError, ReleaseStore

log = structlog.get_logger(__name__)
FIXTURE_NAMESPACE = "fixture-staging"  # the only namespace that accepts test-only manifests


def verify_release(
    store: ReleaseStore,
    ref: str,
    spec: EvalSpec,
    namespace: str,
    *,
    manifest_sha256: str | None = None,
) -> tuple[Manifest, GestureModel]:
    """The registered manifest and its loaded model, after every check the store does (bytes,
    size, validation, a smoke inference). Raises ArtifactError or RefusedError."""
    manifest = store.manifest(ref)
    if manifest_sha256 is not None and manifest.digest != manifest_sha256:
        raise ArtifactError(
            f"{ref}: manifest {manifest.digest[:12]} is not the recorded {manifest_sha256[:12]}"
        )
    if manifest.test_only and namespace != FIXTURE_NAMESPACE:
        raise RefusedError(f"{ref} is test-only and may only run in {FIXTURE_NAMESPACE}")
    _, model = store.resolve(manifest, spec)
    return manifest, model


def _verified(store: ReleaseStore, ref: str, spec: EvalSpec, namespace: str, **kw: Any) -> Manifest:
    try:
        return verify_release(store, ref, spec, namespace, **kw)[0]
    except ArtifactError as exc:
        raise RefusedError(f"release not usable: {exc}") from exc


def _evidence(raw: bytes, policy: Policy, spec: EvalSpec) -> GateDecision:
    """The stored decision, after checking it still follows from its stored report."""
    try:
        stored = json.loads(raw)
        saved = GateDecision.model_validate(stored["decision"])
        report = stored["report"]
    except (ValueError, KeyError, TypeError, ValidationError) as exc:
        raise RefusedError(f"evidence is not a stored evaluate result: {exc}") from exc
    if report is None:
        raise RefusedError(f"evidence has no report: the decision was {saved.decision}")
    try:
        recomputed = decide(EvaluationReport.model_validate(report), policy, spec)
    except ValidationError as exc:
        raise RefusedError(
            f"evidence report does not match the report schema: {exc.error_count()} errors"
        ) from exc
    if recomputed != saved:
        raise RefusedError("the stored decision does not follow from its report under the pinned policy")
    return saved


def _evidence_record(decision: GateDecision, file_sha256: str) -> dict[str, Any]:
    return {
        "evidence_file_sha256": file_sha256,
        "decision": decision.decision,
        "mode": decision.mode,
        "authorizes": decision.authorizes,
        "report_sha256": decision.report_sha256,
        "policy_sha256": decision.policy_sha256,
        "spec_digest": decision.spec_digest,
        "cohort_digest": decision.cohort_digest,
        "baseline_ref": decision.baseline_ref,
        "baseline_manifest_sha256": decision.baseline_manifest_sha256,
        "candidate_manifest_sha256": decision.candidate_manifest_sha256,
    }


def bootstrap(directory: Path, namespace: str, ref: str, operation_id: str) -> tuple[Event, bool]:
    try:
        state = ReleaseState.open_or_create(directory, namespace)
    except StateError as exc:
        raise RefusedError(str(exc)) from exc
    spec = load_spec()

    def check(pointer: Pointer) -> Planned:  # transition() already requires generation 0
        manifest = _verified(state.store, ref, spec, namespace)
        return Planned(
            manifest.ref,
            manifest.digest,
            None,
            None,
            {"bootstrap": "explicitly selected baseline, no gate evidence", "test_only": manifest.test_only},
        )

    request = Request("bootstrap", operation_id, namespace, ref, 0, None)
    return state.transition(request, check)


def open_state(directory: Path) -> ReleaseState:
    try:
        return ReleaseState.open(directory)
    except StateError as exc:
        raise RefusedError(str(exc)) from exc


def activate(
    directory: Path,
    namespace: str,
    ref: str,
    evidence: Path,
    expected_generation: int,
    operation_id: str,
    *,
    policy: Policy | None = None,
) -> tuple[Event, bool]:
    state = open_state(directory)
    try:
        raw = evidence.read_bytes()
    except OSError as exc:
        raise RefusedError(f"cannot read the evidence file {evidence.name}: {exc.strerror}") from exc
    file_sha256 = hashlib.sha256(raw).hexdigest()
    pinned, spec = policy or load_policy(), load_spec()

    def check(pointer: Pointer) -> Planned:
        if pointer.active_ref is None:
            raise RefusedError("nothing is active: bootstrap a verified baseline first")
        decision = _evidence(raw, pinned, spec)
        if decision.decision != "pass":
            raise RefusedError(f"gate decision is {decision.decision} ({', '.join(decision.reasons)})")
        if decision.authorizes != namespace:
            raise RefusedError(f"evidence authorizes {decision.authorizes}, not {namespace}")
        if decision.candidate_ref != ref:
            raise RefusedError(f"evidence is for {decision.candidate_ref}, not {ref}")
        if ref == pointer.active_ref:
            raise RefusedError(f"{ref} is already active")
        if decision.baseline_manifest_sha256 != pointer.active_manifest_sha256:
            raise RefusedError(
                f"evidence was measured against {decision.baseline_ref}"
                f" ({str(decision.baseline_manifest_sha256)[:12]}), but the active release is"
                f" {pointer.active_ref} ({str(pointer.active_manifest_sha256)[:12]})"
            )
        manifest = _verified(
            state.store, ref, spec, namespace, manifest_sha256=decision.candidate_manifest_sha256
        )
        return Planned(
            manifest.ref,
            manifest.digest,
            pointer.active_ref,
            pointer.active_manifest_sha256,
            _evidence_record(decision, file_sha256),
        )

    request = Request("activate", operation_id, namespace, ref, expected_generation, file_sha256)
    return state.transition(request, check)


def rollback(
    directory: Path,
    namespace: str,
    expected_generation: int,
    operation_id: str,
    *,
    signal: dict[str, Any] | None = None,
) -> tuple[Event, bool]:
    """``signal``: the operator signal this rollback answers (an operator-log record). It is
    part of the request, so retrying with the same operation id must cite the same signal."""
    state = open_state(directory)
    spec = load_spec()

    def check(pointer: Pointer) -> Planned:
        if pointer.previous_ref is None or pointer.previous_manifest_sha256 is None:
            raise RefusedError("there is no previous release to roll back to")
        manifest = _verified(
            state.store,
            pointer.previous_ref,
            spec,
            namespace,
            manifest_sha256=pointer.previous_manifest_sha256,
        )
        evidence: dict[str, Any] = {
            "rolled_back": pointer.active_ref,
            "rolled_back_manifest_sha256": pointer.active_manifest_sha256,
        }
        if signal is not None:
            evidence["signal"] = signal
        return Planned(manifest.ref, manifest.digest, None, None, evidence)

    cited = canonical_digest(signal) if signal is not None else None
    request = Request("rollback", operation_id, namespace, None, expected_generation, cited)
    return state.transition(request, check)


# --- runtime binding ----------------------------------------------------------------------


@dataclass(frozen=True)
class BoundRelease:
    """The release one new session runs: resolved, verified and loaded when its perceptor is
    built, then held in memory for the whole session."""

    namespace: str
    generation: int
    ref: str
    manifest_sha256: str
    artifact_sha256: str
    model: GestureModel
    load_id: int


def bind_active(directory: Path) -> tuple[ReleaseState, BoundRelease]:
    """Bind the active release for a new session, recording the load. Raises ReleaseNotReadyError
    (and records a failed load when the state exists) instead of selecting anything else."""
    try:
        state = ReleaseState.open(directory)
        namespace = state.namespace
    except StateError as exc:
        log.error("gesture_release_not_ready", reason=str(exc))
        raise ReleaseNotReadyError(f"staging state unavailable: {exc}") from exc
    pointer = state.pointer()
    try:
        if pointer.active_ref is None or pointer.active_manifest_sha256 is None:
            raise ArtifactError("no release is active (bootstrap first)")
        manifest, model = verify_release(
            state.store,
            pointer.active_ref,
            load_spec(),
            namespace,
            manifest_sha256=pointer.active_manifest_sha256,
        )
    except (ArtifactError, RefusedError) as exc:
        load_id = state.record_load(pointer, "failed", detail=str(exc))
        log.error(
            "gesture_release_load_failed",
            generation=pointer.generation,
            ref=pointer.active_ref,
            load_id=load_id,
            reason=str(exc),
        )
        raise ReleaseNotReadyError(f"staging release not ready: {exc}") from exc
    load_id = state.record_load(pointer, "loaded", artifact_sha256=manifest.artifact.sha256)
    release = BoundRelease(
        namespace, pointer.generation, manifest.ref, manifest.digest, manifest.artifact.sha256, model, load_id
    )
    return state, release


def readiness(directory: Path) -> dict[str, Any]:
    """Whether a new staging session could bind its release now; checks without recording."""
    try:
        state = ReleaseState.open(directory)
        namespace = state.namespace
    except StateError as exc:
        return {"status": "error", "detail": str(exc)}
    pointer = state.pointer()
    body: dict[str, Any] = {
        "namespace": namespace,
        "generation": pointer.generation,
        "active": pointer.active_ref,
    }
    try:
        if pointer.active_ref is None:
            raise ArtifactError("no release is active (bootstrap first)")
        verify_release(
            state.store,
            pointer.active_ref,
            load_spec(),
            namespace,
            manifest_sha256=pointer.active_manifest_sha256,
        )
    except (ArtifactError, RefusedError) as exc:
        return {"status": "error", **body, "detail": str(exc)}
    return {"status": "ok", **body}
