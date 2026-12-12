"""Versioned records of the release workflow (VG-02): release manifest, gate policy,
paired evaluation report and gate decision. Every record carries a ``schema_id`` and
rejects unknown fields, so a record from another schema version fails loudly."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from backend.model_release.spec import canonical_digest

Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Mode = Literal["fixture", "heldout"]
ArmRole = Literal["baseline", "candidate"]
CheckStatus = Literal["pass", "fail", "insufficient", "rejected", "not_gated"]
Decision = Literal["pass", "fail", "insufficient_evidence", "rejected"]

ARTIFACT_FORMAT: Literal["npz-gesture-mlp/1"] = (
    "npz-gesture-mlp/1"  # the arrays scripts/train_gestures.py save() writes
)
FEATURE_SCHEMA: Literal["vg-hand-features-62/1"] = (
    "vg-hand-features-62/1"  # backend.hands.learned.hand_features
)
MAX_ARTIFACT_BYTES = 32 * 1024 * 1024


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    @property
    def digest(self) -> str:
        """SHA-256 of the record as canonical JSON."""
        return canonical_digest(self.model_dump(mode="json"))


class Thresholds(Record):
    min_confidence: float = Field(gt=0, le=1)
    middle_finger_confidence: float = Field(gt=0, le=1)


class ArtifactRef(Record):
    format: Literal["npz-gesture-mlp/1"] = ARTIFACT_FORMAT
    sha256: Sha256
    bytes: int = Field(gt=0, le=MAX_ARTIFACT_BYTES)


class LabelSchema(Record):
    classes: list[str] = Field(min_length=2)
    classes_sha256: Sha256
    label_map_sha256: Sha256  # the eval spec's label map the classes are scored through


class Manifest(Record):
    """One immutable release: artifact bytes plus everything that changes its output."""

    schema_id: Literal["vg-gesture-manifest/1"] = "vg-gesture-manifest/1"
    model_id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,63}$")
    version: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
    artifact: ArtifactRef
    feature_schema: Literal["vg-hand-features-62/1"] = FEATURE_SCHEMA
    label_schema: LabelSchema
    thresholds: Thresholds
    test_only: bool = False  # deliberate or fixture variants: never outside fixture evaluation
    provenance: dict[str, str] = Field(default_factory=dict)

    @property
    def ref(self) -> str:
        return f"{self.model_id}@{self.version}"


class SupportRule(Record):
    min_true_per_label: int = Field(ge=1)
    min_predicted_critical: int = Field(ge=1)


class QualityRule(Record):
    macro_f1_drop_max: float = Field(ge=0)
    critical_precision_drop_max: float = Field(ge=0)
    critical_recall_drop_max: float = Field(ge=0)


class LatencyRule(Record):
    p95_ratio_max: float = Field(gt=1)
    gated_modes: list[Mode]


class Policy(Record):
    schema_id: Literal["vg-gesture-policy/1"] = "vg-gesture-policy/1"
    policy_id: str
    revision: int = Field(ge=1)
    spec_digest: Sha256
    cohorts: dict[str, Mode]  # cohort id -> the only mode it may be scored in
    support: dict[Mode, SupportRule]
    quality: QualityRule
    latency: LatencyRule
    authorizes: dict[Mode, str]  # what a pass in that mode allows VG-03 to activate into
    notes: list[str] = Field(default_factory=list)


class ArmReport(Record):
    role: ArmRole
    manifest: Manifest
    manifest_sha256: Sha256
    identity: dict[str, Any]
    metrics: dict[str, Any]
    fine_slices: dict[str, Any]
    predictions_sha256: Sha256
    failed_cases: int = Field(ge=0)
    failed_case_ids: list[str]  # the first 20


class TimingReport(Record):
    boundary: str
    order: str
    cases: int
    warmup_calls: int
    repeats: int
    samples_per_arm: int
    baseline: dict[str, float]
    candidate: dict[str, float]
    p95_ratio: float


class EvaluationReport(Record):
    schema_id: Literal["vg-gesture-eval-report/1"] = "vg-gesture-eval-report/1"
    spec: dict[str, Any]
    policy_sha256: Sha256
    mode: Mode
    evidence_label: str
    cohort: dict[str, Any]
    baseline: ArmReport
    candidate: ArmReport
    timing: TimingReport | None
    environment: dict[str, Any]
    origin_commit: str | None
    created_utc: str | None


class Check(Record):
    check: str
    status: CheckStatus
    detail: str
    values: dict[str, Any] = Field(default_factory=dict)


class GateDecision(Record):
    schema_id: Literal["vg-gesture-gate/1"] = "vg-gesture-gate/1"
    decision: Decision
    reasons: list[str]  # the checks that did not pass
    checks: list[Check]
    mode: Mode | None
    authorizes: str | None  # set only on pass
    report_sha256: str | None  # None when no report could be produced (invalid artifact)
    policy_sha256: str
    spec_digest: str
    cohort_digest: str | None
    baseline_ref: str
    baseline_manifest_sha256: str | None  # the active release a promotion must still find
    candidate_ref: str
    candidate_manifest_sha256: str | None
