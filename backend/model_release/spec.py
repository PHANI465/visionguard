"""The frozen gesture evaluation spec (``specs/eval_v<revision>.json``) and its digest."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.core.types import HandGesture

SPECS = Path(__file__).resolve().parent / "specs"


def canonical_digest(value: object) -> str:
    """SHA-256 of ``value`` as sorted, compact JSON: stable across OS line endings."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def text_digest(path: Path) -> str:
    """SHA-256 of a text file with line endings normalized to LF (a Windows checkout may be CRLF)."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def file_digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


@dataclass(frozen=True)
class TimingSpec:
    cases: int
    warmup_calls: int
    repeats: int
    seed: int


@dataclass(frozen=True)
class EvalSpec:
    spec_id: str
    revision: int
    labels: tuple[HandGesture, ...]
    fine_to_label: dict[str, HandGesture]
    critical: HandGesture
    min_support: int
    heldout_aspect: float
    timing: TimingSpec
    raw: dict[str, Any]

    @property
    def digest(self) -> str:
        return canonical_digest(self.raw)

    def ref(self) -> dict[str, object]:
        return {"spec_id": self.spec_id, "revision": self.revision, "digest": self.digest}

    def label_for(self, fine: str) -> HandGesture:
        return self.fine_to_label.get(fine, HandGesture.OTHER)


def load_spec(path: Path | None = None) -> EvalSpec:
    raw: dict[str, Any] = json.loads((path or SPECS / "eval_v1.json").read_text(encoding="utf-8"))
    label_map = raw["label_map"]
    timing = raw["timing"]
    return EvalSpec(
        spec_id=raw["spec_id"],
        revision=int(raw["revision"]),
        labels=tuple(HandGesture(v) for v in label_map["labels"]),
        fine_to_label={k: HandGesture(v) for k, v in label_map["fine_to_label"].items()},
        critical=HandGesture(raw["critical_label"]),
        min_support=int(raw["slices"]["min_support"]),
        heldout_aspect=float(raw["modes"]["heldout"]["source_aspect"]),
        timing=TimingSpec(
            int(timing["cases"]), int(timing["warmup_calls"]), int(timing["repeats"]), int(timing["seed"])
        ),
        raw=raw,
    )
