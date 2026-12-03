"""Rule-profile schema (data/rules/*.json, rules_profiles table, /config/* API).

OWNED BY THE LEAD.

A rule fires while ``signals[signal] <op> value`` has held continuously for at
least ``min_duration_s``. Its contribution is ``severity``; the rule score of a
frame is the **max** over active rules (00-ANALYSIS C5). The pseudo-signal
``activity`` compares against the current ActivityLabel value.
"""

from __future__ import annotations

import re
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.core.types import ActivityLabel, Signals

RULE_SIGNALS: frozenset[str] = Signals.field_names() | {"activity"}
_SLUG = re.compile(r"^[a-z][a-z0-9_]{1,49}$")


class Op(StrEnum):
    EQ = "=="
    NE = "!="
    GT = ">"
    GTE = ">="
    LT = "<"
    LTE = "<="


class Rule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    description: str = ""
    signal: str
    op: Op
    value: bool | int | float | str
    min_duration_s: float = Field(default=0.0, ge=0.0, le=3600.0)
    severity: float = Field(ge=0.0, le=1.0)
    cooldown_s: float = Field(default=10.0, ge=0.0, le=3600.0)
    enabled: bool = True

    @field_validator("id")
    @classmethod
    def _slug(cls, v: str) -> str:
        if not _SLUG.match(v):
            raise ValueError("rule id must be a lowercase slug (a-z, 0-9, _), 2-50 chars")
        return v

    @model_validator(mode="after")
    def _check_signal(self) -> Rule:
        if self.signal not in RULE_SIGNALS:
            raise ValueError(f"unknown signal {self.signal!r}; allowed: {sorted(RULE_SIGNALS)}")
        valid_activity = self.op in (Op.EQ, Op.NE) and self.value in {a.value for a in ActivityLabel}
        if self.signal == "activity" and not valid_activity:
            raise ValueError("activity rules need op ==/!= and a valid ActivityLabel value")
        return self


class Thresholds(BaseModel):
    model_config = ConfigDict(extra="forbid")

    low: float = Field(default=0.3, ge=0.0, le=1.0)
    medium: float = Field(default=0.6, ge=0.0, le=1.0)
    high: float = Field(default=0.8, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _ordered(self) -> Thresholds:
        if not (self.low < self.medium < self.high):
            raise ValueError("thresholds must satisfy low < medium < high")
        return self


class RuleProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    rules: list[Rule]
    thresholds: Thresholds = Field(default_factory=Thresholds)
    baseline_enabled: bool = True
    baseline_window_s: float = Field(default=60.0, ge=10.0, le=600.0)
    ema_alpha: float = Field(default=0.4, gt=0.0, le=1.0)  # smoothing of raw score
    alerts_enabled: bool = True  # False => no AnomalyEvents/webhooks (self_track)
    severity_enabled: bool = True  # False => score always 0, flags still logged
    event_cooldown_s: float = Field(default=10.0, ge=0.0)  # min gap between events at the same level

    @field_validator("name")
    @classmethod
    def _slug(cls, v: str) -> str:
        if not _SLUG.match(v):
            raise ValueError("profile name must be a lowercase slug")
        return v

    @model_validator(mode="after")
    def _unique_ids(self) -> RuleProfile:
        ids = [r.id for r in self.rules]
        if len(ids) != len(set(ids)):
            raise ValueError("rule ids must be unique within a profile")
        return self
