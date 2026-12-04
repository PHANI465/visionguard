"""Continuous-duration rules evaluated on the source timeline."""

import operator
from dataclasses import dataclass

from backend.core.rules import Op, Rule, RuleProfile
from backend.core.types import ActivityLabel, Signals


@dataclass
class RuleEvaluation:
    score: float
    active: list[str]
    newly_active: list[str]


@dataclass
class _State:
    condition_since_ts: float | None = None
    active: bool = False
    last_fired_ts: float | None = None


_ORDER = {Op.GT: operator.gt, Op.GTE: operator.ge, Op.LT: operator.lt, Op.LTE: operator.le}


def _matches(rule: Rule, signals: Signals, label: ActivityLabel | None) -> bool:
    actual = label if rule.signal == "activity" else getattr(signals, rule.signal)
    expected = rule.value
    if actual is None:
        return False
    if isinstance(actual, bool):
        if not isinstance(expected, bool):
            return False
    elif isinstance(actual, int | float):
        try:
            actual, expected = float(actual), float(expected)
        except ValueError:
            return False
        if rule.op in _ORDER:
            return bool(_ORDER[rule.op](actual, expected))
    elif not isinstance(expected, str):
        return False
    return bool(actual == expected if rule.op == Op.EQ else rule.op == Op.NE and actual != expected)


class RuleEngine:
    def __init__(self, profile: RuleProfile) -> None:
        self._rules = [(rule, _State()) for rule in profile.rules if rule.enabled]

    def update(self, signals: Signals, activity_label: ActivityLabel | None, ts: float) -> RuleEvaluation:
        result = RuleEvaluation(0.0, [], [])
        for rule, state in self._rules:
            if not _matches(rule, signals, activity_label):
                state.condition_since_ts = None
                state.active = False
                continue
            if state.condition_since_ts is None:
                state.condition_since_ts = ts
            if ts - state.condition_since_ts < rule.min_duration_s:
                continue
            result.active.append(rule.id)
            result.score = max(result.score, rule.severity)
            if not state.active and (
                state.last_fired_ts is None or ts - state.last_fired_ts >= rule.cooldown_s
            ):
                result.newly_active.append(rule.id)
                state.last_fired_ts = ts
            state.active = True
        return result
