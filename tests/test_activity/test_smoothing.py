from collections.abc import Sequence

from backend.activity.smoothing import DwellSmoother, DwellThresholds
from backend.core.testing import make_fused
from backend.core.types import ActivityLabel as Label
from backend.core.types import ActivityPrediction, FusedFeatures


class Scripted:
    """Returns the next scripted label; the window's last timestamp is the prediction time."""

    name = "scripted"
    window_size = 1
    stride = 1

    def __init__(self, labels: Sequence[Label]) -> None:
        self._labels = iter(labels)

    def predict(self, window: Sequence[FusedFeatures]) -> ActivityPrediction:
        label = next(self._labels)
        probabilities = dict.fromkeys(Label, 0.0)
        probabilities[label] = 0.7
        probabilities[Label.FOCUSED_WORK] += 0.3
        ts = window[-1].timestamp
        return ActivityPrediction(label, 0.9, probabilities, ts - 6, ts, self.name)


def run(labels: Sequence[Label], dwell: float = 2.5) -> list[ActivityPrediction]:
    smoother = DwellSmoother(Scripted(labels), DwellThresholds(dwell))
    return [smoother.predict([make_fused(i, float(i))]) for i in range(len(labels))]


F, P, A = Label.FOCUSED_WORK, Label.PHONE_USE, Label.LOOKING_AWAY


def test_short_runs_and_alternation_never_show() -> None:
    raw = [F, P, P, P, F, A, P, A, P, F]
    shown = run(raw)
    assert [p.label for p in shown] == [F] * len(raw)
    assert not any(p.changed for p in shown)
    held = shown[1]
    assert held.confidence == 0.3  # the shown label's own probability, not the raw confidence
    assert held.model == "scripted"


def test_a_sustained_label_shows_after_the_dwell_and_marks_one_change() -> None:
    shown = run([F, P, P, P, P, P, F, F, F, F])
    assert [p.label for p in shown] == [F, F, F, F, P, P, P, P, P, F]
    assert [i for i, p in enumerate(shown) if p.changed] == [4, 9]
    assert shown[4].confidence == 0.9


def test_first_prediction_shows_immediately_and_a_new_candidate_restarts_the_clock() -> None:
    shown = run([P, A, A, F, F, F, F], dwell=2)
    assert shown[0].label == P
    assert not shown[0].changed
    # A at t=1,2 then F from t=3: F's clock starts at 3 and shows at 5.
    assert [p.label for p in shown] == [P, P, P, P, P, F, F]


def test_wrapper_exposes_the_inner_classifier_shape() -> None:
    inner = Scripted([F])
    smoother = DwellSmoother(inner)
    assert (smoother.name, smoother.window_size, smoother.stride, smoother.inner) == ("scripted", 1, 1, inner)
