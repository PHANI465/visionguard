from backend.tracking.replay_inputs import InputCache
from scripts.score_tracking_inputs import dropouts


def test_replay_manifest_contains_only_fingerprint_and_counts() -> None:
    cache = InputCache("fixture-fingerprint", {})
    assert cache.manifest() == {"fingerprint": "fixture-fingerprint", "frames": {}}
    cache.close()
    assert not cache.clips


def test_dropout_intervals_ignore_unbounded_and_unlabeled_losses() -> None:
    rows = [(0, False), (1, True), (1.2, False), (1.4, True), (1.6, False), (2.4, True)]
    assert dropouts(rows, [(0, 1.9), (2, 3)]) == [0.4]
