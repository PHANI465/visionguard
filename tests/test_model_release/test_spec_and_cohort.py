import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from backend.core.types import HandGesture
from backend.hands.learned import MERGED, TO_GESTURE
from backend.model_release.cohort import (
    FIXTURE_V1,
    SHAPES,
    Cohort,
    author_fixture,
    load_fixture,
    load_heldout,
    write_fixture,
)
from backend.model_release.spec import SPECS, canonical_digest, load_spec, text_digest


def test_the_spec_label_map_is_the_one_the_live_code_uses() -> None:
    spec = load_spec()
    assert spec.fine_to_label == TO_GESTURE
    assert spec.raw["label_map"]["merged_before_mapping"] == MERGED
    assert set(spec.labels) == set(HandGesture)
    assert spec.critical == HandGesture.MIDDLE_FINGER
    assert spec.label_for("call") == HandGesture.OTHER


def test_the_spec_digest_ignores_formatting_but_not_content(tmp_path: Path) -> None:
    spec = load_spec()
    reflowed = tmp_path / "spec.json"
    reflowed.write_text(json.dumps(spec.raw, indent=4), encoding="utf-8")
    assert load_spec(reflowed).digest == spec.digest
    changed = dict(spec.raw, revision=2)
    reflowed.write_text(json.dumps(changed), encoding="utf-8")
    assert load_spec(reflowed).digest != spec.digest
    assert spec.ref() == {"spec_id": "vg-gesture-eval", "revision": 1, "digest": canonical_digest(spec.raw)}


def test_text_digest_is_line_ending_neutral(tmp_path: Path) -> None:
    (tmp_path / "lf").write_bytes(b"a\nb\n")
    (tmp_path / "crlf").write_bytes(b"a\r\nb\r\n")
    assert text_digest(tmp_path / "lf") == text_digest(tmp_path / "crlf")
    assert text_digest(SPECS / "eval_v1.json")


def test_the_committed_fixture_is_the_authored_one(tmp_path: Path) -> None:
    regenerated = write_fixture(tmp_path / "fixture.json")
    assert load_fixture(regenerated).digest == load_fixture(FIXTURE_V1).digest
    assert json.loads(FIXTURE_V1.read_text(encoding="utf-8"))["cases"] == author_fixture()["cases"]


def test_fixture_shape() -> None:
    cohort = load_fixture()
    assert len(cohort) == 120
    assert Counter(cohort.fine) == {name: 12 for name in SHAPES}
    assert cohort.world is not None
    assert cohort.points.min() >= 0
    assert cohort.points.max() <= 1
    summary = cohort.summary(load_spec())
    assert summary["label_support"] == {
        "open_palm": 24,
        "fist": 12,
        "point": 12,
        "peace": 12,
        "thumb": 12,
        "middle_finger": 12,
        "pinch": 12,
        "other": 24,
    }
    assert summary["distinct_groups"] == 1


def test_a_fixture_file_must_say_it_is_one(tmp_path: Path) -> None:
    path = tmp_path / "x.json"
    path.write_text(json.dumps({"mode": "heldout", "cases": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="not a fixture"):
        load_fixture(path)


def test_cohort_validation_and_digest() -> None:
    cohort = load_fixture()
    with pytest.raises(ValueError, match="points"):
        replace(cohort, aspects=cohort.aspects[:-1])
    with pytest.raises(ValueError, match="one entry per case"):
        replace(cohort, labels=cohort.labels[:-1])
    with pytest.raises(ValueError, match="unique"):
        replace(cohort, case_ids=(cohort.case_ids[0],) * len(cohort))
    assert cohort.world is not None
    with pytest.raises(ValueError, match="world"):
        replace(cohort, world=cohort.world[:, :, :2])
    relabelled = replace(cohort, labels=(HandGesture.FIST, *cohort.labels[1:]))
    assert relabelled.digest != cohort.digest
    assert replace(cohort, world=None).digest != cohort.digest


def write_cache(path: Path) -> None:
    """A miniature train_gestures cache: subject 7 is in train and test, so its test hand goes."""
    rng = np.random.default_rng(0)
    np.savez_compressed(
        path,
        points=rng.uniform(0.3, 0.7, (6, 21, 2)).astype(np.float32),
        labels=np.asarray([0, 1, 2, 0, 1, 2], np.int16),
        split=np.asarray([0, 1, 2, 2, 2, 2], np.int8),
        subject=np.asarray([7, 8, 7, 9, 9, 10], np.int32),
        classes=np.asarray(["middle_finger", "no_gesture", "palm"]),
    )


def test_heldout_drops_subjects_seen_in_training(tmp_path: Path) -> None:
    cache = tmp_path / "landmarks.npz"
    write_cache(cache)
    spec = load_spec()
    cohort = load_heldout(cache, spec)
    assert cohort.mode == "heldout"
    assert cohort.case_ids == ("hagrid-row-0000003", "hagrid-row-0000004", "hagrid-row-0000005")
    assert cohort.fine == ("middle_finger", "no_gesture", "palm")
    assert cohort.labels == (HandGesture.MIDDLE_FINGER, HandGesture.OTHER, HandGesture.OPEN_PALM)
    assert cohort.groups == ("s9", "s9", "s10")
    assert cohort.world is None
    np.testing.assert_allclose(cohort.aspects, spec.heldout_aspect)
    assert cohort.provenance["excluded_overlap_hands"] == 1
    assert isinstance(cohort.provenance["cache_sha256"], str)
    assert load_heldout(cache, spec, cache_digest=False).provenance["cache_sha256"] is None
    assert isinstance(cohort, Cohort)
