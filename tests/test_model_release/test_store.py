from pathlib import Path

import numpy as np
import pytest

from backend.hands.learned import GestureModel
from backend.model_release import store as store_module
from backend.model_release.fixture_models import (
    FIXTURE_MODELS,
    LIVE_THRESHOLDS,
    centroid_model,
    install_fixture_models,
)
from backend.model_release.schemas import Manifest, Thresholds
from backend.model_release.spec import file_digest, load_spec
from backend.model_release.store import (
    ArtifactError,
    ReleaseStore,
    make_manifest,
    register_artifact,
    validate_model,
    write_gesture_npz,
)
from scripts.train_gestures import save
from tests.test_model_release.conftest import ModelWriter

SPEC = load_spec()
# The fixture models' identities, pinned: the same on every OS (VG-03 activates these).
FIXTURE_ARTIFACTS = {
    "baseline-1": "8db8e21bc0f3b4673adc7e6b1dade731f42513aa5369feb7dbd618e320c9d090",
    "candidate-pass-1": "e3192dc373fabf69cf309ab23b6c057a74986d04317d27fb9a48f06d0db5e48f",
    "candidate-degraded-1": "7323bd9356b9094f2490543b35b0982c47f125daab180a50bbe65bc7da354bad",
}
FIXTURE_MANIFESTS = {
    "baseline-1": "968c3edd8ee96566f4710f1c5d55ce96f015f5d6d1ced5c127e35c6c8182f9e7",
    "candidate-pass-1": "6908bfe1f3d75024203ff17d5a1578ed118110f430609ad490cd790c68f7bd35",
    "candidate-degraded-1": "79ce57446cd04114dbfe5b9e02c9265b158cfa4f43a4c295b532f6df421b3c5f",
}


def test_the_deterministic_writer_matches_the_training_format(tmp_path: Path) -> None:
    model = centroid_model()
    ours, theirs, again = tmp_path / "a.npz", tmp_path / "b.npz", tmp_path / "c.npz"
    write_gesture_npz(model, ours)
    write_gesture_npz(model, again)
    save(model, theirs)
    assert file_digest(ours) == file_digest(again)
    with np.load(ours) as a, np.load(theirs) as b:
        assert sorted(a.files) == sorted(b.files)
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
    loaded = GestureModel.load(ours)
    np.testing.assert_allclose(
        loaded.probabilities(np.ones((1, 21, 2)) * 0.5), model.probabilities(np.ones((1, 21, 2)) * 0.5)
    )


def test_fixture_models_have_pinned_identities(tmp_path: Path) -> None:
    store = ReleaseStore(tmp_path / "store")
    manifests = install_fixture_models(store, SPEC, tmp_path / "work")
    assert {v: m.artifact.sha256 for v, m in manifests.items()} == FIXTURE_ARTIFACTS
    assert {v: m.digest for v, m in manifests.items()} == FIXTURE_MANIFESTS
    assert all(m.test_only for m in manifests.values())
    assert [f.version for f in FIXTURE_MODELS] == list(FIXTURE_ARTIFACTS)
    # Installing again is a no-op.
    assert install_fixture_models(store, SPEC, tmp_path / "work") == manifests


def test_put_artifact_is_write_once(write_model: ModelWriter, tmp_path: Path) -> None:
    store = ReleaseStore(tmp_path / "store")
    source = write_model()
    ref = store.put_artifact(source)
    stored = store.artifact_path(ref.sha256)
    assert stored.read_bytes() == source.read_bytes()
    assert ref.bytes == source.stat().st_size
    assert store.put_artifact(source) == ref  # same bytes: kept
    stored.chmod(0o644)
    stored.write_bytes(b"x" * ref.bytes)  # silent corruption in the store
    with pytest.raises(ArtifactError, match="corrupt; refusing to overwrite"):
        store.put_artifact(source)
    with pytest.raises(ArtifactError, match="not a regular file"):
        store.put_artifact(tmp_path)
    empty = tmp_path / "empty.npz"
    empty.write_bytes(b"")
    with pytest.raises(ArtifactError, match="limit"):
        store.put_artifact(empty)


def test_manifest_refs_are_validated(tmp_path: Path) -> None:
    store = ReleaseStore(tmp_path / "store")
    for bad in ("../x@1", "x", "X@1", "x@../1"):
        with pytest.raises(ArtifactError, match="MODEL_ID@VERSION"):
            store.manifest(bad)
    with pytest.raises(ArtifactError, match="not registered"):
        store.manifest("gesture-mlp@1")
    path = store.manifest_path("gesture-mlp@1")
    path.parent.mkdir(parents=True)
    path.write_text('{"schema_id": "vg-gesture-manifest/2"}', encoding="utf-8")
    with pytest.raises(ArtifactError, match="invalid manifest"):
        store.manifest("gesture-mlp@1")


def test_releases_are_immutable(write_model: ModelWriter, tmp_path: Path) -> None:
    store = ReleaseStore(tmp_path / "store")
    first = register_artifact(store, write_model(), "gesture-mlp", "1", SPEC, LIVE_THRESHOLDS)
    assert register_artifact(store, write_model(), "gesture-mlp", "1", SPEC, LIVE_THRESHOLDS) == first
    stricter = Thresholds(min_confidence=0.7, middle_finger_confidence=0.8)
    with pytest.raises(ArtifactError, match="already registered with different content"):
        register_artifact(store, write_model(), "gesture-mlp", "1", SPEC, stricter)
    garbage = tmp_path / "garbage.npz"
    garbage.write_bytes(b"not a zip at all")
    with pytest.raises(ArtifactError, match="does not load"):
        register_artifact(store, garbage, "gesture-mlp", "2", SPEC, LIVE_THRESHOLDS)
    with pytest.raises(ArtifactError, match="invalid manifest"):
        register_artifact(store, write_model(), "Bad_Id", "1", SPEC, LIVE_THRESHOLDS)


def test_resolve_refuses_missing_resized_and_tampered_bytes(write_model: ModelWriter, tmp_path: Path) -> None:
    store = ReleaseStore(tmp_path / "store")
    manifest = register_artifact(store, write_model(), "gesture-mlp", "1", SPEC, LIVE_THRESHOLDS)
    path, model = store.resolve(manifest, SPEC)
    assert model.thresholds.min_confidence == 0.6
    data = path.read_bytes()
    path.chmod(0o644)
    path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))  # same size, one bit flipped
    with pytest.raises(ArtifactError, match="do not match their digest"):
        store.resolve(manifest, SPEC)
    path.write_bytes(data + b"\0")
    with pytest.raises(ArtifactError, match="size differs"):
        store.resolve(manifest, SPEC)
    path.unlink()
    with pytest.raises(ArtifactError, match="missing"):
        store.resolve(manifest, SPEC)


def test_resolve_refuses_bytes_that_are_not_a_model(tmp_path: Path) -> None:
    store = ReleaseStore(tmp_path / "store")
    junk = tmp_path / "junk.npz"
    junk.write_bytes(b"not a zip at all")
    artifact = store.put_artifact(junk)
    manifest = make_manifest("gesture-mlp", "1", artifact, centroid_model(), SPEC, LIVE_THRESHOLDS)
    with pytest.raises(ArtifactError, match="does not load"):
        store.resolve(manifest, SPEC)


def manifest_for(model: GestureModel, tmp_path: Path) -> Manifest:
    path = tmp_path / "m.npz"
    write_gesture_npz(model, path)
    return make_manifest(
        "gesture-mlp", "1", ReleaseStore(tmp_path).put_artifact(path), model, SPEC, LIVE_THRESHOLDS
    )


def test_validate_model_catches_what_the_loader_does_not(tmp_path: Path) -> None:
    good = centroid_model()
    manifest = manifest_for(good, tmp_path)
    validate_model(good, manifest, SPEC)
    ((w, b),) = good.weights

    def broken(
        weights: list[tuple[np.ndarray, np.ndarray]] | None = None,
        mean: np.ndarray | None = None,
        std: np.ndarray | None = None,
        classes: list[str] | None = None,
    ) -> GestureModel:
        return GestureModel(
            weights or good.weights,
            good.mean if mean is None else mean,
            good.std if std is None else std,
            classes or good.classes,
        )

    cases = {
        "classes differ": broken(classes=list(reversed(good.classes))),
        "62 features": broken(mean=good.mean[:-1]),
        "does not chain": broken(weights=[(w[:-1], b)]),
        "non-finite": broken(std=np.where(np.arange(62) == 0, np.nan, good.std).astype(np.float32)),
        "must be positive": broken(std=np.where(np.arange(62) == 0, -1.0, good.std).astype(np.float32)),
    }
    for message, model in cases.items():
        with pytest.raises(ArtifactError, match=message):
            validate_model(model, manifest, SPEC)
    foreign = manifest.model_copy(
        update={"label_schema": manifest.label_schema.model_copy(update={"label_map_sha256": "0" * 64})}
    )
    with pytest.raises(ArtifactError, match="label map"):
        validate_model(good, foreign, SPEC)


def test_validate_model_checks_the_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    good = centroid_model()
    manifest = manifest_for(good, tmp_path)
    monkeypatch.setattr(GestureModel, "probabilities", lambda self, points: np.full((1, 3), 0.2))
    with pytest.raises(ArtifactError, match="output shape"):
        validate_model(good, manifest, SPEC)
    n = len(good.classes)
    monkeypatch.setattr(GestureModel, "probabilities", lambda self, points: np.full((1, n), 0.5))
    with pytest.raises(ArtifactError, match="sum to 1"):
        validate_model(good, manifest, SPEC)


def test_size_limit(write_model: ModelWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store_module, "MAX_ARTIFACT_BYTES", 10)
    with pytest.raises(ArtifactError, match="the limit is 10"):
        ReleaseStore(tmp_path / "store").put_artifact(write_model())
