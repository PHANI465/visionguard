"""The local release store: content-addressed, write-once artifacts plus their manifests.

    <root>/artifacts/sha256/<hex>.npz        bytes never replaced in place
    <root>/manifests/<model_id>/<version>.json

Artifacts are resolved only from here, by manifest, and validated before use: regular file
inside the store, size and SHA-256 as declared, then the checks ``GestureModel.load`` does
not do (feature width, normalization shapes, finite values, classes and label map, output
shape on a known hand). Any failure is an ``ArtifactError``.
"""

from __future__ import annotations

import io
import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from pydantic import ValidationError

from backend.hands.learned import GestureModel, LearnedGestureThresholds, hand_features
from backend.model_release.cohort import load_fixture
from backend.model_release.schemas import (
    MAX_ARTIFACT_BYTES,
    ArtifactRef,
    LabelSchema,
    Manifest,
    Thresholds,
)
from backend.model_release.spec import EvalSpec, canonical_digest, file_digest

FEATURES = int(hand_features(np.zeros((1, 21, 2))).shape[1])
REF = re.compile(r"^(?P<model_id>[a-z0-9][a-z0-9-]{0,63})@(?P<version>[A-Za-z0-9][A-Za-z0-9._-]{0,63})$")
_EPOCH = (1980, 1, 1, 0, 0, 0)
# The zip "made by" OS byte. zipfile takes it from the running platform (0 on Windows, 3
# elsewhere), so without pinning, Linux and Windows write different bytes for one model.
# 0 keeps the fixture digests VG-02 pinned on Windows.
_MADE_BY_OS = 0


class ArtifactError(ValueError):
    """A release artifact or manifest is missing, corrupt, incompatible or ambiguous."""


def label_map_digest(spec: EvalSpec) -> str:
    return canonical_digest(spec.raw["label_map"])


def thresholds_of(manifest: Manifest) -> LearnedGestureThresholds:
    t = manifest.thresholds
    return LearnedGestureThresholds(t.min_confidence, t.middle_finger_confidence)


def write_gesture_npz(model: GestureModel, path: Path) -> None:
    """The ``scripts/train_gestures.py`` ``save()`` format, with fixed zip timestamps, "made by"
    OS byte and dtypes so the same model always gives the same bytes on every OS (``np.savez``
    stamps the time and uses the platform's default int)."""
    arrays: dict[str, npt.NDArray[Any]] = {
        "layers": np.asarray(len(model.weights), dtype=np.int64),
        "mean": np.asarray(model.mean, dtype=np.float32),
        "std": np.asarray(model.std, dtype=np.float32),
        "classes": np.asarray(model.classes),
        "temperature": np.asarray(model.temperature, dtype=np.float64),
    }
    for i, (w, b) in enumerate(model.weights):
        arrays[f"w{i}"] = np.asarray(w, dtype=np.float32)
        arrays[f"b{i}"] = np.asarray(b, dtype=np.float32)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        for key, array in arrays.items():
            buffer = io.BytesIO()
            np.save(buffer, array, allow_pickle=False)
            info = zipfile.ZipInfo(f"{key}.npy", date_time=_EPOCH)
            info.external_attr = 0o644 << 16
            info.create_system = _MADE_BY_OS
            zf.writestr(info, buffer.getvalue())


def validate_model(model: GestureModel, manifest: Manifest, spec: EvalSpec) -> None:
    """Raise ArtifactError unless the loaded model is what the manifest and spec promise."""
    problems = []
    if model.classes != manifest.label_schema.classes:
        problems.append("classes differ from the manifest")
    if canonical_digest(model.classes) != manifest.label_schema.classes_sha256:
        problems.append("classes_sha256 does not match the classes")
    if manifest.label_schema.label_map_sha256 != label_map_digest(spec):
        problems.append(f"label map is not the one in eval spec r{spec.revision}")
    if model.mean.shape != (FEATURES,) or model.std.shape != (FEATURES,):
        problems.append(f"mean and std must have {FEATURES} features")
    width = FEATURES
    for i, (w, b) in enumerate(model.weights):
        if w.ndim != 2 or w.shape[0] != width or b.shape != (w.shape[1],):
            problems.append(f"layer {i} shape {w.shape} / {b.shape} does not chain from width {width}")
            break
        width = w.shape[1]
    arrays = [model.mean, model.std, *(a for pair in model.weights for a in pair)]
    if not all(np.isfinite(a).all() for a in arrays) or not np.isfinite(model.temperature):
        problems.append("non-finite values")
    if (model.std <= 0).any() or model.temperature <= 0:
        problems.append("std and temperature must be positive")
    if not problems:
        hand = load_fixture().points[:1].astype(np.float64)
        probs = model.probabilities(hand)
        if probs.shape != (1, len(model.classes)) or not np.isfinite(probs).all():
            problems.append(f"output shape {probs.shape} is not (1, {len(model.classes)}) or not finite")
        elif abs(float(probs.sum()) - 1.0) > 1e-4:
            problems.append("output probabilities do not sum to 1")
    if problems:
        raise ArtifactError(f"{manifest.ref}: " + "; ".join(problems))


class ReleaseStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.artifacts = root / "artifacts" / "sha256"
        self.manifests = root / "manifests"

    def artifact_path(self, sha256: str) -> Path:
        return self.artifacts / f"{sha256}.npz"

    def put_artifact(self, source: Path) -> ArtifactRef:
        """Copy bytes into the store under their digest. An existing copy is kept, after
        checking it still has that digest."""
        if source.is_symlink() or not source.is_file():
            raise ArtifactError(f"{source.name} is not a regular file")
        size = source.stat().st_size
        if not 0 < size <= MAX_ARTIFACT_BYTES:
            raise ArtifactError(f"{source.name} is {size} bytes; the limit is {MAX_ARTIFACT_BYTES}")
        sha = file_digest(source)
        target = self.artifact_path(sha)
        if target.exists():
            if file_digest(target) != sha:
                raise ArtifactError(f"stored artifact {sha[:12]} is corrupt; refusing to overwrite it")
            return ArtifactRef(sha256=sha, bytes=size)
        self.artifacts.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=self.artifacts, delete=False, suffix=".part") as tmp:
            temporary = Path(tmp.name)
        try:
            shutil.copyfile(source, temporary)
            if file_digest(temporary) != sha:
                raise ArtifactError(f"{source.name} changed while it was copied")
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        target.chmod(0o444)
        return ArtifactRef(sha256=sha, bytes=size)

    def manifest_path(self, ref: str) -> Path:
        match = REF.fullmatch(ref)
        if match is None:
            raise ArtifactError(f"{ref!r} is not MODEL_ID@VERSION")
        return self.manifests / match["model_id"] / f"{match['version']}.json"

    def register(self, manifest: Manifest, spec: EvalSpec) -> Path:
        """Write the manifest after validating its artifact. Re-registering identical content is
        a no-op; different content under the same ref is refused (releases are immutable)."""
        self.resolve(manifest, spec)
        path = self.manifest_path(manifest.ref)
        text = manifest.model_dump_json(indent=1) + "\n"
        if path.exists():
            if self.manifest(manifest.ref) != manifest:
                raise ArtifactError(f"{manifest.ref} is already registered with different content")
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))
        return path

    def manifest(self, ref: str) -> Manifest:
        path = self.manifest_path(ref)
        if not path.is_file():
            raise ArtifactError(f"{ref} is not registered in this store")
        try:
            return Manifest.model_validate_json(path.read_bytes())
        except ValidationError as exc:
            raise ArtifactError(f"{ref}: invalid manifest: {exc.error_count()} schema errors") from exc

    def resolve(self, manifest: Manifest, spec: EvalSpec) -> tuple[Path, GestureModel]:
        """The validated artifact path and model for a manifest, from this store only."""
        path = self.artifact_path(manifest.artifact.sha256)
        if path.is_symlink() or not path.is_file():
            raise ArtifactError(f"{manifest.ref}: artifact {manifest.artifact.sha256[:12]} is missing")
        if not path.resolve().is_relative_to(self.artifacts.resolve()):
            raise ArtifactError(f"{manifest.ref}: artifact resolves outside the store")
        if path.stat().st_size != manifest.artifact.bytes:
            raise ArtifactError(f"{manifest.ref}: artifact size differs from the manifest")
        if file_digest(path) != manifest.artifact.sha256:
            raise ArtifactError(f"{manifest.ref}: artifact bytes do not match their digest")
        try:
            model = GestureModel.load(path, thresholds_of(manifest))
        except (OSError, KeyError, ValueError, zipfile.BadZipFile) as exc:
            raise ArtifactError(f"{manifest.ref}: artifact does not load: {exc}") from exc
        validate_model(model, manifest, spec)
        return path, model


def make_manifest(
    model_id: str,
    version: str,
    artifact: ArtifactRef,
    model: GestureModel,
    spec: EvalSpec,
    thresholds: Thresholds,
    *,
    test_only: bool = False,
    provenance: dict[str, str] | None = None,
) -> Manifest:
    try:
        return Manifest(
            model_id=model_id,
            version=version,
            artifact=artifact,
            label_schema=LabelSchema(
                classes=model.classes,
                classes_sha256=canonical_digest(model.classes),
                label_map_sha256=label_map_digest(spec),
            ),
            thresholds=thresholds,
            test_only=test_only,
            provenance=provenance or {},
        )
    except ValidationError as exc:
        raise ArtifactError(f"invalid manifest for {model_id}@{version}: {exc}") from exc


def register_artifact(
    store: ReleaseStore,
    source: Path,
    model_id: str,
    version: str,
    spec: EvalSpec,
    thresholds: Thresholds,
    *,
    test_only: bool = False,
    provenance: dict[str, str] | None = None,
) -> Manifest:
    """Copy a GestureModel-format file into the store and register a manifest for it."""
    artifact = store.put_artifact(source)
    try:
        model = GestureModel.load(store.artifact_path(artifact.sha256))
    except (OSError, KeyError, ValueError, zipfile.BadZipFile) as exc:
        raise ArtifactError(f"{source.name} does not load as a gesture model: {exc}") from exc
    manifest = make_manifest(
        model_id, version, artifact, model, spec, thresholds, test_only=test_only, provenance=provenance
    )
    store.register(manifest, spec)
    return manifest
