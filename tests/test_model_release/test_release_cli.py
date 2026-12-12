import argparse
import json
from pathlib import Path

import pytest

from scripts import model_release
from tests.test_model_release.conftest import ModelWriter
from tests.test_model_release.test_spec_and_cohort import write_cache

BASE, PASS, DEGRADED = (
    f"gesture-fixture@{v}" for v in ("baseline-1", "candidate-pass-1", "candidate-degraded-1")
)


@pytest.fixture
def store(tmp_path: Path) -> Path:
    root = tmp_path / "store"
    assert model_release.main(["fixture-models", "--store", str(root)]) == 0
    return root


def evaluate(store: Path, candidate: str, out: Path, *extra: str) -> int:
    argv = [
        "evaluate",
        "--mode",
        "fixture",
        "--store",
        str(store),
        "--baseline",
        BASE,
        "--candidate",
        candidate,
    ]
    return model_release.main([*argv, "--out", str(out), *extra])


def test_pass_fail_and_reconstruction(
    store: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    passed, failed = tmp_path / "pass.json", tmp_path / "fail.json"
    assert evaluate(store, PASS, passed, "--timing") == 0
    out = capsys.readouterr().out
    assert "decision    PASS  (authorizes fixture-staging)" in out
    assert str(tmp_path) not in out
    assert evaluate(store, DEGRADED, failed) == 2
    assert "decision    FAIL" in capsys.readouterr().out
    stored = json.loads(passed.read_text(encoding="utf-8"))
    assert stored["report"]["timing"]["samples_per_arm"] == 600  # all 120 fixture cases x 5
    assert stored["decision"]["decision"] == "pass"
    assert model_release.main(["gate", "--result", str(failed)]) == 2
    assert "matches the stored decision" in capsys.readouterr().out
    # A stored decision that no longer follows from its report is caught.
    stored["decision"]["decision"] = "fail"
    stored["decision"]["authorizes"] = None
    passed.write_text(json.dumps(stored), encoding="utf-8")
    assert model_release.main(["gate", "--result", str(passed)]) == 1
    assert "DIFFERS FROM" in capsys.readouterr().out


def test_a_corrupt_artifact_is_rejected_without_a_report(
    store: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for artifact in (store / "artifacts" / "sha256").glob("e3192dc3*.npz"):
        artifact.chmod(0o644)
        artifact.write_bytes(b"\0" * artifact.stat().st_size)
    out = tmp_path / "corrupt.json"
    assert evaluate(store, PASS, out) == 3
    assert "do not match their digest" in capsys.readouterr().out
    stored = json.loads(out.read_text(encoding="utf-8"))
    assert stored["report"] is None
    assert stored["decision"]["reasons"] == ["artifact"]
    assert model_release.main(["gate", "--result", str(out)]) == 3
    assert "no report" in capsys.readouterr().out
    assert evaluate(store, "gesture-fixture@never-registered", tmp_path / "x.json") == 3


def test_register_and_heldout(
    write_model: ModelWriter, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "store"
    reg = ["register", "--store", str(root), "--model-id", "gesture-mlp"]
    assert (
        model_release.main(
            [*reg, "--artifact", str(write_model()), "--version", "a", "--provenance", "data=x"]
        )
        == 0
    )
    assert model_release.main([*reg, "--artifact", str(write_model("b.npz", seed=5)), "--version", "b"]) == 0
    assert "registered gesture-mlp@b" in capsys.readouterr().out
    clash = [*reg, "--artifact", str(write_model()), "--version", "a", "--min-confidence", "0.7"]
    assert model_release.main(clash) == 3
    assert "different content" in capsys.readouterr().out
    cache = tmp_path / "landmarks.npz"
    write_cache(cache)
    argv = ["evaluate", "--mode", "heldout", "--cache", str(cache), "--store", str(root)]
    argv += ["--baseline", "gesture-mlp@a", "--candidate", "gesture-mlp@b", "--out", str(tmp_path / "h.json")]
    # Three held-out cases cannot support a decision; latency is required in held-out mode.
    assert model_release.main(argv) == 2
    decision = json.loads((tmp_path / "h.json").read_text(encoding="utf-8"))["decision"]
    assert decision["decision"] in ("insufficient_evidence", "fail")
    assert "cohort_support" in decision["reasons"]
    statuses = {c["check"]: c["status"] for c in decision["checks"]}
    assert statuses["latency_p95"] == "insufficient"


def test_fixture_models_are_refused_on_the_heldout_cohort(
    store: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cache = tmp_path / "landmarks.npz"
    write_cache(cache)
    argv = ["evaluate", "--mode", "heldout", "--cache", str(cache), "--store", str(store)]
    argv += ["--baseline", BASE, "--candidate", PASS, "--out", str(tmp_path / "h.json")]
    assert model_release.main(argv) == 3
    assert "test-only" in capsys.readouterr().out


def test_key_value() -> None:
    assert model_release.key_value("a=b=c") == ("a", "b=c")
    with pytest.raises(argparse.ArgumentTypeError, match="KEY=VALUE"):
        model_release.key_value("novalue")
