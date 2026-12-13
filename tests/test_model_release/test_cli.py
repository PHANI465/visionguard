import argparse
import json
from pathlib import Path

import numpy as np
import pytest

from backend.model_release.arms import LearnedArm, RulesArm
from backend.model_release.cohort import FIXTURE_V1, load_fixture
from backend.model_release.spec import SPECS
from scripts import model_release
from tests.test_model_release.conftest import ModelWriter
from tests.test_model_release.test_spec_and_cohort import write_cache


def small_spec(tmp_path: Path) -> Path:
    raw = json.loads((SPECS / "eval_v1.json").read_text(encoding="utf-8"))
    raw["timing"].update(cases=5, warmup_calls=2, repeats=2)
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def test_make_fixture_reproduces_the_committed_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "fx.json"
    assert model_release.main(["make-fixture", "--out", str(out)]) == 0
    assert load_fixture(out).digest == load_fixture(FIXTURE_V1).digest
    assert "wrote fx.json" in capsys.readouterr().out


def test_fixture_baseline_end_to_end(
    write_model: ModelWriter, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = write_model()
    out = tmp_path / "report.json"
    argv = ["baseline", "--mode", "fixture", "--arm", f"learned={model}", "--arm", "rules"]
    argv += ["--timing", "--spec", str(small_spec(tmp_path)), "--out", str(out)]
    assert model_release.main(argv) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert [a["name"] for a in report["results"]["arms"]] == ["learned", "rules"]
    run = report["run"]
    assert run["timing"]["learned"]["samples"] == 10
    assert run["environment"]["cpu"]
    assert run["environment"]["python"]
    assert run["created_utc"].endswith("Z")
    text = capsys.readouterr().out
    assert "fixture: authored landmarks" in text
    assert "rules" in text
    assert "timing      learned: p50" in text
    assert str(tmp_path) not in text  # no local paths in the printed summary
    assert str(tmp_path) not in json.dumps(report["results"])  # nor in the stored results


def test_heldout_baseline_end_to_end(
    write_model: ModelWriter, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cache = tmp_path / "landmarks.npz"
    write_cache(cache)
    out = tmp_path / "heldout.json"
    argv = ["baseline", "--mode", "heldout", "--arm", f"learned={write_model()}", "--cache", str(cache)]
    assert model_release.main([*argv, "--out", str(out)]) == 0
    results = json.loads(out.read_text(encoding="utf-8"))["results"]
    assert results["cohort"]["cases"] == 3
    assert results["evidence_mode"] == "heldout"
    assert "held-out" in capsys.readouterr().out


def test_parse_arm(write_model: ModelWriter) -> None:
    assert isinstance(model_release.parse_arm("rules"), RulesArm)
    arm = model_release.parse_arm(f"candidate={write_model()}")
    assert isinstance(arm, LearnedArm)
    assert arm.name == "candidate"
    for bad in ("learned", "=x", "x="):
        with pytest.raises(argparse.ArgumentTypeError, match="NAME=PATH"):
            model_release.parse_arm(bad)
    with pytest.raises(argparse.ArgumentTypeError, match="no artifact"):
        model_release.parse_arm("x=does-not-exist.npz")


def test_num_marks_undefined_metrics() -> None:
    assert model_release.num(None) == "n/a"
    assert model_release.num(0.98765) == "0.988"


def test_environment_records_threads_and_blas(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    # Hermetic: a developer shell may set these (VG-05 capped them to fit a small memory budget).
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    env = model_release.environment()
    assert env["thread_env"] == {
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": None,
        "MKL_NUM_THREADS": None,
    }
    assert env["numpy"] == np.__version__
    assert isinstance(env["blas"], list)


def test_git_commit_is_a_sha_or_none() -> None:
    commit = model_release.git_commit()
    assert commit is None or len(commit.split("+")[0]) == 40
