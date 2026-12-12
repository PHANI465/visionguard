"""Evaluation cohorts: ordered cases with expected HandGesture labels.

Two sources, labelled by evidence mode:

* ``fixture``: authored hand geometry (no people, no recordings). Each case has world
  landmarks for the joint-angle rules and image landmarks for the learned model. It proves
  the control path and determinism, never quality.
* ``heldout``: HaGRIDv2 test-split hands from the ``scripts/train_gestures.py`` landmark
  cache, minus any subject that also appears in train or val.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt

from backend.core.types import FloatArray, HandGesture
from backend.model_release.spec import EvalSpec, file_digest

Mode = Literal["fixture", "heldout"]
Geometry = npt.NDArray[np.float64]  # authoring precision; the cohort stores float32
FIXTURES = Path(__file__).resolve().parent / "fixtures"
FIXTURE_V1 = FIXTURES / "gesture_fixture_v1.json"
FIXTURE_ID = "gesture-fixture-v1"
SPLIT_TEST, SPLITS_SEEN = 2, (0, 1)


@dataclass(frozen=True)
class Cohort:
    cohort_id: str
    mode: Mode
    case_ids: tuple[str, ...]
    points: FloatArray  # (N, 21, 2) normalized image landmarks, 0..1
    aspects: FloatArray  # (N,) frame width / height
    labels: tuple[HandGesture, ...]
    fine: tuple[str, ...]  # source class (fixture shape or HaGRID class)
    groups: tuple[str, ...]  # source group: subject for HaGRID, one authored group for the fixture
    world: FloatArray | None = None  # (N, 21, 3) metres; only the fixture has it
    provenance: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.case_ids)
        if self.points.shape != (n, 21, 2) or self.aspects.shape != (n,):
            raise ValueError("points must be (N, 21, 2) and aspects (N,) for N case ids")
        if not (len(self.labels) == len(self.fine) == len(self.groups) == n):
            raise ValueError("labels, fine classes and groups need one entry per case")
        if len(set(self.case_ids)) != n:
            raise ValueError("case ids must be unique")
        if self.world is not None and self.world.shape != (n, 21, 3):
            raise ValueError("world landmarks must be (N, 21, 3)")

    def __len__(self) -> int:
        return len(self.case_ids)

    @property
    def digest(self) -> str:
        """SHA-256 over the ordered ids, labels, fine classes, aspects and landmark bytes."""
        sha = hashlib.sha256()
        sha.update(json.dumps([self.case_ids, self.labels, self.fine, self.groups]).encode())
        sha.update(np.ascontiguousarray(self.aspects, dtype="<f4").tobytes())
        sha.update(np.ascontiguousarray(self.points, dtype="<f4").tobytes())
        if self.world is not None:
            sha.update(np.ascontiguousarray(self.world, dtype="<f4").tobytes())
        return sha.hexdigest()

    def summary(self, spec: EvalSpec) -> dict[str, object]:
        support = {g.value: sum(label == g for label in self.labels) for g in spec.labels}
        return {
            "cohort_id": self.cohort_id,
            "mode": self.mode,
            "cases": len(self),
            "digest": self.digest,
            "label_support": support,
            "distinct_groups": len(set(self.groups)),
            "provenance": self.provenance,
        }


# --- authored fixture -------------------------------------------------------------------

FINGER_NAMES = ("index", "middle", "ring", "pinky")
_MCP_X = (-0.03, -0.01, 0.01, 0.03)  # palm width 0.06 m
_BONES = (0.04, 0.025, 0.02)
_TURNS = {"straight": (0.0, 0.0, 0.0), "curled": (0.0, 80.0, 160.0), "half": (0.0, 35.0, 70.0)}

# name -> (straight fingers, thumb, half-bent fingers, expected gesture). The expected label
# is the authored intent, not what any classifier says.
SHAPES: dict[str, tuple[tuple[str, ...], str, tuple[str, ...], HandGesture]] = {
    "palm_thumb_out": (FINGER_NAMES, "out", (), HandGesture.OPEN_PALM),
    "palm_thumb_in": (FINGER_NAMES, "tucked", (), HandGesture.OPEN_PALM),
    "fist": ((), "tucked", (), HandGesture.FIST),
    "thumb_up": ((), "out", (), HandGesture.THUMB),
    "point": (("index",), "tucked", (), HandGesture.POINT),
    "peace": (("index", "middle"), "tucked", (), HandGesture.PEACE),
    "middle_finger": (("middle",), "tucked", (), HandGesture.MIDDLE_FINGER),
    "ok_sign": (("middle", "ring", "pinky"), "pinch", (), HandGesture.PINCH),
    "ring_pinky": (("ring", "pinky"), "tucked", (), HandGesture.OTHER),
    "half_bent": ((), "tucked", FINGER_NAMES, HandGesture.OTHER),
}
ROTATIONS_DEG = (-25, 0, 25)
SIDES = ("right", "left")
ASPECTS = {"4x3": 4 / 3, "16x9": 16 / 9}
_SCALE = 1.5  # metres -> image heights: a 9 cm palm spans 0.135 of the frame height
_CENTER = (0.5, 0.6)


def _finger(mcp: Geometry, turns: tuple[float, float, float]) -> list[Geometry]:
    points = [mcp]
    for length, angle in zip(_BONES, turns, strict=True):
        rad = np.radians(angle)
        points.append(points[-1] + length * np.array([0.0, -np.cos(rad), np.sin(rad)]))
    return points[1:]


def hand_world(straight: tuple[str, ...], thumb: str, half: tuple[str, ...]) -> Geometry:
    """(21, 3) world landmarks in metres, fingers pointing to -y (up in the image)."""
    points: Geometry = np.zeros((21, 3))
    for index, (name, x) in enumerate(zip(FINGER_NAMES, _MCP_X, strict=True)):
        mcp = np.array([x, -0.09, 0.0])
        shape = "straight" if name in straight else "half" if name in half else "curled"
        start = 5 + 4 * index
        points[start] = mcp
        points[start + 1 : start + 4] = _finger(mcp, _TURNS[shape])
    points[1] = (-0.035, -0.02, 0.0)
    points[2] = (-0.055, -0.045, 0.0)
    if thumb == "out":
        direction = np.array([-0.6, -0.8, 0.0])
        points[3] = points[2] + 0.03 * direction
        points[4] = points[3] + 0.025 * direction
    elif thumb == "tucked":
        points[3] = (-0.045, -0.07, 0.01)
        points[4] = (-0.025, -0.075, 0.02)
    else:  # pinch: thumb tip on the index tip
        points[4] = points[8]
        points[3] = (points[2] + points[4]) / 2
    return points


def _pose(world: Geometry, degrees: float, side: str) -> Geometry:
    """Rotate in the image plane and mirror a left hand, as a camera would see it."""
    rad = np.radians(degrees)
    rot = np.array([[np.cos(rad), -np.sin(rad), 0], [np.sin(rad), np.cos(rad), 0], [0, 0, 1]])
    posed: Geometry = world @ rot.T
    if side == "left":
        posed[:, 0] *= -1
    return posed


def _image(world: Geometry, aspect: float) -> Geometry:
    """Normalized image landmarks: x divided by the aspect so pixel proportions match the world."""
    xy = world[:, :2] * _SCALE
    xy = xy - xy.mean(axis=0)
    xy[:, 0] /= aspect
    image: Geometry = np.clip(xy + np.asarray(_CENTER), 0.0, 1.0)
    return image


def author_fixture() -> dict[str, object]:
    """The v1 fixture: 10 shapes x 3 rotations x 2 sides x 2 aspects = 120 cases."""
    cases = []
    for (name, (straight, thumb, half, label)), degrees, side, (tag, aspect) in product(
        SHAPES.items(), ROTATIONS_DEG, SIDES, ASPECTS.items()
    ):
        world = _pose(hand_world(straight, thumb, half), degrees, side)
        cases.append(
            {
                "case_id": f"fx1-{name}-{side}-r{degrees:+d}-{tag}",
                "label": label.value,
                "shape": name,
                "aspect": round(aspect, 6),
                "image": np.round(_image(world, aspect), 6).tolist(),
                "world": np.round(world, 6).tolist(),
            }
        )
    return {
        "cohort_id": FIXTURE_ID,
        "mode": "fixture",
        "source": "authored geometry, backend/model_release/cohort.py author_fixture()",
        "cases": cases,
    }


def write_fixture(path: Path = FIXTURE_V1) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(author_fixture(), indent=1) + "\n").encode("utf-8"))
    return path


def load_fixture(path: Path = FIXTURE_V1) -> Cohort:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("mode") != "fixture":
        raise ValueError(f"{path.name} is not a fixture cohort")
    cases = data["cases"]
    return Cohort(
        cohort_id=str(data["cohort_id"]),
        mode="fixture",
        case_ids=tuple(c["case_id"] for c in cases),
        points=np.asarray([c["image"] for c in cases], dtype=np.float32),
        aspects=np.asarray([c["aspect"] for c in cases], dtype=np.float32),
        labels=tuple(HandGesture(c["label"]) for c in cases),
        fine=tuple(c["shape"] for c in cases),
        groups=tuple("authored" for _ in cases),
        world=np.asarray([c["world"] for c in cases], dtype=np.float32),
        provenance={"source": data["source"], "file": path.name},
    )


# --- HaGRID held-out --------------------------------------------------------------------


def load_heldout(cache: Path, spec: EvalSpec, *, cache_digest: bool = True) -> Cohort:
    """The HaGRID test split from the ``train_gestures.py`` cache (points, labels, split,
    subject, classes), without test subjects that also occur in train or val."""
    with np.load(cache, allow_pickle=False) as data:
        split, subject = data["split"], data["subject"]
        classes = [str(c) for c in data["classes"]]
        seen = np.unique(subject[np.isin(split, SPLITS_SEEN)])
        test = split == SPLIT_TEST
        keep = np.flatnonzero(test & ~np.isin(subject, seen))
        excluded = int(test.sum()) - len(keep)
        rows = keep.tolist()
        points = data["points"][keep].astype(np.float32)
        fine = tuple(classes[i] for i in data["labels"][keep])
        groups = tuple(f"s{s}" for s in subject[keep])
    return Cohort(
        cohort_id=f"hagrid2-test-v{spec.revision}",
        mode="heldout",
        case_ids=tuple(f"hagrid-row-{r:07d}" for r in rows),
        points=points,
        aspects=np.full(len(rows), spec.heldout_aspect, dtype=np.float32),
        labels=tuple(spec.label_for(f) for f in fine),
        fine=fine,
        groups=groups,
        provenance={
            "source": "HaGRIDv2 annotations_with_landmarks, CC BY-SA 4.0",
            "split": "test",
            "cache_sha256": file_digest(cache) if cache_digest else None,
            "excluded_overlap_hands": excluded,
            "case_id_scheme": "row index in the landmark cache identified by cache_sha256",
        },
    )
