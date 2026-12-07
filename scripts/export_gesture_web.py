"""Export the gesture MLP for the browser demo, plus a parity fixture for the TypeScript port.

    uv run python scripts/export_gesture_web.py

Writes:

* ``frontend/public/models/hand_gestures.web.json``: the weights of ``models/hand_gestures.npz``
  as base64 little-endian float32, which the in-browser demo (``frontend/src/demo``) loads.
  The weights are trained on HaGRIDv2 landmarks, so they carry its CC BY-SA 4.0 licence.
* ``frontend/src/demo/fixtures/parity.json``: landmark inputs with the probabilities and pose
  features the Python code computes for them. The Vitest suite checks the port against it.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from backend.config import ROOT_DIR
from backend.core.types import PersonPose, PoseLandmark
from backend.hands.learned import GestureModel
from backend.pose.features import compute_pose_features

WEB_MODEL = ROOT_DIR / "frontend" / "public" / "models" / "hand_gestures.web.json"
FIXTURE = ROOT_DIR / "frontend" / "src" / "demo" / "fixtures" / "parity.json"
SEED = 20261207
HAND_CASES = 12
POSE_CASES = 36
SHOULDERS = [PoseLandmark.LEFT_SHOULDER, PoseLandmark.RIGHT_SHOULDER]


def encode(array: npt.NDArray[Any]) -> str:
    return base64.b64encode(np.ascontiguousarray(array, dtype="<f4").tobytes()).decode("ascii")


def web_model(model: GestureModel) -> dict[str, Any]:
    return {
        "licence": "Trained on HaGRIDv2 landmarks (CC BY-SA 4.0, github.com/hukenovs/hagrid)",
        "classes": model.classes,
        "temperature": model.temperature,
        "mean": encode(model.mean),
        "std": encode(model.std),
        "layers": [
            {"inputs": int(w.shape[0]), "outputs": int(w.shape[1]), "w": encode(w), "b": encode(b)}
            for w, b in model.weights
        ],
    }


def finite(value: float) -> float | None:
    """JSON has no infinity: an unmeasurable distance is written as null."""
    return value if math.isfinite(value) else None


def hand_cases(model: GestureModel, rng: np.random.Generator) -> list[dict[str, Any]]:
    cases = []
    for _ in range(HAND_CASES):
        # A loose hand shape: knuckles fanned above the wrist plus noise, in 0..1.
        landmarks = np.clip(0.5 + rng.normal(0, 0.08, size=(21, 2)), 0, 1).astype(np.float32)
        landmarks[0] = (0.5, 0.75)
        aspect = float(rng.choice([4 / 3, 16 / 9, 1.0]))
        points = np.asarray(landmarks, dtype=np.float64)[None].copy()
        points[..., 0] *= aspect
        probs = model.probabilities(points)[0]
        prediction = model.predict(landmarks, aspect)
        cases.append(
            {
                "landmarks": landmarks.tolist(),
                "aspect": aspect,
                "probabilities": probs.tolist(),
                "name": prediction.name,
                "gesture": prediction.gesture.value,
            }
        )
    return cases


def pose_cases(rng: np.random.Generator) -> list[dict[str, Any]]:
    cases = []
    for case in range(POSE_CASES):
        keypoints = np.zeros((33, 4), dtype=np.float32)
        keypoints[:, :2] = rng.uniform(0.1, 0.9, size=(33, 2))
        keypoints[:, 2] = rng.normal(0, 0.05, size=33)
        keypoints[:, 3] = rng.uniform(0.3, 1.0, size=33)
        if case % 6:  # most cases keep the shoulders in view so the features get measured
            keypoints[SHOULDERS, 3] = 0.9
        features = compute_pose_features(PersonPose(keypoints, None, 1.0))
        cases.append(
            {
                "keypoints": keypoints.tolist(),
                "features": {
                    "shoulder_angle": finite(features.shoulder_angle_deg),
                    "lean": finite(features.torso_lean_deg),
                    "yaw": finite(features.body_yaw_proxy),
                    "left_hand_face": finite(features.left_hand_face_dist),
                    "right_hand_face": finite(features.right_hand_face_dist),
                    "left_extension": finite(features.left_arm_extension),
                    "right_extension": finite(features.right_arm_extension),
                    "posture": features.posture.value,
                    "near_face": features.hand_near_face,
                    "near_ear": features.hand_near_ear,
                    "reaching": features.reaching,
                },
            }
        )
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT_DIR / "models" / "hand_gestures.npz")
    args = parser.parse_args()
    model = GestureModel.load(args.model)
    rng = np.random.default_rng(SEED)
    WEB_MODEL.parent.mkdir(parents=True, exist_ok=True)
    WEB_MODEL.write_text(json.dumps(web_model(model)) + "\n", encoding="utf-8", newline="\n")
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    fixture = {"hands": hand_cases(model, rng), "poses": pose_cases(rng)}
    FIXTURE.write_text(json.dumps(fixture) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {WEB_MODEL.relative_to(ROOT_DIR)} and {FIXTURE.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()
