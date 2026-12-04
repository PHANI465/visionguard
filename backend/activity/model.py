from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from backend.core.features import FEATURE_DIM, FEATURE_SCHEMA_VERSION
from backend.core.types import ActivityLabel, ActivityPrediction, FusedFeatures

if TYPE_CHECKING:
    from backend.activity._gru import ActivityGRU as ActivityGRU


def __getattr__(name: str) -> type["ActivityGRU"]:
    if name == "ActivityGRU":
        from backend.activity._gru import ActivityGRU

        return ActivityGRU
    raise AttributeError(name)


class TemporalModelClassifier:
    name = "gru-v1"

    def __init__(self, path: Path | str) -> None:
        import torch

        from backend.activity._gru import ActivityGRU

        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("schema_version") != FEATURE_SCHEMA_VERSION:
            raise ValueError(
                f"Feature schema_version mismatch: expected {FEATURE_SCHEMA_VERSION}, "
                f"found {checkpoint.get('schema_version')!r}"
            )
        self.loco = checkpoint.get("metrics", {}).get("loco", {})
        self.split: dict[str, list[str]] = checkpoint.get("split", {})
        self.labels = [ActivityLabel(label) for label in checkpoint["labels"]]
        if len(self.labels) != len(ActivityLabel) or set(self.labels) != set(ActivityLabel):
            raise ValueError("Checkpoint must describe each activity exactly once")
        self.window_size, self.stride = int(checkpoint["window"]), int(checkpoint["stride"])
        self.mean = torch.as_tensor(checkpoint["mean"], dtype=torch.float32)
        self.std = torch.as_tensor(checkpoint["std"], dtype=torch.float32)
        if (
            min(self.window_size, self.stride) < 1
            or self.mean.shape != (FEATURE_DIM,)
            or self.std.shape != (FEATURE_DIM,)
            or not torch.isfinite(self.mean).all()
            or not torch.isfinite(self.std).all()
            or not (self.std > 0).all()
        ):
            raise ValueError("Invalid checkpoint window, stride or feature normalization")
        self.network = ActivityGRU()
        self.network.load_state_dict(checkpoint["state_dict"])
        self.network.eval()
        self._previous: ActivityLabel | None = None

    def predict(self, window: Sequence[FusedFeatures]) -> ActivityPrediction:
        import torch

        frames = window[-self.window_size :]
        if not frames:
            raise ValueError("Activity prediction requires at least one frame")
        batch = torch.from_numpy(np.stack([f.vector for f in frames])).unsqueeze(0)
        with torch.inference_mode():
            values = self.network((batch - self.mean) / self.std).softmax(dim=-1)[0].tolist()
        probabilities = dict(zip(self.labels, values, strict=True))
        label = max(self.labels, key=probabilities.__getitem__)
        changed = self._previous is not None and label != self._previous
        self._previous = label
        return ActivityPrediction(
            label,
            probabilities[label],
            probabilities,
            frames[0].timestamp,
            frames[-1].timestamp,
            self.name,
            changed,
        )
