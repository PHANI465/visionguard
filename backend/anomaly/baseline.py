"""Clean-frame calibration in the versioned upper-body/gaze subspace."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.special import gammaincc
from sklearn.covariance import LedoitWolf

from backend.core.features import BASELINE_INDICES
from backend.core.types import FusedFeatures


@dataclass(frozen=True)
class BaselineThresholds:
    tail_mass: float = 0.01
    variance_floor: float = 1e-10


class GaussianBaseline:
    def __init__(self, window_s: float, min_samples: int = 150, max_extend_factor: float = 3) -> None:
        if window_s <= 0 or min_samples < 2 or max_extend_factor < 1:
            raise ValueError("Invalid baseline calibration limits")
        self.window_s = window_s
        self.min_samples = min_samples
        self.deadline_s = window_s * max_extend_factor
        self.reason: str | None = None
        self.progress = 0.0
        self._start: float | None = None
        self._samples: list[NDArray[np.float64]] = []
        self._mean: NDArray[np.float64] | None = None
        self.precision: NDArray[np.float64] | None = None
        self._limits = BaselineThresholds()

    @property
    def ready(self) -> bool:
        return self.precision is not None

    @property
    def failed(self) -> bool:
        return self.reason is not None

    def update(self, features: FusedFeatures, active: bool = False) -> float:
        if self.failed:
            return 0.0
        if self._start is None:
            self._start = features.timestamp
        elapsed = features.timestamp - self._start
        present = features.signals.pose_present and features.signals.face_present
        sample = features.vector[list(BASELINE_INDICES)].astype(np.float64)
        if not self.ready:
            if present and not active and elapsed <= self.deadline_s:
                self._samples.append(sample)
            count = len(self._samples)
            self.progress = min(1.0, elapsed / self.window_s, count / self.min_samples)
            if elapsed >= self.window_s and count >= self.min_samples:
                fit = LedoitWolf(store_precision=False).fit(np.stack(self._samples))
                self._mean = fit.location_
                eigenvalues, axes = np.linalg.eigh(fit.covariance_)
                self.precision = (axes / np.maximum(eigenvalues, self._limits.variance_floor)) @ axes.T
                self._samples.clear()
            elif elapsed >= self.deadline_s:
                self.reason = f"Baseline collected {count} of {self.min_samples} required clean frames"
                self._samples.clear()
            return 0.0
        if not present:
            return 0.0
        assert self._mean is not None
        assert self.precision is not None
        centered = sample - self._mean
        squared = max(0.0, float(centered @ self.precision @ centered))
        tail = gammaincc(len(sample) / 2, squared / 2)
        return float(np.clip(1 - tail / self._limits.tail_mass, 0, 1))
