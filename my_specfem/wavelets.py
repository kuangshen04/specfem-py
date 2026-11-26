"""Source time functions, independent of mesh and field storage."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Ricker:
    frequency_hz: float
    peak_time_s: float = 0.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.frequency_hz) or self.frequency_hz <= 0:
            raise ValueError("Ricker frequency must be finite and positive")
        if not np.isfinite(self.peak_time_s):
            raise ValueError("Ricker peak time must be finite")

    def __call__(self, time_s: float) -> float:
        phase_squared = (np.pi * self.frequency_hz * (time_s - self.peak_time_s)) ** 2
        return float((1 - 2 * phase_squared) * np.exp(-phase_squared))
