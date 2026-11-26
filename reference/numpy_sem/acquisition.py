"""Point stencils bound to the hand-written NumPy discretization."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from my_specfem.wavelets import Ricker
from .sem import PointStencil


@dataclass(frozen=True)
class PointForce:
    stencil: PointStencil
    peak_force_n: NDArray[np.float64]  # Cartesian force vector, including amplitude.
    wavelet: Ricker

    def add_to(self, load: NDArray[np.float64], time_s: float) -> None:
        self.stencil.add_load(load, self.wavelet(time_s) * self.peak_force_n)


@dataclass(frozen=True)
class AcousticPointSource:
    """Scalar load in the potential equation, with amplitude in cubic metres."""

    stencil: PointStencil
    amplitude_m3: float
    wavelet: Ricker

    def add_to(self, load: NDArray[np.float64], time_s: float) -> None:
        self.stencil.add_load(load, np.array([self.wavelet(time_s) * self.amplitude_m3]))


@dataclass(frozen=True)
class Receiver:
    station_id: str
    stencil: PointStencil
