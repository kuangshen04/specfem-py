"""Physical material parameters shared by numerical implementations."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AcousticMaterial:
    density: float
    vp: float

    def __post_init__(self) -> None:
        values = np.array([self.density, self.vp])
        if not np.all(np.isfinite(values) & (values > 0)):
            raise ValueError("density and vp must be finite and positive")

    @property
    def bulk_modulus(self) -> float:
        return self.density * self.vp**2


@dataclass(frozen=True)
class IsotropicMaterial:
    density: float
    vp: float
    vs: float

    def __post_init__(self) -> None:
        values = np.array([self.density, self.vp, self.vs])
        if not np.all(np.isfinite(values) & (values > 0)):
            raise ValueError("density, vp and vs must be finite and positive")
        if self.bulk_modulus <= 0:
            raise ValueError("bulk modulus must be positive")

    @property
    def shear_modulus(self) -> float:
        return self.density * self.vs**2

    @property
    def bulk_modulus(self) -> float:
        return self.density * self.vp**2 - (4 / 3) * self.shear_modulus

    @property
    def lame_lambda(self) -> float:
        return self.bulk_modulus - (2 / 3) * self.shear_modulus
