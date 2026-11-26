from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from my_specfem.materials import IsotropicMaterial

from .sem import SpectralDomain


def isotropic_stress(
    gradient: NDArray[np.float64],
    lame_lambda: NDArray[np.float64],
    shear_modulus: NDArray[np.float64],
) -> NDArray[np.float64]:
    volumetric_strain = np.trace(gradient, axis1=-2, axis2=-1)
    symmetric_gradient = gradient + gradient.swapaxes(-1, -2)
    return (
        (lame_lambda * volumetric_strain)[..., None, None] * np.eye(3)
        + shear_modulus[..., None, None] * symmetric_gradient
    )


@dataclass(frozen=True)
class ElasticOperator:
    domain: SpectralDomain
    mass: NDArray[np.float64]
    lame_lambda: NDArray[np.float64]
    shear_modulus: NDArray[np.float64]

    def stiffness(self, displacement: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute Ku by integrating stress against the test-function gradient."""
        gradient = self.domain.gradient(self.domain.gather(displacement))
        stress = isotropic_stress(
            gradient,
            self.lame_lambda[:, None, None, None],
            self.shear_modulus[:, None, None, None],
        )
        # The boundary integral is zero on every traction-free exterior face.
        return self.domain.assemble(self.domain.integrate_gradient(stress))

    def acceleration(
        self, displacement: NDArray[np.float64], force: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return (force - self.stiffness(displacement)) / self.mass[:, None]


def elastic_operator(
    domain: SpectralDomain,
    materials: Mapping[int, IsotropicMaterial],
) -> ElasticOperator:
    region_ids = domain.grid.mesh.region_ids[domain.element_ids]
    missing = set(region_ids).difference(materials)
    if missing:
        raise ValueError(f"undefined material regions: {sorted(missing)}")
    element_materials = [materials[region] for region in region_ids]
    density = np.array([material.density for material in element_materials])
    mass = domain.assemble(density[:, None, None, None] * domain.volume_weights)
    lam = np.array([material.lame_lambda for material in element_materials])
    mu = np.array([material.shear_modulus for material in element_materials])
    return ElasticOperator(domain, mass, lam, mu)
