"""Local impedance boundaries contribute velocity-dependent damping forms."""

from dataclasses import dataclass

import firedrake as fd

from my_specfem.materials import AcousticMaterial
from my_specfem.materials import IsotropicMaterial


@dataclass(frozen=True)
class AcousticImpedance:
    material: AcousticMaterial
    markers: tuple[int, ...]

    def form(self, space, spatial):
        if space.value_shape:
            raise ValueError("acoustic impedance requires a scalar potential space")
        trial, test = fd.TrialFunction(space), fd.TestFunction(space)
        ds = spatial.surface_measure(space.mesh(), self.markers)
        return trial * test / (self.material.density * self.material.vp) * ds


@dataclass(frozen=True)
class ElasticImpedance:
    material: IsotropicMaterial
    markers: tuple[int, ...]

    def form(self, space, spatial):
        if space.value_shape != (3,):
            raise ValueError("elastic impedance requires a 3D displacement space")
        trial, test = fd.TrialFunction(space), fd.TestFunction(space)
        normal = fd.FacetNormal(space.mesh())
        normal_pair = fd.dot(trial, normal) * fd.dot(test, normal)
        ds = spatial.surface_measure(space.mesh(), self.markers)
        return self.material.density * (
            self.material.vp * normal_pair
            + self.material.vs * (fd.inner(trial, test) - normal_pair)
        ) * ds
