"""Spatial schemes construct complete semidiscrete forms, independently of time stepping."""

from collections.abc import Mapping
from dataclasses import dataclass

import firedrake as fd

from .discretization import gll_quadrature


@dataclass(frozen=True)
class HexCG:
    """Continuous tensor-product elements with collocated GLL integration.

    A future DG scheme supplies its own complete forms, including interior
    numerical fluxes. Choosing a discontinuous space alone is insufficient.
    """

    degree: int = 4

    def volume_measure(self, mesh):
        return fd.dx(domain=mesh, scheme=gll_quadrature(self.degree, 3))

    def surface_measure(self, mesh, markers="everywhere", *, intersect_measures=None):
        return fd.Measure(
            "ds", domain=mesh, subdomain_id=markers,
            intersect_measures=intersect_measures,
            metadata={"quadrature_rule": gll_quadrature(self.degree, 2)},
        )

    def _material_measures(self, mesh, materials):
        measure = self.volume_measure(mesh)
        if not isinstance(materials, Mapping):
            return [(materials, measure)]
        dm = mesh.topology_dm
        regions = {dm.getLabelValue("Cell Sets", c) for c in range(*dm.getHeightStratum(0))}
        missing = regions.difference(materials)
        if missing:
            raise ValueError(f"undefined material regions: {sorted(missing)}")
        return [(materials[region], measure(region)) for region in sorted(regions)]

    def acoustic_forms(self, mesh, materials):
        space = fd.FunctionSpace(mesh, "Q", self.degree, variant="spectral")
        trial, test = fd.TrialFunction(space), fd.TestFunction(space)
        terms = self._material_measures(mesh, materials)
        mass = sum(trial * test / m.bulk_modulus * dx for m, dx in terms)
        stiffness = sum(fd.inner(fd.grad(trial), fd.grad(test)) / m.density * dx for m, dx in terms)
        return space, mass, stiffness

    def elastic_forms(self, mesh, materials):
        space = fd.VectorFunctionSpace(mesh, "Q", self.degree, variant="spectral")
        trial, test = fd.TrialFunction(space), fd.TestFunction(space)
        terms = self._material_measures(mesh, materials)

        def stress(material):
            return (material.lame_lambda * fd.div(trial) * fd.Identity(3)
                    + 2 * material.shear_modulus * fd.sym(fd.grad(trial)))

        mass = sum(m.density * fd.inner(trial, test) * dx for m, dx in terms)
        stiffness = sum(fd.inner(stress(m), fd.grad(test)) * dx for m, dx in terms)
        return space, mass, stiffness
