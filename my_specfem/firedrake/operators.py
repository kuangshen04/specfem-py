"""Volume weak forms; forces are dual fields and accelerations are primal fields."""

from collections.abc import Mapping

import firedrake as fd
import numpy as np

from .discretization import gll_quadrature


class WaveOperator:
    def __init__(self, space, mass_form, stiffness_form, degree):
        self.space = space
        self.degree = degree
        self.mass_matrix = fd.assemble(mass_form)
        self.stiffness_matrix = fd.assemble(stiffness_form)
        self.mass = fd.Cofunction(space.dual())
        self.residual = fd.Cofunction(space.dual())
        with self.mass.dat.vec_wo as mass:
            self.mass_matrix.petscmat.getDiagonal(mass)
            if np.any(mass.array_r <= 0):
                raise ValueError("each field DOF must have positive lumped mass")

    def acceleration(self, displacement, load, result):
        with displacement.dat.vec_ro as q, self.residual.dat.vec_wo as rhs:
            self.stiffness_matrix.petscmat.mult(q, rhs)
            rhs.scale(-1)
            with load.dat.vec_ro as force:
                rhs.axpy(1, force)
            with self.mass.dat.vec_ro as mass, result.dat.vec_wo as acceleration:
                acceleration.pointwiseDivide(rhs, mass)


def _material_measures(mesh, materials, degree):
    measure = fd.dx(domain=mesh, scheme=gll_quadrature(degree, 3))
    if not isinstance(materials, Mapping):
        return [(materials, measure)]
    dm = mesh.topology_dm
    regions = {dm.getLabelValue("Cell Sets", c) for c in range(*dm.getHeightStratum(0))}
    missing = regions.difference(materials)
    if missing:
        raise ValueError(f"undefined material regions: {sorted(missing)}")
    return [(materials[region], measure(region)) for region in sorted(regions)]


def acoustic_operator(mesh, materials, degree=4):
    space = fd.FunctionSpace(mesh, "Q", degree, variant="spectral")
    trial, test = fd.TrialFunction(space), fd.TestFunction(space)
    terms = _material_measures(mesh, materials, degree)
    return WaveOperator(
        space, sum(trial * test / material.bulk_modulus * measure for material, measure in terms),
        sum(fd.inner(fd.grad(trial), fd.grad(test)) / material.density * measure
            for material, measure in terms), degree,
    )


def elastic_operator(mesh, materials, degree=4):
    space = fd.VectorFunctionSpace(mesh, "Q", degree, variant="spectral")
    trial, test = fd.TrialFunction(space), fd.TestFunction(space)
    terms = _material_measures(mesh, materials, degree)

    def stress(material):
        return (material.lame_lambda * fd.div(trial) * fd.Identity(3)
                + 2 * material.shear_modulus * fd.sym(fd.grad(trial)))

    return WaveOperator(
        space, sum(material.density * fd.inner(trial, test) * measure for material, measure in terms),
        sum(fd.inner(stress(material), fd.grad(test)) * measure for material, measure in terms), degree,
    )
