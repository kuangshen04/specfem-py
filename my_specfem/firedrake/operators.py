"""Semidiscrete M qddot + C qdot + K q = f, independent of the time algorithm."""

from math import isclose

import firedrake as fd
import numpy as np

from .linear_solve import DiagonalSolve, LUSolve
from .spatial import HexCG


class WaveOperator:
    def __init__(self, space, mass_form, stiffness_form, spatial, boundaries=(),
                 mass_inverse=DiagonalSolve, shifted_inverse=LUSolve):
        self.space = space
        self.spatial = spatial
        self.degree = spatial.degree
        self.mass_matrix = fd.assemble(mass_form)
        self.stiffness_matrix = fd.assemble(stiffness_form)
        self.damping_matrix = (
            fd.assemble(sum(boundary.form(space, spatial) for boundary in boundaries))
            if boundaries else None
        )
        self.mass_inverse = mass_inverse(self.mass_matrix.petscmat)
        self.shifted_inverse_factory = shifted_inverse
        self._shift = None
        self._shifted_matrix = None
        self._shifted_inverse = None
        self.mass = fd.Cofunction(space.dual())
        self.residual = fd.Cofunction(space.dual())
        self.damping_load = fd.Cofunction(space.dual())
        with self.mass.dat.vec_wo as mass:
            self.mass_matrix.petscmat.getDiagonal(mass)
            if np.any(mass.array_r <= 0):
                raise ValueError("each field DOF must have a positive mass diagonal")

    def acceleration(self, displacement, load, result, *, velocity=None, velocity_shift=0.0):
        """Solve (M + velocity_shift C) a = f - K q - C velocity.

        With zero shift this evaluates acceleration at the supplied state.
        Newmark uses a half-step velocity and shift=dt/2 to handle damping
        consistently with its final velocity correction.
        """
        with displacement.dat.vec_ro as q, self.residual.dat.vec_wo as rhs:
            self.stiffness_matrix.petscmat.mult(q, rhs)
            rhs.scale(-1)
            with load.dat.vec_ro as force:
                rhs.axpy(1, force)
            if self.damping_matrix is not None:
                if velocity is None:
                    raise ValueError("velocity is required for a damped operator")
                with velocity.dat.vec_ro as v, self.damping_load.dat.vec_wo as damping:
                    self.damping_matrix.petscmat.mult(v, damping)
                    rhs.axpy(-1, damping)
            inverse = self.mass_inverse
            if self.damping_matrix is not None and velocity_shift != 0:
                if self._shift is None or not isclose(velocity_shift, self._shift, rel_tol=1e-12, abs_tol=0):
                    self._shifted_matrix = self.mass_matrix.petscmat.copy()
                    self._shifted_matrix.axpy(velocity_shift, self.damping_matrix.petscmat)
                    self._shifted_inverse = self.shifted_inverse_factory(self._shifted_matrix)
                    self._shift = velocity_shift
                inverse = self._shifted_inverse
            with result.dat.vec_wo as acceleration:
                inverse.solve(rhs, acceleration)


def acoustic_operator(mesh, materials, degree=4, *, spatial=None, boundaries=(),
                      mass_inverse=DiagonalSolve, shifted_inverse=LUSolve):
    spatial = HexCG(degree) if spatial is None else spatial
    space, mass, stiffness = spatial.acoustic_forms(mesh, materials)
    return WaveOperator(space, mass, stiffness, spatial, boundaries, mass_inverse, shifted_inverse)


def elastic_operator(mesh, materials, degree=4, *, spatial=None, boundaries=(),
                     mass_inverse=DiagonalSolve, shifted_inverse=LUSolve):
    spatial = HexCG(degree) if spatial is None else spatial
    space, mass, stiffness = spatial.elastic_forms(mesh, materials)
    return WaveOperator(space, mass, stiffness, spatial, boundaries, mass_inverse, shifted_inverse)
