"""Explicit choices for diagonal or assembled matrix inversion."""

import numpy as np
from firedrake.petsc import PETSc


class DiagonalSolve:
    def __init__(self, matrix):
        self.diagonal = matrix.getDiagonal()
        off_diagonal = matrix.copy()
        negative = self.diagonal.copy()
        negative.scale(-1)
        off_diagonal.setDiagonal(negative, addv=True)
        valid = off_diagonal.norm() <= 1e-12 * self.diagonal.norm()
        off_diagonal.destroy()
        negative.destroy()
        if not valid or np.any(self.diagonal.array_r <= 0):
            raise ValueError("DiagonalSolve requires a positive diagonal matrix")

    def solve(self, rhs, result):
        result.pointwiseDivide(rhs, self.diagonal)


class LUSolve:
    def __init__(self, matrix):
        self.solver = PETSc.KSP().create(comm=matrix.comm)
        self.solver.setOperators(matrix)
        self.solver.setType("preonly")
        self.solver.getPC().setType("lu")
        self.solver.setErrorIfNotConverged(True)

    def solve(self, rhs, result):
        self.solver.solve(rhs, result)
