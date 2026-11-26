"""Sparse point evaluation and its dual transpose for point injection."""

import firedrake as fd
import numpy as np


class PointOperator:
    def __init__(self, space, positions):
        if len(positions) == 0:
            raise ValueError("at least one point is required")
        self.space = space
        cloud = fd.VertexOnlyMesh(space.mesh(), positions, reorder=False)
        shape = space.value_shape
        point_space = (
            fd.VectorFunctionSpace(cloud, "DG", 0, dim=shape[0])
            if shape else fd.FunctionSpace(cloud, "DG", 0)
        )
        self.sampled = fd.Function(point_space)
        self.point_load = fd.Cofunction(point_space.dual())
        self.matrix = fd.assemble(fd.interpolate(fd.TrialFunction(space), point_space))
        self.components = shape[0] if shape else 1

    def sample(self, field):
        with field.dat.vec_ro as source, self.sampled.dat.vec_wo as result:
            self.matrix.petscmat.mult(source, result)
        return self.sampled.dat.data_ro.copy().reshape(-1, self.components)

    def inject(self, values, load):
        """Overwrite a dual load with the transpose of point evaluation."""
        values = np.asarray(values, dtype=float)
        if values.size != self.point_load.dat.data.size:
            raise ValueError("point load shape must match points and field components")
        self.point_load.dat.data[:] = values.reshape(self.point_load.dat.data.shape)
        with self.point_load.dat.vec_ro as source, load.dat.vec_wo as result:
            self.matrix.petscmat.multTranspose(source, result)


class PointSource:
    def __init__(self, points, amplitude, wavelet):
        self.wavelet = wavelet
        self.peak_load = fd.Cofunction(points.space.dual())
        points.inject(amplitude, self.peak_load)

    def evaluate(self, time, load):
        with self.peak_load.dat.vec_ro as peak, load.dat.vec_wo as result:
            peak.copy(result)
            result.scale(self.wavelet(time))
