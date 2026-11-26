"""Serial Firedrake acoustic prototype, run in the optional Linux environment."""

from time import perf_counter

import firedrake as fd
import numpy as np
from FIAT.quadrature import GaussLobattoLegendreQuadratureLineRule
from FIAT.reference_element import UFCInterval
from finat.point_set import PointSet
from finat.quadrature import QuadratureRule, TensorProductQuadratureRule

from my_specfem.acoustic import pressure_from_potential_acceleration
from my_specfem.acquisition import PRESSURE_CHANNELS, Ricker, Seismogram
from my_specfem.time_integration import initialize, newmark_step


class FiredrakeAcoustic:
    def __init__(self, cells, size, density=1000.0, vp=1500.0, degree=4):
        started = perf_counter()
        self.mesh = fd.BoxMesh(*cells, *size, hexahedral=True)
        if self.mesh.comm.size != 1:
            raise ValueError("this prototype requires one MPI rank")
        self.space = fd.FunctionSpace(self.mesh, "Q", degree, variant="spectral")
        trial, test = fd.TrialFunction(self.space), fd.TestFunction(self.space)

        # Collocate mass AND stiffness quadrature with the p+1 interpolation nodes.
        line = UFCInterval()
        fiat_rule = GaussLobattoLegendreQuadratureLineRule(line, degree + 1)
        factors = [
            QuadratureRule(PointSet(fiat_rule.get_points()), fiat_rule.get_weights())
            for _ in range(3)
        ]
        quadrature = TensorProductQuadratureRule(factors)
        measure = fd.dx(scheme=quadrature)
        self.mass_matrix = fd.assemble(trial * test / (density * vp**2) * measure)
        self.stiffness_matrix = fd.assemble(
            fd.inner(fd.grad(trial), fd.grad(test)) / density * measure
        )
        self.mass = self.mass_matrix.petscmat.getDiagonal().array.copy()
        vector_space = fd.VectorFunctionSpace(self.mesh, self.space.ufl_element())
        self.coordinates = fd.Function(vector_space).interpolate(
            fd.SpatialCoordinate(self.mesh)
        ).dat.data_ro.copy()
        self._input, self._output = self.stiffness_matrix.petscmat.createVecs()
        self.setup_seconds = perf_counter() - started

    def stiffness(self, potential):
        self._input.array[:] = potential[:, 0]
        self.stiffness_matrix.petscmat.mult(self._input, self._output)
        return self._output.array.copy()[:, None]

    def point_matrix(self, points):
        """Assemble point evaluation through Firedrake, preserving input order."""
        cloud = fd.VertexOnlyMesh(self.mesh, points, reorder=False)
        space = fd.FunctionSpace(cloud, "DG", 0)
        operator = fd.assemble(fd.interpolate(fd.TrialFunction(self.space), space))
        matrix = operator.petscmat
        return matrix.getValues(
            np.arange(len(points), dtype=np.int32),
            np.arange(len(self.mass), dtype=np.int32),
        )


def simulate(
    operator, positions, station_ids, *, t0, dt, steps,
    source_position=None, amplitude_m3=0.01, frequency_hz=20.0,
    initial_potential=None,
):
    """Reuse the project's Newmark and pressure definitions with Firedrake operators."""
    point_started = perf_counter()
    receiver_matrix = operator.point_matrix(positions)
    source_load = np.zeros((len(operator.mass), 1))
    if source_position is not None:
        source_load = amplitude_m3 * operator.point_matrix([source_position]).T
    wavelet = Ricker(frequency_hz)

    def acceleration(potential, time):
        return (
            source_load * wavelet(time) - operator.stiffness(potential)
        ) / operator.mass[:, None]

    initial = np.zeros_like(source_load) if initial_potential is None else initial_potential
    times = t0 + dt * np.arange(steps + 1)
    values = np.empty((len(times), len(positions), 1))
    point_seconds = perf_counter() - point_started
    started = perf_counter()
    state = initialize(times[0], initial, np.zeros_like(initial), acceleration)
    for index, time in enumerate(times):
        if index:
            state = newmark_step(state, time, acceleration)
        pressure = pressure_from_potential_acceleration(state.qddot)
        values[index] = receiver_matrix @ pressure
    timings = {
        "point_operator_setup_seconds": point_seconds,
        "timestepping_seconds": perf_counter() - started,
    }
    return Seismogram(times, station_ids, PRESSURE_CHANNELS, values), timings
