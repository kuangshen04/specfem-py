import unittest

import firedrake as fd
import numpy as np

from examples.firedrake_cases import coupled_box
from my_specfem.materials import AcousticMaterial, IsotropicMaterial
from my_specfem.firedrake.acquisition import PointOperator
from my_specfem.firedrake.discretization import box_mesh
from my_specfem.firedrake.forward import run_acoustic
from my_specfem.firedrake.operators import acoustic_operator, elastic_operator
from my_specfem.firedrake.time_integration import State


class PhysicsTests(unittest.TestCase):
    def test_point_interpolation_and_load_pairing(self):
        mesh = box_mesh((2, 1, 1), (8, 3, 2))
        operator = elastic_operator(mesh, IsotropicMaterial(2500, 3000, 1700))
        positions = [(5.1, 0.7, 1.6), (1.1, 2.1, 0.3)]
        points = PointOperator(operator.space, positions)
        field = fd.Function(operator.space).interpolate(fd.SpatialCoordinate(mesh))
        np.testing.assert_allclose(points.sample(field), positions, atol=1e-12)
        field.dat.data[:] = np.random.default_rng(5).normal(size=field.dat.data.shape)
        forces = np.array([[3., -2., 1.], [5., 2., -1.]])
        load = fd.Cofunction(operator.space.dual())
        points.inject(forces, load)
        np.testing.assert_allclose(np.sum(field.dat.data_ro * load.dat.data_ro),
                                   np.sum(points.sample(field) * forces))
        np.testing.assert_allclose(load.dat.data_ro.sum(axis=0), forces.sum(axis=0), atol=1e-12)

    def test_rigid_box_standing_wave(self):
        mesh = box_mesh((4, 1, 1), (120, 40, 30))
        operator = acoustic_operator(mesh, AcousticMaterial(1000, 1500))
        state = State.zero(operator.space)
        state.q.interpolate(fd.cos(np.pi * fd.SpatialCoordinate(mesh)[0] / 120))
        position = (23, 17, 12)
        trace = run_acoustic(
            operator, None, PointOperator(operator.space, [position]), ("A",),
            t0=0, dt=0.00025, steps=640, state=state,
        )
        omega = 1500 * np.pi / 120
        exact = omega**2 * np.cos(np.pi * position[0] / 120) * np.cos(omega * trace.time_s)
        self.assertGreater(trace.values[0, 0, 0], 0)
        error = np.linalg.norm(trace.values[:, 0, 0] - exact) / np.linalg.norm(exact)
        self.assertLess(error, 0.01)

    def test_acoustic_mass_and_constant_mode(self):
        mesh = box_mesh((2, 1, 1), (120, 40, 30))
        material = AcousticMaterial(1000, 1500)
        operator = acoustic_operator(mesh, material)
        np.testing.assert_allclose(operator.mass.dat.data_ro.sum(), 120 * 40 * 30 / material.bulk_modulus)
        potential = fd.Function(operator.space).assign(1)
        load = fd.Cofunction(operator.space.dual())
        acceleration = fd.Function(operator.space)
        operator.acceleration(potential, load, acceleration)
        np.testing.assert_allclose(acceleration.dat.data_ro, 0, atol=1e-8)

    def test_plane_pulse_reflection_and_transmission(self):
        pressure, displacement = coupled_box()
        np.testing.assert_array_equal(pressure.time_s, displacement.time_s)
        self.assertEqual(tuple(channel.name for channel in pressure.channels), ("pressure",))
        self.assertEqual(tuple(channel.name for channel in displacement.channels), ("ux", "uy", "uz"))
        time = pressure.time_s
        fluid_speed, solid_speed = 1500.0, 3000.0
        fluid_impedance = 1000.0 * fluid_speed
        solid_impedance = 2500.0 * solid_speed
        reflection = (solid_impedance - fluid_impedance) / (solid_impedance + fluid_impedance)
        width = 35.0

        def travelling_pressure(offset):
            return (fluid_speed / width)**2 * (1 - offset**2) * np.exp(-0.5 * offset**2)

        incident = travelling_pressure((481 - 300 - fluid_speed * time) / width)
        reflected = reflection * travelling_pressure((2 * 600 - 481 - 300 - fluid_speed * time) / width)
        # p_transmitted = Z_s * du_x/dt for the right-going P wave.
        offset = (600 - 300 - fluid_speed * (time - (751 - 600) / solid_speed)) / width
        expected_u = (
            -(1 + reflection) * fluid_speed * offset * np.exp(-0.5 * offset**2)
            / (width * solid_impedance)
        )
        reflection_window = time > 0.21
        measured_reflection = pressure.values[:, 0, 0] - incident
        p_error = np.linalg.norm((measured_reflection - reflected)[reflection_window])
        p_error /= np.linalg.norm(reflected[reflection_window])
        u_error = np.linalg.norm(displacement.values[:, 0, 0] - expected_u)
        u_error /= np.linalg.norm(expected_u)
        self.assertLess(p_error, 0.02, f"relative reflected pressure error: {p_error:.3%}")
        self.assertLess(u_error, 0.02, f"relative transmitted displacement error: {u_error:.3%}")
        self.assertLess(np.max(np.abs(displacement.values[:, 0, 1:])), 1e-10)
