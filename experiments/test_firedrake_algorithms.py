"""Run in the optional container: python3 -m unittest experiments.test_firedrake_algorithms -v."""

import json
import unittest
from pathlib import Path

import firedrake as fd
import numpy as np

from experiments.run_firedrake import acoustic_pulse, coupled_box
from main import coupled_box as numpy_coupled_box
from my_specfem.acoustic import AcousticMaterial
from my_specfem.elastic import IsotropicMaterial
from my_specfem.firedrake.boundaries import AcousticImpedance, ElasticImpedance
from my_specfem.firedrake.discretization import box_mesh
from my_specfem.firedrake.linear_solve import DiagonalSolve, LUSolve
from my_specfem.firedrake.operators import WaveOperator, acoustic_operator, elastic_operator
from my_specfem.firedrake.spatial import HexCG
from my_specfem.firedrake.systems import SingleDomain
from my_specfem.firedrake.time_integration import Newmark, RK4, State
from my_specfem.io import write_seismogram


class UniformDamping:
    """Manufactured oscillator damping for checking the complete matrix equation."""

    def form(self, space, spatial):
        return 0.6 * fd.TrialFunction(space) * fd.TestFunction(space) * fd.dx


class AlgorithmTests(unittest.TestCase):
    def test_damped_oscillator_and_consistent_mass(self):
        mesh = box_mesh((1, 1, 1), (1, 1, 1))
        space = fd.FunctionSpace(mesh, "Q", 1)
        mass = fd.TrialFunction(space) * fd.TestFunction(space) * fd.dx
        # Full quadrature makes M non-diagonal. Choosing diagonal inversion
        # must fail instead of silently changing the semidiscrete equation.
        with self.assertRaisesRegex(ValueError, "positive diagonal"):
            WaveOperator(space, mass, 4 * mass, HexCG(1))
        operator = WaveOperator(space, mass, 4 * mass, HexCG(1),
                                (UniformDamping(),), mass_inverse=LUSolve)
        system = SingleDomain(operator)
        omega = np.sqrt(4 - 0.3**2)
        exact = np.exp(-0.3) * (np.cos(omega) + 0.3 / omega * np.sin(omega))
        for algorithm, expected_ratio in [(Newmark, 3.8), (RK4, 14.0)]:
            errors = []
            for steps in (20, 40):
                state = State.zero(space)
                state.q.assign(1)
                states = (state,)
                stepper = algorithm()
                stepper.prepare(states)
                system.accelerations(states, 0)
                for step in range(steps):
                    stepper.step(system, states, step / steps, 1 / steps)
                errors.append(float(np.max(np.abs(state.q.dat.data_ro - exact))))
            self.assertGreater(errors[0] / errors[1], expected_ratio, (algorithm.__name__, errors))

    def test_impedance_boundary_work(self):
        mesh = box_mesh((2, 1, 1), (8, 3, 2))
        water = AcousticMaterial(1000, 1500)
        rock = IsotropicMaterial(2500, 3000, 1700)
        operators = [
            (acoustic_operator(mesh, water, boundaries=(AcousticImpedance(water, (1, 2)),)),
             1.0, 12 / (water.density * water.vp)),
            (elastic_operator(mesh, rock, boundaries=(ElasticImpedance(rock, (1, 2)),)),
             fd.Constant((2, 3, 5)), 12 * rock.density * (rock.vp * 4 + rock.vs * 34)),
        ]
        for operator, value, expected in operators:
            velocity = fd.Function(operator.space).assign(value)
            load = fd.Cofunction(operator.space.dual())
            matrix = operator.damping_matrix.petscmat
            self.assertTrue(matrix.isSymmetric(tol=1e-10))
            with velocity.dat.vec_ro as v, load.dat.vec_wo as force:
                matrix.mult(v, force)
                work = v.dot(force)
            self.assertGreater(work, 0)
            np.testing.assert_allclose(work, expected, rtol=1e-12)

    def test_plane_pulse_absorption_with_both_steppers(self):
        directory = Path("output/firedrake_algorithms")
        directory.mkdir(parents=True, exist_ok=True)
        report = {}
        for algorithm in (Newmark, RK4):
            absorbing = acoustic_pulse(stepper=algorithm())
            reflecting = acoustic_pulse(absorbing=False, stepper=algorithm())
            t = absorbing.time_s
            reflected_window = (t > 0.38) & (t < 0.56)
            ratio = (np.linalg.norm(absorbing.values[reflected_window])
                     / np.linalg.norm(reflecting.values[reflected_window]))
            offset = (300 - 200 - 1500 * t) / 30
            exact = (1500 / 30)**2 * (1 - offset**2) * np.exp(-0.5 * offset**2)
            error = np.linalg.norm(absorbing.values[:, 0, 0] - exact) / np.linalg.norm(exact)
            self.assertLess(ratio, 0.02, (algorithm.__name__, ratio))
            self.assertLess(error, 0.02, (algorithm.__name__, error))
            report[algorithm.__name__] = {
                "reflected_to_rigid_pressure_ratio": float(ratio),
                "analytic_pressure_relative_error": float(error),
            }
            for name, trace in [("absorbing", absorbing), ("reflecting", reflecting)]:
                write_seismogram(directory / f"{algorithm.__name__}_{name}.csv", trace)
        (directory / "absorption.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))

    def test_rk4_uses_existing_fluid_solid_system(self):
        actual, expected = coupled_box(stepper=RK4()), numpy_coupled_box()
        for trace, reference in zip(actual, expected):
            np.testing.assert_array_equal(trace.time_s, reference.time_s)
            error = np.linalg.norm(trace.values - reference.values) / np.linalg.norm(reference.values)
            self.assertLess(error, 0.005)


if __name__ == "__main__":
    unittest.main()
