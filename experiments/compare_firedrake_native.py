"""Validate native Firedrake volume, point, interface and complete forward workflows."""

import json
from importlib.metadata import version
from pathlib import Path

import firedrake as fd
import numpy as np

import main as reference
from experiments import run_firedrake as cases
from my_specfem.acoustic import AcousticMaterial, acoustic_operator as numpy_acoustic
from my_specfem.coupling import fluid_solid_interface
from my_specfem.elastic import IsotropicMaterial, elastic_operator as numpy_elastic
from my_specfem.firedrake.acquisition import PointOperator
from my_specfem.firedrake.coupling import FluidSolidInterface
from my_specfem.firedrake.discretization import box_mesh
from my_specfem.firedrake.operators import acoustic_operator, elastic_operator
from my_specfem.firedrake.time_integration import State, correct, predict
from my_specfem.io import write_seismogram
from my_specfem.mesh import box_mesh as numpy_box
from my_specfem.sem import discretize, spectral_domain


def relative_error(actual, expected):
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def permutation(space, domain):
    coordinates = fd.Function(fd.VectorFunctionSpace(
        space.mesh(), "Q", space.ufl_element().degree(), variant="spectral"
    )).interpolate(fd.SpatialCoordinate(space.mesh())).dat.data_ro
    lookup = {tuple(np.round(x, 9)): i for i, x in enumerate(domain.coordinates)}
    indices = np.array([lookup[tuple(np.round(x, 9))] for x in coordinates])
    assert len(np.unique(indices)) == domain.node_count == len(coordinates)
    np.testing.assert_allclose(coordinates, domain.coordinates[indices], atol=1e-9)
    return indices


def check_volume():
    # Two materials exercise region integration and assembly at their shared face.
    mesh = box_mesh((2, 1, 1), (8.0, 3.0, 2.0))
    x = fd.SpatialCoordinate(mesh)
    dg = fd.FunctionSpace(mesh, "DG", 0)
    mesh.mark_entities(fd.Function(dg).interpolate(fd.conditional(fd.lt(x[0], 4), 1, 0)), 10)
    mesh.mark_entities(fd.Function(dg).interpolate(fd.conditional(fd.gt(x[0], 4), 1, 0)), 20)
    materials = {10: IsotropicMaterial(2000, 2800, 1500), 20: IsotropicMaterial(3000, 3500, 1900)}
    operator = elastic_operator(mesh, materials)
    domain = spectral_domain(discretize(numpy_box((2, 1, 1), (8, 3, 2), np.array([[[10]], [[20]]]))))
    expected = numpy_elastic(domain, materials)
    indices = permutation(operator.space, domain)
    mass = operator.mass.dat.data_ro
    np.testing.assert_allclose(mass, np.repeat(expected.mass[indices, None], 3, axis=1), rtol=1e-12)
    diagonal = operator.mass_matrix.petscmat.getDiagonal()
    off_diagonal = operator.mass_matrix.petscmat.copy()
    diagonal.scale(-1)
    off_diagonal.setDiagonal(diagonal, addv=True)
    assert off_diagonal.norm() < 1e-12 * np.linalg.norm(mass)
    diagonal.destroy()
    off_diagonal.destroy()
    q = np.random.default_rng(42).normal(size=(domain.node_count, 3))
    field = fd.Function(operator.space)
    field.dat.data[:] = q[indices]
    force = fd.Cofunction(operator.space.dual())
    with field.dat.vec_ro as u, force.dat.vec_wo as result:
        operator.stiffness_matrix.petscmat.mult(u, result)
    error = relative_error(force.dat.data_ro, expected.stiffness(q)[indices])
    assert error < 1e-11
    field.assign(fd.Constant((1, 1, 1)))
    with field.dat.vec_ro as u, force.dat.vec_wo as result:
        operator.stiffness_matrix.petscmat.mult(u, result)
    assert np.linalg.norm(force.dat.data_ro) < 1e-12 * np.linalg.norm(expected.stiffness(q))
    return {"elastic_heterogeneous_stiffness_relative_error": error}


def check_points():
    mesh = box_mesh((2, 1, 1), (8, 3, 2))
    operator = elastic_operator(mesh, IsotropicMaterial(2500, 3000, 1700))
    points = PointOperator(operator.space, [(5.1, 0.7, 1.6), (1.1, 2.1, 0.3)])
    field = fd.Function(operator.space).interpolate(fd.SpatialCoordinate(mesh))
    np.testing.assert_allclose(points.sample(field), [(5.1, 0.7, 1.6), (1.1, 2.1, 0.3)], atol=1e-12)
    field.dat.data[:] = np.random.default_rng(5).normal(size=field.dat.data.shape)
    forces = np.array([[3., -2., 1.], [5., 2., -1.]])
    load = fd.Cofunction(operator.space.dual())
    points.inject(forces, load)
    np.testing.assert_allclose(np.sum(field.dat.data_ro * load.dat.data_ro), np.sum(points.sample(field) * forces))
    np.testing.assert_allclose(load.dat.data_ro.sum(axis=0), forces.sum(axis=0), atol=1e-12)


def check_interface(stepped):
    condition = (lambda x: fd.And(fd.gt(x[0], 2), fd.lt(x[1], 3))) if stepped else (lambda x: fd.gt(x[0], 2))
    meshes = cases.partitioned_box((2, 2, 1), (4, 6, 4), condition)
    water, rock = AcousticMaterial(1000, 1500), IsotropicMaterial(2500, 3000, 1500)
    acoustic, elastic = acoustic_operator(meshes.fluid, water), elastic_operator(meshes.solid, rock)
    interface = FluidSolidInterface(meshes, acoustic, elastic)
    regions = np.array([[[0], [0]], [[1], [0 if stepped else 1]]])
    mesh = numpy_box((2, 2, 1), (4, 6, 4), regions)
    grid = discretize(mesh)
    fluid = spectral_domain(grid, np.flatnonzero(mesh.region_ids == 0))
    solid = spectral_domain(grid, np.flatnonzero(mesh.region_ids == 1))
    assert fluid.node_count + solid.node_count > grid.node_count
    f_indices, s_indices = permutation(acoustic.space, fluid), permutation(elastic.space, solid)
    expected = fluid_solid_interface(fluid, solid)
    rng = np.random.default_rng(41)
    p, u = rng.normal(size=(fluid.node_count, 1)), rng.normal(size=(solid.node_count, 3))
    pressure, displacement = fd.Function(acoustic.space), fd.Function(elastic.space)
    pressure.dat.data[:] = p[f_indices, 0]
    displacement.dat.data[:] = u[s_indices]
    fluid_load, solid_load = fd.Cofunction(acoustic.space.dual()), fd.Cofunction(elastic.space.dual())
    interface.fluid_load(displacement, fluid_load)
    interface.solid_load(pressure, solid_load)
    expected_f, expected_s = np.zeros_like(p), np.zeros_like(u)
    expected.add_fluid_load(expected_f, u)
    expected.add_solid_load(expected_s, p)
    f_error = relative_error(fluid_load.dat.data_ro, expected_f[f_indices, 0])
    s_error = relative_error(solid_load.dat.data_ro, expected_s[s_indices])
    assert max(f_error, s_error) < 1e-11
    np.testing.assert_allclose(np.sum(pressure.dat.data_ro * fluid_load.dat.data_ro),
                               np.sum(displacement.dat.data_ro * solid_load.dat.data_ro), rtol=1e-12)
    np.testing.assert_allclose(acoustic.mass.dat.data_ro, numpy_acoustic(fluid, {0: water}).mass[f_indices], rtol=1e-12)
    np.testing.assert_allclose(elastic.mass.dat.data_ro,
                               np.repeat(numpy_elastic(solid, {1: rock}).mass[s_indices, None], 3, axis=1), rtol=1e-12)
    return {("stepped" if stepped else "planar") + "_interface_load_relative_error": max(f_error, s_error)}


def check_newmark():
    mesh = box_mesh((1, 1, 1), (1, 1, 1))
    space = fd.FunctionSpace(mesh, "Q", 1)
    errors = []
    for steps in (50, 100):
        state = State.zero(space)
        state.q.assign(1)
        state.qddot.assign(-4 * state.q)
        for _ in range(steps):
            predict(state, 1 / steps)
            state.qddot.assign(-4 * state.q)
            correct(state, 1 / steps)
        errors.append(abs(state.q.dat.data_ro[0] - np.cos(2)))
    assert errors[0] / errors[1] > 3.9


def check_waveforms(directory):
    report = {}
    coupled = cases.coupled_box()
    for name, actual, expected in [
        ("elastic", (cases.homogeneous_box(),), (reference.homogeneous_box(),)),
        ("acoustic", (cases.acoustic_box(),), (reference.acoustic_box(),)),
        ("coupled", coupled, reference.coupled_box()),
    ]:
        for i, (trace, ref) in enumerate(zip(actual, expected)):
            np.testing.assert_array_equal(trace.time_s, ref.time_s)
            assert trace.channels == ref.channels and trace.station_ids == ref.station_ids
            error = relative_error(trace.values, ref.values)
            assert error < 1e-9, (name, i, error)
            key = f"{name}_{trace.channels[0].name}"
            report[key + "_relative_error"] = error
            write_seismogram(directory / (key + ".csv"), trace)
            write_seismogram(directory / (key + "_numpy.csv"), ref)

    # Independent one-dimensional impedance prediction, before end reflections return.
    pressure, displacement = coupled
    time = pressure.time_s
    reflection = (2500 * 3000 - 1000 * 1500) / (2500 * 3000 + 1000 * 1500)

    def travelling_pressure(offset):
        return (1500 / 35)**2 * (1 - offset**2) * np.exp(-0.5 * offset**2)

    incident = travelling_pressure((481 - 300 - 1500 * time) / 35)
    reflected = reflection * travelling_pressure((1200 - 481 - 300 - 1500 * time) / 35)
    mask = time > 0.21
    p_error = relative_error((pressure.values[:, 0, 0] - incident)[mask], reflected[mask])
    offset = (600 - 300 - 1500 * (time - (751 - 600) / 3000)) / 35
    expected_u = -(1 + reflection) * 1500 * offset * np.exp(-0.5 * offset**2) / (35 * 2500 * 3000)
    u_error = relative_error(displacement.values[:, 0, 0], expected_u)
    assert p_error < 0.02 and u_error < 0.02
    assert np.max(np.abs(displacement.values[:, 0, 1:])) < 1e-10
    report.update(reflection_analytic_relative_error=p_error, transmission_analytic_relative_error=u_error)
    return report


def main():
    directory = Path("output/firedrake_native")
    directory.mkdir(parents=True, exist_ok=True)
    report = {"firedrake": version("firedrake")}
    report.update(check_volume())
    check_points()
    check_newmark()
    report.update(check_interface(False))
    report.update(check_interface(True))
    report.update(check_waveforms(directory))
    (directory / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
