"""Run with python -m experiments.compare_firedrake from the project root."""

import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.firedrake_acoustic import FiredrakeAcoustic, simulate
from main import SOURCE_POSITION, acoustic_box
from my_specfem.acoustic import AcousticMaterial, acoustic_operator
from my_specfem.io import write_seismogram
from my_specfem.mesh import box_mesh
from my_specfem.sem import discretize, spectral_domain


def relative_error(actual, expected):
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def main():
    directory = Path("output") / "firedrake"
    directory.mkdir(parents=True, exist_ok=True)
    operator = FiredrakeAcoustic((4, 2, 2), (400.0, 200.0, 200.0))
    reference_domain = spectral_domain(discretize(box_mesh((4, 2, 2), (400.0, 200.0, 200.0))))
    reference_operator = acoustic_operator(reference_domain, {0: AcousticMaterial(1000.0, 1500.0)})

    # Only verification needs this permutation between the two independent DOF orderings.
    reference_nodes = {
        tuple(np.round(coordinate, 9)): node
        for node, coordinate in enumerate(reference_domain.coordinates)
    }
    permutation = np.array([reference_nodes[tuple(np.round(x, 9))] for x in operator.coordinates])
    np.testing.assert_allclose(operator.coordinates, reference_domain.coordinates[permutation], atol=1e-9)
    assert len(np.unique(permutation)) == reference_domain.node_count == len(operator.mass)
    np.testing.assert_allclose(operator.mass, reference_operator.mass[permutation], rtol=1e-11)
    assert np.all(operator.mass > 0)

    off_diagonal = operator.mass_matrix.petscmat.copy()
    off_diagonal.setDiagonal(-operator.mass_matrix.petscmat.getDiagonal(), addv=True)
    off_diagonal_ratio = off_diagonal.norm() / np.linalg.norm(operator.mass)
    assert off_diagonal_ratio < 1e-11
    off_diagonal.destroy()
    potential = np.random.default_rng(42).normal(size=(reference_domain.node_count, 1))
    stiffness_error = relative_error(
        operator.stiffness(potential[permutation]), reference_operator.stiffness(potential)[permutation]
    )
    assert stiffness_error < 1e-11

    receiver_positions = [(143.0, 92.0, 88.0), (269.0, 114.0, 93.0)]
    point_matrix = operator.point_matrix(receiver_positions)
    np.testing.assert_allclose(point_matrix @ operator.coordinates, receiver_positions, atol=1e-9)
    np.testing.assert_allclose(point_matrix.sum(axis=1), 1, atol=1e-12)
    source = operator.point_matrix([SOURCE_POSITION]).T
    assert abs(source.sum() - 1) < 1e-12
    station_ids = ("STA01", "STA02")
    trace, firedrake_timings = simulate(
        operator, receiver_positions, station_ids,
        t0=-0.075, dt=0.001, steps=200, source_position=SOURCE_POSITION,
    )
    started = perf_counter()
    reference = acoustic_box()
    numpy_seconds = perf_counter() - started
    np.testing.assert_array_equal(trace.time_s, reference.time_s)
    waveform_error = relative_error(trace.values, reference.values)
    assert waveform_error < 1e-9
    write_seismogram(directory / "pressure.csv", trace)
    write_seismogram(directory / "numpy_pressure.csv", reference)

    stationary = FiredrakeAcoustic((4, 1, 1), (120.0, 40.0, 30.0))
    position = (23.0, 17.0, 12.0)
    potential = np.cos(np.pi * stationary.coordinates[:, :1] / 120)
    standing_trace, _ = simulate(
        stationary, [position], ("A",), t0=0.0, dt=0.00025, steps=640,
        initial_potential=potential,
    )
    omega = 1500 * np.pi / 120
    expected = omega**2 * np.cos(np.pi * position[0] / 120) * np.cos(omega * standing_trace.time_s)
    standing_error = relative_error(standing_trace.values[:, 0, 0], expected)
    assert standing_trace.values[0, 0, 0] > 0
    assert standing_error < 0.01
    write_seismogram(directory / "standing_pressure.csv", standing_trace)

    report = {
        "python": platform.python_version(),
        "firedrake": version("firedrake"),
        "nodes": len(operator.mass),
        "mass_off_diagonal_relative_norm": float(off_diagonal_ratio),
        "mass_relative_error": relative_error(operator.mass, reference_operator.mass[permutation]),
        "stiffness_relative_error": stiffness_error,
        "pressure_relative_error": waveform_error,
        "standing_wave_relative_error": standing_error,
        "firedrake_setup_seconds": operator.setup_seconds,
        "firedrake_point_operator_setup_seconds": firedrake_timings["point_operator_setup_seconds"],
        "firedrake_timestepping_seconds": firedrake_timings["timestepping_seconds"],
        "firedrake_full_example_seconds": operator.setup_seconds + sum(firedrake_timings.values()),
        "numpy_full_example_seconds": numpy_seconds,
        "timing_note": (
            "One serial run in the same container. Imports and verification excluded. "
            "Firedrake uses an assembled sparse stiffness matrix; "
            "NumPy uses elementwise matrix-free application."
        ),
    }
    (directory / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
