"""Run all three teaching cases using native Firedrake fields."""

from argparse import ArgumentParser
from pathlib import Path

import firedrake as fd
import numpy as np

from main import SOURCE_POSITION
from my_specfem.acoustic import AcousticMaterial
from my_specfem.acquisition import Ricker
from my_specfem.elastic import IsotropicMaterial
from my_specfem.firedrake.acquisition import PointOperator, PointSource
from my_specfem.firedrake.boundaries import AcousticImpedance
from my_specfem.firedrake.coupling import FluidSolidInterface
from my_specfem.firedrake.discretization import box_mesh, fluid_solid_meshes
from my_specfem.firedrake.forward import run_acoustic, run_coupled, run_elastic
from my_specfem.firedrake.operators import acoustic_operator, elastic_operator
from my_specfem.firedrake.time_integration import Newmark, RK4, State
from my_specfem.io import write_seismogram


def homogeneous_box(*, stepper=None):
    mesh = box_mesh((4, 2, 2), (400.0, 200.0, 200.0))
    operator = elastic_operator(mesh, IsotropicMaterial(2500.0, 3000.0, 1700.0))
    source = PointSource(PointOperator(operator.space, [SOURCE_POSITION]), [1e8, 0, 0], Ricker(20))
    receivers = PointOperator(operator.space, [(143, 92, 88), (269, 114, 93)])
    return run_elastic(operator, source, receivers, ("STA01", "STA02"),
                       t0=-0.075, dt=0.001, steps=200, stepper=stepper)


def acoustic_box(*, stepper=None):
    mesh = box_mesh((4, 2, 2), (400.0, 200.0, 200.0))
    operator = acoustic_operator(mesh, AcousticMaterial(1000.0, 1500.0))
    source = PointSource(PointOperator(operator.space, [SOURCE_POSITION]), [0.01], Ricker(20))
    receivers = PointOperator(operator.space, [(143, 92, 88), (269, 114, 93)])
    return run_acoustic(operator, source, receivers, ("STA01", "STA02"),
                        t0=-0.075, dt=0.001, steps=200, stepper=stepper)


def partitioned_box(cells, size, solid_condition):
    """Build one tagged parent mesh; conditions receive its spatial coordinate."""
    mesh = box_mesh(cells, size)
    dg = fd.FunctionSpace(mesh, "DG", 0)
    condition = solid_condition(fd.SpatialCoordinate(mesh))
    for region, value in [(10, 0), (20, 1)]:
        marker = fd.Function(dg).interpolate(fd.conditional(condition, value, 1 - value))
        mesh.mark_entities(marker, region)
    return fluid_solid_meshes(mesh)


def coupled_box(*, stepper=None):
    meshes = partitioned_box((48, 1, 1), (1200.0, 80.0, 80.0), lambda x: fd.gt(x[0], 600))
    acoustic = acoustic_operator(meshes.fluid, AcousticMaterial(1000.0, 1500.0))
    elastic = elastic_operator(meshes.solid, IsotropicMaterial(2500.0, 3000.0, 3000 / np.sqrt(2)))
    interface = FluidSolidInterface(meshes, acoustic, elastic)
    fluid = State.zero(acoustic.space)
    x = fd.SpatialCoordinate(meshes.fluid)
    offset = (x[0] - 300) / 35
    fluid.q.interpolate(fd.exp(-0.5 * offset**2))
    fluid.qdot.interpolate((1500 / 35) * offset * fd.exp(-0.5 * offset**2))
    return run_coupled(
        acoustic, elastic, interface,
        PointOperator(acoustic.space, [(481, 29, 31)]),
        PointOperator(elastic.space, [(751, 29, 31)]), ("FLUID",), ("SOLID",),
        t0=0, dt=0.0003, steps=1400, fluid_state=fluid, stepper=stepper,
    )


def acoustic_pulse(*, absorbing=True, stepper=None, steps=1200, dt=0.0005):
    """Right-going plane pulse; compare reflection from the two x boundaries."""
    mesh = box_mesh((24, 1, 1), (600, 40, 40))
    material = AcousticMaterial(1000, 1500)
    boundaries = (AcousticImpedance(material, (1, 2)),) if absorbing else ()
    operator = acoustic_operator(mesh, material, boundaries=boundaries)
    state = State.zero(operator.space)
    offset = (fd.SpatialCoordinate(mesh)[0] - 200) / 30
    state.q.interpolate(fd.exp(-0.5 * offset**2))
    state.qdot.interpolate((1500 / 30) * offset * fd.exp(-0.5 * offset**2))
    return run_acoustic(
        operator, None, PointOperator(operator.space, [(300, 17, 18)]), ("PULSE",),
        t0=0, dt=dt, steps=steps, state=state, stepper=stepper,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("elastic", "acoustic", "coupled", "absorbing"), default="elastic")
    parser.add_argument("--stepper", choices=("newmark", "rk4"), default="newmark")
    args = parser.parse_args()
    case = args.case
    stepper = {"newmark": Newmark, "rk4": RK4}[args.stepper]()
    if case == "coupled":
        traces = zip(("coupled_pressure.csv", "coupled_displacement.csv"), coupled_box(stepper=stepper))
    elif case == "absorbing":
        traces = [("absorbing_pressure.csv", acoustic_pulse(stepper=stepper))]
    elif case == "acoustic":
        traces = [("acoustic_pressure.csv", acoustic_box(stepper=stepper))]
    else:
        traces = [("elastic_displacement.csv", homogeneous_box(stepper=stepper))]
    directory = Path("output/firedrake_native")
    directory.mkdir(parents=True, exist_ok=True)
    for filename, trace in traces:
        write_seismogram(directory / filename, trace)
        print(f"Wrote {directory / filename}")


if __name__ == "__main__":
    main()
