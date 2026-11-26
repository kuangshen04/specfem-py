"""Run a teaching case with the main Firedrake implementation."""

from argparse import ArgumentParser
from pathlib import Path


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("elastic", "acoustic", "coupled", "absorbing"), default="elastic")
    parser.add_argument("--stepper", choices=("newmark", "rk4"), default="newmark")
    parser.add_argument("--output", type=Path, default=Path("output/firedrake"))
    args = parser.parse_args()

    try:
        from examples.firedrake_cases import acoustic_box, acoustic_pulse, coupled_box, homogeneous_box
        from my_specfem.firedrake.time_integration import Newmark, RK4
    except ModuleNotFoundError as error:
        if error.name != "firedrake":
            raise
        parser.exit(2, "Firedrake is required for the main solver. Use the Docker command in README.md; "
                    "the NumPy reference is available through python -m reference.numpy_sem.cases.\n")
    from my_specfem.io import write_seismogram

    stepper = {"newmark": Newmark, "rk4": RK4}[args.stepper]()
    if args.case == "coupled":
        outputs = zip(("coupled_pressure.csv", "coupled_displacement.csv"), coupled_box(stepper=stepper))
    elif args.case == "absorbing":
        outputs = [("absorbing_pressure.csv", acoustic_pulse(stepper=stepper))]
    elif args.case == "acoustic":
        outputs = [("acoustic_pressure.csv", acoustic_box(stepper=stepper))]
    else:
        outputs = [("elastic_displacement.csv", homogeneous_box(stepper=stepper))]
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, trace in outputs:
        path = args.output / filename
        write_seismogram(path, trace)
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
