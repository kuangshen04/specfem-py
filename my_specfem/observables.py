"""Physical observables and sampled data shared by both implementations."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


def pressure_from_potential_acceleration(potential_acceleration):
    """Return pressure in Pa from an array or symbolic field of chi acceleration."""
    return -potential_acceleration


@dataclass(frozen=True)
class Channel:
    name: str
    unit: str


DISPLACEMENT_CHANNELS = (Channel("ux", "m"), Channel("uy", "m"), Channel("uz", "m"))
PRESSURE_CHANNELS = (Channel("pressure", "Pa"),)


@dataclass(frozen=True)
class Seismogram:
    time_s: NDArray[np.float64]
    station_ids: tuple[str, ...]
    channels: tuple[Channel, ...]
    values: NDArray[np.float64]  # (sample, station, channel)
