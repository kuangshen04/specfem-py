"""Forward orchestration; only sampled receiver values become NumPy arrays."""

import firedrake as fd
import numpy as np

from my_specfem.acoustic import pressure_from_potential_acceleration
from my_specfem.acquisition import DISPLACEMENT_CHANNELS, PRESSURE_CHANNELS, Seismogram

from .time_integration import State, correct, predict


def _times(t0, dt, steps):
    if not np.isfinite(t0) or not np.isfinite(dt) or dt <= 0:
        raise ValueError("initial time must be finite and dt must be positive")
    if not isinstance(steps, int) or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    return t0 + dt * np.arange(steps + 1)


def _values(times, receivers, station_ids, channels):
    if len(set(station_ids)) != len(station_ids):
        raise ValueError("station IDs must be unique")
    if receivers.sampled.dat.data_ro.shape[0] != len(station_ids):
        raise ValueError("one station ID is required per receiver")
    return np.empty((len(times), len(station_ids), len(channels)))


def _run_single(operator, source, receivers, station_ids, observe, channels, *, t0, dt, steps, state):
    times = _times(t0, dt, steps)
    values = _values(times, receivers, station_ids, channels)
    state = State.zero(operator.space) if state is None else state
    load = fd.Cofunction(operator.space.dual())

    def update(time):
        if source is not None:
            source.evaluate(time, load)
        operator.acceleration(state.q, load, state.qddot)

    update(times[0])
    for index, time in enumerate(times):
        if index:
            step = float(time - times[index - 1])
            predict(state, step)
            update(time)
            correct(state, step)
        values[index] = receivers.sample(observe(state))
    return Seismogram(times, station_ids, channels, values)


def run_elastic(operator, source, receivers, station_ids, *, t0, dt, steps, state=None):
    return _run_single(
        operator, source, receivers, station_ids, lambda s: s.q, DISPLACEMENT_CHANNELS,
        t0=t0, dt=dt, steps=steps, state=state,
    )


def run_acoustic(operator, source, receivers, station_ids, *, t0, dt, steps, state=None):
    pressure = fd.Function(operator.space)

    def observe(state):
        pressure.assign(pressure_from_potential_acceleration(state.qddot))
        return pressure

    return _run_single(
        operator, source, receivers, station_ids, observe, PRESSURE_CHANNELS,
        t0=t0, dt=dt, steps=steps, state=state,
    )


def run_coupled(
    acoustic, elastic, interface, fluid_receivers, solid_receivers,
    fluid_stations, solid_stations, *, t0, dt, steps, fluid_state=None, solid_state=None,
):
    times = _times(t0, dt, steps)
    fluid_values = _values(times, fluid_receivers, fluid_stations, PRESSURE_CHANNELS)
    solid_values = _values(times, solid_receivers, solid_stations, DISPLACEMENT_CHANNELS)
    fluid = State.zero(acoustic.space) if fluid_state is None else fluid_state
    solid = State.zero(elastic.space) if solid_state is None else solid_state
    fluid_load = fd.Cofunction(acoustic.space.dual())
    solid_load = fd.Cofunction(elastic.space.dual())
    pressure = fd.Function(acoustic.space)

    def update():
        interface.fluid_load(solid.q, fluid_load)
        acoustic.acceleration(fluid.q, fluid_load, fluid.qddot)
        pressure.assign(pressure_from_potential_acceleration(fluid.qddot))
        interface.solid_load(pressure, solid_load)
        elastic.acceleration(solid.q, solid_load, solid.qddot)

    update()
    for index, time in enumerate(times):
        if index:
            step = float(time - times[index - 1])
            # Both predictions must precede either domain's acceleration update.
            predict(fluid, step)
            predict(solid, step)
            update()
            correct(fluid, step)
            correct(solid, step)
        fluid_values[index] = fluid_receivers.sample(pressure)
        solid_values[index] = solid_receivers.sample(solid.q)
    return (
        Seismogram(times, fluid_stations, PRESSURE_CHANNELS, fluid_values),
        Seismogram(times, solid_stations, DISPLACEMENT_CHANNELS, solid_values),
    )
