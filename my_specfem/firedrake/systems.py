"""Evaluate semidiscrete equations; systems own physics dependencies, not time loops."""

import firedrake as fd

from my_specfem.observables import pressure_from_potential_acceleration


class SingleDomain:
    def __init__(self, operator, source=None):
        self.operator = operator
        self.source = source
        self.load = fd.Cofunction(operator.space.dual())

    def accelerations(self, states, time, velocity_shift=0.0):
        state, = states
        if self.source is not None:
            self.source.evaluate(time, self.load)
        self.operator.acceleration(state.q, self.load, state.qddot,
                                   velocity=state.qdot, velocity_shift=velocity_shift)


class FluidSolid:
    def __init__(self, acoustic, elastic, interface):
        self.acoustic = acoustic
        self.elastic = elastic
        self.interface = interface
        self.fluid_load = fd.Cofunction(acoustic.space.dual())
        self.solid_load = fd.Cofunction(elastic.space.dual())
        self.pressure = fd.Function(acoustic.space)

    def accelerations(self, states, time, velocity_shift=0.0):
        fluid, solid = states
        self.interface.fluid_load(solid.q, self.fluid_load)
        self.acoustic.acceleration(fluid.q, self.fluid_load, fluid.qddot,
                                   velocity=fluid.qdot, velocity_shift=velocity_shift)
        self.pressure.assign(pressure_from_potential_acceleration(fluid.qddot))
        self.interface.solid_load(self.pressure, self.solid_load)
        self.elastic.acceleration(solid.q, self.solid_load, solid.qddot,
                                  velocity=solid.qdot, velocity_shift=velocity_shift)
