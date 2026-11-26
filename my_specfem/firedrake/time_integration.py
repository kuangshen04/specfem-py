"""Selectable time algorithms for native second-order field systems."""

from dataclasses import dataclass

import firedrake as fd


@dataclass
class State:
    q: fd.Function
    qdot: fd.Function
    qddot: fd.Function

    @classmethod
    def zero(cls, space):
        return cls(*(fd.Function(space) for _ in range(3)))


def predict(state, dt):
    """Advance to the new displacement and half-step velocity in place."""
    state.qdot.assign(state.qdot + (0.5 * dt) * state.qddot)
    state.q.assign(state.q + dt * state.qdot)


def correct(state, dt):
    """Complete the velocity after all domain accelerations have been updated."""
    state.qdot.assign(state.qdot + (0.5 * dt) * state.qddot)


class Newmark:
    """beta=0, gamma=1/2; solve the velocity correction when damping is present."""

    def prepare(self, states):
        pass

    def step(self, system, states, time, dt):
        for state in states:
            predict(state, dt)
        system.accelerations(states, time + dt, velocity_shift=0.5 * dt)
        for state in states:
            correct(state, dt)


class RK4:
    """Classical four-stage Runge-Kutta applied to (q, qdot)."""

    def __init__(self):
        self.work = None
        self.q_rates = None
        self.v_rates = None

    def prepare(self, states):
        self.work = tuple(State.zero(s.q.function_space()) for s in states)
        self.q_rates = [[fd.Function(s.q.function_space()) for s in states] for _ in range(4)]
        self.v_rates = [[fd.Function(s.q.function_space()) for s in states] for _ in range(4)]

    def step(self, system, states, time, dt):
        for stage, factor in enumerate((0, 0.5, 0.5, 1)):
            for domain, (state, work) in enumerate(zip(states, self.work)):
                work.q.assign(state.q)
                work.qdot.assign(state.qdot)
                if stage:
                    work.q.assign(work.q + factor * dt * self.q_rates[stage - 1][domain])
                    work.qdot.assign(work.qdot + factor * dt * self.v_rates[stage - 1][domain])
            system.accelerations(self.work, time + factor * dt)
            for domain, work in enumerate(self.work):
                self.q_rates[stage][domain].assign(work.qdot)
                self.v_rates[stage][domain].assign(work.qddot)
        for domain, state in enumerate(states):
            state.q.assign(state.q + (dt / 6) * sum(
                weight * self.q_rates[stage][domain] for stage, weight in enumerate((1, 2, 2, 1))
            ))
            state.qdot.assign(state.qdot + (dt / 6) * sum(
                weight * self.v_rates[stage][domain] for stage, weight in enumerate((1, 2, 2, 1))
            ))
        # Pressure is an observable of acceleration at the completed time level.
        system.accelerations(states, time + dt)
