"""Explicit Newmark with native Function states for every physics domain."""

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
