"""Particle swarm optimization (PSO) - built from scratch - a
population-based metaheuristic where a swarm of candidate
solutions ("particles") drifts through the search space, each one
pulled simultaneously toward its own best-ever position and the
whole swarm's best-ever position.

## Three forces on every particle's velocity

Each particle has a position and a velocity in the search space.
Every step, each dimension of its velocity updates as:

    velocity = w * velocity
             + c1 * r1 * (personal_best - position)
             + c2 * r2 * (global_best - position)

three terms pulling in different ways: **inertia** (`w * velocity`)
keeps the particle moving the way it already was; the **cognitive**
term pulls it back toward the best position *it personally* has
found; the **social** term pulls it toward the best position
*anyone in the swarm* has found. `r1, r2` are independent random
numbers in `[0, 1)` per dimension, so no two particles - and no two
steps - pull by quite the same amount.

## No gradient, no derivative, just comparisons

Unlike gradient descent, PSO never needs the cost function to be
differentiable - it only ever calls `cost_fn` and compares the
numbers that come back. That makes it usable on cost landscapes
that are noisy, discontinuous, or defined by a black-box simulation
with no derivative available at all, at the cost of needing many
more function evaluations than a gradient-based method would for a
smooth, well-behaved problem.
"""

from __future__ import annotations

import random

__all__ = ["particle_swarm_optimize"]


def particle_swarm_optimize(
    cost_fn,
    dimensions: int,
    bounds: list,
    num_particles: int = 30,
    iterations: int = 200,
    inertia: float = 0.7,
    cognitive: float = 1.5,
    social: float = 1.5,
    rng: random.Random | None = None,
):
    """Returns `(best_position, best_value)` minimizing `cost_fn`
    over a `dimensions`-dimensional box given by `bounds`, a list
    of `(low, high)` pairs, one per dimension."""
    rng = rng if rng is not None else random.Random()

    positions = [[rng.uniform(lo, hi) for lo, hi in bounds] for _ in range(num_particles)]
    spans = [hi - lo for lo, hi in bounds]
    velocities = [[rng.uniform(-span, span) * 0.1 for span in spans] for _ in range(num_particles)]

    personal_best_positions = [list(p) for p in positions]
    personal_best_values = [cost_fn(p) for p in positions]

    global_best_index = min(range(num_particles), key=lambda i: personal_best_values[i])
    global_best_position = list(personal_best_positions[global_best_index])
    global_best_value = personal_best_values[global_best_index]

    for _ in range(iterations):
        for i in range(num_particles):
            for d in range(dimensions):
                r1, r2 = rng.random(), rng.random()
                velocities[i][d] = (
                    inertia * velocities[i][d]
                    + cognitive * r1 * (personal_best_positions[i][d] - positions[i][d])
                    + social * r2 * (global_best_position[d] - positions[i][d])
                )
                positions[i][d] += velocities[i][d]

                lo, hi = bounds[d]
                if positions[i][d] < lo:
                    positions[i][d] = lo
                    velocities[i][d] = 0.0
                elif positions[i][d] > hi:
                    positions[i][d] = hi
                    velocities[i][d] = 0.0

            value = cost_fn(positions[i])
            if value < personal_best_values[i]:
                personal_best_values[i] = value
                personal_best_positions[i] = list(positions[i])

                if value < global_best_value:
                    global_best_value = value
                    global_best_position = list(positions[i])

    return global_best_position, global_best_value
