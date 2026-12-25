# particle-swarm-optimizer

Particle swarm optimization (PSO) - built entirely from scratch -
a population-based metaheuristic where a swarm of candidate
solutions drifts through the search space, each one pulled
simultaneously toward its own best-ever position and the whole
swarm's best-ever position.

## Decisions worth knowing

- **Three forces on every particle's velocity**: `velocity = w *
  velocity + c1*r1*(personal_best - position) + c2*r2*(global_best
  - position)` - inertia keeps it moving as it was, the cognitive
  term pulls toward its own best find, the social term pulls
  toward the swarm's best find, with independent random `r1, r2`
  per dimension so no two particles pull alike.
- **No gradient, no derivative, just comparisons**: `cost_fn` is
  only ever called and compared, never differentiated - usable on
  noisy, discontinuous, or black-box cost surfaces where gradient
  descent has nothing to work with, at the cost of needing many
  more evaluations than a gradient method on a smooth problem.

## Usage

```python
from particle_swarm_optimizer import particle_swarm_optimize

def sphere(x):
    return sum(xi**2 for xi in x)

best_position, best_value = particle_swarm_optimize(
    sphere, dimensions=3, bounds=[(-10, 10)] * 3, iterations=300
)
```

## Tests

`pytest` (7 tests, including a determinism check and a boundary-
optimum case) plus an end-to-end demo: a two-hyperparameter
validation-loss-style scenario and a 5-dimensional sphere function.

- `test_converges_well_across_several_random_dimensionalities` is
  the strongest available correctness check - across random
  problem sizes, the swarm must reliably converge close to the
  sphere function's known minimum, which is what the inertia/
  cognitive/social balance in the velocity update is tuned to
  achieve.

## Known limitations

- `inertia`, `cognitive` and `social` default to commonly-used
  values (0.7, 1.5, 1.5) but are not adaptively tuned during a
  run - some PSO variants decay inertia over time, this one does
  not.
- A particle that hits a bound has its velocity in that dimension
  zeroed rather than reflected or wrapped, which can slow
  convergence for optima that sit exactly on the boundary.
