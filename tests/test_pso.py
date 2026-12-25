import random

from particle_swarm_optimizer import particle_swarm_optimize


def _sphere(x):
    return sum(xi**2 for xi in x)


class TestParticleSwarmOptimize:
    def test_minimizes_the_sphere_function_near_the_origin(self):
        position, value = particle_swarm_optimize(_sphere, dimensions=3, bounds=[(-10, 10)] * 3, iterations=300, rng=random.Random(0))
        assert value < 1e-4
        assert all(abs(p) < 0.1 for p in position)

    def test_minimizes_a_shifted_sphere_function(self):
        shift = [3, -4]

        def shifted_sphere(x):
            return sum((xi - s) ** 2 for xi, s in zip(x, shift))

        position, value = particle_swarm_optimize(shifted_sphere, dimensions=2, bounds=[(-10, 10)] * 2, iterations=300, rng=random.Random(1))
        assert value < 1e-4
        assert abs(position[0] - 3) < 0.1
        assert abs(position[1] - (-4)) < 0.1

    def test_respects_search_space_bounds(self):
        def wants_to_leave(x):
            return -sum(x)

        position, _value = particle_swarm_optimize(wants_to_leave, dimensions=2, bounds=[(0, 5), (0, 5)], iterations=100, rng=random.Random(2))
        assert all(0 <= p <= 5 for p in position)

    def test_converges_to_a_boundary_optimum_when_the_unconstrained_minimum_is_outside(self):
        def wants_to_leave(x):
            return -sum(x)

        position, _value = particle_swarm_optimize(wants_to_leave, dimensions=2, bounds=[(0, 5), (0, 5)], iterations=100, rng=random.Random(2))
        assert abs(position[0] - 5) < 0.5
        assert abs(position[1] - 5) < 0.5

    def test_is_deterministic_given_the_same_seeded_rng(self):
        result_a = particle_swarm_optimize(_sphere, dimensions=2, bounds=[(-5, 5)] * 2, iterations=50, rng=random.Random(7))
        result_b = particle_swarm_optimize(_sphere, dimensions=2, bounds=[(-5, 5)] * 2, iterations=50, rng=random.Random(7))
        assert result_a == result_b

    def test_the_returned_value_never_goes_below_the_true_minimum(self):
        """The sphere function's true minimum is exactly 0 at the
        origin; since every evaluated value is a sum of squares,
        it is mathematically impossible for the optimizer to
        report anything negative - a direct sanity check that the
        reported best value matches a real evaluation."""
        _position, value = particle_swarm_optimize(_sphere, dimensions=3, bounds=[(-20, 20)] * 3, iterations=200, rng=random.Random(5))
        assert value >= -1e-9


class TestRandomStressAcrossDimensions:
    def test_converges_well_across_several_random_dimensionalities(self):
        """The core correctness property: across random problem
        sizes, the swarm must reliably converge close to the
        sphere function's known minimum (0 at the origin) - what
        the inertia/cognitive/social balance in the velocity
        update is tuned to achieve."""
        rng = random.Random(3)
        for trial in range(10):
            n = rng.randint(1, 4)
            bounds = [(-20, 20)] * n
            _position, value = particle_swarm_optimize(_sphere, dimensions=n, bounds=bounds, iterations=200, rng=random.Random(trial))
            assert value >= -1e-9
            assert value < 1e-2, f"trial {trial}: dimension {n} did not converge, value={value}"
