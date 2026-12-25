"""Check superdroplet drizzle against exact means and conservation."""

from itertools import permutations

import numpy as np
import pytest
from particula.dynamics.coagulation.particle_resolved_step import (
    super_droplet_drizzle as drizzle,
)
from particula.particles.particle_data_initialization import (
    create_resolved_particle_data,
)

AIR = (283.15, 90000.0)


def _box(radius, counts, volume=1.0):
    radius = np.asarray(radius, dtype=float)
    return create_resolved_particle_data(
        masses=1000 * 4 / 3 * np.pi * radius**3,
        density=1000.0,
        volume=volume,
        population=np.asarray(counts),
        charge=0.0,
    )


def _step(box, time_step, max_step=1.0, seed=1, **options):
    rng = np.random.default_rng(seed)
    return drizzle.get_drizzle_coagulation_step(
        box, time_step, max_step, *AIR, rng, **options
    )


def _log_spaced(n, mean_radius=13.4e-6, number=1e8):
    """Exponential in volume, one slot for each interval of log radius."""
    edge = np.geomspace(1e-6 / mean_radius, 2.6, n + 1) ** 3
    share = np.exp(-edge[:-1]) - np.exp(-edge[1:])
    first = (1 + edge) * np.exp(-edge)
    volume = (first[:-1] - first[1:]) / share
    counts = np.maximum(np.round(share * number), 1)
    return _box(mean_radius * np.cbrt(volume), counts)


class _Tickets:
    """Return listed tickets, and fail on any further draw."""

    def __init__(self, *draws):
        self.draws = list(draws)

    def random(self, n):
        draw = np.array(self.draws.pop(0), dtype=float)
        assert len(draw) == n
        return draw


def test_draw_rounds_up_or_down():
    """The ticket decides only the fractional part."""
    mean = np.array([0.0, 0.25, 0.25, 7.5, 7.5, 3.0])
    tickets = [0.0, 0.2, 0.25, 0.4, 0.5, 0.0]
    drawn = drizzle._draw_collected(mean, _Tickets(tickets))
    np.testing.assert_array_equal(drawn, [0, 1, 0, 8, 7, 3])


def test_tiny_chance_needs_two_tickets():
    """A chance of q/4 accepts ticket 0 only for a second below 1/4."""
    q = 2.0**-53
    mean = np.array([q / 4, q / 4, q / 4, q])
    drawn = drizzle._draw_collected(
        mean, _Tickets([0.0, 0.0, q, 0.0], [0.24, 0.26])
    )
    np.testing.assert_array_equal(drawn, [1, 0, 0, 1])


def test_nearly_equal_drops_do_not_stop_the_step():
    """Fall speeds that differ in the last digits give a chance near zero."""
    radius = 20e-6 * (1 + np.array([0.0, 1e-13]))
    step = _step(_box(radius, [10, 10]), 1.0)
    assert (step.passes, step.collisions) == (1, 0)


def test_collect_moves_whole_drops():
    """Three pairs: some left over, all shared, and a single product."""
    box = _box([1e-5, 2e-5, 1e-5, 2e-5, 1e-5, 2e-5], [100, 7, 21, 7, 1, 1])
    m = box.masses[0, :2, 0].copy()
    lost = drizzle._collect(
        box, np.array([0, 2, 4]), np.array([1, 3, 5]), np.array([5, 3, 1])
    )
    assert lost == 35 + 21 + 1
    np.testing.assert_array_equal(box.population[0], [65, 7, 3, 4, 0, 1])
    expected = [m[0], m[1] + 5 * m[0], *[m[1] + 3 * m[0]] * 2, 0, m.sum()]
    np.testing.assert_allclose(box.masses[0, :, 0], expected, rtol=1e-15)


@pytest.mark.parametrize("seed", range(20))
def test_bound_covers_every_pair(seed):
    """Compare the grouped bound with all pairs of random boxes."""
    rng = np.random.default_rng(seed)
    n = rng.integers(2, 200)
    radius = np.exp(rng.uniform(np.log(1e-6), np.log(2e-3), n))
    if seed % 4 == 0:
        radius[:] = radius[0]
    speed = drizzle.get_drop_terminal_velocity_beard1976(radius, *AIR)
    counts = np.floor(10 ** rng.uniform(0, 9, n))
    i, j = np.triu_indices(n, 1)
    exact = drizzle.get_drizzle_kernel_long1974(
        radius[i], radius[j], speed[i], speed[j]
    ) * np.minimum(counts[i], counts[j])
    assert drizzle._largest_share_rate(radius, speed, counts) >= exact.max()


def test_mean_loss_is_exact(monkeypatch):
    """Average one pass over every match and rounding for three slots.

    The expected loss must be K a b h / V summed over the slot pairs.
    """
    radius = np.array([40e-6, 12e-6, 9e-6])
    counts = np.array([3, 5000, 20000])
    box = _box(radius, counts, volume=1e-6)
    speed = drizzle.get_drop_terminal_velocity_beard1976(radius, *AIR)
    expected = sum(
        drizzle.get_drizzle_kernel_long1974(
            radius[i], radius[j], speed[i], speed[j]
        )
        * counts[i]
        * counts[j]
        / 1e-6
        for i, j in ((0, 1), (0, 2), (1, 2))
    )
    means = []

    def capture(mean, _):
        means.append(mean.copy())
        return np.zeros(len(mean), dtype=np.int64)

    monkeypatch.setattr(drizzle, "_draw_collected", capture)
    orders = list(permutations(range(3)))
    loss = 0.0

    class Order(np.random.Generator):
        def permutation(self, active):
            return np.array(self.order)

    for order in orders:
        rng = Order(np.random.PCG64(1))
        rng.order = order
        done = drizzle._run_pass(box, 0.01, *AIR, rng, 0.5)
        assert done.duration == 0.01
        few = min(counts[order[0]], counts[order[1]])
        loss += float(means[-1][0]) * few / len(orders)
    assert loss == pytest.approx(expected * 0.01, rel=1e-12)


def test_step_is_shortened_not_refused():
    """A pass length that would empty a slot is cut into equal parts."""
    box = _box([60e-6, 60e-6, 10e-6], [10**6, 10**6, 10**6])
    step = _step(box, 1000.0, max_step=1000.0)
    assert step.passes > 1
    assert step.shortest_pass < 1000


def test_conserves_water_and_counts_losses():
    """Mass is kept and every lost drop is reported."""
    box = _log_spaced(64)
    before = box.copy()
    step = _step(box, 900.0, max_step=5.0, seed=4)
    water = [(p.population[0] @ p.masses[0])[0] for p in (box, step.particle)]
    assert water[1] == pytest.approx(water[0], rel=1e-12)
    lost = box.population.sum() - step.particle.population.sum()
    assert lost == step.drops_lost > 0
    assert step.collisions > 0
    np.testing.assert_array_equal(box.population, before.population)
    np.testing.assert_array_equal(box.masses, before.masses)


def test_reproducible_and_seeded():
    """The generator alone decides the outcome."""
    box = _log_spaced(32)
    runs = [_step(box, 300.0, seed=s).particle.population for s in (7, 7, 8)]
    np.testing.assert_array_equal(runs[0], runs[1])
    assert np.any(runs[0] != runs[2])


def test_failure_restores_the_generator():
    """Running out of passes leaves the caller's stream where it was."""
    rng = np.random.default_rng(3)
    state = rng.bit_generator.state
    box = _box([60e-6, 60e-6, 10e-6], [10**6, 10**6, 10**6])
    with pytest.raises(ValueError, match="passes needed"):
        drizzle.get_drizzle_coagulation_step(
            box, 1000.0, 1000.0, *AIR, rng, max_passes=1
        )
    assert rng.bit_generator.state == state


@pytest.mark.parametrize(
    "options",
    [
        dict(max_share=0.51),
        dict(max_share=0.0),
        dict(max_passes=0),
        dict(max_passes=3),
    ],
)
def test_rejects_controls(options):
    """Reject shares above one half and impossible pass limits."""
    with pytest.raises(ValueError):
        _step(_log_spaced(8), 10.0, **options)


def test_empty_cases():
    """One slot, no time or no drops change nothing."""
    one = _box([2e-5], [100])
    assert _step(one, 10.0).drops_lost == 0
    many = _step(_log_spaced(8), 0.0)
    assert (many.drops_lost, many.shortest_pass) == (0, 0.0)
    assert _step(_box([0.0, 0.0], [0, 0]), 10.0).drops_lost == 0


@pytest.mark.stochastic
def test_golovin_solution(monkeypatch):
    """Unequal counts reproduce Golovin (1963) with the additive kernel.

    With K = b (x₁ + x₂) for drop volumes x and water fraction L, the
    number falls as exp(-b L t) and the second volume moment grows as
    exp(2 b L t).
    """
    b = 1500.0

    def additive(r1, r2, v1, v2):
        return b * 4 / 3 * np.pi * (np.power(r1, 3) + np.power(r2, 3))

    monkeypatch.setattr(drizzle, "get_drizzle_kernel_long1974", additive)
    box = _log_spaced(128)

    def moments(particle):
        x = particle.masses[0, :, 0] / 1000
        return np.array([particle.population[0] @ x**k for k in (0, 1, 2)])

    start = moments(box)
    time_step = 1 / (b * start[1])
    runs = np.array(
        [
            moments(_step(box, time_step, time_step / 100, seed=s).particle)
            for s in range(64)
        ]
    )
    ratio = runs / start / np.exp([-1, 0, 2])
    error = ratio.std(axis=0, ddof=1) / np.sqrt(len(runs))
    # A slot hides its own collisions, which biases both by about 1/128.
    assert abs(ratio[:, 0].mean() - 1) < 0.01 + 4 * error[0]
    assert abs(ratio[:, 2].mean() - 1) < 0.02 + 4 * error[2]
    assert error[0] < 0.02 and error[2] < 0.05
