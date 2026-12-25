"""Superdroplet collisions of cloud and drizzle drops in one mixed box.

Each slot of a resolved ParticleData stands for a whole number of equal
drops. The method is that of Shima et al. (2009, section 5.1.3),
https://doi.org/10.1002/qj.441. A pass matches the n occupied slots into
random pairs, and every pair has the chance 1/F of being matched, with
F = n(n-1)/(2 floor(n/2)). In a pair with a >= b drops, each of the b
drops collects on average

- p = F K a h / V

of the a drops, for kernel K [m³/s], pass length h [s] and volume V [m³].
The number collected is floor(p), plus one with the chance p - floor(p).
A few large drops can thus collect many cloud droplets in one pass.

The a drops lose the share p b / a on average. Passes are shortened to
keep this share at one half or less for every possible pair. Then no pair
ever asks for more drops than it has, and the mean loss is exactly
K a b h / V per pair of slots. Drops within one slot never meet.

This keeps a pass valid but not accurate, because the drops and fall
speeds stay fixed within it. Choose max_step by halving it until the
results of interest stop changing. The starting slots matter too. Rare
large drops start drizzle, and slots with equal drop counts represent
them poorly. Slots spaced evenly in log radius do better with fewer slots
(Unterstrasser et al., 2017, https://doi.org/10.5194/gmd-10-1521-2017).

Collisions follow the gravitational kernel in drizzle_kernel with the
fall speeds of Beard (1976).
"""

from dataclasses import dataclass
from math import ceil
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from particula.dynamics.coagulation.coagulation_strategy import (
    _native_validation as native,
)
from particula.dynamics.coagulation.drizzle_kernel import (
    get_drizzle_kernel_long1974,
)
from particula.dynamics.coagulation.particle_resolved_step import (
    _super_droplet as sd,
)
from particula.particles.particle_data import ParticleData
from particula.particles.properties.drop_terminal_velocity import (
    get_drop_terminal_velocity_beard1976,
)

_GROUPS = 64


@dataclass(frozen=True)
class DrizzleStep:
    """Detached result of get_drizzle_coagulation_step.

    Attributes:
        particle: New state. The input is never modified.
        passes: Number of matching passes.
        shortest_pass: Shortest pass [s].
        collisions: Number of slot pairs that merged drops.
        drops_lost: Fall in the number of represented drops in the box.
    """

    particle: ParticleData
    passes: int
    shortest_pass: float
    collisions: int
    drops_lost: int


class _Pass(NamedTuple):
    """State after one pass, its length [s], merged pairs and lost drops."""

    particle: ParticleData
    duration: float
    collisions: int
    drops_lost: int


def _largest_share_rate(
    radius: sd._Values, speed: sd._Values, counts: sd._Values
) -> float:
    """Bound K min(a, b) [m³/s] over all pairs, by groups of radius.

    Area and efficiency never decrease with either radius. The largest
    speed difference between two groups joins the fastest drop of one to
    the slowest of the other.
    """
    log_radius = np.log(radius)
    span = np.ptp(log_radius)
    position = (log_radius - log_radius.min()) / (span or 1.0)
    groups = np.minimum((_GROUPS * position).astype(np.intp), _GROUPS - 1)
    _, groups, sizes = np.unique(
        groups, return_inverse=True, return_counts=True
    )

    def maxima(values: sd._Values) -> sd._Values:
        result = np.full(len(sizes), -np.inf)
        np.maximum.at(result, groups, values)
        return result

    left, right = np.triu_indices(len(sizes))
    possible = (left != right) | (sizes[left] > 1)
    left, right = left[possible], right[possible]
    top, count = maxima(radius), maxima(counts)
    fast, slow = maxima(speed), -maxima(-speed)
    difference = np.maximum(fast[left] - slow[right], fast[right] - slow[left])
    kernel = get_drizzle_kernel_long1974(
        top[left], top[right], difference, np.zeros(len(left))
    )
    # Far more than the rounding of either evaluation of the kernel.
    margin = 1 + 64 * np.finfo(float).eps
    return float((kernel * np.minimum(count[left], count[right])).max()) * (
        margin
    )


def _draw_collected(
    mean: sd._Values, rng: np.random.Generator
) -> NDArray[np.int64]:
    """Round each mean up or down at random without changing its average.

    Tickets are multiples of q = 2**-53, so only the ticket 0 lies below
    a chance smaller than q. A second ticket then accepts with chance/q.
    Drops of nearly equal fall speed need this.
    """
    whole = np.floor(mean)
    chance = mean - whole
    up = rng.random(len(mean)) < chance
    small = up & (chance < sd._TICKET_QUANTUM)
    if np.any(small):
        second = rng.random(np.count_nonzero(small))
        up[small] = second < chance[small] / sd._TICKET_QUANTUM
    return whole.astype(np.int64) + up


def _collect(
    box: ParticleData,
    donor: sd._Indices,
    collector: sd._Indices,
    collected: NDArray[np.int64],
) -> int:
    """Merge drops in place for disjoint pairs and return the drops lost."""
    counts, mass = box.population[0], box.masses[0]
    few = counts[collector].astype(np.int64)
    lost = collected * few
    remaining = counts[donor].astype(np.int64) - lost
    if np.any(remaining < 0):
        raise ArithmeticError("a pair collected more drops than it holds")
    mass[collector] += collected[:, None] * mass[donor]
    # With none left, the two slots share the products. A single product
    # leaves the donor slot empty.
    empty = remaining == 0
    remaining[empty] = few[empty] // 2
    counts[collector[empty]] = few[empty] - remaining[empty]
    mass[donor[empty]] = mass[collector[empty]]
    counts[donor] = remaining
    mass[donor[remaining == 0]] = 0
    return sum(map(int, lost))


def _run_pass(
    particle: ParticleData,
    longest: float,
    temperature: float,
    pressure: float,
    rng: np.random.Generator,
    max_share: float,
) -> _Pass:
    """Make one pass of the given length [s], or an equal part of it."""
    before = sd._preflight(particle, False, None)
    box = particle.copy()
    counts = box.population[0]
    active = np.flatnonzero(counts)
    if active.size < 2 or not longest:
        return _Pass(box, longest, 0, 0)
    radius = box.radii[0]
    speed = np.zeros_like(radius)
    speed[active] = get_drop_terminal_velocity_beard1976(
        radius[active], temperature, pressure, box.effective_density[0, active]
    )
    scale = sd._factor(active.size) / float(box.volume[0])
    rate = scale * _largest_share_rate(
        radius[active], speed[active], counts[active]
    )
    h = longest / max(1, ceil(longest * rate / max_share))
    if not h:
        raise ValueError("no representable pass meets max_share")

    left, right = sd._matching(rng.permutation(active)).T
    # In a tie the lower slot gives, and later takes the smaller share.
    gives = (counts[left] > counts[right]) | (
        (counts[left] == counts[right]) & (left < right)
    )
    donor = np.where(gives, left, right)
    collector = np.where(gives, right, left)
    kernel = get_drizzle_kernel_long1974(
        radius[donor], radius[collector], speed[donor], speed[collector]
    )
    if np.any(scale * kernel * counts[collector] > rate):
        raise ArithmeticError("a selected pair exceeds its bound")
    collected = _draw_collected(scale * kernel * counts[donor] * h, rng)
    hit = collected > 0
    lost = _collect(box, donor[hit], collector[hit], collected[hit])
    if lost:
        sd._check_conservation(before, sd._inventory(box), lost)
    return _Pass(box, h, int(np.count_nonzero(hit)), lost)


def get_drizzle_coagulation_step(
    particle: ParticleData,
    time_step: float,
    max_step: float,
    temperature: float,
    pressure: float,
    rng: np.random.Generator,
    max_share: float = 0.5,
    max_passes: int = 100_000,
) -> DrizzleStep:
    # pylint: disable=too-many-arguments, too-many-positional-arguments
    """Advance gravitational drop collisions in one box by time_step.

    Args:
        particle: One resolved box of uncharged drops, with a whole number
            of drops in every slot.
        time_step: Duration to simulate [s], zero or more.
        max_step: Longest single pass [s]. This controls accuracy.
        temperature: Air temperature [K].
        pressure: Air pressure [Pa].
        rng: NumPy generator. It advances only if the whole step succeeds.
        max_share: Largest average share of a slot that one pass may
            collect, above 0 and at most 0.5. Passes are shortened to
            meet it.
        max_passes: Most passes allowed before the step is given up.

    Returns:
        New particle data with the work done. Drop number never rises, and
        the mass of each species is conserved to rounding.

    Raises:
        TypeError: The particle data or generator has the wrong type.
        ValueError: Invalid state or controls, charged drops, a drop outside
            the range of the fall speed fits, or too many passes.
        ArithmeticError: Overflow or an inconsistent inventory.

    Examples:
        ```py title="Ten seconds in a 1 m³ box"
        import numpy as np
        from particula.dynamics.coagulation.particle_resolved_step import (
            super_droplet_drizzle as drizzle,
        )
        from particula.particles.particle_data_initialization import (
            create_resolved_particle_data,
        )
        radius = np.geomspace(5e-6, 50e-6, 64)
        box = create_resolved_particle_data(
            masses=1000 * 4 / 3 * np.pi * radius**3,
            density=1000.0,
            volume=1.0,
            population=np.full(64, 1_000_000),
            charge=0.0,
        )
        step = drizzle.get_drizzle_coagulation_step(
            box, 10.0, 1.0, 283.15, 90000.0, np.random.default_rng(1)
        )
        step.particle
        ```
    """
    native.positive_scalar(time_step, "time_step", zero_allowed=True)
    native.positive_scalar(max_step, "max_step")
    native.positive_scalar(temperature, "temperature")
    native.positive_scalar(pressure, "pressure")
    native.positive_scalar(max_share, "max_share")
    if max_share > 0.5:
        raise ValueError("max_share must not exceed 0.5")
    if (
        isinstance(max_passes, bool)
        or not isinstance(max_passes, int)
        or max_passes < 1
    ):
        raise ValueError("max_passes must be a positive integer")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("expected a NumPy generator")
    parts = max(1, ceil(time_step / max_step))
    if parts > max_passes:
        raise ValueError("time_step / max_step exceeds max_passes")
    state = rng.bit_generator.state
    box, passes, collisions, lost, shortest = particle, 0, 0, 0, time_step
    try:
        for _ in range(parts):
            left = time_step / parts
            while True:
                if passes == max_passes:
                    raise ValueError(
                        f"more than {max_passes} passes needed. Use a "
                        "shorter time_step or more slots."
                    )
                done = _run_pass(
                    box, left, temperature, pressure, rng, max_share
                )
                box = done.particle
                passes += 1
                shortest = min(shortest, done.duration)
                collisions += done.collisions
                lost += done.drops_lost
                if done.duration >= left:
                    break
                left -= done.duration
    except BaseException:
        rng.bit_generator.state = state
        raise
    return DrizzleStep(box, passes, shortest, collisions, lost)
