"""Cloud droplet activation in updrafts, over many grid cells at once.

An updraft cools air until droplets take up vapor as fast as cooling supplies
it. The supersaturation at that moment is the peak, and every particle whose
critical supersaturation lies below it becomes a droplet.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._arrays import nonnegative, positive

GRAVITY = 9.80665  # m/s²
GAS_CONSTANT_AIR = 287.05  # J/(kg K)
GAS_CONSTANT_VAPOR = 461.5  # J/(kg K)
HEAT_CAPACITY_AIR = 1004.64  # J/(kg K)
WATER_DENSITY = 998.0  # kg/m³
SURFACE_TENSION = 0.072  # N/m

THERMAL_ACCOMMODATION = 0.96

# Range of the peak supersaturation returned. The upper end is reached in very
# clean air, the lower where large particles take all the vapor as haze.
_S_MIN, _S_MAX = 1e-6, 0.05

# The parcel starts below saturation by _LEAD times a first estimate of the
# peak. Its first step cools it by _FIRST of that estimate, and no step is
# expected to change its supersaturation by more than _FARTHEST of it.
_LEAD = 3.0
_FIRST = 0.3
_FARTHEST = 0.5
# Error allowed in a step: in supersaturation, relative to the estimate, and
# in total droplet surface, relative to itself.
_S_ERROR = 0.02
_X_ERROR = 0.05
_MOST_STEPS = 400

# Cells per pass, and the share still climbing below which the rest are
# dropped from the work arrays.
_BLOCK = 2048
_KEEP = 0.75

# Single precision is enough for the climb and takes half the time.
_REAL = np.float32

_Real = NDArray[np.floating]


def activate(
    number: ArrayLike,
    edges: ArrayLike,
    kappa: ArrayLike,
    temperature: ArrayLike,
    pressure: ArrayLike,
    air_density: ArrayLike,
    updraft: ArrayLike,
    accommodation: float = 1.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the activated fraction of each bin and the peak supersaturation.

    A parcel in each cell rises from just below saturation until its
    supersaturation peaks, while water condenses on every bin. Large particles
    therefore take up only the water they have time for. Temperature and
    pressure are held at their cloud base values, and there is no entrainment
    and no liquid water beforehand.

    The work grows with the number of cells that have an updraft, so pass zero
    where there is no cloud.

    Args:
        number: Particles in each bin [1/kg of air], shape (bin, *cells).
        edges: Dry radius at the bin edges [m], shape (bin + 1,), increasing.
            Number is taken as uniform in log radius within a bin.
        kappa: Hygroscopicity, scalar or shape (bin,).
        temperature: Air temperature at cloud base [K], scalar or (*cells).
        pressure: Air pressure at cloud base [Pa], scalar or (*cells).
        air_density: Air density [kg/m³], scalar or (*cells). Use 1 if number
            is per m³.
        updraft: Vertical velocity [m/s], scalar or (*cells). Nothing
            activates where it is zero or negative.
        accommodation: Mass accommodation coefficient of water, 0 to 1.

    Returns:
        fraction: Activated fraction of each bin, shape (bin, *cells).
        peak: Peak supersaturation, 0.01 for 1%, shape (*cells). It is zero
            where the updraft is, and otherwise from 1e-6 to 0.05.

    Raises:
        ValueError: If an input is out of range, or if the shapes do not fit
            together.

    References:
        - Pruppacher and Klett (1997), Microphysics of Clouds and
          Precipitation, 2nd ed., section 13.1 for droplet growth.
        - Twomey (1959), Geofis. Pura Appl. 43, 243-249, for the estimate.
          https://doi.org/10.1007/BF01993560
        - Verwer et al. (1999), SIAM J. Sci. Comput. 20, 1456-1480, for the
          time stepping. https://doi.org/10.1137/S1064827597326651
        - Petters and Kreidenweis (2007), Atmos. Chem. Phys. 7, 1961-1971.
          https://doi.org/10.5194/acp-7-1961-2007
    """
    n = nonnegative(number, "number")
    edge = positive(edges, "edges")
    if edge.ndim != 1 or edge.size < 2 or np.any(np.diff(edge) <= 0):
        raise ValueError("edges must be increasing dry radii")
    bins = edge.size - 1
    if n.ndim == 0 or n.shape[0] != bins:
        raise ValueError(f"number must have {bins} bins first")
    if not 0 < accommodation <= 1:
        raise ValueError("accommodation must be above 0 and at most 1")
    cells = n.shape[1:]
    k = np.broadcast_to(positive(kappa, "kappa"), (bins,))[:, None]
    w = np.asarray(updraft, dtype=np.float64)
    if not np.all(np.isfinite(w)):
        raise ValueError("updraft must be finite")
    t, p, rho, w = (
        np.broadcast_to(value, cells).ravel()
        for value in (
            positive(temperature, "temperature"),
            positive(pressure, "pressure"),
            positive(air_density, "air_density"),
            w,
        )
    )

    n = n.reshape(bins, -1)
    log_edge = np.log(edge)
    dry_cubed = np.exp(1.5 * (log_edge[1:] + log_edge[:-1]))[:, None]
    peak = np.zeros(t.size)
    rising = np.flatnonzero(w > 0)
    for start in range(0, rising.size, _BLOCK):
        block = rising[start : start + _BLOCK]
        air = _Air(t[block], p[block], accommodation)
        peak[block] = _rise(
            (n[:, block] * rho[block]).astype(_REAL),
            dry_cubed.astype(_REAL),
            k.astype(_REAL),
            air,
            w[block].astype(_REAL),
        )

    # Share of each bin above the dry radius that just activates
    fraction = np.zeros((bins, t.size))
    kelvin = _kelvin_radius(t[rising])
    log_critical = np.log(4 * kelvin**3 / (27 * k * peak[rising] ** 2)) / 3
    fraction[:, rising] = np.clip(
        (log_edge[1:, None] - log_critical) / np.diff(log_edge)[:, None],
        0.0,
        1.0,
    )
    return fraction.reshape((bins, *cells)), peak.reshape(cells)


def _kelvin_radius(t: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the radius [m] at which curvature adds 1/e-fold humidity."""
    return 2 * SURFACE_TENSION / (GAS_CONSTANT_VAPOR * WATER_DENSITY * t)


def _latent_heat(t: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the latent heat of condensation [J/kg] at t [K]."""
    return 2.501e6 - 2370.0 * (t - 273.15)


class _Air:
    """Coefficients that depend on temperature and pressure alone, by cell.

    Attributes:
        cooling: Supersaturation made per metre of ascent [1/m].
        depletion: Supersaturation lost per water condensed [m³/kg].
        kelvin: Kelvin radius [m].
        resistance: Resistance to growth in a continuum [s/m²].
        slip: What to add to it per inverse radius [s/m].
    """

    def __init__(
        self,
        t: NDArray[np.float64],
        p: NDArray[np.float64],
        accommodation: float,
    ) -> None:
        """Evaluate the coefficients at t [K] and p [Pa]."""
        celsius = t - 273.15
        latent = _latent_heat(t)
        # Buck (1996) over liquid at all temperatures
        vapor_pressure = 611.21 * np.exp(
            (18.678 - celsius / 234.5) * (celsius / (257.14 + celsius))
        )
        rho = p / (GAS_CONSTANT_AIR * t)
        warming = latent / (HEAT_CAPACITY_AIR * GAS_CONSTANT_VAPOR * t * t)
        self.cooling = GRAVITY * (warming - 1 / (GAS_CONSTANT_AIR * t))
        self.depletion = (
            p * GAS_CONSTANT_VAPOR / (GAS_CONSTANT_AIR * vapor_pressure)
            + latent * warming
        ) / rho
        self.kelvin = _kelvin_radius(t)

        # Resistance to growth from vapor diffusion and heat conduction. Each
        # is raised by a length over radius where the air is not a continuum.
        diffusivity = 2.11e-5 * (t / 273.15) ** 1.94 * (101325.0 / p)
        conductivity = 1e-3 * (4.39 + 0.071 * t)
        by_vapor = (
            WATER_DENSITY
            * GAS_CONSTANT_VAPOR
            * t
            / (vapor_pressure * diffusivity)
        )
        by_heat = (
            WATER_DENSITY
            * latent
            / (conductivity * t)
            * (latent / (GAS_CONSTANT_VAPOR * t) - 1)
        )
        vapor_length = (
            diffusivity
            / accommodation
            * np.sqrt(2 * np.pi / (GAS_CONSTANT_VAPOR * t))
        )
        heat_length = (
            conductivity
            / (THERMAL_ACCOMMODATION * rho * HEAT_CAPACITY_AIR)
            * np.sqrt(2 * np.pi / (GAS_CONSTANT_AIR * t))
        )
        self.resistance = by_vapor + by_heat
        self.slip = by_vapor * vapor_length + by_heat * heat_length

        for name, value in vars(self).items():
            setattr(self, name, value.astype(_REAL))

    def keep(self, cells: NDArray[np.bool_]) -> None:
        """Drop the cells that are False."""
        for name, value in vars(self).items():
            setattr(self, name, value[cells])


def _sum_bins(values: _Real) -> _Real:
    """Sum over bins in a fixed order, whatever the number of cells.

    NumPy adds bin by bin, except for a single cell, where it sums in pairs.
    """
    if values.shape[1] > 1:
        return values.sum(axis=0)
    total = values[0].copy()
    for one_bin in values[1:]:
        total += one_bin
    return total


def _estimate(
    number: _Real, dry_cubed: _Real, kappa: _Real, air: _Air, w: _Real
) -> _Real:
    """Return the peak to within some tens of percent, by bisection.

    Droplet sizes come from Twomey's lower bound for the time integral of
    supersaturation, starting from equilibrium at 100% humidity. This sets the
    time scale of the parcel and has little effect on its result.
    """
    critical_sq = 4 * air.kelvin**3 / (27 * kappa * dry_cubed)
    start_sq = kappa * dry_cubed / air.kelvin
    gain = 1 / ((air.resistance + air.slip / 1e-6) * air.cooling * w)
    demand = 1 / (4 * np.pi * WATER_DENSITY * air.depletion * gain)
    low = np.full(w.shape, np.log(1e-5))
    high = np.full(w.shape, np.log(_S_MAX))
    radius = np.empty_like(number)
    for _ in range(8):
        middle = 0.5 * (low + high)
        s = np.exp(middle).astype(_REAL)
        np.subtract(s * s, critical_sq, out=radius)
        above = radius > 0
        radius *= gain
        radius += start_sq
        np.maximum(radius, 0, out=radius)
        np.sqrt(radius, out=radius)
        radius *= number
        radius *= above
        short = s * _sum_bins(radius) < demand
        low = np.where(short, middle, low)
        high = np.where(short, high, middle)
    return np.exp(0.5 * (low + high)).astype(_REAL)


def _haze_radius(
    s: _Real, dry_cubed: _Real, kappa: _Real, kelvin: _Real
) -> _Real:
    """Return the radius [m] in equilibrium with a supersaturation s < 0.

    Newton's method on r³ = d³ + kappa d³ r / (kelvin - s r), where d is the
    dry radius. It starts above the root and stays there.
    """
    solute = kappa * dry_cubed
    r = np.minimum(
        np.sqrt(solute / kelvin + np.cbrt(dry_cubed) ** 2),
        np.cbrt(dry_cubed - solute / s),
    )
    for _ in range(4):
        shared = 1 / (kelvin - s * r)
        excess = r * r * r - dry_cubed - solute * r * shared
        r -= excess / (3 * r * r - solute * kelvin * shared * shared)
    return r


class _Growth:
    """Growth of every particle at one instant, in arrays that are reused.

    Attributes:
        radius: Radius [m].
        curvature: Its inverse [1/m].
        rate: G [m²/s] in d(radius²)/dt = 2 G (s - balance).
        solute: Drop in equilibrium humidity due to the solute.
        balance: Supersaturation in equilibrium with the particle, from
            kappa-Koehler theory for dilute solutions.
    """

    def __init__(self, shape: tuple[int, ...]) -> None:
        """Set aside memory for (bin, cell) arrays."""
        self.radius, self.curvature, self.rate, self.solute, self.balance = (
            np.empty((5, *shape), dtype=_REAL)
        )

    def update(
        self, square: _Real, dry_cubed: _Real, kappa: _Real, air: _Air
    ) -> None:
        """Evaluate the growth at squared radii [m²]."""
        np.sqrt(square, out=self.radius)
        np.divide(1, self.radius, out=self.curvature)
        np.multiply(self.curvature, air.slip, out=self.rate)
        self.rate += air.resistance
        np.divide(1, self.rate, out=self.rate)
        np.multiply(square, self.radius, out=self.solute)
        self.solute -= dry_cubed
        np.divide(kappa * dry_cubed, self.solute, out=self.solute)
        np.multiply(self.curvature, air.kelvin, out=self.balance)
        self.balance -= self.solute


def _highest(before: _Real, after: _Real, up: _Real, down: _Real) -> _Real:
    """Return the maximum of s in a step from both ends and their slopes.

    The slopes are per step, and the curve between the ends is a cubic. If the
    last slope is still positive the peak is taken as the larger end.
    """
    ends = np.maximum(before, after)
    change = after - before
    cubic = up + down - 2 * change
    square = 3 * change - 2 * up - down
    root = np.sqrt(np.maximum(square * square - 3 * cubic * up, 0))
    at = np.clip(up / np.maximum(root - square, 1e-30), 0, 1)
    inside = before + at * (up + at * (square + at * cubic))
    return np.where(down <= 0, np.maximum(inside, ends), ends)


def _rise(
    number: _Real, dry_cubed: _Real, kappa: _Real, air: _Air, w: _Real
) -> NDArray[np.float64]:
    """Lift a parcel in each cell and return its peak supersaturation.

    Supersaturation s and the squared radii x advance together by the second
    order method ROS2 of Verwer et al. (1999). It is linearly implicit, which
    haze needs because it responds much faster than the parcel cools. Particles
    are coupled only through s, so each linear system is solved directly.
    Every cell has its own step, set by the error of the step before.
    """
    gamma = 1 - 0.5**0.5
    unit = _estimate(number, dry_cubed, kappa, air, w)
    s = -_LEAD * unit
    x = _haze_radius(s, dry_cubed, kappa, air.kelvin) ** 2
    least = np.cbrt(dry_cubed) ** 2 * (1 + 1e-5)
    cooling = air.cooling * w  # supersaturation made per second
    uptake = (4 * np.pi * WATER_DENSITY) * air.depletion * number
    step = _FIRST * unit / cooling
    s_before, slope_before, step_before = s, cooling, step

    peak = np.zeros(w.size)
    cell = np.arange(w.size)  # where each column of the arrays came from
    climbing = np.ones(w.size, dtype=bool)
    now, mid = _Growth(x.shape), _Growth(x.shape)
    work = np.empty((8, *x.shape), dtype=_REAL)
    for _ in range(_MOST_STEPS):
        taken, stiff, damping, gain, back, x_1, x_2, scratch = work
        now.update(x, dry_cubed, kappa, air)
        drive = np.subtract(s, now.balance, out=now.balance)
        np.multiply(uptake, now.radius, out=taken)
        taken *= now.rate
        slope = cooling - _sum_bins(np.multiply(taken, drive, out=scratch))

        # Haze can hold s so steady that the slope is lost in rounding, so a
        # fall in s also counts as having passed the peak
        past = (s > 0) & (slope <= 0)
        past |= (s_before > 0) & (s < s_before - 0.002 * unit)
        past |= s >= _S_MAX
        past &= climbing
        if past.any():
            peak[cell[past]] = _highest(
                s_before[past],
                s[past],
                (slope_before * step_before)[past],
                (slope * step_before)[past],
            )
            climbing &= ~past
            if not climbing.any():
                break

        step = np.minimum(step, _FARTHEST * unit / np.abs(slope))
        part = gamma * step
        # Slope of balance over radius, where positive. Particles with a
        # negative slope grow freely, and the method stays second order
        # without them in the matrix.
        np.multiply(now.solute, now.solute, out=stiff)
        stiff *= x
        stiff *= now.radius
        stiff *= 3 / (kappa * dry_cubed)
        stiff -= np.multiply(now.curvature, air.kelvin, out=scratch)
        np.maximum(stiff, 0, out=stiff)
        stiff *= now.curvature
        stiff *= now.curvature

        # Eliminate the particles, which leaves one equation for s
        np.multiply(now.rate, 2 * part, out=gain)
        np.multiply(gain, stiff, out=damping)
        damping *= 0.5
        damping += 1
        np.divide(1, damping, out=damping)
        np.multiply(taken, stiff, out=back)
        back *= damping
        back *= 0.5 * part
        whole = 1 + part * _sum_bins(taken)
        whole -= _sum_bins(np.multiply(back, gain, out=scratch))

        # First stage, at the start of the step
        push = np.multiply(now.rate, drive, out=now.rate)
        push *= 2
        s_1 = slope + _sum_bins(np.multiply(back, push, out=scratch))
        s_1 /= whole
        np.multiply(gain, s_1, out=x_1)
        x_1 += push
        x_1 *= damping

        # Second stage, at its end
        np.multiply(x_1, step, out=scratch)
        scratch += x
        np.maximum(scratch, least, out=scratch)
        mid.update(scratch, dry_cubed, kappa, air)
        drive = np.subtract(s + step * s_1, mid.balance, out=mid.balance)
        push = np.multiply(mid.rate, drive, out=mid.rate)
        np.multiply(push, mid.radius, out=scratch)
        scratch *= uptake
        s_2 = cooling - _sum_bins(scratch) - 2 * s_1
        push -= x_1
        push *= 2
        s_2 += _sum_bins(np.multiply(back, push, out=scratch))
        s_2 /= whole
        np.multiply(gain, s_2, out=x_2)
        x_2 += push
        x_2 *= damping

        np.add(x_1, x_2, out=scratch)
        np.abs(scratch, out=scratch)
        scratch *= uptake
        surface_error = _sum_bins(scratch)
        surface = _sum_bins(np.multiply(uptake, x, out=scratch))
        error = np.maximum(
            step * np.abs(s_1 + s_2) / (2 * _S_ERROR * unit),
            step * surface_error / np.maximum(2 * _X_ERROR * surface, 1e-30),
        )

        s_before, slope_before, step_before = s, slope, step
        s = s + step * (1.5 * s_1 + 0.5 * s_2)
        x_1 *= 1.5 * step
        x_2 *= 0.5 * step
        x += x_1
        x += x_2
        np.maximum(x, least, out=x)
        step = step * np.clip(0.9 / np.sqrt(np.maximum(error, 1e-6)), 0.3, 2.5)

        if np.count_nonzero(climbing) < _KEEP * climbing.size:
            air.keep(climbing)
            x, uptake = x[:, climbing], uptake[:, climbing]
            unit, cooling = unit[climbing], cooling[climbing]
            cell = cell[climbing]
            s, slope_before, step = (
                value[climbing] for value in (s, slope_before, step)
            )
            s_before, step_before = s_before[climbing], step_before[climbing]
            climbing = np.ones(cell.size, dtype=bool)
            now, mid = _Growth(x.shape), _Growth(x.shape)
            work = np.empty((8, *x.shape), dtype=_REAL)
    else:
        peak[cell[climbing]] = s[climbing]  # haze after a very long climb
    return np.clip(peak, _S_MIN, _S_MAX)
