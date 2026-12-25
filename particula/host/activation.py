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
# peak, and each step cools it by that estimate over _STEPS. Steps lengthen
# by _HURRY each time while haze holds the parcel below saturation, and by
# _STRETCH each time once _EVEN_STEPS have passed.
_LEAD = 3.0
_STEPS = 20
_HURRY = 1.2
_EVEN_STEPS = 150
_STRETCH = 1.05
_MOST_STEPS = 300

# Cells per pass. Keeps the work arrays in cache and bounds their memory.
_BLOCK = 1024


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
            n[:, block] * rho[block], dry_cubed, k, air, w[block]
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
        self._resistance = by_vapor + by_heat
        self._slip = by_vapor * vapor_length + by_heat * heat_length

    def keep(self, cells: NDArray[np.bool_]) -> None:
        """Drop the cells that are False."""
        for name, value in vars(self).items():
            setattr(self, name, value[cells])

    def growth(self, r: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return G [m²/s] in r dr/dt = G (s - s_equilibrium)."""
        return r / (self._resistance * r + self._slip)


def _sum_bins(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Sum over bins in a fixed order, whatever the number of cells."""
    total = np.zeros(values.shape[1])
    for one_bin in values:
        total += one_bin
    return total


def _estimate(
    number: NDArray[np.float64],
    dry_cubed: NDArray[np.float64],
    kappa: NDArray[np.float64],
    air: _Air,
    w: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return the peak to within some tens of percent, by bisection.

    Droplet sizes come from Twomey's lower bound for the time integral of
    supersaturation, starting from equilibrium at 100% humidity. This sets the
    time scale of the parcel and has little effect on its result.
    """
    critical_sq = 4 * air.kelvin**3 / (27 * kappa * dry_cubed)
    start_sq = kappa * dry_cubed / air.kelvin
    growth = air.growth(np.full((1, w.size), 1e-6))[0]
    gain = growth / (air.cooling * w)
    demand = 1 / (4 * np.pi * WATER_DENSITY * air.depletion * gain)
    low = np.full(w.shape, np.log(1e-5))
    high = np.full(w.shape, np.log(_S_MAX))
    for _ in range(8):
        middle = 0.5 * (low + high)
        s = np.exp(middle)
        excess = s * s - critical_sq
        radius = np.sqrt(start_sq + gain * np.maximum(excess, 0.0))
        short = s * _sum_bins(number * (excess > 0) * radius) < demand
        low = np.where(short, middle, low)
        high = np.where(short, high, middle)
    return np.exp(0.5 * (low + high))


def _equilibrium(
    r: NDArray[np.float64],
    dry_cubed: NDArray[np.float64],
    kappa: NDArray[np.float64],
    kelvin: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return kappa-Koehler supersaturation at radius r and its slope [1/m].

    This is the form for dilute solutions, which holds near saturation.
    """
    water = r * r * r - dry_cubed
    solute = kappa * dry_cubed / water
    return kelvin / r - solute, 3 * r * r * solute / water - kelvin / (r * r)


def _rise(
    number: NDArray[np.float64],
    dry_cubed: NDArray[np.float64],
    kappa: NDArray[np.float64],
    air: _Air,
    w: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Lift a parcel in each cell and return its peak supersaturation.

    Steps are linearly implicit in supersaturation and in the radius of haze
    particles, which respond much faster than the parcel cools.
    """
    unit = _estimate(number, dry_cubed, kappa, air, w)
    pace = np.ones(w.size)  # length of a step relative to the usual one
    s = -_LEAD * unit

    # Bisect for the radius in equilibrium at the start. It lies between the
    # dry radius and the equilibrium radius at saturation.
    smallest = np.cbrt(dry_cubed) * (1 + 1e-6)
    low = np.broadcast_to(smallest, number.shape)
    high = np.maximum(np.sqrt(kappa * dry_cubed / air.kelvin), 2 * smallest)
    for _ in range(30):
        r = 0.5 * (low + high)
        dry = _equilibrium(r, dry_cubed, kappa, air.kelvin)[0] < s
        low, high = np.where(dry, r, low), np.where(dry, high, r)

    peak = np.zeros(w.size)
    best = s
    stretch = 1.0
    active = np.arange(w.size)
    for count in range(_MOST_STEPS):
        if count > _EVEN_STEPS:
            stretch *= _STRETCH
        supply = unit / _STEPS * pace * stretch  # supersaturation made
        step = supply / (air.cooling * w)  # seconds
        growth = air.growth(r)
        balance, slope = _equilibrium(r, dry_cubed, kappa, air.kelvin)
        # A stable particle nears equilibrium within the step
        growth /= 1 + step * growth * np.maximum(slope, 0.0) / r
        uptake = (
            (4 * np.pi * WATER_DENSITY * air.depletion * step)
            * number
            * r
            * growth
        )
        before = s
        s = (s + supply + _sum_bins(uptake * balance)) / (1 + _sum_bins(uptake))
        rise = (s - before) * _STEPS / unit
        pace = np.where((s < 0) & (rise < 0.5), pace * _HURRY, pace)
        pace = np.where(rise > 1, np.maximum(pace / _HURRY, 1), pace)
        best = np.maximum(best, s)
        # A fall this large is the far side of the peak and not rounding
        done = ((best > 0) & (best - s > 0.02 * unit)) | (s >= _S_MAX)
        r = np.sqrt(
            np.maximum(
                r * r + 2 * step * growth * (s - balance), smallest * smallest
            )
        )
        if done.any():
            peak[active[done]] = best[done]
            going = ~done
            active = active[going]
            if not active.size:
                break
            air.keep(going)
            number, r = number[:, going], r[:, going]
            s, best, unit = s[going], best[going], unit[going]
            pace, w = pace[going], w[going]
    else:
        peak[active] = best  # still haze after a very long climb
    return np.clip(peak, _S_MIN, _S_MAX)
