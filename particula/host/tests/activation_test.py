"""Tests for activation over many cells."""

from math import erf, log, sqrt

import numpy as np
import pytest
from particula.host import activate, activation
from particula.host.activation import (
    GAS_CONSTANT_VAPOR,
    SURFACE_TENSION,
    WATER_DENSITY,
)
from particula.particles import get_kappa_kohler_critical_dry_diameter

EDGES = np.geomspace(5e-9, 1e-6, 25)


def _lognormal(edges, *modes):
    """Return number per m³ in each bin for (radius, spread, per cm³) modes."""
    total = np.zeros(edges.size - 1)
    for radius, spread, per_cm3 in modes:
        below = [
            0.5 * (1 + erf(log(edge / radius) / (sqrt(2) * log(spread))))
            for edge in edges
        ]
        total += per_cm3 * 1e6 * np.diff(below)
    return total


RF02 = _lognormal(EDGES, (11e-9, 1.2, 125), (60e-9, 1.7, 65))


def _cells(count):
    """Return number, temperature, pressure, density and updraft by cell."""
    rng = np.random.default_rng(7)
    temperature = rng.uniform(255.0, 300.0, count)
    pressure = rng.uniform(6e4, 1e5, count)
    number = RF02[:, None] * rng.uniform(0.1, 10.0, count)
    density = pressure / (287.0 * temperature)
    return number, temperature, pressure, density, rng.uniform(0.05, 1, count)


def _pyrcel_constants(monkeypatch):
    """Use the constants of pyrcel, whose latent heat is 10% low at 10 C."""
    monkeypatch.setattr(activation, "GRAVITY", 9.81)
    monkeypatch.setattr(activation, "GAS_CONSTANT_AIR", 287.68)
    monkeypatch.setattr(activation, "GAS_CONSTANT_VAPOR", 461.89)
    monkeypatch.setattr(activation, "WATER_DENSITY", 1000.0)
    monkeypatch.setattr(activation, "HEAT_CAPACITY_AIR", 1004.0)
    monkeypatch.setattr(
        activation, "_latent_heat", lambda t: np.full_like(t, 2.25e6)
    )


POLLUTED = ((50e-9, 1.8, 1000),)
MARINE = ((11e-9, 1.2, 125), (60e-9, 1.7, 65))
CLEAN = ((11e-9, 1.2, 25), (60e-9, 1.7, 13))


# Peaks in percent from pyrcel 2.0.0, run at 283.15 K and 950 hPa with 60 bins
# per mode and kappa 0.61, starting at 98% relative humidity.
@pytest.mark.parametrize(
    ("modes", "updraft", "accommodation", "expected"),
    [
        (MARINE, 0.2, 1.0, 0.275),
        (MARINE, 0.6, 1.0, 0.4999),
        (MARINE, 0.6, 0.1, 0.5854),
        (CLEAN, 0.05, 1.0, 0.2226),
        (CLEAN, 0.6, 1.0, 0.9623),
        (POLLUTED, 0.05, 1.0, 0.07171),
        (POLLUTED, 0.6, 1.0, 0.2220),
        (POLLUTED, 0.6, 0.1, 0.2737),
    ],
)
def test_peak_matches_a_full_parcel_model(
    monkeypatch, modes, updraft, accommodation, expected
):
    """With equal constants the short climb is within 5% of pyrcel."""
    _pyrcel_constants(monkeypatch)
    number = _lognormal(EDGES, *modes)
    _, peak = activate(
        number, EDGES, 0.61, 283.15, 95e3, 1.0, updraft, accommodation
    )
    assert 100 * peak == pytest.approx(expected, rel=0.05)


def test_shorter_steps_change_little(monkeypatch):
    """The step length is short enough over a wide range of cells."""
    number, t, p, rho, w = _cells(40)
    _, usual = activate(number, EDGES, 0.61, t, p, rho, w)
    monkeypatch.setattr(activation, "_S_ERROR", 2e-4)
    monkeypatch.setattr(activation, "_X_ERROR", 5e-4)
    monkeypatch.setattr(activation, "_FARTHEST", 0.05)
    monkeypatch.setattr(activation, "_MOST_STEPS", 4000)
    _, fine = activate(number, EDGES, 0.61, t, p, rho, w)
    np.testing.assert_allclose(usual, fine, rtol=0.03)
    assert np.median(np.abs(usual / fine - 1)) < 0.01


def test_result_does_not_depend_on_when_finished_cells_are_dropped(
    monkeypatch,
):
    """Block size and the clearing of the work arrays change no bits."""
    number, t, p, rho, w = _cells(50)
    _, usual = activate(number, EDGES, 0.61, t, p, rho, w)
    for block, keep in ((7, 1.0), (50, 0.0)):
        monkeypatch.setattr(activation, "_BLOCK", block)
        monkeypatch.setattr(activation, "_KEEP", keep)
        _, other = activate(number, EDGES, 0.61, t, p, rho, w)
        np.testing.assert_array_equal(other, usual)


def test_thick_haze_still_gives_an_answer():
    """Dense coarse particles in weak updrafts hold the peak near zero."""
    number = _lognormal(EDGES, (2e-7, 1.6, 5000))
    with np.errstate(all="raise", under="ignore"):
        fraction, peak = activate(number, EDGES, 0.61, 255.0, 7e4, 1.0, 0.01)
    assert 1e-6 <= peak < 1e-4
    assert fraction[:12].sum() == 0


def test_peak_grows_with_updraft_and_falls_with_number():
    """Faster cooling raises the peak, and more particles lower it."""
    updraft = np.array([0.05, 0.1, 0.3, 1.0, 3.0])
    number = np.repeat(RF02[:, None], 5, axis=1)
    _, peak = activate(number, EDGES, 0.61, 283.0, 9e4, 1.0, updraft)
    assert np.all(np.diff(peak) > 0)
    scaled = RF02[:, None] * updraft
    _, peak = activate(scaled, EDGES, 0.61, 283.0, 9e4, 1.0, 0.3)
    assert np.all(np.diff(peak) < 0)


def test_cutoff_is_the_critical_diameter():
    """The dry size cutoff at the peak agrees with particula's own."""
    fraction, peak = activate(RF02, EDGES, 0.61, 283.0, 9e4, 1.0, 0.3)
    partial = int(np.flatnonzero((fraction > 0) & (fraction < 1))[0])
    cutoff = (
        EDGES[partial + 1]
        * (EDGES[partial] / EDGES[partial + 1]) ** (fraction[partial])
    )
    kelvin = 4 * SURFACE_TENSION / (GAS_CONSTANT_VAPOR * WATER_DENSITY * 283.0)
    expected = get_kappa_kohler_critical_dry_diameter(
        0.61, 1 + float(peak), kelvin
    )
    assert 2 * cutoff == pytest.approx(expected, rel=2e-3)


def test_kappa_may_differ_between_bins():
    """Bins that take up less water need a higher supersaturation."""
    kappa = np.full(24, 0.61)
    all_salt, _ = activate(RF02, EDGES, kappa, 283.0, 9e4, 1.0, 0.3)
    kappa[14] = 0.001
    mixed, _ = activate(RF02, EDGES, kappa, 283.0, 9e4, 1.0, 0.3)
    assert all_salt[14] == 1
    assert mixed[14] == 0


def test_lower_accommodation_raises_the_peak():
    """Slower uptake lets the supersaturation climb further."""
    _, fast = activate(RF02, EDGES, 0.61, 283.0, 9e4, 1.0, 0.3)
    _, slow = activate(RF02, EDGES, 0.61, 283.0, 9e4, 1.0, 0.3, 0.1)
    assert slow > fast


def test_nothing_activates_without_an_updraft():
    """Still and sinking air return zeros and raise no warning."""
    number = np.repeat(RF02[:, None], 3, axis=1)
    fraction, peak = activate(
        number, EDGES, 0.61, 283.0, 9e4, 1.0, [0.0, -1.0, 0.3]
    )
    assert np.all(fraction[:, :2] == 0)
    assert np.all(peak[:2] == 0)
    assert peak[2] > 0


def test_clean_air_reaches_the_upper_limit():
    """Without particles the peak is the top of the range searched."""
    _, peak = activate(np.zeros(24), EDGES, 0.61, 283.0, 9e4, 1.0, 0.3)
    assert peak == pytest.approx(0.05, rel=1e-5)


def test_result_does_not_depend_on_how_cells_are_split_or_shaped():
    """Pieces and a column by level layout give the same bits."""
    number, t, p, rho, w = _cells(60)
    w[::4] = -0.1
    fraction, peak = activate(number, EDGES, 0.61, t, p, rho, w)
    for part in (slice(0, 1), slice(1, 8), slice(8, None)):
        some, some_peak = activate(
            number[:, part], EDGES, 0.61, t[part], p[part], rho[part], w[part]
        )
        np.testing.assert_array_equal(some, fraction[:, part])
        np.testing.assert_array_equal(some_peak, peak[part])
    grid = (12, 5)
    shaped, shaped_peak = activate(
        number.reshape(24, *grid),
        EDGES,
        0.61,
        *(value.reshape(grid) for value in (t, p, rho, w)),
    )
    np.testing.assert_array_equal(shaped.reshape(24, 60), fraction)
    np.testing.assert_array_equal(shaped_peak.ravel(), peak)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"number": -RF02}, "number must be nonnegative"),
        ({"number": RF02[1:]}, "24 bins"),
        ({"edges": EDGES[::-1]}, "edges must be increasing"),
        ({"kappa": 0.0}, "kappa must be positive"),
        ({"updraft": np.nan}, "updraft must be finite"),
        ({"accommodation": 0.0}, "accommodation"),
    ],
)
def test_rejects_bad_input(change, message):
    """Bad values and shapes raise an error that names the input."""
    inputs = {
        "number": RF02,
        "edges": EDGES,
        "kappa": 0.61,
        "temperature": 283.0,
        "pressure": 9e4,
        "air_density": 1.0,
        "updraft": 0.3,
    }
    with pytest.raises(ValueError, match=message):
        activate(**(inputs | change))
