"""Check water drop fall speeds against measurements and limits."""

import numpy as np
import pytest
from particula.particles.properties.drop_terminal_velocity import (
    LARGEST_RADIUS,
    SPHERE_RADIUS,
    STOKES_RADIUS,
    get_drop_terminal_velocity_beard1976,
)
from particula.particles.properties.settling_velocity import (
    get_particle_settling_velocity_via_system_state,
)

AIR = dict(temperature=293.15, pressure=101325.0)


def test_measured_speeds():
    """Gunn and Kinzer (1949), diameters 0.1 to 5 mm at 20 °C, 1013 hPa."""
    diameter = np.array([0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0]) * 1e-3
    measured = [0.27, 0.72, 2.06, 4.03, 6.49, 8.06, 9.09]
    speed = get_drop_terminal_velocity_beard1976(diameter / 2, **AIR)
    np.testing.assert_allclose(speed[1:], measured[1:], rtol=0.04)
    np.testing.assert_allclose(speed[0], measured[0], rtol=0.08)


def test_small_drops_follow_stokes():
    """Up to 9.5 µm only the buoyancy of air separates the two formulas."""
    radius = np.geomspace(1e-7, STOKES_RADIUS, 20)
    speed = get_drop_terminal_velocity_beard1976(radius, **AIR)
    stokes = get_particle_settling_velocity_via_system_state(
        radius, 1000.0, **AIR
    )
    np.testing.assert_allclose(speed / stokes, 1 - 1.204e-3, rtol=1e-5)


@pytest.mark.parametrize("edge", [STOKES_RADIUS, SPHERE_RADIUS])
@pytest.mark.parametrize("state", [(293.15, 101325.0), (273.15, 70000.0)])
def test_ranges_join(edge, state):
    """The three fits meet to within 1%."""
    below, above = get_drop_terminal_velocity_beard1976(
        np.array([edge, edge * (1 + 1e-9)]), *state
    )
    assert above == pytest.approx(below, rel=0.01)


def test_thin_air_speeds_rain():
    """Lower pressure leaves cloud droplets alone but speeds up rain."""
    radius = np.array([5e-6, 1e-3])
    low = get_drop_terminal_velocity_beard1976(radius, 293.15, 70000.0)
    high = get_drop_terminal_velocity_beard1976(radius, 293.15, 101325.0)
    assert low[0] == pytest.approx(high[0], rel=0.01)
    assert 1.1 < low[1] / high[1] < 1.25


def test_domain():
    """Reject drops outside the fits, but accept small dense aerosol."""
    with pytest.raises(ValueError, match="7 mm"):
        get_drop_terminal_velocity_beard1976(LARGEST_RADIUS * 1.01, **AIR)
    with pytest.raises(ValueError, match="density"):
        get_drop_terminal_velocity_beard1976(2e-5, **AIR, drop_density=1800.0)
    get_drop_terminal_velocity_beard1976(1e-7, **AIR, drop_density=1800.0)
