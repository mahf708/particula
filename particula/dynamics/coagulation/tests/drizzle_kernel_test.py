"""Check the gravitational collection kernel by hand and by symmetry."""

import numpy as np
import pytest
from particula.dynamics.coagulation.drizzle_kernel import (
    get_collision_efficiency_long1974 as efficiency,
)
from particula.dynamics.coagulation.drizzle_kernel import (
    get_drizzle_kernel_long1974 as kernel,
)


def test_efficiency_values():
    """Long (1974) in cm: 4.5e4 R² (1 - 3e-4/r), then the two limits."""
    assert efficiency(30e-6, 10e-6) == pytest.approx(
        4.5e4 * 30e-4**2 * (1 - 3e-4 / 10e-4)
    )
    assert efficiency(20e-6, 3e-6) == 1e-3
    assert efficiency(20e-6, 1e-6) == 1e-3
    assert efficiency(49.9e-6, 49.9e-6) == 1
    assert efficiency(50e-6, 1e-6) == 1


def test_efficiency_is_symmetric_and_monotone():
    """The pass bound relies on E never decreasing with either radius."""
    radius = np.geomspace(1e-7, 3e-3, 400)
    table = efficiency(radius[:, None], radius[None])
    np.testing.assert_array_equal(table, table.T)
    assert np.all(np.diff(table, axis=0) >= 0)


def test_kernel_value():
    """Swept area times speed difference, and none at equal speed."""
    expected = np.pi * (70e-6) ** 2 * 0.3
    assert kernel(60e-6, 10e-6, 0.31, 0.01) == pytest.approx(expected)
    assert kernel(10e-6, 60e-6, 0.01, 0.31) == pytest.approx(expected)
    assert kernel(60e-6, 60e-6, 0.3, 0.3) == 0
