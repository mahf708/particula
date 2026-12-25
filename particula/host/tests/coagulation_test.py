"""Tests for the many-cell Brownian kernel."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from particula.dynamics import get_brownian_kernel_via_system_state
from particula.host import brownian_kernel, coagulation
from particula.util import constants

RADIUS = np.geomspace(1e-9, 1e-5, 17)
MASS = 1770.0 * 4 / 3 * np.pi * RADIUS**3


def _cells(count):
    """Return temperatures and pressures from the surface to 20 hPa."""
    rng = np.random.default_rng(3)
    return rng.uniform(180.0, 320.0, count), rng.uniform(2e3, 1.05e5, count)


def test_matches_the_one_cell_kernel():
    """Every cell agrees with the existing kernel to rounding."""
    temperature, pressure = _cells(60)
    kernel = brownian_kernel(RADIUS, MASS, temperature, pressure)
    expected = np.stack(
        [
            get_brownian_kernel_via_system_state(RADIUS, MASS, t, p)
            for t, p in zip(
                temperature.tolist(), pressure.tolist(), strict=True
            )
        ],
        axis=-1,
    )
    np.testing.assert_allclose(kernel, expected, rtol=1e-11)


def test_sizes_may_differ_between_cells():
    """Radius and mass with a cell axis match one call per cell."""
    temperature, pressure = _cells(5)
    growth = np.linspace(1.0, 2.0, 5)
    radius = RADIUS[:, None] * growth
    mass = MASS[:, None] * growth**3
    kernel = brownian_kernel(radius, mass, temperature, pressure)
    for i in range(5):
        np.testing.assert_array_equal(
            kernel[..., i],
            brownian_kernel(
                radius[:, i], mass[:, i], temperature[i], pressure[i]
            ),
        )


def test_result_does_not_depend_on_how_cells_are_split():
    """One call and uneven pieces agree bit for bit, across blocks."""
    temperature, pressure = _cells(2 * coagulation._BLOCK + 7)
    whole = brownian_kernel(RADIUS, MASS, temperature, pressure)
    cuts = [0, 1, 4, 700, 1500, temperature.size]
    pieces = [
        brownian_kernel(RADIUS, MASS, temperature[a:b], pressure[a:b])
        for a, b in zip(cuts[:-1], cuts[1:], strict=True)
    ]
    np.testing.assert_array_equal(whole, np.concatenate(pieces, axis=-1))


def test_host_array_shapes():
    """Column by level input keeps its shape, and scalars give one matrix."""
    temperature, pressure = _cells(12)
    flat = brownian_kernel(RADIUS, MASS, temperature, pressure)
    grid = brownian_kernel(
        RADIUS, MASS, temperature.reshape(3, 4), pressure.reshape(3, 4)
    )
    assert grid.shape == (17, 17, 3, 4)
    np.testing.assert_array_equal(grid.reshape(flat.shape), flat)
    np.testing.assert_array_equal(grid, np.swapaxes(grid, 0, 1))
    assert brownian_kernel(RADIUS, MASS, 280.0, 9e4).shape == (17, 17)


def test_strided_read_only_input_is_not_changed():
    """A host may pass a read-only view with gaps between its values."""
    temperature, pressure = _cells(8)
    padded = np.full((8, 2), np.nan)
    padded[:, 0] = temperature
    view = padded[:, 0]
    view.flags.writeable = False
    np.testing.assert_array_equal(
        brownian_kernel(RADIUS, MASS, view, pressure),
        brownian_kernel(RADIUS, MASS, temperature, pressure),
    )


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, np.inf])
@pytest.mark.parametrize("position", range(4))
def test_rejects_values_that_are_not_positive_and_finite(bad, position):
    """One bad value in any input raises instead of spreading."""
    temperature, pressure = _cells(3)
    inputs = [RADIUS.copy(), MASS.copy(), temperature, pressure]
    inputs[position][1] = bad
    with pytest.raises(ValueError, match="positive and finite"):
        brownian_kernel(*inputs)


def test_rejects_shapes_that_do_not_fit():
    """Mismatched bins or cells raise a clear error."""
    temperature, pressure = _cells(3)
    with pytest.raises(ValueError, match="bins"):
        brownian_kernel(RADIUS, MASS[:-1], temperature, pressure)
    with pytest.raises(ValueError, match="radius must have shape"):
        brownian_kernel(np.ones((17, 2)), MASS, temperature, pressure)


def test_constants_equal_those_of_particula():
    """The copied constants stay equal to the package's own."""
    assert coagulation.BOLTZMANN == float(constants.BOLTZMANN_CONSTANT)
    assert coagulation.GAS_CONSTANT == float(constants.GAS_CONSTANT)
    assert coagulation.MOLAR_MASS_AIR == float(constants.MOLECULAR_WEIGHT_AIR)
    assert coagulation.REF_VISCOSITY == float(constants.REF_VISCOSITY_AIR_STP)
    assert coagulation.REF_TEMPERATURE == float(constants.REF_TEMPERATURE_STP)
    assert coagulation.SUTHERLAND == float(constants.SUTHERLAND_CONSTANT)


def test_file_runs_with_numpy_alone():
    """The module loads by path without importing Particula or SciPy."""
    code = (
        "import runpy, sys\n"
        "f = runpy.run_path(sys.argv[1])['brownian_kernel']\n"
        "f([1e-8, 1e-7], [1e-20, 1e-17], [280.0, 290.0], 9e4)\n"
        "assert not {'particula', 'scipy'} & set(sys.modules)\n"
    )
    path = str(Path(coagulation.__file__))
    subprocess.run(  # noqa: S603
        [sys.executable, "-c", code, path], check=True
    )
