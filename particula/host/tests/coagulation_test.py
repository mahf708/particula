"""Tests for coagulation over many cells."""

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from particula.dynamics import get_brownian_kernel_via_system_state
from particula.host import brownian_kernel, coagulate, coagulation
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


def test_folder_runs_with_numpy_alone(tmp_path):
    """A copy of the folder works without importing Particula or SciPy."""
    shutil.copytree(Path(coagulation.__file__).parent, tmp_path / "copied")
    code = (
        "import sys\n"
        "from copied import brownian_kernel\n"
        "brownian_kernel([1e-8, 1e-7], [1e-20, 1e-17], [280.0, 290.0], 9e4)\n"
        "assert not {'particula', 'scipy'} & set(sys.modules)\n"
    )
    subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], check=True, cwd=tmp_path
    )


def _population(count):
    """Return bin masses, number per kg, kernel and density in each cell."""
    radius = np.geomspace(5e-9, 1e-6, 16)
    mass = 1770.0 * 4 / 3 * np.pi * radius**3
    temperature, pressure = _cells(count)
    number = 1e9 * np.random.default_rng(5).random((16, count))
    kernel = brownian_kernel(radius, mass, temperature, pressure)
    return mass, number, kernel, pressure / (287.0 * temperature)


@pytest.mark.parametrize("time_step", [1.0, 100.0, 1e5, 1e7])
def test_step_keeps_mass_and_stays_nonnegative(time_step):
    """Mass holds to rounding for any time step, and number only falls."""
    mass, number, kernel, density = _population(40)
    after = coagulate(number, mass, kernel, density, time_step)
    np.testing.assert_allclose(mass @ after, mass @ number, rtol=1e-11)
    assert np.all(after >= 0)
    assert np.all(after.sum(axis=0) < number.sum(axis=0))


def test_constant_kernel_converges_to_the_exact_number():
    """Total number approaches 1 / (1 + K N t / 2) at first order."""
    mass = np.geomspace(1e-20, 1e-16, 30)
    number = np.zeros(30)
    number[0] = 1e9
    constant, density = 1e-14, 1.2
    halving_time = 2 / (constant * density * number.sum())
    kernel = np.full((30, 30), constant)
    errors = []
    for substeps in (25, 50, 100):
        after = coagulate(number, mass, kernel, density, halving_time, substeps)
        errors.append(abs(after.sum() / number.sum() - 0.5))
    assert errors[-1] < 5e-3
    np.testing.assert_allclose(
        np.divide(errors[:-1], errors[1:]), 2.0, rtol=0.05
    )


def test_substeps_equal_repeated_calls():
    """Substeps inside one call are the same as shorter calls."""
    mass, number, kernel, density = _population(6)
    once = coagulate(number, mass, kernel, density, 4000.0, substeps=4)
    for _ in range(4):
        number = coagulate(number, mass, kernel, density, 1000.0)
    np.testing.assert_array_equal(once, number)


def test_short_step_removes_one_particle_per_collision():
    """Total loss equals half the sum of the kernel over all pairs."""
    radius = np.geomspace(5e-9, 1e-6, 80)
    mass = 1770.0 * 4 / 3 * np.pi * radius**3
    number = 1e9 * np.exp(-0.5 * (np.log(radius / 5e-8) / 0.5) ** 2)
    kernel = get_brownian_kernel_via_system_state(radius, mass, 280.0, 9e4)
    after = coagulate(number, mass, kernel, 1.0, 1e-3)
    # One particle disappears in each collision.
    expected = -0.5 * number @ kernel @ number * 1e-3
    assert after.sum() - number.sum() == pytest.approx(expected, rel=1e-3)


def test_step_does_not_depend_on_how_cells_are_split():
    """One call and uneven pieces give the same bits."""
    mass, number, kernel, density = _population(coagulation._BLOCK + 5)
    whole = coagulate(number, mass, kernel, density, 1e3)
    for part in (slice(0, 3), slice(3, 900), slice(900, None)):
        np.testing.assert_array_equal(
            whole[:, part],
            coagulate(
                number[:, part],
                mass,
                kernel[..., part],
                density[part],
                1e3,
            ),
        )


def test_step_keeps_the_host_shape_and_input():
    """Column by level arrays come back in shape, with the input unchanged."""
    mass, number, kernel, density = _population(12)
    before = number.copy()
    flat = coagulate(number, mass, kernel, density, 100.0)
    grid = coagulate(
        number.reshape(16, 3, 4),
        mass,
        kernel.reshape(16, 16, 3, 4),
        density.reshape(3, 4),
        100.0,
    )
    np.testing.assert_array_equal(grid.reshape(16, 12), flat)
    np.testing.assert_array_equal(number, before)
    np.testing.assert_array_equal(
        coagulate(number, mass, kernel, density, 0.0), before
    )


def test_empty_cells_stay_empty():
    """A cell without particles is left alone and raises no warning."""
    mass, number, kernel, density = _population(4)
    number[:, 1] = 0.0
    after = coagulate(number, mass, kernel, density, 1e4)
    assert np.all(after[:, 1] == 0)
    assert np.all(np.isfinite(after))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"number": -np.ones((16, 3))}, "number must be nonnegative"),
        ({"mass": np.ones(16)}, "increasing"),
        ({"kernel": np.ones((16, 16, 2))}, "kernel must have shape"),
        ({"number": np.ones((15, 3))}, "16 bins"),
        ({"time_step": np.nan}, "time_step"),
        ({"substeps": 0}, "substeps"),
        ({"air_density": 0.0}, "air_density"),
    ],
)
def test_step_rejects_bad_input(change, message):
    """Bad values and shapes raise an error that names the input."""
    mass, number, kernel, density = _population(3)
    inputs = {
        "number": number,
        "mass": mass,
        "kernel": kernel,
        "air_density": density,
        "time_step": 10.0,
    }
    with pytest.raises(ValueError, match=message):
        coagulate(**(inputs | change))
