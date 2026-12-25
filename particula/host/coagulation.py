"""Brownian coagulation kernel over many grid cells at once.

The equations and constants are those of
``particula.dynamics.get_brownian_kernel_via_system_state``, which handles one
temperature and pressure per call. The tests hold the two together.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

# SI values, equal to those in particula.util.constants.
BOLTZMANN = 1.380649e-23  # J/K
GAS_CONSTANT = 8.31446261815324  # J/(mol K)
MOLAR_MASS_AIR = 0.0289644  # kg/mol
REF_VISCOSITY = 1.716e-5  # Pa s, at REF_TEMPERATURE
REF_TEMPERATURE = 273.15  # K
SUTHERLAND = 110.4  # K

# Cells per pass. Keeps the work arrays in cache and bounds their memory.
_BLOCK = 1024


def brownian_kernel(
    radius: ArrayLike,
    mass: ArrayLike,
    temperature: ArrayLike,
    pressure: ArrayLike,
) -> NDArray[np.float64]:
    """Return the Fuchs Brownian kernel for every pair of bins in every cell.

    Collision efficiency is one. Each cell's result depends only on that
    cell's inputs, so it does not change with how cells are split among calls.

    Args:
        radius: Particle radius [m], shape (bin,) when every cell has the
            same sizes, or (bin, *cells) when sizes vary, as with water uptake.
        mass: Particle mass [kg], shape (bin,) or (bin, *cells).
        temperature: Air temperature [K], scalar or shape (*cells).
        pressure: Air pressure [Pa], scalar or shape (*cells).

    Returns:
        Kernel [m³/s], shape (bin, bin, *cells), symmetric in the two bins.

    Raises:
        ValueError: If an input is not positive and finite, or if the shapes
            do not fit together.
    """
    r, m, t, p = (
        _positive(value, name)
        for value, name in (
            (radius, "radius"),
            (mass, "mass"),
            (temperature, "temperature"),
            (pressure, "pressure"),
        )
    )
    cells = np.broadcast_shapes(t.shape, p.shape)
    t = np.broadcast_to(t, cells).ravel()
    p = np.broadcast_to(p, cells).ravel()
    r = _per_cell(r, cells, "radius")
    m = _per_cell(m, cells, "mass")
    n = r.shape[0]
    if m.shape[0] != n:
        raise ValueError(f"radius has {n} bins but mass has {m.shape[0]}")

    kernel = np.empty((n, n, t.size))
    for start in range(0, t.size, _BLOCK):
        block = slice(start, start + _BLOCK)
        # A single column stands for all cells and is broadcast as it is.
        r_block = r if r.shape[1] == 1 else r[:, block]
        m_block = m if m.shape[1] == 1 else m[:, block]
        _fill(kernel[:, :, block], r_block, m_block, t[block], p[block])
    return kernel.reshape((n, n, *cells))


def _positive(value: ArrayLike, name: str) -> NDArray[np.float64]:
    """Return a float64 array, rejecting nonpositive and nonfinite values."""
    array = np.asarray(value, dtype=np.float64)
    if not np.all((array > 0) & (array < np.inf)):
        raise ValueError(f"{name} must be positive and finite")
    return array


def _per_cell(
    array: NDArray[np.float64], cells: tuple[int, ...], name: str
) -> NDArray[np.float64]:
    """Return bin values as (bin, cell), or (bin, 1) when cells share them."""
    if array.ndim == 1:
        return array[:, None]
    if array.shape[1:] != cells:
        raise ValueError(
            f"{name} must have shape (bin,) or (bin, *cells) with cells "
            f"{cells}, got {array.shape}"
        )
    return array.reshape(array.shape[0], -1)


def _fill(
    out: NDArray[np.float64],
    r: NDArray[np.float64],
    m: NDArray[np.float64],
    t: NDArray[np.float64],
    p: NDArray[np.float64],
) -> None:
    """Write the kernel of one block of cells into out (bin, bin, cell)."""
    # Air: Sutherland viscosity and molecular mean free path
    ratio = t / REF_TEMPERATURE
    viscosity = (
        REF_VISCOSITY
        * ratio
        * np.sqrt(ratio)
        * (REF_TEMPERATURE + SUTHERLAND)
        / (t + SUTHERLAND)
    )
    air_path = (2 * viscosity / p) / np.sqrt(
        8 * MOLAR_MASS_AIR / (np.pi * GAS_CONSTANT * t)
    )

    # Each bin: diffusivity, thermal speed and Fuchs collection length
    knudsen = air_path / r
    slip = 1 + knudsen * (1.257 + 0.4 * np.exp(-1.1 / knudsen))
    diffusivity = BOLTZMANN * t * slip / (6 * np.pi * viscosity * r)
    speed_sq = 8 * BOLTZMANN * t / (np.pi * m)
    path = 8 * diffusivity / (np.pi * np.sqrt(speed_sq))
    reach = 2 * r + path
    chord_sq = 4 * r * r + path * path
    g = (reach * reach * reach - chord_sq * np.sqrt(chord_sq)) / (
        6 * r * path
    ) - 2 * r
    g_sq = g * g

    # Each pair, using symmetry
    for i in range(r.shape[0]):
        contact = r[i] + r[i:]
        d = diffusivity[i] + diffusivity[i:]
        pair = (4 * np.pi * d * contact) / (
            contact / (contact + np.sqrt(g_sq[i] + g_sq[i:]))
            + 4 * d / (contact * np.sqrt(speed_sq[i] + speed_sq[i:]))
        )
        out[i, i:] = pair
        out[i:, i] = pair
