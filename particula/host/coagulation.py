"""Coagulation of size bins over many grid cells at once.

``brownian_kernel`` gives the rate at which particles of two sizes meet, and
``coagulate`` advances the number in each bin with that or any other kernel.

The equations and constants of the kernel are those of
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


def coagulate(
    number: ArrayLike,
    mass: ArrayLike,
    kernel: ArrayLike,
    air_density: ArrayLike,
    time_step: float,
    substeps: int = 1,
) -> NDArray[np.float64]:
    """Return the number in each bin after particles collide for one step.

    A merged particle rarely has the mass of a bin, so it is shared between
    the two bins around it in the proportions that keep both number and mass
    (the fixed pivot of Kumar and Ramkrishna, 1996). A merged particle heavier
    than the last bin goes into that bin, which keeps mass but not number.

    The time step is semi-implicit, after Jacobson et al. (1994): bins are
    solved in order of size, and each one loses particles at its new number
    and its partners' old numbers. Total mass is kept to rounding and no bin
    turns negative, for any time step. The error is first order in
    time_step / substeps. It is small when few particles in a bin collide per
    substep, so raise substeps for long steps or crowded cells.

    Args:
        number: Particles in each bin [1/kg of air], shape (bin, *cells).
        mass: Particle mass of each bin [kg], shape (bin,), increasing.
        kernel: Coagulation kernel [m³/s], symmetric in the two bins, shape
            (bin, bin) or (bin, bin, *cells). Kernels of several processes
            may be added together.
        air_density: Air density [kg/m³], scalar or shape (*cells). Use 1 if
            number is per m³.
        time_step: Time to advance [s].
        substeps: Equal parts to divide the time step into, in every cell.

    Returns:
        New number [1/kg of air], shape (bin, *cells). The input is unchanged.

    Raises:
        ValueError: If an input is out of range, or if the shapes do not fit
            together.

    References:
        - Kumar and Ramkrishna (1996), Chem. Eng. Sci. 51, 1311-1332.
          https://doi.org/10.1016/0009-2509(96)88489-2
        - Jacobson et al. (1994), Atmos. Environ. 28, 1327-1338.
          https://doi.org/10.1016/1352-2310(94)90280-1
    """
    old = _nonnegative(number, "number")
    m = _positive(mass, "mass")
    k = _nonnegative(kernel, "kernel")
    if not 0 <= time_step < np.inf:
        raise ValueError("time_step must be nonnegative and finite")
    if substeps < 1:
        raise ValueError("substeps must be at least 1")
    if m.ndim != 1 or np.any(np.diff(m) <= 0):
        raise ValueError("mass must be one increasing value per bin")
    n = m.size
    if old.ndim == 0 or old.shape[0] != n:
        raise ValueError(f"number must have {n} bins first")
    cells = old.shape[1:]
    if k.shape not in ((n, n), (n, n, *cells)):
        raise ValueError(
            f"kernel must have shape {(n, n)} or {(n, n, *cells)}, "
            f"got {k.shape}"
        )
    density = np.broadcast_to(_positive(air_density, "air_density"), cells)

    old = old.reshape(n, -1)
    k = k.reshape(n, n, -1)
    exposure = density.ravel() * (time_step / substeps)  # kg s/m³
    table = _merge_table(m)
    new = np.empty_like(old)
    for start in range(0, old.shape[1], _BLOCK):
        block = slice(start, start + _BLOCK)
        k_block = k if k.shape[2] == 1 else k[:, :, block]
        rate = k_block * exposure[block]
        state = old[:, block]
        for _ in range(substeps):
            state = _collide(state, rate, table)
        new[:, block] = state
    return new.reshape((n, *cells))


# For bins i and j, the bin below the merged particle, the share of bin i's
# loss that stays in bin i, and the particles added to that bin and the next.
_Merge = tuple[int, float, float, float]


def _merge_table(m: NDArray[np.float64]) -> list[list[_Merge]]:
    """Tabulate where the mass of a bin i particle goes on meeting bin j."""
    last = m.size - 1
    table = []
    for i, first in enumerate(m):
        row = []
        for second in m:
            total = first + second
            low, share = last, 1.0
            if total < m[-1]:
                low = int(np.searchsorted(m, total, side="right")) - 1
                to_low = (m[low + 1] - total) / (m[low + 1] - m[low])
                share = to_low * m[low] / total
            to_low = share * first / m[low]
            to_high = (1 - share) * first / m[min(low + 1, last)]
            stays = share if low == i else 0.0
            row.append((low, float(stays), float(to_low), float(to_high)))
        table.append(row)
    return table


def _collide(
    number: NDArray[np.float64],
    rate: NDArray[np.float64],
    table: list[list[_Merge]],
) -> NDArray[np.float64]:
    """Advance a block of cells (bin, cell) by one substep.

    Rate is the kernel times air density times the substep. Mass only ever
    stays in its bin or moves to a heavier one, so one pass from light to
    heavy solves every bin.
    """
    new = number.copy()
    for i, row in enumerate(table):
        met = rate[i] * number  # collisions of one particle of bin i
        leaves = np.zeros(number.shape[1])
        for j, (_, stays, _, _) in enumerate(row):
            leaves += (1.0 - stays) * met[j]
        new[i] /= 1.0 + leaves  # bin i already holds its gains
        for j, (low, _, to_low, to_high) in enumerate(row):
            merged = new[i] * met[j]
            if low > i:
                new[low] += to_low * merged
            if to_high:
                new[low + 1] += to_high * merged
    return new


def _nonnegative(value: ArrayLike, name: str) -> NDArray[np.float64]:
    """Return a float64 array, rejecting negative and nonfinite values."""
    array = np.asarray(value, dtype=np.float64)
    if not np.all((array >= 0) & (array < np.inf)):
        raise ValueError(f"{name} must be nonnegative and finite")
    return array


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
