"""Gravitational collection of cloud droplets by drizzle drops.

A falling drop overtakes slower ones in its path. The kernel is

- K = π (r₁ + r₂)² |v₁ − v₂| E

with radii r [m], terminal velocities v [m/s] and collision efficiency E.
Long (1974) approximates E for a larger drop of radius R and a smaller
one of radius r:

- E = 4.5 × 10⁸ m⁻² R² (1 − 3 µm / r), for R < 50 µm
- E = 1, for R ≥ 50 µm

Below 50 µm, E is at least 0.001. Dunnavan (2026, Eq. 19) states the fit,
this floor and the switch to 1, citing Long (1974) and Simmel et al.
(2002). Wang et al. (2007) describe the same switch at 50 µm. Dunnavan
labels the two drops the other way round. Here the squared radius is that
of the larger drop, as in the dissertation listed below. The fit alone
would reach 1.06 just below 50 µm. This module also caps it at 1.
Every merging is assumed to last. The kernel omits turbulence, breakup
and Brownian motion, and vanishes for two drops falling at one speed.

References:
    - Long, A. B. (1974). Solutions to the droplet collection equation for
      polynomial kernels. Journal of the Atmospheric Sciences, 31(4),
      1040-1052.
      https://doi.org/10.1175/1520-0469(1974)031<1040:STTDCE>2.0.CO;2
    - Dunnavan, E. L. (2026). BinMod1D v1.0.10. Geoscientific Model
      Development, 19(15), 7503-7523.
      https://doi.org/10.5194/gmd-19-7503-2026
    - Wang, L.-P., Xue, Y., & Grabowski, W. W. (2007). A bin integral
      method for solving the kinetic collection equation. Journal of
      Computational Physics, 226(1), 59-88.
      https://doi.org/10.1016/j.jcp.2007.03.029
    - Dissertation, University of Reading, Eq. 1.19:
      https://www.reading.ac.uk/maths-and-stats/-/media/project/uor-main/schools-departments/maths/documents/peter-barnet.pdf
"""

import numpy as np
from numpy.typing import NDArray

_UNIT_RADIUS = 50e-6  # m


def get_collision_efficiency_long1974(
    radius1: float | NDArray[np.float64],
    radius2: float | NDArray[np.float64],
) -> NDArray[np.float64]:
    """Calculate the collision efficiency of two falling drops.

    The result is symmetric and never decreases with either radius.

    Args:
        radius1: Radii of the first drops [m], positive.
        radius2: Radii of the second drops [m], broadcast against the first.

    Returns:
        Collision efficiency between 0.001 and 1 [dimensionless].

    References:
        - Long (1974) with the limits given by Dunnavan (2026), see the
          module docstring.
    """
    large = np.maximum(radius1, radius2)
    small = np.minimum(radius1, radius2)
    fit = 4.5e8 * large**2 * (1 - 3e-6 / small)
    return np.where(large < _UNIT_RADIUS, np.clip(fit, 1e-3, 1.0), 1.0)


def get_drizzle_kernel_long1974(
    radius1: float | NDArray[np.float64],
    radius2: float | NDArray[np.float64],
    velocity1: float | NDArray[np.float64],
    velocity2: float | NDArray[np.float64],
) -> NDArray[np.float64]:
    """Calculate the gravitational collection kernel for pairs of drops.

    Args:
        radius1: Radii of the first drops [m], positive.
        radius2: Radii of the second drops [m].
        velocity1: Terminal velocities of the first drops [m/s].
        velocity2: Terminal velocities of the second drops [m/s].

    Returns:
        Kernel for each broadcast pair [m³/s].

    Examples:
        ```py title="One drizzle drop and one cloud droplet"
        import numpy as np
        from particula.dynamics.coagulation.drizzle_kernel import (
            get_drizzle_kernel_long1974,
        )
        from particula.particles.properties.drop_terminal_velocity import (
            get_drop_terminal_velocity_beard1976,
        )
        radius = np.array([60e-6, 10e-6])
        speed = get_drop_terminal_velocity_beard1976(
            radius, 283.15, 90000.0
        )
        get_drizzle_kernel_long1974(*radius, *speed)  # m³/s
        ```
    """
    area = np.pi * np.square(np.add(radius1, radius2))
    speed = np.abs(np.subtract(velocity1, velocity2))
    return area * speed * get_collision_efficiency_long1974(radius1, radius2)
