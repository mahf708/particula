"""Terminal velocity of water drops in still air from cloud to rain sizes.

Beard (1976) divides drops into three ranges of diameter D. Up to 19 µm
the drop follows Stokes' law with a slip correction. Up to 1.07 mm the
Reynolds number is a polynomial in the logarithm of the Davies number.
Larger drops deform, and the fit uses the Bond and physical property
numbers. Each fit has its own small error, so the speed steps by less
than 1% at the boundaries between ranges.

References:
    - Beard, K. V. (1976). Terminal velocity and shape of cloud and
      precipitation drops aloft. Journal of the Atmospheric Sciences,
      33(5), 851-864.
      https://doi.org/10.1175/1520-0469(1976)033<0851:TVASOC>2.0.CO;2
    - The equations and coefficients are reprinted in the supplement,
      Eqs. S5-S19, of https://doi.org/10.5194/acp-2022-409.
"""

import numpy as np
from numpy.polynomial.polynomial import polyval
from numpy.typing import NDArray

from particula.gas.properties.dynamic_viscosity import _unobserved_viscosity
from particula.gas.properties.mean_free_path import _unobserved_path
from particula.particles.properties.settling_velocity import (
    get_particle_settling_velocity,
)
from particula.particles.properties.slip_correction_module import (
    get_cunningham_slip_correction,
)
from particula.util.constants import (
    GAS_CONSTANT,
    MOLECULAR_WEIGHT_AIR,
    STANDARD_GRAVITY,
)
from particula.util.validate_inputs import validate_inputs

STOKES_RADIUS = 9.5e-6  # m, half of 19 µm
SPHERE_RADIUS = 5.35e-4  # m, half of 1.07 mm
LARGEST_RADIUS = 3.5e-3  # m, half of 7 mm
_DAVIES = (
    -0.318657e1,
    0.992696,
    -0.153193e-2,
    -0.987059e-3,
    -0.578878e-3,
    0.855176e-4,
    -0.327815e-5,
)
_BOND = (
    -0.500015e1,
    0.523778e1,
    -0.204914e1,
    0.475294,
    -0.542819e-1,
    0.238449e-2,
)


def _water_surface_tension(temperature: float) -> float:
    """Return the tension of pure water [N/m], extrapolated below 0 °C.

    This is the international correlation of Vargaftik et al. (1983),
    https://doi.org/10.1063/1.555688.
    """
    reduced = 1 - temperature / 647.15
    return 0.2358 * reduced**1.256 * (1 - 0.625 * reduced)


@validate_inputs(
    {
        "drop_radius": "positive",
        "temperature": "positive",
        "pressure": "positive",
        "drop_density": "positive",
    }
)
def get_drop_terminal_velocity_beard1976(
    drop_radius: float | NDArray[np.float64],
    temperature: float,
    pressure: float,
    drop_density: float | NDArray[np.float64] = 1000.0,
) -> NDArray[np.float64]:
    """Calculate the terminal velocity of water drops in still dry air.

    Args:
        drop_radius: Radius of a sphere with the volume of the drop [m].
        temperature: Air temperature [K].
        pressure: Air pressure [Pa].
        drop_density: Density of the drop [kg/m³], broadcast against the
            radius. The fits above 9.5 µm were made for water, and require
            900 to 1200 kg/m³ here.

    Returns:
        Terminal velocity [m/s] with the broadcast shape of the radius and
        density.

    Raises:
        ValueError: A drop is wider than 7 mm, or one larger than 9.5 µm in
            radius has a density unlike that of water.

    Examples:
        ```py title="Drizzle drop of 100 µm radius"
        from particula.particles.properties.drop_terminal_velocity import (
            get_drop_terminal_velocity_beard1976,
        )
        get_drop_terminal_velocity_beard1976(100e-6, 293.15, 101325.0)
        # about 0.71 m/s
        ```

    References:
        - Beard (1976), see the module docstring.
    """
    radius, density = np.broadcast_arrays(
        np.asarray(drop_radius, dtype=np.float64),
        np.asarray(drop_density, dtype=np.float64),
    )
    if np.any(radius > LARGEST_RADIUS):
        raise ValueError(
            "drop wider than 7 mm, outside the fits of Beard (1976)"
        )
    large = radius > STOKES_RADIUS
    if np.any(large & ((density < 900) | (density > 1200))):
        raise ValueError(
            "drops above 9.5 µm in radius need a density of 900 to 1200 kg/m³"
        )
    viscosity = _unobserved_viscosity(temperature=temperature)
    path = _unobserved_path(
        temperature=temperature, pressure=pressure, dynamic_viscosity=viscosity
    )
    air_density = pressure * MOLECULAR_WEIGHT_AIR / (GAS_CONSTANT * temperature)
    slip = np.asarray(get_cunningham_slip_correction(path / radius))
    velocity = np.array(
        get_particle_settling_velocity(
            particle_radius=radius,
            particle_density=density,
            slip_correction_factor=slip,
            dynamic_viscosity=viscosity,
            fluid_density=air_density,
        )
    )
    weight = 4 * (density - air_density) * STANDARD_GRAVITY / 3
    diameter = 2 * radius

    middle = large & (radius <= SPHERE_RADIUS)
    davies = np.log(
        weight[middle] * air_density * diameter[middle] ** 3 / viscosity**2
    )
    velocity[middle] = (
        viscosity
        * slip[middle]
        * np.exp(polyval(davies, _DAVIES))
        / (air_density * diameter[middle])
    )

    rain = radius > SPHERE_RADIUS
    tension = _water_surface_tension(temperature)
    # Sixth root of σ³ρ²/(μ⁴ g Δρ), with weight = 4 g Δρ / 3.
    root = (
        tension**3 * air_density**2 / (viscosity**4 * weight[rain] * 0.75)
    ) ** (1 / 6)
    bond = weight[rain] * diameter[rain] ** 2 / tension
    velocity[rain] = (
        viscosity
        * root
        * np.exp(polyval(np.log(bond * root), _BOND))
        / (air_density * diameter[rain])
    )
    return velocity
