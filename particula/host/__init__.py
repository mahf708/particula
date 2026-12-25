"""Array functions for calling Particula from inside another model.

A host model holds its state as arrays over many grid cells. These functions
take those arrays and return arrays, with no Particula objects to build. They
use NumPy alone, so the folder can also be copied out of this package.

Prototype: names and signatures may change.
"""

from .activation import activate
from .coagulation import brownian_kernel, coagulate

__all__ = ["activate", "brownian_kernel", "coagulate"]
