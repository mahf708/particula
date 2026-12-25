"""Input checks shared by the host functions."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def nonnegative(value: ArrayLike, name: str) -> NDArray[np.float64]:
    """Return a float64 array, rejecting negative and nonfinite values."""
    array = np.asarray(value, dtype=np.float64)
    if not np.all((array >= 0) & (array < np.inf)):
        raise ValueError(f"{name} must be nonnegative and finite")
    return array


def positive(value: ArrayLike, name: str) -> NDArray[np.float64]:
    """Return a float64 array, rejecting nonpositive and nonfinite values."""
    array = np.asarray(value, dtype=np.float64)
    if not np.all((array > 0) & (array < np.inf)):
        raise ValueError(f"{name} must be positive and finite")
    return array
