"""Shared numpy array type aliases used across the package."""

from __future__ import annotations

from typing import Any, TypeAlias

import numpy as np
import numpy.typing as npt

FloatArray: TypeAlias = npt.NDArray[np.floating[Any]]
IntArray: TypeAlias = npt.NDArray[np.int_]
LabelArray: TypeAlias = npt.NDArray[np.int_]
