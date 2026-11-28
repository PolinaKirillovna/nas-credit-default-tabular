"""Statistical helpers: mean and Student-t confidence intervals."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from nas_credit.arrays import FloatArray


def confidence_interval(
    values: FloatArray | list[float] | pd.Series[float], confidence: float = 0.95
) -> tuple[float, float]:
    """Return (mean, half-width) of a two-sided t-interval.

    With n <= 30 seeds the t-interval is the appropriate choice; the half-width
    is t_{1-alpha/2, n-1} * s / sqrt(n). For n == 1 the half-width is 0.
    """
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        raise ValueError("Need at least one value")
    mean = float(arr.mean())
    if n == 1:
        return mean, 0.0
    sem = float(arr.std(ddof=1) / np.sqrt(n))
    t_crit = float(stats.t.ppf(0.5 + confidence / 2.0, df=n - 1))
    return mean, t_crit * sem
