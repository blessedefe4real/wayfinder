"""Section IV statistics: mean (eq. 9), sample covariance (eq. 10), correlation (eq. 11).

The report's tables use the population standard deviation (divide by N) while its
covariance uses N - 1, so `std` defaults to ddof=0 to reproduce the tables.

The correlation coefficient must lie in [-1, 1]. The report divides both covariances by
1.75 (roughly sigma_d * sigma_t of the odometry phase only), which gives -0.84 and 9.77.
`correlation` is the Pearson coefficient with consistent N - 1 normalisation:
-0.75 for odometry and +0.58 for tracking.
"""
from __future__ import annotations

import numpy as np


def mean(x):
    """Eq. (9)."""
    x = np.asarray(x, float)
    return x.sum() / len(x)


def std(x, ddof=0):
    """Standard deviation; ddof=0 (population) matches the report's tables."""
    return float(np.std(np.asarray(x, float), ddof=ddof))


def covariance(d, t):
    """Eq. (10): sum((d_i - d_bar)(t_i - t_bar)) / (N - 1)."""
    d, t = np.asarray(d, float), np.asarray(t, float)
    return float(((d - d.mean()) * (t - t.mean())).sum() / (len(d) - 1))


def correlation(d, t):
    """Eq. (11): rho(d, t) = Cov(d, t) / (sigma_d * sigma_t)."""
    return covariance(d, t) / (std(d, ddof=1) * std(t, ddof=1))


def summarise(d, t):
    return {
        "n": len(d),
        "mean_distance": mean(d),
        "std_distance": std(d),
        "mean_time": mean(t),
        "std_time": std(t),
        "covariance": covariance(d, t),
        "correlation": correlation(d, t),
    }
