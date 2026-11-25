"""Out-of-sample evaluation: R2_oos, Clark-West and Diebold-Mariano tests."""

from __future__ import annotations

import numpy as np
from scipy.stats import t as tdist


def newey_west_var(u: np.ndarray, lags: int) -> float:
    """Newey-West (Bartlett kernel) long-run variance of a mean-zero series ``u``."""
    n = u.size
    s = u @ u / n
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        s += 2.0 * w * (u[lag:] @ u[:-lag]) / n
    return s


def r2oos(y: np.ndarray, f: np.ndarray, bench: np.ndarray) -> float:
    """Campbell-Thompson out-of-sample R2 of forecast ``f`` against benchmark ``bench``."""
    y, f, bench = map(np.asarray, (y, f, bench))
    ok = ~(np.isnan(y) | np.isnan(f) | np.isnan(bench))
    return 1.0 - np.sum((y[ok] - f[ok]) ** 2) / np.sum((y[ok] - bench[ok]) ** 2)


def _hac_mean_test(d: np.ndarray, lags: int) -> tuple[float, int]:
    """t-statistic of the mean of ``d`` with Newey-West (Bartlett) standard errors."""
    d = d[~np.isnan(d)]
    n = d.size
    # Matches statsmodels OLS(d, const).fit(cov_type="HAC", maxlags=lags), which applies
    # the small-sample factor n / (n - k) with k = 1 regressor.
    var_mean = newey_west_var(d - d.mean(), lags) / n * n / (n - 1)
    return float(d.mean() / np.sqrt(var_mean)), n


def clark_west(y, f, bench, lags: int = 12) -> float:
    """One-sided p-value for H0: R2_oos <= 0 (MSPE-adjusted, Clark & West 2007).

    Same construction as the authors' ``RSZ_Signif``: regress
    f_t = (y-bench)^2 - (y-f)^2 + (bench-f)^2 on a constant with HAC(12) errors.
    """
    y, f, bench = map(np.asarray, (y, f, bench))
    adj = (y - bench) ** 2 - (y - f) ** 2 + (bench - f) ** 2
    tval, n = _hac_mean_test(adj, lags)
    return float(1.0 - tdist.cdf(tval, n - 1))


def diebold_mariano(loss_a, loss_b, h: int = 12, one_sided: bool = True) -> float:
    """DM test with the Harvey-Leybourne-Newbold small-sample correction.

    H1 (one-sided): model b has lower expected loss than model a, i.e. mean(loss_a - loss_b) > 0.
    """
    d = np.asarray(loss_a) - np.asarray(loss_b)
    d = d[~np.isnan(d)]
    n = d.size
    tval, _ = _hac_mean_test(d, h - 1 if h > 1 else 0)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = tval * hln
    if one_sided:
        return float(1.0 - tdist.cdf(stat, n - 1))
    return float(2.0 * (1.0 - tdist.cdf(abs(stat), n - 1)))
