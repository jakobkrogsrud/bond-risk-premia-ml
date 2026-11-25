"""Economic value of excess-return forecasts.

Part A - replication of the paper's Section 5.1 (mean-variance investor):
    w_t = (1/gamma) * Sigma_{t+1|t}^{-1} * xr_hat_t,   each weight winsorised to [-1, 2]
    Sigma_{t+1|t} = sum_{l>=0} alpha * exp(-alpha*l) * e_{t-l} e_{t-l}'   (Thornton-Valente 2012)
    u_{t+1} = w_t' xr_{t+1} - gamma/2 * w_t' Sigma_{t+1|t} w_t
    CER gain (annual, %) = 100 * mean(u_model - u_EH); significance: one-sided DM/HLN test.

The forecast errors e entering Sigma must be *known* at t. With 12-month returns the error of a
forecast made at t-l is realised at t-l+12, so only errors of forecasts made at t-12 and earlier
are used (``realised_only=True``). ``realised_only=False`` uses errors up to t-1, which mirrors
the "economic agents know" timing of the paper's forecasting design.

Part B - implementable strategy (our extension): every month a new tranche invests w_t in the
n-year zero (financed at the 1-year rate) and holds it 12 months; the portfolio holds 12
overlapping tranches with 1/12 of capital each. Monthly tranche returns come from the monthly
zero curve, so returns are non-overlapping and Sharpe ratios, drawdowns, turnover and
transaction costs are well defined.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from brp.evaluate import diebold_mariano

H = 12


# ---------------------------------------------------------------------------------------
# Part A: replication
# ---------------------------------------------------------------------------------------
def ewma_cov(errors: np.ndarray, t: int, alpha: float = 0.05, realised_only: bool = True,
             fallback: np.ndarray | None = None, min_obs: int = 12) -> np.ndarray:
    """Sigma_{t+1|t} from forecast errors of origins <= t-12 (or <= t-1).

    Until ``min_obs`` errors are available the in-sample ``fallback`` covariance is used.
    """
    last = t - H if realised_only else t - 1
    if last + 1 < min_obs:  # too few realised errors for a stable (multivariate) estimate
        return fallback
    E = errors[: last + 1][::-1]  # most recent first, l = 0, 1, ...
    w = alpha * np.exp(-alpha * np.arange(len(E)))
    return (E * w[:, None]).T @ E


def mv_weights(xr_hat: np.ndarray, Sigma: np.ndarray, gamma: float,
               bounds=(-1.0, 2.0)) -> np.ndarray:
    # pseudo-inverse: the six maturities are highly collinear, so Sigma can be near-singular
    w = np.linalg.pinv(Sigma, rcond=1e-10) @ xr_hat / gamma
    return np.clip(w, *bounds)


def realised_utilities(F: np.ndarray, Yv: np.ndarray, fallback: np.ndarray, gamma: float = 5.0,
                       alpha: float = 0.05, realised_only: bool = True, bounds=(-1.0, 2.0),
                       cols: list[int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-origin utilities u_{t+1} and weights for one model.

    F, Yv: (T, M) forecasts and realised excess returns at OOS origins;
    fallback: (M, M) covariance used before any OOS error is realised (training-sample
    covariance of returns around their mean).
    cols: subset of maturities (e.g. [0] for 2y, [5] for 10y, None for all).
    """
    cols = list(range(F.shape[1])) if cols is None else cols
    F, Yv, fb = F[:, cols], Yv[:, cols], fallback[np.ix_(cols, cols)]
    E = Yv - F
    T = len(F)
    u = np.full(T, np.nan)
    W = np.full((T, len(cols)), np.nan)
    for t in range(T):
        S = ewma_cov(E, t, alpha, realised_only, fb)
        w = mv_weights(F[t], S, gamma, bounds)
        W[t] = w
        u[t] = w @ Yv[t] - 0.5 * gamma * w @ S @ w
    return u, W


def cer_table(fc_models: dict[str, pd.DataFrame], fallback: np.ndarray, gamma: float = 5.0,
              realised_only: bool = True, bounds=(-1.0, 2.0),
              cases=(("2y", [0]), ("10y", [5]), ("All", None))) -> pd.DataFrame:
    """Annualised CER gains (%) vs. the EH benchmark with one-sided DM/HLN p-values."""
    any_fc = next(iter(fc_models.values()))
    M = sum(c.startswith("f") for c in any_fc.columns)
    Yv = any_fc[[f"y{m}" for m in range(M)]].to_numpy()
    B = any_fc[[f"b{m}" for m in range(M)]].to_numpy()
    rows = []
    for case, cols in cases:
        u_eh, _ = realised_utilities(B, Yv, fallback, gamma, realised_only=realised_only,
                                     bounds=bounds, cols=cols)
        for name, fc in fc_models.items():
            F = fc[[f"f{m}" for m in range(M)]].to_numpy()
            u, _ = realised_utilities(F, Yv, fallback, gamma, realised_only=realised_only,
                                      bounds=bounds, cols=cols)
            d = u - u_eh
            rows.append({"case": case, "model": name, "CER_gain_pct": 100 * np.nanmean(d),
                         # H1: the model's utility loss is lower than EH's (loss_b < loss_a)
                         "p_DM": diebold_mariano(-u_eh, -u, h=H)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------
# Part B: implementable tranche strategy
# ---------------------------------------------------------------------------------------
def tranche_monthly_returns(yields_m: pd.DataFrame, n_years: int,
                            dates: pd.DatetimeIndex) -> np.ndarray:
    """R[t, k] = excess log return in month k (1..12) of a tranche opened at origin t.

    Long the n-year zero, short the 1-year zero, both bought at t:
      month k: [p_{t+k}^{(12n-k)} - p_{t+k-1}^{(12n-k+1)}] - [p_{t+k}^{(12-k)} - p_{t+k-1}^{(13-k)}]
    The 12 monthly returns sum exactly to xr_{t+12}^{(n)}. p^(0) = 0 (bond matures at par).
    """
    pos = {d: i for i, d in enumerate(yields_m.index)}
    Ym = yields_m.to_numpy()

    def logp(row, mat_months):
        if mat_months == 0:
            return 0.0
        return -(mat_months / 12.0) * Ym[row, mat_months - 1]

    R = np.full((len(dates), H), np.nan)
    for t, d in enumerate(dates):
        i = pos[d]
        if i + H >= len(Ym):
            continue
        for k in range(1, H + 1):
            long = logp(i + k, 12 * n_years - k) - logp(i + k - 1, 12 * n_years - k + 1)
            short = logp(i + k, 12 - k) - logp(i + k - 1, 13 - k)
            R[t, k - 1] = long - short
    return R


def tranche_strategy(w: np.ndarray, R: np.ndarray, cost_bp: float = 0.0) -> pd.DataFrame:
    """Monthly returns of the 12-tranche strategy for one maturity.

    w: (T,) weight chosen at each origin; R: (T, 12) monthly tranche excess returns.
    Month s collects tranches opened at s-12..s-1 (k = s - t). Turnover in month s is the
    traded notional |w_new - w_expiring| / 12 (opening tranche s-1's replacement); costs are
    cost_bp basis points per unit traded.
    Only months with a full set of 12 active tranches are returned.
    """
    T = len(w)
    rows = []
    for s in range(H, T + 1):  # month (s-1, s]: tranches t = s-12..s-1 are active
        ret = 0.0
        for t in range(s - H, s):
            k = s - t  # 1..12
            ret += w[t] * R[t, k - 1] / H
        w_new = w[s] if s < T else 0.0
        turnover = abs(w_new - w[s - H]) / H
        rows.append({"step": s, "gross": ret, "turnover": turnover,
                     "net": ret - cost_bp * 1e-4 * turnover})
    return pd.DataFrame(rows)


def perf_stats(r: np.ndarray) -> dict:
    """Annualised mean, vol, Sharpe and maximum drawdown of monthly (log) excess returns."""
    r = np.asarray(r)
    mu, sd = r.mean() * 12, r.std(ddof=1) * np.sqrt(12)
    wealth = np.cumsum(r)
    mdd = np.max(np.maximum.accumulate(wealth) - wealth)
    return {"ann_mean_pct": 100 * mu, "ann_vol_pct": 100 * sd,
            "sharpe": mu / sd if sd > 0 else np.nan, "max_dd_pct": 100 * mdd}
