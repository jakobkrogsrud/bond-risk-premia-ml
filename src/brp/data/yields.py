"""Zero-coupon yields -> log prices, forward rates and 1-year excess holding-period returns.

Notation follows Bianchi, Büchner & Tamoni (2021), Section 1 (Campbell-Shiller identity):

    p_t^(n)  = -n * y_t^(n)                     log price of an n-year zero (n in years)
    f_t^(n)  = p_t^(n-1) - p_t^(n)              1-year forward rate from t+n-1 to t+n
    xr_{t+1}^(n) = p_{t+1}^(n-1) - p_t^(n) - y_t^(1)   1-year log excess return

With monthly data, "t+1" (one year ahead) is 12 rows ahead. All rates are decimals
(0.05 = 5%) and continuously compounded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MATURITIES = (2, 3, 4, 5, 7, 10)  # target bond maturities in years (paper, Table 1)
FWD_COLS = ["y1"] + [f"f{n}" for n in range(2, 11)]  # Cochrane-Piazzesi predictors
XR_COLS = [f"xr{n}" for n in MATURITIES]
H = 12  # holding period in months


def load_liu_wu(path) -> pd.DataFrame:
    """Load the Liu & Wu (2021) monthly zero-coupon curve.

    The workbook has a text header, then a row of maturity labels ("1 m" ... "360 m"),
    then one row per month with a YYYYMM date in the first column. Values are annualised
    continuously-compounded yields in percent.

    Returns a DataFrame indexed by month-end dates, columns = maturity in months (int),
    values in decimals.
    """
    raw = pd.read_excel(path, header=None)
    hdr_row = raw.index[raw.iloc[:, 1].astype(str).str.strip() == "1 m"][0]
    body = raw.iloc[hdr_row + 1 :].copy()
    dates = pd.to_datetime(body.iloc[:, 0].astype(int).astype(str), format="%Y%m")
    body.index = dates + pd.offsets.MonthEnd(0)
    body = body.iloc[:, 1:].astype(float) / 100.0
    body.columns = range(1, body.shape[1] + 1)
    body.index.name = "date"
    return body


def annual_curve(yields_m: pd.DataFrame, max_years: int = 10) -> pd.DataFrame:
    """Select the 1..max_years annual maturities (columns 'y1'..'y10')."""
    out = yields_m[[12 * n for n in range(1, max_years + 1)]].copy()
    out.columns = [f"y{n}" for n in range(1, max_years + 1)]
    return out


def forwards(curve: pd.DataFrame) -> pd.DataFrame:
    """1-year yield plus forward rates f^(2..10): the 10 yields-only predictors."""
    p = {n: -n * curve[f"y{n}"] for n in range(1, 11)}
    out = pd.DataFrame({"y1": curve["y1"]}, index=curve.index)
    for n in range(2, 11):
        out[f"f{n}"] = p[n - 1] - p[n]
    return out


def excess_returns(curve: pd.DataFrame) -> pd.DataFrame:
    """1-year log excess returns, aligned to the FORECAST ORIGIN t.

    Row t holds xr over (t, t+12], i.e. the value is only realised at t+12. This is the
    "pre-aligned" layout the authors' code expects (ModelComparison_Rolling.py). The
    column ``realised`` records the month in which each target becomes known, which the
    splitting code uses to prevent look-ahead.
    """
    p = {n: -n * curve[f"y{n}"] for n in range(1, 11)}
    out = pd.DataFrame(index=curve.index)
    for n in MATURITIES:
        out[f"xr{n}"] = p[n - 1].shift(-H) - p[n] - curve["y1"]
    out["realised"] = curve.index.to_series().shift(-H).values
    return out


def build_yields_dataset(path, start: str, end_origin: str) -> pd.DataFrame:
    """Predictors (y1, f2..f10) and targets (xr2..xr10) for origins in [start, end_origin].

    ``end_origin`` is the last forecast origin; its target is realised 12 months later.
    """
    curve = annual_curve(load_liu_wu(path))
    df = forwards(curve).join(excess_returns(curve))
    df = df.loc[start:end_origin]
    if df[FWD_COLS + XR_COLS].isna().any().any():
        raise ValueError("Missing values in yields dataset; check sample bounds.")
    return df


def lagged_forwards(path, start: str, end_origin: str, lags: int = 11) -> np.ndarray:
    """Forward rates at t, t-1, ..., t-lags stacked side by side (Table 1, last row).

    The 9- and 10-year yields start in 1971:08, so the first ``lags`` rows have missing lags;
    they are returned as NaN and skipped by the engine when training.
    """
    fw = forwards(annual_curve(load_liu_wu(path)))
    blocks = [fw.shift(k).add_suffix(f"_l{k}") for k in range(lags + 1)]
    return pd.concat(blocks, axis=1).loc[start:end_origin].to_numpy()


def ew_portfolio(xr: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Equally weighted average across the six maturities (paper's xr^(EW))."""
    arr = np.asarray(xr, dtype=float)
    return arr.mean(axis=1)
