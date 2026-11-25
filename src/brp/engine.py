"""Recursive (expanding-window) out-of-sample forecasting engine.

At each forecast origin i the model is (re)fitted on the rows allowed by the chosen
convention (see ``brp.splits``) and forecasts the 12-month excess return over (i, i+12].
The historical-mean benchmark (expectations hypothesis) uses exactly the same rows, as in
the authors' ``R2OOS``.

Hyperparameter search schedule follows the authors' code: search at the first origin and
whenever the 1-based step counter j satisfies j % hyper_every == 0 (HyperFreq = 48).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from brp.evaluate import clark_west, r2oos
from brp.models.base import Blocks, Model
from brp.paths import FORECASTS
from brp.splits import embargo, train_rows


def run_recursive(model: Model, blocks: Blocks, Y: np.ndarray, dates: pd.DatetimeIndex,
                  origins: np.ndarray, convention: str, hyper_every: int = 48,
                  refit_every: int = 1, verbose: bool = False,
                  importance: list | None = None, blocks_at=None) -> pd.DataFrame:
    """Return a long DataFrame: one row per origin with forecast/benchmark/actual per maturity.

    ``blocks_at(i)``, if given, returns the predictor blocks as they were known at origin i
    (real-time data vintages); rows 0..i of those blocks are used for fitting and forecasting.

    If ``importance`` is a list and the model exposes ``importance()``, the per-origin
    gradient-at-the-mean importances are appended to it (paper Section 4.3).

    ``refit_every`` > 1 refits the model only every k origins (between refits the last fitted
    model forecasts from the new predictors); used only as a documented compute compromise.
    """
    M = Y.shape[1]
    F = np.full((len(origins), M), np.nan)
    B = np.full((len(origins), M), np.nan)
    gap = embargo(convention)
    complete = np.all([np.isfinite(v).all(axis=1) for v in blocks.values()], axis=0)
    t0 = time.time()
    last_search_block = 0
    for j, i in enumerate(origins, start=1):
        if blocks_at is not None:  # real-time data: predictors as known at origin i
            blocks = blocks_at(int(i))
            complete = np.all([np.isfinite(v).all(axis=1) for v in blocks.values()], axis=0)
        all_rows = train_rows(int(i), convention)
        rows = all_rows[complete[all_rows]]  # skip rows with missing predictors (lagged inputs)
        if (j - 1) % refit_every == 0:
            # authors: search at j == 1 and whenever j % HyperFreq == 0; with sparser refits,
            # search at the first refit on or after each such boundary
            search = (j == 1) or (j // hyper_every > last_search_block)
            model.fit({k: v[rows] for k, v in blocks.items()}, Y[rows], search=search, gap=gap)
            if search:
                last_search_block = j // hyper_every
        F[j - 1] = model.predict({k: v[i : i + 1] for k, v in blocks.items()})[0]
        if importance is not None and hasattr(model, "importance"):
            importance.append(model.importance({k: v[rows] for k, v in blocks.items()}))
        B[j - 1] = Y[all_rows].mean(axis=0)  # EH benchmark: identical for every model
        if verbose and (j % 24 == 0 or j == len(origins)):
            print(f"  step {j}/{len(origins)}  {time.time() - t0:.0f}s", flush=True)
    out = {"date": dates[origins]}
    for m in range(M):
        out[f"f{m}"] = F[:, m]
        out[f"b{m}"] = B[:, m]
        out[f"y{m}"] = Y[origins, m]
    return pd.DataFrame(out)


def summarize(fc: pd.DataFrame, labels: list[str], lags: int = 12) -> pd.DataFrame:
    """R2_oos (%) and Clark-West p-values per maturity plus the equally weighted portfolio."""
    M = len(labels)
    F = fc[[f"f{m}" for m in range(M)]].to_numpy()
    B = fc[[f"b{m}" for m in range(M)]].to_numpy()
    Yv = fc[[f"y{m}" for m in range(M)]].to_numpy()
    rows = {}
    for m, lab in enumerate(labels + ["EW"]):
        if lab == "EW":
            y, f, b = Yv.mean(1), F.mean(1), B.mean(1)
        else:
            y, f, b = Yv[:, m], F[:, m], B[:, m]
        rows[lab] = {"R2oos": 100 * r2oos(y, f, b), "p_CW": clark_west(y, f, b, lags)}
    return pd.DataFrame(rows).T


def save(fc: pd.DataFrame, tag: str) -> Path:
    path = FORECASTS / f"{tag}.csv.gz"
    fc.to_csv(path, index=False, float_format="%.8g")
    return path


def load(tag: str) -> pd.DataFrame | None:
    path = FORECASTS / f"{tag}.csv.gz"
    return pd.read_csv(path, parse_dates=["date"]) if path.exists() else None
