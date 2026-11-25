"""Real-time FRED-MD panels: what an investor could actually see at each forecast origin.

At the end of month t the latest published FRED-MD vintage is the one labelled t (released
during month t). Its last complete observation is t-1. So the real-time predictor for origin
t, and for every training row s <= t, is the vintage-t value dated s-1: a one-month
publication lag for all series, measured as the data looked at time t (revisions excluded).

Two comparison panels isolate the two effects:
  * "final_lag1": the final (2019-02) vintage, all series lagged one month -> publication lag only
  * "realtime"  : vintage-t data, all series lagged one month          -> lag + no revisions
The series set is the intersection of all vintages used, so the columns are stable.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from brp.data.fredmd import SERIES_GROUP, read_fredmd, remove_outliers, transform
from brp.paths import DATA_RAW

VINT = DATA_RAW / "fredmd_vintages"


@lru_cache(maxsize=None)
def _vintage(label: str) -> tuple[pd.DataFrame, pd.Series]:
    return read_fredmd(VINT / f"{label}.csv")


def common_series(first: str, last: str) -> list[str]:
    cols = None
    for p in pd.period_range(first, last, freq="M"):
        f = VINT / f"{p.strftime('%Y-%m')}.csv"
        if not f.exists():
            continue
        c = set(_vintage(p.strftime("%Y-%m"))[0].columns)
        cols = c if cols is None else cols & c
    return sorted(cols, key=lambda s: (SERIES_GROUP.get(s, 9), s))


def transformed(label: str, cols: list[str]) -> pd.DataFrame:
    lv, tc = _vintage(label)
    lv = lv[cols].ffill()
    return remove_outliers(pd.DataFrame({c: transform(lv[c], int(tc[c])) for c in cols}))


def panel_lag1(df: pd.DataFrame, dates: pd.DatetimeIndex) -> np.ndarray:
    """Value dated s-1 for each row s (one-month lag), aligned to ``dates``; pre-history -> 0.

    Align first, then shift: a vintage labelled t ends at t-1, so shifting on its own index
    would drop that last observation and leave the origin row t empty.
    """
    return df.reindex(df.index.union(dates)).shift(1).reindex(dates).fillna(0.0).to_numpy()


class RealTimePanel:
    """Callable ``blocks_at(i)`` for the engine (cached per vintage)."""

    def __init__(self, dates: pd.DatetimeIndex, fwd: np.ndarray, first: str, last: str,
                 final_label: str = "2019-02"):
        self.dates, self.fwd = dates, fwd
        self.cols = common_series(first, last)
        self.groups = np.array([SERIES_GROUP.get(c, 9) for c in self.cols])
        self.final = panel_lag1(transformed(final_label, self.cols), dates)
        self._cache: dict[str, np.ndarray] = {}

    def __call__(self, i: int) -> dict[str, np.ndarray]:
        p = self.dates[i].to_period("M")
        floor = pd.Period("1999-08", "M")  # first FRED-MD vintage
        while not (VINT / f"{p.strftime('%Y-%m')}.csv").exists():  # latest published vintage
            p -= 1
            if p < floor:
                raise FileNotFoundError(f"no FRED-MD vintage on or before {self.dates[i]:%Y-%m}"
                                        f" in {VINT}; run scripts/download_data.py")
        label = p.strftime("%Y-%m")
        if label not in self._cache:
            self._cache = {label: panel_lag1(transformed(label, self.cols), self.dates)}
        X = self._cache[label].copy()
        X[i + 1 :] = np.nan  # never used, but make sure nothing after t can leak
        return {"fwd": self.fwd, "macro": X}

    def final_blocks(self) -> dict[str, np.ndarray]:
        return {"fwd": self.fwd, "macro": self.final}
