"""German government bond curve (Bundesbank, Svensson method), for the cross-market extension.

Source: Bundesbank time series BBSIS.M.I.ZST.ZI.EUR.S1311.B.A604.R{nn}XX.R.A.A._Z._Z.A
("Term structure of interest rates on listed Federal securities, residual maturity nn years,
monthly"). We verified that the monthly values equal the last daily observation of each month
(month-end), not monthly averages. Available 1972:09 onwards for 1..10-year maturities.

Assumption: the Svensson spot rates are treated as continuously compounded, as in the
Bundesbank's estimation method; the same return algebra as for the US then applies.
"""

from __future__ import annotations

import pandas as pd

from brp.paths import DATA_RAW


def load_bund_curve() -> pd.DataFrame:
    cols = {}
    for n in range(1, 11):
        d = pd.read_csv(DATA_RAW / f"bbk_zero_{n}y.csv", skiprows=8, header=None, usecols=[0, 1],
                        names=["d", "v"], encoding="utf-8-sig")
        d = d[pd.to_numeric(d["v"], errors="coerce").notna()]
        idx = pd.PeriodIndex(d["d"], freq="M").to_timestamp(how="end").normalize()
        cols[f"y{n}"] = pd.Series(d["v"].astype(float).to_numpy() / 100.0, index=idx)
    curve = pd.DataFrame(cols).dropna()
    curve.index = curve.index + pd.offsets.MonthEnd(0)
    curve.index.name = "date"
    return curve
