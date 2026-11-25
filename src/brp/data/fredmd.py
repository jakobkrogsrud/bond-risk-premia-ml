"""FRED-MD macro panel (McCracken & Ng 2016): load, transform, group, (optionally) lag.

Files (downloaded by scripts/download_data.py from the St. Louis Fed research site):
  * replication: vintage 2019-02 from the historical-vintage archive (covers 1959-2019:01)
  * extension:   the latest monthly file ("current.csv")
  * real-time:   every monthly vintage 1999-08 .. 2025-12 in data/raw/fredmd_vintages/

Steps, all of which use only information dated <= t for row t:
  1. Stationarity transforms from the "Transform:" row (tcodes 1-7).
  2. Group assignment following the McCracken-Ng appendix (8 groups). The paper reports
     16/31/10/10/14/22/16/5 series per group + 4 unclassified; FRED-MD's own list gives 20
     price series, so we keep FRED-MD's assignment (documented deviation).
  3. Optional one-month lag of non-market series (IA C.6): interest rates & FX (group 6),
     stock market (group 8) and the oil price are NOT lagged.
  4. Missing values: columns with gaps are filled with the in-sample mean at the model's
     scaling step; here we only forward-fill isolated *interior* gaps (value of t-1 is known
     at t) and leave leading NaNs, which ``macro_panel`` replaces by 0 after a training-free
     cross-sectional rule (see ``fill_leading``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from brp.paths import DATA_RAW

GROUPS = {
    1: ["RPI", "W875RX1", "INDPRO", "IPFPNSS", "IPFINAL", "IPCONGD", "IPDCONGD", "IPNCONGD",
        "IPBUSEQ", "IPMAT", "IPDMAT", "IPNMAT", "IPMANSICS", "IPB51222S", "IPB51222s",
        "IPFUELS", "CUMFNS"],
    2: ["HWI", "HWIURATIO", "CLF16OV", "CE16OV", "UNRATE", "UEMPMEAN", "UEMPLT5", "UEMP5TO14",
        "UEMP15OV", "UEMP15T26", "UEMP27OV", "CLAIMSx", "PAYEMS", "USGOOD", "CES1021000001",
        "USCONS", "MANEMP", "DMANEMP", "NDMANEMP", "SRVPRD", "USTPU", "USWTRADE", "USTRADE",
        "USFIRE", "USGOVT", "CES0600000007", "AWOTMAN", "AWHMAN", "CES0600000008",
        "CES2000000008", "CES3000000008"],
    3: ["HOUST", "HOUSTNE", "HOUSTMW", "HOUSTS", "HOUSTW", "PERMIT", "PERMITNE", "PERMITMW",
        "PERMITS", "PERMITW"],
    4: ["DPCERA3M086SBEA", "CMRMTSPLx", "RETAILx", "ACOGNO", "AMDMNOx", "ANDENOx", "AMDMUOx",
        "BUSINVx", "ISRATIOx", "UMCSENTx"],
    5: ["M1SL", "M2SL", "M2REAL", "AMBSL", "BOGMBASE", "TOTRESNS", "NONBORRES", "BUSLOANS",
        "REALLN", "NONREVSL", "CONSPI", "MZMSL", "DTCOLNVHFNM", "DTCTHFNM", "INVEST"],
    6: ["FEDFUNDS", "CP3Mx", "TB3MS", "TB6MS", "GS1", "GS5", "GS10", "AAA", "BAA", "COMPAPFFx",
        "TB3SMFFM", "TB6SMFFM", "T1YFFM", "T5YFFM", "T10YFFM", "AAAFFM", "BAAFFM", "TWEXMMTH",
        "TWEXAFEGSMTHx", "EXSZUSx", "EXJPUSx", "EXUSUKx", "EXCAUSx"],
    7: ["WPSFD49207", "PPIFGS", "WPSFD49502", "PPIFCG", "WPSID61", "PPIITM", "WPSID62", "PPICRM",
        "OILPRICEx", "PPICMM", "CPIAUCSL", "CPIAPPSL", "CPITRNSL", "CPIMEDSL", "CUSR0000SAC",
        "CUSR0000SAD", "CUSR0000SAS", "CPIULFSL", "CUSR0000SA0L2", "CUSR0000SA0L5", "PCEPI",
        "DDURRG3M086SBEA", "DNDGRG3M086SBEA", "DSERRG3M086SBEA"],
    8: ["S&P 500", "S&P: indust", "S&P div yield", "S&P PE ratio", "VXOCLSx", "VIXCLSx"],
}
GROUP_NAMES = {1: "Output & income", 2: "Labor market", 3: "Housing",
               4: "Consumption, orders & inventories", 5: "Money & credit",
               6: "Interest & exchange rates", 7: "Prices", 8: "Stock market",
               9: "Unclassified"}
SERIES_GROUP = {s: g for g, lst in GROUPS.items() for s in lst}
NOT_LAGGED = {s for s, g in SERIES_GROUP.items() if g in (6, 8)} | {"OILPRICEx"}

# Replication: vintage 2019-02 (127 series; complete through 2018:12 except late-starting
# series). The paper reports 128 series; the VXO index is no longer in the 2019 vintages.
FILES = {"rep": "fredmd_vintages/2019-02.csv", "ext": "fredmd_current.csv"}


def read_fredmd(path) -> tuple[pd.DataFrame, pd.Series]:
    """Raw levels (month-end index) and the transformation code of each series."""
    raw = pd.read_csv(path)
    first = raw.columns[0]
    tc_row = raw[first].astype(str).str.lower().str.startswith("transform")
    tcodes = raw.loc[tc_row].iloc[0, 1:].astype(float).astype(int)
    body = raw.loc[~tc_row].dropna(subset=[first])
    body = body[body[first].astype(str).str.match(r"^\d")]
    idx = pd.to_datetime(body[first], format="mixed") + pd.offsets.MonthEnd(0)
    data = body.drop(columns=first).apply(pd.to_numeric, errors="coerce")
    data.index = idx
    data.index.name = "date"
    return data.dropna(how="all"), tcodes


def transform(x: pd.Series, code: int) -> pd.Series:
    """McCracken-Ng stationarity transforms (each uses data dated <= t only)."""
    if code in (4, 5, 6):
        x = np.log(x.where(x > 0))
    if code in (1, 4):
        return x
    if code in (2, 5):
        return x.diff()
    if code in (3, 6):
        return x.diff().diff()
    if code == 7:
        return (x / x.shift(1) - 1.0).diff()
    raise ValueError(code)


def remove_outliers(df: pd.DataFrame, k: float = 10.0) -> pd.DataFrame:
    """McCracken-Ng (2016) outlier rule, as in FRED-MD's own code: a transformed value is an
    outlier if it is more than ``k`` interquartile ranges from the series median. Outliers are
    set to missing and replaced by the previous month's value (known at t).

    Without it, NONBORRES (tcode 7) jumps to +21 in 2008-02 (pre-2008 s.d. 0.05) and the
    ridge forecasts of Table 2 explode to -220% at that single origin. Median and IQR are
    taken over the whole file, as in FRED-MD; for real-time vintages that is the vintage's
    own data, so no future information enters.
    """
    med = df.median()
    iqr = df.quantile(0.75) - df.quantile(0.25)
    out = (df - med).abs() > k * iqr
    return df.mask(out).ffill().where(df.notna())


def load_transformed(sample: str = "rep") -> tuple[pd.DataFrame, np.ndarray]:
    path = DATA_RAW / FILES[sample]
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run scripts/download_data.py")
    levels, tcodes = read_fredmd(path)
    # interior gaps (e.g. quarterly consumer sentiment before 1978, ragged edge): carry the last
    # known level forward -- uses only information available at t -- then transform
    levels = levels.ffill()
    out = pd.DataFrame({c: transform(levels[c], int(tcodes[c])) for c in levels.columns})
    out = remove_outliers(out)
    groups = np.array([SERIES_GROUP.get(c, 9) for c in out.columns])
    return out, groups


def macro_panel(dates: pd.DatetimeIndex, sample: str = "rep",
                lag_nonmarket: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Macro predictors aligned to forecast origins ``dates``.

    Late-starting series (ACOGNO from 1992, the trade-weighted dollar from 1973) are set to 0
    before their first observation: after differencing, 0 is a neutral value, so the series
    contributes nothing until it exists. The paper reports a "balanced panel" without saying
    how these were filled.
    """
    df, groups = load_transformed(sample)
    if lag_nonmarket:
        lag_cols = [c for c in df.columns if c not in NOT_LAGGED]
        df[lag_cols] = df[lag_cols].shift(1)
    df = df.reindex(dates)
    keep = df.notna().any().to_numpy()
    df, groups = df.loc[:, keep], groups[keep]
    df = df.fillna(0.0)
    return df.to_numpy(), groups
