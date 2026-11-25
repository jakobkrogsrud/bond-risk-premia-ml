"""Economic evaluation: paper Tables 3, 5, 6 plus the implementable tranche strategy.

    python scripts/econ.py --app yields --convention paper
    python scripts/econ.py --app yields --convention strict

Models: EH (historical mean), PCA(3), extreme trees and the best NN of the application
(NN 1 layer, 3 nodes for yields; group-ensemble + fwd-rate net for macro).
Outputs (outputs/tables/): econ_<app>_<sample>_<conv>_{cer,regimes,tranche}.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from brp.config import LW_FILE  # noqa: E402
from brp.data.datasets import load_app  # noqa: E402
from brp.data.yields import MATURITIES, load_liu_wu  # noqa: E402
from brp.engine import load  # noqa: E402
from brp.evaluate import r2oos  # noqa: E402
from brp.paths import DATA_RAW, TABLES  # noqa: E402
from brp.portfolio import (cer_table, perf_stats, realised_utilities,  # noqa: E402
                           tranche_monthly_returns, tranche_strategy)
from brp.splits import train_rows  # noqa: E402

BEST = {"yields": {"pca": "pca3", "et": "et", "nn": "nn1_3"},
        "macro": {"pca": "m_pca_ln", "et": "m_et", "nn": "m_grp1_fwdnet"}}
GAMMA = 5.0
COSTS_BP = (0, 1, 2, 5)


def nber(dates: pd.DatetimeIndex) -> np.ndarray:
    rec = pd.read_csv(DATA_RAW / "USREC.csv", parse_dates=["observation_date"])
    rec = rec.set_index(rec["observation_date"] + pd.offsets.MonthEnd(0))["USREC"]
    return rec.reindex(dates).fillna(0).to_numpy().astype(bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", default="yields", choices=["yields", "macro"])
    ap.add_argument("--sample", default="rep", choices=["rep", "ext"])
    ap.add_argument("--convention", default="paper", choices=["paper", "strict"])
    a = ap.parse_args()
    tag = f"{a.app}_{a.sample}_{a.convention}"

    fcs = {}
    for key, name in BEST[a.app].items():
        fc = load(f"{tag}_{name}")
        if fc is None:
            print(f"missing forecasts for {name}; skipping")
            continue
        fcs[key] = fc
    if not fcs:
        sys.exit("no forecasts available")
    any_fc = next(iter(fcs.values()))
    dates = pd.DatetimeIndex(any_fc["date"])
    M = len(MATURITIES)
    Yv = any_fc[[f"y{m}" for m in range(M)]].to_numpy()
    B = any_fc[[f"b{m}" for m in range(M)]].to_numpy()

    # fallback covariance before any OOS error is realised: in-sample return covariance
    d = load_app(a.app if a.app == "yields" else "yields", a.sample)
    first = int(d["origins"][0])
    rows = train_rows(first, a.convention)
    fallback = np.cov(d["Y"][rows].T)
    realised_only = a.convention == "strict"

    # ---- Table 5: CER gains (paper uses errors through t-1 in its "agents know" design) ----
    cer = cer_table(fcs, fallback, GAMMA, realised_only=realised_only)
    cer.to_csv(TABLES / f"econ_{tag}_cer.csv", index=False, float_format="%.4f")
    print("\nCER gains vs EH (% p.a., gamma=5)\n", cer.round(3).to_string(index=False))

    # ---- Tables 3 & 6: expansions vs recessions (classified by forecast-origin month) ----
    rec = nber(dates)
    reg_rows = []
    for key, fc in fcs.items():
        F = fc[[f"f{m}" for m in range(M)]].to_numpy()
        for lab, m in (("2y", 0), ("10y", 5)):
            u, W = realised_utilities(F, Yv, fallback, GAMMA, realised_only=realised_only,
                                      cols=[m])
            port = W[:, 0] * Yv[:, m]
            for reg, mask in (("Exp", ~rec), ("Rec", rec)):
                reg_rows.append({
                    "model": key, "maturity": lab, "regime": reg, "n": int(mask.sum()),
                    "R2oos": 100 * r2oos(Yv[mask, m], F[mask, m], B[mask, m]),
                    "Sharpe": port[mask].mean() / port[mask].std(ddof=1)})
    regimes = pd.DataFrame(reg_rows)
    regimes.to_csv(TABLES / f"econ_{tag}_regimes.csv", index=False, float_format="%.4f")
    print("\nExpansions vs recessions\n", regimes.round(3).to_string(index=False))

    # ---- Extension: implementable 12-tranche strategy with costs ----
    ym = load_liu_wu(LW_FILE)
    tr_rows, series = [], []
    models = {"EH": B, **{k: fc[[f"f{m}" for m in range(M)]].to_numpy() for k, fc in fcs.items()}}
    for lab, m, n in (("2y", 0, 2), ("10y", 5, 10)):
        R = tranche_monthly_returns(ym, n, dates)
        for key, F in models.items():
            _, W = realised_utilities(F, Yv, fallback, GAMMA, realised_only=True, cols=[m])
            base = tranche_strategy(W[:, 0], R, cost_bp=0)
            st2 = tranche_strategy(W[:, 0], R, cost_bp=2)
            # month (s-1, s] ends s months after the first origin
            end = [dates[0] + pd.offsets.MonthEnd(int(s)) for s in base["step"]]
            series.append(pd.DataFrame({"date": end, "maturity": lab, "model": key,
                                        "gross": base["gross"], "net_2bp": st2["net"],
                                        "turnover": base["turnover"]}))
            for c in COSTS_BP:
                st = tranche_strategy(W[:, 0], R, cost_bp=c)
                ps = perf_stats(st["net"].to_numpy())
                tr_rows.append({"maturity": lab, "model": key, "cost_bp": c, **ps,
                                "turnover_ann": 12 * base["turnover"].mean(),
                                "avg_weight": W[:, 0].mean()})
    tranche = pd.DataFrame(tr_rows)
    # break-even cost vs EH: the cost (bp) at which mean net excess return equals EH's
    be = []
    for (lab, key), g in tranche[tranche.cost_bp == 0].groupby(["maturity", "model"]):
        if key == "EH":
            continue
        eh = tranche[(tranche.maturity == lab) & (tranche.model == "EH") & (tranche.cost_bp == 0)]
        dmu = (g.ann_mean_pct.iloc[0] - eh.ann_mean_pct.iloc[0]) / 100
        dto = g.turnover_ann.iloc[0] - eh.turnover_ann.iloc[0]
        be.append({"maturity": lab, "model": key,
                   # no break-even if the model already earns less than EH before costs
                   "breakeven_bp": np.nan if dmu <= 0 else (dmu / dto * 1e4 if dto > 0
                                                              else np.inf)})
    tranche = tranche.merge(pd.DataFrame(be), on=["maturity", "model"], how="left")
    tranche.to_csv(TABLES / f"econ_{tag}_tranche.csv", index=False, float_format="%.4f")
    pd.concat(series).to_csv(TABLES / f"econ_{tag}_tranche_series.csv", index=False,
                             float_format="%.6g")
    print("\nTranche strategy (monthly, non-overlapping)\n",
          tranche[tranche.cost_bp.isin([0, 2])].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
