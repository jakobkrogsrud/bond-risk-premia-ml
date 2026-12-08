"""Collect every number quoted in the manuscript into outputs/tables/numbers.json.

    python scripts/make_numbers.py

Keys are generated systematically from the result tables, so the text never contains a
hand-typed result (missing results show up as "[key?]" in the Word file):

  t1_<conv>_<model>_<col>     Table 1 R2_oos (%), conv in paper/realised/strict, col in EW/2y/10y
  t1_ppr_<model>_<col>        the paper's published value
  t2_...                      the same for Table 2 (forward rates + macro)
  t1_p_<conv>_<model>         Clark-West p-value of the EW portfolio
  t1_mad_lin / t1_mad_all     mean |ours - paper| over all cells (linear models / all computed)
  la_<table>_<model>          look-ahead effect paper -> realised (EW, pp)
  cer_<app>_<conv>_<model>_<case>   CER gain vs EH (% p.a.), case in 2y/10y/All
  tr_<app>_<conv>_<model>_<mat>_<stat>  tranche strategy (sharpe, mean, mdd, be = break-even bp)
  ext_<region>_<app>_<conv>_<model>_<period>  extension EW R2_oos by subperiod
  rt_<panel>_<model>          real-time macro check, EW R2_oos
  n_* counts (origins, models, comparisons)
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from brp import paper_values as pv  # noqa: E402
from brp.paths import TABLES  # noqa: E402

COLMAP = {"EW": "EW", "xr2": "2y", "xr10": "10y"}
LINEAR = {"pca10", "pca5", "pca3", "pcasq5", "pcasq3", "pls5", "pls3", "ridge", "lasso", "enet"}
LINEAR |= {"m_pca8", "m_pca_ln", "m_pls8", "m_ridge_cp", "m_lasso_cp", "m_enet_cp", "m_ridge_fw",
           "m_lasso_fw", "m_enet_fw"}


def f1(v) -> str:
    return "n/a" if v is None or pd.isna(v) else f"{v:.1f}"


def p3(v) -> str:
    return "n/a" if pd.isna(v) else ("<0.001" if v < 0.001 else f"{v:.3f}")


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def main():
    N: dict[str, str] = {}
    res = {}
    for tab in ("table1", "table2"):
        short = "t1" if tab == "table1" else "t2"
        for conv in ("paper", "realised", "strict"):
            p = TABLES / f"{tab}_{conv}.csv"
            if not p.exists():
                continue
            df = pd.read_csv(p)
            res[(short, conv)] = df.set_index("model")
            for _, r in df.iterrows():
                for c, lab in COLMAP.items():
                    N[f"{short}_{conv}_{r['model']}_{lab}"] = f1(r[c])
                    N[f"{short}_ppr_{r['model']}_{lab}"] = f1(r[f"paper_{c}"])
                N[f"{short}_p_{conv}_{r['model']}"] = p3(r["p_EW"])
            if conv == "paper":
                cells = df[pv.COLS].to_numpy() - df[[f"paper_{c}" for c in pv.COLS]].to_numpy()
                lin = df["model"].isin(LINEAR).to_numpy()
                N[f"{short}_mad_all"] = f1(np.abs(cells).mean())
                N[f"{short}_n_models"] = str(len(df))
                if lin.any():
                    N[f"{short}_mad_lin"] = f1(np.abs(cells[lin]).mean())
                    N[f"{short}_within3_lin"] = str(int((np.abs(cells[lin]) <= 3).sum()))
                    N[f"{short}_cells_lin"] = str(int(cells[lin].size))
                # neural networks: range of EW R2_oos, ours and published, and mean |gap|
                nn = df["model"].str.contains(r"(?:^|_)nn\d", regex=True).to_numpy()
                if nn.any():
                    ew = df.loc[nn, ["model", "EW", "paper_EW"]].set_index("model")
                    N[f"{short}_nn_min"], N[f"{short}_nn_max"] = f1(ew.EW.min()), f1(ew.EW.max())
                    N[f"{short}_nn_ppr_min"] = f1(ew.paper_EW.min())
                    N[f"{short}_nn_ppr_max"] = f1(ew.paper_EW.max())
                    N[f"{short}_mad_nn"] = f1(np.abs(cells[nn]).mean())
                    N[f"{short}_nn_n"] = str(int(nn.sum()))
                # all networks incl. group ensembles: how many beat the published value
                allnn = df["model"].str.contains(r"nn\d|grp\d", regex=True)
                N[f"{short}_nnall_n"] = str(int(allnn.sum()))
                N[f"{short}_nnall_above"] = str(int((df.loc[allnn, "EW"] > df.loc[allnn, "paper_EW"]).sum()))
        if (short, "paper") in res and (short, "realised") in res:
            a, b = res[(short, "paper")], res[(short, "realised")]
            common = a.index.intersection(b.index)
            la = (b.loc[common, "EW"] - a.loc[common, "EW"])
            for m, v in la.items():
                N[f"la_{short}_{m}"] = f1(v)
            lin = la[la.index.isin(LINEAR)]
            if len(lin):
                N[f"la_{short}_lin_min"], N[f"la_{short}_lin_max"] = f1(lin.max()), f1(lin.min())
                # size of the drop, as a positive number, for "falls by X to Y pp"
                N[f"la_{short}_lin_drop_min"] = f1(-lin.max())
                N[f"la_{short}_lin_drop_max"] = f1(-lin.min())
        if (short, "paper") in res and (short, "strict") in res:
            a, b = res[(short, "paper")], res[(short, "strict")]
            common = a.index.intersection(b.index)
            N[f"{short}_n_pos_paper"] = str(int((a.loc[common, "EW"] > 0).sum()))
            N[f"{short}_n_pos_strict"] = str(int((b.loc[common, "EW"] > 0).sum()))
            N[f"{short}_n_common"] = str(len(common))

    for p in TABLES.glob("econ_*_cer.csv"):
        _, app, _sample, conv, _ = p.stem.split("_")
        for _, r in pd.read_csv(p).iterrows():
            N[f"cer_{app}_{conv}_{r['model']}_{r['case']}"] = f"{r['CER_gain_pct']:.2f}"
            N[f"cerp_{app}_{conv}_{r['model']}_{r['case']}"] = p3(r["p_DM"])
    for p in TABLES.glob("econ_*_tranche.csv"):
        _, app, _sample, conv, _ = p.stem.split("_")
        for _, r in pd.read_csv(p).iterrows():
            k = f"tr_{app}_{conv}_{r['model']}_{r['maturity']}"
            c = int(r["cost_bp"])
            N[f"{k}_sharpe_c{c}"] = f"{r['sharpe']:.2f}"
            N[f"{k}_mean_c{c}"] = f"{r['ann_mean_pct']:.2f}"
            if c == 0:
                N[f"{k}_mdd"] = f"{r['max_dd_pct']:.1f}"
                N[f"{k}_turnover"] = f"{r['turnover_ann']:.2f}"
                if not pd.isna(r.get("breakeven_bp")):
                    N[f"{k}_be"] = f"{r['breakeven_bp']:.0f}"

    p = TABLES / "extension_subperiods.csv"
    if p.exists():
        df = pd.read_csv(p)
        for _, r in df[df.target == "EW"].iterrows():
            per = slug(r["period"].split("(")[0])
            N[f"ext_{r['region']}_{r['app']}_{r['convention']}_{r['model']}_{per}"] = f1(r["R2oos"])
            N[f"extp_{r['region']}_{r['app']}_{r['convention']}_{r['model']}_{per}"] = p3(r["p_CW"])

    p = TABLES / "realtime.csv"
    if p.exists():
        for _, r in pd.read_csv(p).iterrows():
            N[f"rt_{r['panel']}_{r['model']}"] = f1(r["EW"])
            N[f"rtp_{r['panel']}_{r['model']}"] = p3(r["p_EW"])

    p = TABLES / "importance_groups.csv"  # written by make_figures.py (F6)
    if p.exists():
        imp = pd.read_csv(p).set_index("group")
        for g, r in imp.iterrows():
            for mat in ("2y", "10y"):
                N[f"imp_{slug(g)}_{mat}"] = f"{r[mat]:.0f}"
        for mat in ("2y", "10y"):
            top = imp[mat].sort_values(ascending=False)
            N[f"imp_top1_{mat}"], N[f"imp_top2_{mat}"] = top.index[0].lower(), top.index[1].lower()
            N[f"imp_top2share_{mat}"] = f"{top.iloc[:2].sum():.0f}"

    p = TABLES / "tree_sensitivity.csv"
    if p.exists():
        for _, r in pd.read_csv(p).iterrows():
            N[f"ts_{slug(r['model'])}_leaf{r['min_samples_leaf']}_{r['convention']}"] = f1(r["EW"])

    # expansion / recession split (BBT Tables 3 and 6)
    for app in ("yields", "macro"):
        for conv in ("paper", "strict"):
            f = TABLES / f"econ_{app}_rep_{conv}_regimes.csv"
            if f.exists():
                for _, r in pd.read_csv(f).iterrows():
                    k = f"reg_{app}_{conv}_{r['model']}_{r['maturity']}_{r['regime'].lower()}"
                    N[k] = f1(r["R2oos"])
                    N[f"{k}_n"] = str(int(r["n"]))
    # countercyclicality (BBT Section 6.1): correlation of the 10y NN premium forecast with
    # year-on-year industrial-production growth at the forecast origin, Newey-West(12) p-value
    from scipy.stats import norm

    from brp.data.fredmd import FILES, read_fredmd
    from brp.engine import load
    from brp.evaluate import newey_west_var
    from brp.paths import DATA_RAW

    ip = np.log(read_fredmd(DATA_RAW / FILES["rep"])[0]["INDPRO"])
    ipg = (ip - ip.shift(12)).dropna()
    for app, model in (("yields", "nn1_3"), ("macro", "m_grp1_fwdnet")):
        for conv in ("paper", "strict"):
            fc = load(f"{app}_rep_{conv}_{model}")
            if fc is None:
                continue
            f = pd.Series(fc["f5"].to_numpy(), index=pd.DatetimeIndex(fc["date"]))
            g = ipg.reindex(f.index.to_period("M").to_timestamp("M"))
            g.index = f.index
            ok = f.notna() & g.notna()
            zf = (f[ok] - f[ok].mean()) / f[ok].std(ddof=0)
            zg = (g[ok] - g[ok].mean()) / g[ok].std(ddof=0)
            rho = float((zf * zg).mean())
            u = (zf * zg - rho).to_numpy()
            tstat = rho / np.sqrt(newey_west_var(u, 12) / len(u))
            N[f"cyc_{app}_{conv}"] = f"{100 * rho:.1f}"
            N[f"cycp_{app}_{conv}"] = p3(2 * norm.sf(abs(tstat)))
    (TABLES / "numbers.json").write_text(json.dumps(N, indent=1, sort_keys=True))
    print(f"wrote {len(N)} numbers to {TABLES / 'numbers.json'}")


if __name__ == "__main__":
    main()
