"""Extensions: post-publication US sample (to 2025) and German Bunds; subperiod analysis.

    python scripts/extension.py --jobs 7 [--skip-macro]

Key models only (compute tiering, SPEC section 4.4):
  yields: EH (implicit), PCA(3), elastic net, extreme trees, NN 1 layer (3 nodes)
  macro : elastic net (CP), extreme trees, NN group-ensemble + fwd net
Runs both the paper and the strict convention. Output: outputs/tables/extension_subperiods.csv
and extension.md.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from brp.data.yields import XR_COLS  # noqa: E402
from brp.engine import load  # noqa: E402
from brp.evaluate import clark_west, r2oos  # noqa: E402
from brp.paths import TABLES  # noqa: E402

KEY = {"yields": ["pca3", "enet", "et", "nn1_3"],
       "de_yields": ["pca3", "enet", "et", "nn1_3"],
       "macro": ["m_enet_cp", "m_et", "m_grp1_fwdnet"]}
PERIODS = {
    "US": [("1989-01", "2006-12", "Pre-GFC (origins 1989-2006)"),
           ("2007-01", "2014-12", "GFC & ZLB (2007-2014)"),
           ("2015-01", "2017-12", "Normalisation (2015-2017)"),
           ("2018-01", "2024-12", "Post-publication (2018-2024)"),
           ("2021-01", "2022-12", "Inflation shock (2021-2022)"),
           ("1989-01", "2017-12", "Paper OOS (1989-2017)"),
           ("1989-01", "2024-12", "Full (1989-2024)")],
    "DE": [("1990-01", "2006-12", "Pre-GFC (1990-2006)"),
           ("2007-01", "2014-12", "GFC & euro crisis (2007-2014)"),
           ("2015-01", "2021-12", "Negative rates (2015-2021)"),
           ("2018-01", "2025-10", "Post-publication (2018-2025)"),
           ("1990-01", "2025-10", "Full (1990-2025)")],
}


def run(app, sample, conv, models, jobs):
    cmd = [sys.executable, "scripts/run_models.py", "--app", app, "--sample", sample,
           "--convention", conv, "--jobs", str(jobs), "--models", *models]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def subperiods(app, sample, conv, models, region):
    rows = []
    for name in models:
        fc = load(f"{app}_{sample}_{conv}_{name}")
        if fc is None:
            continue
        d = pd.DatetimeIndex(fc["date"])
        F = fc[[f"f{m}" for m in range(6)]].to_numpy()
        B = fc[[f"b{m}" for m in range(6)]].to_numpy()
        Y = fc[[f"y{m}" for m in range(6)]].to_numpy()
        for a, b, lab in PERIODS[region]:
            mask = (d >= pd.Timestamp(a)) & (d <= pd.Timestamp(b) + pd.offsets.MonthEnd(0))
            if mask.sum() < 12:
                continue
            for m, col in [(0, "2y"), (5, "10y"), (None, "EW")]:
                if m is None:
                    y, f, bb = Y[mask].mean(1), F[mask].mean(1), B[mask].mean(1)
                else:
                    y, f, bb = Y[mask, m], F[mask, m], B[mask, m]
                rows.append({"region": region, "app": app, "convention": conv, "model": name,
                             "period": lab, "n": int(mask.sum()), "target": col,
                             "R2oos": 100 * r2oos(y, f, bb), "p_CW": clark_west(y, f, bb)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=7)
    ap.add_argument("--skip-macro", action="store_true")
    ap.add_argument("--no-run", action="store_true", help="only tabulate cached forecasts")
    a = ap.parse_args()
    specs = [("yields", "ext", "US"), ("de_yields", "rep", "DE")]
    if not a.skip_macro:
        specs.append(("macro", "ext", "US"))
    rows = []
    for app, sample, region in specs:
        for conv in ("paper", "strict"):
            if not a.no_run:
                run(app, sample, conv, KEY[app], a.jobs)
            rows += subperiods(app, sample, conv, KEY[app], region)
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "extension_subperiods.csv", index=False, float_format="%.4f")
    piv = df[df.target == "EW"].pivot_table(index=["region", "app", "model", "period"],
                                            columns="convention", values="R2oos")
    try:  # to_markdown needs the optional 'tabulate' package
        body = piv.round(1).to_markdown()
    except ImportError:
        body = piv.round(1).to_string()
    md = ["# Extension: R2_oos (%) of the EW portfolio by subperiod", "", body]
    (TABLES / "extension.md").write_text("\n".join(md), encoding="utf-8")
    print(piv.round(1).to_string())


if __name__ == "__main__":
    main()
