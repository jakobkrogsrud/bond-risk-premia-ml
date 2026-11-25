"""Real-time macro robustness: final-vintage vs. real-time FRED-MD, origins 1999:08-2017:12.

    python scripts/realtime.py --jobs 3

Three panels for the same origins, strict convention (the only real-time-feasible one):
  final     : final 2019-02 vintage, contemporaneous (as in the paper's Table 2)
  final_lag1: final vintage, all series lagged one month (publication lag only)
  realtime  : vintage published at t, all series lagged one month (lag + no revisions)
Output: outputs/forecasts/realtime_<panel>_<model>.csv.gz and outputs/tables/realtime.csv
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from brp import registry  # noqa: E402
from brp.config import HYPER_EVERY  # noqa: E402
from brp.data.datasets import load_app  # noqa: E402
from brp.data.realtime import SERIES_GROUP, RealTimePanel  # noqa: E402
from brp.engine import load, run_recursive, save, summarize  # noqa: E402
from brp.paths import TABLES  # noqa: E402

MODELS = ["m_enet_cp", "m_et", "m_grp1_fwdnet"]
FIRST, LAST = "1999-08", "2019-02"


def run(panel_kind, name):
    tag = f"realtime_{panel_kind}_{name}"
    if load(tag) is not None:
        return tag, "cached"
    t = time.time()
    d = load_app("yields")
    dates = d["dates"]
    rtp = RealTimePanel(dates, d["blocks"]["fwd"], FIRST, LAST)
    origins = d["origins"][d["dates"][d["origins"]] >= pd.Timestamp(FIRST)]
    if panel_kind == "final":
        m = load_app("macro")
        keep = [SERIES_GROUP.get(c, 9) for c in rtp.cols]  # same series as the real-time panel
        from brp.data.fredmd import load_transformed

        full, _ = load_transformed("rep")
        X = full[rtp.cols].reindex(dates).fillna(0.0).to_numpy()
        blocks, blocks_at = {"fwd": m["blocks"]["fwd"], "macro": X}, None
        _ = keep
    elif panel_kind == "final_lag1":
        blocks, blocks_at = rtp.final_blocks(), None
    else:
        blocks, blocks_at = rtp.final_blocks(), rtp
    model = registry.make(name, groups=rtp.groups)
    fc = run_recursive(model, blocks, d["Y"], dates, origins, "strict", hyper_every=HYPER_EVERY,
                       blocks_at=blocks_at)
    save(fc, tag)
    return tag, f"{time.time() - t:.0f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    jobs = [(p, n) for n in MODELS for p in ("final", "final_lag1", "realtime")]
    jobs.sort(key=lambda x: not registry.is_nn(x[1]))
    for tag, msg in Parallel(n_jobs=a.jobs, backend="loky")(delayed(run)(p, n) for p, n in jobs):
        print(tag, msg, flush=True)
    rows = []
    for p, n in jobs:
        fc = load(f"realtime_{p}_{n}")
        s = summarize(fc, ["xr2", "xr3", "xr4", "xr5", "xr7", "xr10"])
        rows.append({"panel": p, "model": n, **{c: s.loc[c, "R2oos"] for c in s.index},
                     "p_EW": s.loc["EW", "p_CW"]})
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "realtime.csv", index=False, float_format="%.4f")
    print(df.round(2).to_string(index=False))
    _ = np


if __name__ == "__main__":
    main()
