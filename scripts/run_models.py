"""Run recursive out-of-sample forecasts for a set of models and cache them.

Examples
--------
    python scripts/run_models.py --app yields --convention paper --models all --jobs 7
    python scripts/run_models.py --app yields --convention strict --models pca3 nn1_3
    python scripts/run_models.py --app yields --models all --fast      # quick smoke test

Forecasts are written to outputs/forecasts/<app>_<sample>_<convention>_<model>[_fast].csv.gz
and skipped if they already exist (use --force to recompute).
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from brp import registry  # noqa: E402
from brp.config import FAST, HYPER_EVERY  # noqa: E402
from brp.data.datasets import load_app  # noqa: E402
from brp.engine import load, run_recursive, save, summarize  # noqa: E402
from brp.paths import FORECASTS  # noqa: E402


def tag_for(app, sample, convention, name, fast):
    return f"{app}_{sample}_{convention}_{name}" + ("_fast" if fast else "")


def run_one(app, sample, convention, name, fast, force, seed=0):
    tag = tag_for(app, sample, convention, name, fast)
    if not force and load(tag) is not None:
        return tag, "cached", 0.0
    t = time.time()
    try:
        d = load_app(app, sample, lagged=(name == "nn1_7_lag"))
        origins = d["origins"][:: FAST["oos_stride"]] if fast else d["origins"]
        model = registry.make(name, groups=d.get("groups"), fast=fast, seed=seed)
        imp = [] if registry.is_nn(name) else None
        fc = run_recursive(model, d["blocks"], d["Y"], d["dates"], origins, convention,
                           hyper_every=max(1, HYPER_EVERY // (FAST["oos_stride"] if fast else 1)),
                           refit_every=1 if fast else registry.refit_every(name),
                           importance=imp)
        save(fc, tag)
        if imp:
            arrays = {k: np.stack([x[k] for x in imp]) for k in imp[0]}  # [T, d, M]
            if "groups" in d:
                arrays["groups"] = d["groups"]
            np.savez_compressed(FORECASTS / f"{tag}_importance.npz", **arrays)
        s = summarize(fc, d["labels"])
        return tag, f"EW R2oos={s.loc['EW', 'R2oos']:.1f}%", time.time() - t
    except Exception:
        return tag, "FAILED\n" + traceback.format_exc(), time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", default="yields", choices=["yields", "macro", "macro_lag", "de_yields"])
    ap.add_argument("--sample", default="rep", choices=["rep", "ext"])
    ap.add_argument("--convention", default="paper", choices=["paper", "realised", "strict"])
    ap.add_argument("--models", nargs="+", default=["all"])
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    if a.models == ["all"]:
        if a.app == "yields":
            names = list(registry.TABLE1) + list(registry.NN_TABLE1)
        else:
            names = list(registry.TABLE2_LINEAR) + list(registry.NN_TABLE2)
    else:
        names = a.models
    # longest jobs first for better load balancing
    names = sorted(names, key=lambda n: not registry.is_nn(n))
    print(f"Running {len(names)} models: app={a.app} sample={a.sample} conv={a.convention} "
          f"fast={a.fast} jobs={a.jobs}", flush=True)
    res = Parallel(n_jobs=a.jobs, backend="loky", verbose=0)(
        delayed(run_one)(a.app, a.sample, a.convention, n, a.fast, a.force) for n in names)
    for tag, msg, dt in res:
        print(f"{tag:55s} {dt:8.0f}s  {msg}", flush=True)
    if any("FAILED" in m for _, m, _ in res):
        sys.exit(1)


if __name__ == "__main__":
    main()
