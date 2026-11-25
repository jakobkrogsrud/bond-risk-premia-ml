"""Ridge penalty-grid sensitivity (Annex A): R2_oos (%) of the ridge models for several
alpha grids, paper convention, all origins.

    python scripts/ridge_sensitivity.py      -> outputs/tables/ridge_sensitivity.csv

The default grid (RidgeCV's 0.1/1/10) reproduces Table 1 (10 forward rates). With the
~130 macro predictors of Table 2 it is close to OLS, so the grid matters there.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from brp import registry  # noqa: E402
from brp.config import HYPER_EVERY  # noqa: E402
from brp.data.datasets import load_app  # noqa: E402
from brp.engine import run_recursive, summarize  # noqa: E402
from brp.models.linear import Penalized  # noqa: E402
from brp.paths import TABLES  # noqa: E402

GRIDS = {
    "default (0.1-10)": np.array([0.1, 1.0, 10.0]),
    "wide (1e-2-1e4)": np.logspace(-2, 4, 13),
    "wide (1e-1-1e6)": np.logspace(-1, 6, 15),
}
MODELS = {"yields": ["ridge"], "macro": ["m_ridge_cp", "m_ridge_fw"]}


def main():
    rows = []
    for app, names in MODELS.items():
        d = load_app(app, "rep")
        for name in names:
            for label, grid in GRIDS.items():
                Penalized.RIDGE_ALPHAS = grid
                model = registry.make(name, groups=d.get("groups"), fast=False, seed=0)
                fc = run_recursive(model, d["blocks"], d["Y"], d["dates"], d["origins"],
                                   "paper", hyper_every=HYPER_EVERY,
                                   refit_every=registry.refit_every(name))
                s = summarize(fc, d["labels"])["R2oos"]
                rows.append({"app": app, "model": name, "grid": label,
                             **{k: round(float(v), 1) for k, v in s.items()}})
                print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "ridge_sensitivity.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
