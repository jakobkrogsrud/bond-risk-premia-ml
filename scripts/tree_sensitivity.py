"""Tree sensitivity: how much of the trees' R2_oos comes from the look-ahead in the paper design?

Fully grown forests act like nearest-neighbour smoothers. Because forward rates are persistent,
the nearest in-sample rows are the most recent ones, whose (not yet realised) 12-month targets
overlap 11/12 with the target being forecast. Compares leaf sizes under 'paper' and 'realised'.

    python scripts/tree_sensitivity.py [--stride 6]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor  # noqa: E402

from brp.data.datasets import load_app  # noqa: E402
from brp.engine import run_recursive, summarize  # noqa: E402
from brp.models.base import Model  # noqa: E402
from brp.paths import TABLES  # noqa: E402


class Forest(Model):
    inputs = ("fwd",)

    def __init__(self, cls, **kw):
        self.cls, self.kw = cls, kw

    def fit(self, X, Y, *, search, gap):
        self.m = self.cls(n_estimators=300, random_state=0, n_jobs=4, **self.kw).fit(self.flat(X), Y)

    def predict(self, X):
        return self.m.predict(self.flat(X))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=6)
    a = ap.parse_args()
    d = load_app("yields", "rep")
    o = d["origins"][:: a.stride]
    specs = [("Extreme tree", ExtraTreesRegressor, 1), ("Extreme tree", ExtraTreesRegressor, 5),
             ("Extreme tree", ExtraTreesRegressor, 20), ("Random forest", RandomForestRegressor, 1),
             ("Random forest", RandomForestRegressor, 5)]
    rows = []
    for name, cls, leaf in specs:
        for conv in ("paper", "realised"):
            fc = run_recursive(Forest(cls, min_samples_leaf=leaf), d["blocks"], d["Y"], d["dates"], o, conv)
            s = summarize(fc, d["labels"])["R2oos"]
            rows.append({"model": name, "min_samples_leaf": leaf, "convention": conv, **s.round(1).to_dict()})
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(TABLES / "tree_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
