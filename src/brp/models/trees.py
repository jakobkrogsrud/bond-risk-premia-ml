"""Tree ensembles: gradient boosted trees, random forest, extremely randomized trees.

The paper (IA E.3) tunes depth, number of trees and predictor subsampling by validation but
does not publish the grid or code.

* Random forest / extreme trees: one multi-output forest for all maturities, fully grown trees
  (min_samples_leaf = 5), all predictors, 300 trees, refitted monthly, no search. This is the
  specification closest to the published numbers. A time-ordered validation search selects
  shallow trees, which cannot exploit the overlapping not-yet-realised targets of the paper
  design and gives R2_oos about 20 pp lower (documented in the README; see
  ``scripts/tree_sensitivity.py``).
* Gradient boosting: per-maturity models with the grid below, searched on the 85/15 split at
  the 48-month schedule.
"""

from __future__ import annotations

from itertools import product

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor

from brp.models.base import Model
from brp.splits import train_val_split

GRIDS = {
    "rf": {"max_depth": [2, 4, 6, None], "max_features": [0.33, 0.66, 1.0]},
    "et": {"max_depth": [2, 4, 6, None], "max_features": [0.33, 0.66, 1.0]},
    "gbrt": {"max_depth": [1, 2, 3], "learning_rate": [0.01, 0.05, 0.1],
             "n_estimators": [100, 300]},
}


def _make(kind: str, seed: int, n_jobs: int, **hp):
    if kind == "rf":
        return RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=n_jobs,
                                     min_samples_leaf=5, **hp)
    if kind == "et":
        return ExtraTreesRegressor(n_estimators=300, random_state=seed, n_jobs=n_jobs,
                                   min_samples_leaf=5, **hp)
    if kind == "gbrt":
        return GradientBoostingRegressor(random_state=seed, subsample=0.8, **hp)
    raise ValueError(kind)


class Trees(Model):
    def __init__(self, kind: str, inputs=("fwd",), seed: int = 0, n_jobs: int = 1):
        self.kind, self.inputs, self.seed, self.n_jobs = kind, inputs, seed, n_jobs
        self.best: list[dict] | None = None

    def _search(self, Z, Y, gap):
        tr, va = train_val_split(len(Z), gap=gap, rounding="round")
        keys = list(GRIDS[self.kind])
        combos = [dict(zip(keys, v)) for v in product(*GRIDS[self.kind].values())]
        best = []
        for m in range(Y.shape[1]):
            errs = []
            for hp in combos:
                mod = _make(self.kind, self.seed, self.n_jobs, **hp).fit(Z[tr], Y[tr, m])
                errs.append(np.mean((mod.predict(Z[va]) - Y[va, m]) ** 2))
            best.append(combos[int(np.argmin(errs))])
        return best

    def fit(self, X, Y, *, search, gap):
        Z = self.flat(X)
        if self.kind in ("rf", "et"):
            self.models = None
            self.forest = _make(self.kind, self.seed, self.n_jobs, max_depth=None,
                                max_features=1.0).fit(Z, Y)
            return
        if search or self.best is None:
            self.best = self._search(Z, Y, gap)
        self.models = [_make(self.kind, self.seed, self.n_jobs, **self.best[m]).fit(Z, Y[:, m])
                       for m in range(Y.shape[1])]

    def predict(self, X):
        Z = self.flat(X)
        if self.kind in ("rf", "et"):
            return self.forest.predict(Z)
        return np.column_stack([m.predict(Z) for m in self.models])
