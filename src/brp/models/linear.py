"""Linear forecasting models: PCA regression, PLS, ridge, lasso, elastic net, OLS.

Validation for penalised models follows the authors' ``ElasticNet_Exog_Plain``: a single
consecutive split, last 15% of the in-sample rows for validation, then a refit on all rows
with the selected penalty (sklearn *CV refit behaviour). An optional embargo removes rows
between the training and validation blocks.
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNetCV, LassoCV, Ridge
from sklearn.preprocessing import StandardScaler

from brp.models.base import Blocks, Model
from brp.splits import train_val_split

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def _ols(Z: np.ndarray, Y: np.ndarray) -> np.ndarray:
    Z1 = np.column_stack([np.ones(len(Z)), Z])
    beta, *_ = np.linalg.lstsq(Z1, Y, rcond=None)
    return beta


class OLS(Model):
    def __init__(self, inputs=("fwd",)):
        self.inputs = inputs

    def fit(self, X, Y, *, search, gap):
        self.beta = _ols(self.flat(X), Y)

    def predict(self, X):
        Z = self.flat(X)
        return np.column_stack([np.ones(len(Z)), Z]) @ self.beta


class PCAReg(Model):
    """Regress each excess return on the first k principal components of the inputs.

    ``standardize=False`` extracts PCs from the covariance matrix of the raw forward rates
    (the usual term-structure convention: level/slope/curvature); ``squared=True`` adds
    the squared PCs as regressors (paper's "PCA-squared").
    """

    def __init__(self, k: int, squared: bool = False, standardize: bool = False,
                 inputs=("fwd",)):
        self.k, self.squared, self.standardize, self.inputs = k, squared, standardize, inputs

    def _pcs(self, Z):
        Zc = (Z - self.mu) / self.sd
        return Zc @ self.W

    def _design(self, P):
        return np.column_stack([P, P**2]) if self.squared else P

    def fit(self, X, Y, *, search, gap):
        Z = self.flat(X)
        self.mu = Z.mean(0)
        self.sd = Z.std(0, ddof=0) if self.standardize else np.ones(Z.shape[1])
        _, _, vt = np.linalg.svd((Z - self.mu) / self.sd, full_matrices=False)
        self.W = vt[: self.k].T
        self.beta = _ols(self._design(self._pcs(Z)), Y)

    def predict(self, X):
        D = self._design(self._pcs(self.flat(X)))
        return np.column_stack([np.ones(len(D)), D]) @ self.beta


class PLS(Model):
    """Partial least squares (PLS1 per maturity, as described in Internet Appendix E.1)."""

    def __init__(self, k: int, inputs=("fwd",)):
        self.k, self.inputs = k, inputs

    def fit(self, X, Y, *, search, gap):
        Z = self.flat(X)
        self.models = [PLSRegression(n_components=self.k, scale=True).fit(Z, Y[:, m])
                       for m in range(Y.shape[1])]

    def predict(self, X):
        Z = self.flat(X)
        return np.column_stack([m.predict(Z).ravel() for m in self.models])


class Penalized(Model):
    """Ridge / lasso / elastic net with a single time-ordered validation split."""

    # scikit-learn RidgeCV default grid. A wide grid (1e-4..1e4) gives much less negative
    # R2_oos than published (2y: -12% vs -40%); the default grid reproduces Table 1 closely
    # (EW -9.3% vs -9.9%), so the authors most likely used RidgeCV defaults.
    RIDGE_ALPHAS = np.array([0.1, 1.0, 10.0])

    def __init__(self, kind: str, inputs=("fwd",)):
        assert kind in ("ridge", "lasso", "enet")
        self.kind, self.inputs = kind, inputs

    def fit(self, X, Y, *, search, gap):
        Z = self.flat(X)
        self.scaler = StandardScaler().fit(Z)
        Zs = self.scaler.transform(Z)
        tr, va = train_val_split(len(Zs), gap=gap, rounding="round")
        cv = [(tr, va)]
        self.models = []
        for m in range(Y.shape[1]):
            y = Y[:, m]
            if self.kind == "enet":
                mod = ElasticNetCV(cv=cv, max_iter=5000, l1_ratio=[.1, .3, .5, .7, .9],
                                   random_state=42).fit(Zs, y)
            elif self.kind == "lasso":
                mod = LassoCV(cv=cv, max_iter=5000, random_state=42).fit(Zs, y)
            else:
                errs = []
                for a in self.RIDGE_ALPHAS:
                    r = Ridge(alpha=a).fit(Zs[tr], y[tr])
                    errs.append(np.mean((r.predict(Zs[va]) - y[va]) ** 2))
                mod = Ridge(alpha=self.RIDGE_ALPHAS[int(np.argmin(errs))]).fit(Zs, y)
            self.models.append(mod)

    def predict(self, X):
        Zs = self.scaler.transform(self.flat(X))
        return np.column_stack([m.predict(Zs) for m in self.models])
