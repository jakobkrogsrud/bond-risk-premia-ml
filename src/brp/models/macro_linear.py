"""Linear and tree models for the "forward rates + macro" application (paper Table 2).

The Cochrane-Piazzesi (CP) factor is re-estimated in every training window: the average
excess return across maturities is regressed on the 10 forward-rate predictors and the
fitted value is the CP factor (paper Section 3.2, "CP factor").
"""

from __future__ import annotations

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler

from brp.models.base import Blocks, Model
from brp.models.linear import Penalized, _ols
from brp.models.trees import Trees


class CPMixin:
    def _fit_cp(self, F, Y):
        self.cp_beta = _ols(F, Y.mean(1))

    def _cp(self, F):
        return (np.column_stack([np.ones(len(F)), F]) @ self.cp_beta)[:, None]


class MacroPCA(Model, CPMixin):
    """OLS of xr on CP factor + selected principal components of the standardized macro panel.

    ``factors``: list of (component index, power), e.g. Ludvigson-Ng (2009) eq. (8):
    F1, F1^3, F3, F4, F8 -> [(0,1),(0,3),(2,1),(3,1),(7,1)].
    """

    inputs = ("fwd", "macro")

    def __init__(self, factors):
        self.factors = factors

    def _F(self, M):
        P = ((M - self.mu) / self.sd) @ self.W
        return np.column_stack([P[:, k] ** p for k, p in self.factors])

    def fit(self, X, Y, *, search, gap):
        M = X["macro"]
        self.mu, self.sd = M.mean(0), np.where(M.std(0) > 0, M.std(0), 1.0)
        _, _, vt = np.linalg.svd((M - self.mu) / self.sd, full_matrices=False)
        kmax = max(k for k, _ in self.factors) + 1
        self.W = vt[:kmax].T
        self._fit_cp(X["fwd"], Y)
        self.beta = _ols(np.column_stack([self._cp(X["fwd"]), self._F(M)]), Y)

    def predict(self, X):
        Z = np.column_stack([self._cp(X["fwd"]), self._F(X["macro"])])
        return np.column_stack([np.ones(len(Z)), Z]) @ self.beta


class MacroPLS(Model, CPMixin):
    """PLS components of the macro panel (per maturity) + CP factor, combined by OLS."""

    inputs = ("fwd", "macro")

    def __init__(self, k=8):
        self.k = k

    def fit(self, X, Y, *, search, gap):
        self._fit_cp(X["fwd"], Y)
        cp = self._cp(X["fwd"])
        self.models, self.betas = [], []
        for m in range(Y.shape[1]):
            pls = PLSRegression(n_components=self.k, scale=True).fit(X["macro"], Y[:, m])
            Z = np.column_stack([cp, pls.transform(X["macro"])])
            self.models.append(pls)
            self.betas.append(_ols(Z, Y[:, m]))

    def predict(self, X):
        cp = self._cp(X["fwd"])
        out = []
        for pls, b in zip(self.models, self.betas):
            Z = np.column_stack([np.ones(len(cp)), cp, pls.transform(X["macro"])])
            out.append(Z @ b)
        return np.column_stack(out)


class WithCP(Model, CPMixin):
    """Wrap a flat model so that it sees [macro, CP factor] instead of [macro, forwards]."""

    inputs = ("fwd", "macro")

    def __init__(self, inner: Model):
        self.inner = inner
        inner.inputs = ("macro", "cp")

    def _blocks(self, X):
        return {"macro": X["macro"], "cp": self._cp(X["fwd"])}

    def fit(self, X, Y, *, search, gap):
        self._fit_cp(X["fwd"], Y)
        self.inner.fit(self._blocks(X), Y, search=search, gap=gap)

    def predict(self, X):
        return self.inner.predict(self._blocks(X))


def make_macro_linear(name: str) -> Model:
    both = ("macro", "fwd")
    if name == "m_pca8":
        return MacroPCA([(k, 1) for k in range(8)])
    if name == "m_pca_ln":
        return MacroPCA([(0, 1), (0, 3), (2, 1), (3, 1), (7, 1)])
    if name == "m_pls8":
        return MacroPLS(8)
    kind = {"ridge": "ridge", "lasso": "lasso", "enet": "enet"}
    for k in kind:
        if name == f"m_{k}_cp":
            return WithCP(Penalized(k))
        if name == f"m_{k}_fw":
            return Penalized(k, inputs=both)
    if name in ("m_gbrt", "m_rf", "m_et"):
        return Trees(name[2:], inputs=both)
    raise KeyError(name)


__all__ = ["make_macro_linear", "Blocks", "StandardScaler"]
