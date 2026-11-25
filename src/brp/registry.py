"""Named model specifications for every row of the paper's Tables 1 and 2.

``make(name, groups=None, fast=False)`` returns a fresh model instance. Names map 1:1 to the
table rows (see ``LABELS``) so that outputs are traceable to the paper.
"""

from __future__ import annotations

import numpy as np

from brp.config import FAST
from brp.models.linear import PCAReg, PLS, Penalized
from brp.models.nn import ArchSpec, NeuralNet, NNConfig
from brp.models.trees import Trees

# ---- Table 1: forward rates only ----------------------------------------------------------
TABLE1 = {
    "pca10": ("PCA (10 components)", lambda: PCAReg(10)),
    "pca5": ("PCA (5 components)", lambda: PCAReg(5)),
    "pca3": ("PCA (3 components)", lambda: PCAReg(3)),
    "pcasq5": ("PCA-squared (5 components)", lambda: PCAReg(5, squared=True)),
    "pcasq3": ("PCA-squared (3 components)", lambda: PCAReg(3, squared=True)),
    "pls5": ("Partial least squares (5 components)", lambda: PLS(5)),
    "pls3": ("Partial least squares (3 components)", lambda: PLS(3)),
    "ridge": ("Ridge", lambda: Penalized("ridge")),
    "lasso": ("Lasso", lambda: Penalized("lasso")),
    "enet": ("Elastic net", lambda: Penalized("enet")),
    "gbrt": ("Gradient boosted tree", lambda: Trees("gbrt")),
    "rf": ("Random forest", lambda: Trees("rf")),
    "et": ("Extreme tree", lambda: Trees("et")),
}
NN_TABLE1 = {
    "nn1_3": ("NN - 1 layer (3 nodes)", (3,)),
    "nn1_5": ("NN - 1 layer (5 nodes)", (5,)),
    "nn1_7": ("NN - 1 layer (7 nodes)", (7,)),
    "nn2_3": ("NN - 2 layer (3 nodes each)", (3, 3)),
    "nn2_5": ("NN - 2 layer (5 nodes each)", (5, 5)),
    "nn2_7": ("NN - 2 layer (7 nodes each)", (7, 7)),
    "nn3_3": ("NN - 3 layer (3 nodes each)", (3, 3, 3)),
    "nn3_5": ("NN - 3 layer (5 nodes each)", (5, 5, 5)),
    "nn3_7": ("NN - 3 layer (7 nodes each)", (7, 7, 7)),
    "nn3_543": ("NN - 3 layer (5,4,3 nodes each)", (5, 4, 3)),
    "nn1_7_lag": ("NN - 1 layer (7 nodes), lagged inputs: t-1:t-11", (7,)),
}

# ---- Table 2: forward rates + macro -------------------------------------------------------
# (inputs: "fwd" = 10 forward rates, "cp" = in-sample CP factor, "macro" = 128 FRED-MD series)
TABLE2_LINEAR = {
    "m_pca8": "PCA - first 8 PC'S",
    "m_pca_ln": "PCA as in Ludvigson and Ng (2009)",
    "m_pls8": "PLS - 8 components",
    "m_ridge_cp": "Ridge (using CP factor)",
    "m_lasso_cp": "Lasso (using CP factor)",
    "m_enet_cp": "Elastic net (using CP factor)",
    "m_ridge_fw": "Ridge (using fwd rates directly)",
    "m_lasso_fw": "Lasso (using fwd rates directly)",
    "m_enet_fw": "Elastic net (using fwd rates directly)",
    "m_gbrt": "Gradient boosted tree",
    "m_rf": "Random forest",
    "m_et": "Extreme tree",
}
NN_TABLE2 = {
    # name: (label, kind, hidden, fwd_net, lr)
    "m_nn1_direct": ("NN 1 layer (32 nodes), fwd rates direct", "direct", (32,), None, 0.01),
    "m_nn2_direct": ("NN 2 layer (32, 16 nodes), fwd rates direct", "direct", (32, 16), None, 0.01),
    "m_nn3_direct": ("NN 3 layer (32, 16, 8 nodes), fwd rates direct", "direct", (32, 16, 8),
                     None, 0.01),
    "m_nn1_fwdnet": ("NN 1 layer (32 nodes), fwd rates net (1 layer: 3 nodes)", "fwdnet", (32,),
                     (3,), 0.01),
    "m_nn2_fwdnet": ("NN 2 layer (32,16, nodes), fwd rates net (1 layer: 3 nodes)", "fwdnet",
                     (32, 16), (3,), 0.01),
    "m_nn3_fwdnet": ("NN 3 layer (32,16, 8 nodes), fwd rates net (1 layer: 3 nodes)", "fwdnet",
                     (32, 16, 8), (3,), 0.01),
    "m_grp1_direct": ("NN 1 layer group ensem (1 node per group), fwd rates direct", "group", (1,),
                      None, 0.015),
    "m_grp1_fwdnet": ("NN 1 layer group ensem (1 node per group), fwd rates net (1 layer: 3 nodes)",
                      "group", (1,), (3,), 0.015),
    "m_grp2_fwdnet": ("NN 2 layer group ensem (2,1 nodes per group / hidden layer), fwd rates net "
                      "(2 layer: 3 nodes)", "group", (2, 1), (3, 3), 0.015),
    "m_grp3_fwdnet": ("NN 3 layer group ensem (3, 2, 1 nodes per group / hidden layer), fwd rates "
                      "net (3 layer: 3 nodes)", "group", (3, 2, 1), (3, 3, 3), 0.015),
}

# All networks are re-trained every month, as in the authors' code. (An earlier 12-month
# compromise for the macro networks was only needed while targets were in decimals, where the
# L1/L2 penalty prevented early stopping; with percent targets a refit takes ~10 s.)
REFIT_EVERY: dict[str, int] = {}


def refit_every(name: str) -> int:
    return REFIT_EVERY.get(name, 1)


LABELS = {k: v[0] for k, v in {**TABLE1, **NN_TABLE1, **NN_TABLE2}.items()}
LABELS.update(TABLE2_LINEAR)


def _nn_cfg(spec: ArchSpec, fast: bool, groups=None, seed: int = 0) -> NNConfig:
    if fast:
        return NNConfig(spec, n_members=FAST["n_members"], n_avg=FAST["n_avg"],
                        epochs=FAST["epochs"], groups=groups, seed=seed)
    return NNConfig(spec, groups=groups, seed=seed)


def make(name: str, groups: np.ndarray | None = None, fast: bool = False, seed: int = 0):
    if name in TABLE1:
        return TABLE1[name][1]()
    if name in NN_TABLE1:
        spec = ArchSpec("mlp", NN_TABLE1[name][1], lr=0.01)
        return NeuralNet(_nn_cfg(spec, fast, seed=seed))
    if name in NN_TABLE2:
        _, kind, hidden, fwd_net, lr = NN_TABLE2[name]
        spec = ArchSpec(kind, hidden, fwd_net=fwd_net, lr=lr, bias_he=(kind != "group"))
        return NeuralNet(_nn_cfg(spec, fast, groups=groups, seed=seed))
    if name in TABLE2_LINEAR:
        from brp.models.macro_linear import make_macro_linear

        return make_macro_linear(name)
    raise KeyError(name)


def is_nn(name: str) -> bool:
    return name in NN_TABLE1 or name in NN_TABLE2
