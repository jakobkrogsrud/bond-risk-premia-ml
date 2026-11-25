"""Which rows may be used to train a model at forecast origin i.

Rows are positional indices into a dataset where row s holds predictors x_s and the target
xr over (s, s+12], realised at s+12 (see ``brp.data.yields.excess_returns``).

Two conventions:

* ``"paper"``  - replicates the authors' code (ModelComparison_Rolling.py / NNFuncBib.py):
  the model at origin i is trained on all rows s < i. The targets of rows i-11..i-1 are
  realised only *after* i, so this uses up to 11 months of future returns. The authors
  describe it as an "economic agents know" framework (Internet Appendix C.6).
* ``"strict"`` - real-time feasible: only rows whose target is realised by i, i.e.
  s <= i - 12. Inside the training window an 11-row embargo separates the training and
  validation parts so that no training target overlaps the validation period.
"""

from __future__ import annotations

import numpy as np

H = 12
# "realised" = strict training rows but no train/validation embargo (decomposition only)
CONVENTIONS = ("paper", "realised", "strict")


def train_rows(i: int, convention: str, first: int = 0) -> np.ndarray:
    """Positional rows usable for fitting at origin ``i``."""
    if convention == "paper":
        last = i - 1
    elif convention in ("strict", "realised"):
        last = i - H
    else:
        raise ValueError(f"unknown convention {convention!r}")
    if last < first:
        raise ValueError("no training rows available at this origin")
    return np.arange(first, last + 1)


def embargo(convention: str) -> int:
    """Rows dropped between the training and validation blocks."""
    return H - 1 if convention == "strict" else 0


def train_val_split(n: int, val_frac: float = 0.15, gap: int = 0,
                    rounding: str = "round") -> tuple[np.ndarray, np.ndarray]:
    """Consecutive split of ``n`` in-sample rows into train (first) and validation (last).

    ``rounding="round"`` mimics the authors' elastic net (``int(np.round(n*0.85))``);
    ``rounding="keras"`` mimics Keras ``validation_split`` (``int(n*(1-0.15))``).
    ``gap`` rows at the end of the training block are dropped (embargo).
    """
    if rounding == "round":
        n_train = int(np.round(n * (1 - val_frac)))
    elif rounding == "keras":
        n_train = int(n * (1.0 - val_frac))
    else:
        raise ValueError(rounding)
    tr = np.arange(0, max(n_train - gap, 1))
    va = np.arange(n_train, n)
    return tr, va
