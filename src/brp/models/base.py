"""Common model interface used by the recursive engine.

Inputs arrive as a dict of 2-D blocks, e.g. ``{"fwd": (n, 10), "macro": (n, K)}`` so that
architectures can treat forward rates and macro variables differently. Targets ``Y`` are
(n, M) with one column per bond maturity; every model returns an (n_test, M) forecast.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

Blocks = dict[str, np.ndarray]


class Model(ABC):
    #: blocks this model consumes, in the order they are concatenated for "flat" models
    inputs: tuple[str, ...] = ("fwd",)

    def flat(self, X: Blocks) -> np.ndarray:
        return np.concatenate([X[k] for k in self.inputs], axis=1)

    @abstractmethod
    def fit(self, X: Blocks, Y: np.ndarray, *, search: bool, gap: int) -> None:
        """Fit on all available in-sample rows.

        ``search``: whether to (re-)run the hyperparameter search at this origin.
        ``gap``: embargo rows between the training and validation blocks.
        """

    @abstractmethod
    def predict(self, X: Blocks) -> np.ndarray: ...
