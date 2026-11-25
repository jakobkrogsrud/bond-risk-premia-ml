"""Assemble model-ready datasets for each application.

Returns a dict with: blocks (dict of predictor arrays), Y (targets), dates, origins
(positional OOS forecast origins), labels (target names) and, for macro applications,
groups (McCracken-Ng group id per macro column).
"""

from __future__ import annotations

import numpy as np

from brp.config import EXTENSION, LW_FILE, REPLICATION
from brp.data.yields import FWD_COLS, XR_COLS, build_yields_dataset, lagged_forwards


def _sample(sample: str) -> dict:
    return {"rep": REPLICATION, "ext": EXTENSION}[sample]


def load_app(app: str, sample: str = "rep", lagged: bool = False) -> dict:
    if app == "de_yields":
        return _load_bunds()
    s = _sample(sample)
    df = build_yields_dataset(LW_FILE, s["start"], s["end_origin"])
    fwd = lagged_forwards(LW_FILE, s["start"], s["end_origin"]) if lagged else df[FWD_COLS].to_numpy()
    out = {
        "Y": df[XR_COLS].to_numpy(),
        "dates": df.index,
        "origins": np.arange(int(np.argmax(df.index == s["oos_start"])), len(df)),
        "labels": list(XR_COLS),
        "blocks": {"fwd": fwd},
        "frame": df,
    }
    if app in ("macro", "macro_lag"):
        from brp.data.fredmd import macro_panel

        X, groups = macro_panel(df.index, sample=sample, lag_nonmarket=(app == "macro_lag"))
        out["blocks"]["macro"] = X
        out["groups"] = groups
    return out


def _load_bunds() -> dict:
    from brp.config import BUNDS
    from brp.data.bunds import load_bund_curve
    from brp.data.yields import excess_returns, forwards

    curve = load_bund_curve()
    df = forwards(curve).join(excess_returns(curve)).loc[BUNDS["start"]:BUNDS["end_origin"]]
    return {
        "Y": df[XR_COLS].to_numpy(),
        "dates": df.index,
        "origins": np.arange(int(np.argmax(df.index == BUNDS["oos_start"])), len(df)),
        "labels": list(XR_COLS),
        "blocks": {"fwd": df[FWD_COLS].to_numpy()},
        "frame": df,
    }
