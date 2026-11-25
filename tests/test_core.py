"""Core correctness tests: data identities, look-ahead guards, metric fidelity."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brp.config import LW_FILE, REPLICATION  # noqa: E402
from brp.data.yields import (FWD_COLS, XR_COLS, annual_curve, build_yields_dataset,  # noqa: E402
                             load_liu_wu)
from brp.engine import run_recursive  # noqa: E402
from brp.evaluate import clark_west, newey_west_var, r2oos  # noqa: E402
from brp.models.linear import OLS  # noqa: E402
from brp.portfolio import tranche_monthly_returns  # noqa: E402
from brp.splits import embargo, train_rows, train_val_split  # noqa: E402

needs_data = pytest.mark.skipif(not LW_FILE.exists(), reason="Liu-Wu file not downloaded")


@pytest.fixture(scope="module")
def ds():
    return build_yields_dataset(LW_FILE, REPLICATION["start"], REPLICATION["end_origin"])


# ---- data identities ----------------------------------------------------------------------
@needs_data
def test_forwards_sum_to_yield(ds):
    # sum_{k=1..n} f^(k) = n * y^(n) with f^(1) = y1
    curve = annual_curve(load_liu_wu(LW_FILE)).loc[ds.index]
    for n in (2, 5, 10):
        s = ds["y1"] + sum(ds[f"f{k}"] for k in range(2, n + 1))
        np.testing.assert_allclose(s, n * curve[f"y{n}"], atol=1e-12)


@needs_data
def test_target_realised_twelve_months_later(ds):
    lag = (ds["realised"].dt.to_period("M") - ds.index.to_period("M")).apply(lambda x: x.n)
    assert (lag == 12).all()


@needs_data
def test_tranche_returns_sum_to_annual_excess_return(ds):
    ym = load_liu_wu(LW_FILE)
    dates = ds.index[200:260]
    for j, n in enumerate((2, 5, 10)):
        R = tranche_monthly_returns(ym, n, dates)
        np.testing.assert_allclose(R.sum(1), ds.loc[dates, f"xr{n}"], atol=1e-10)


# ---- look-ahead guards --------------------------------------------------------------------
@needs_data
def test_strict_rows_only_use_realised_targets(ds):
    for i in (300, 400, 556):
        rows = train_rows(i, "strict")
        assert ds["realised"].iloc[rows].max() <= ds.index[i]


@needs_data
def test_paper_rows_do_use_unrealised_targets(ds):
    # documents the look-ahead in the authors' design: 11 training targets end after t
    i = 400
    rows = train_rows(i, "paper")
    n_future = (ds["realised"].iloc[rows] > ds.index[i]).sum()
    assert n_future == 11


def test_embargo_separates_train_and_validation():
    tr, va = train_val_split(300, gap=embargo("strict"))
    assert va[0] - tr[-1] - 1 == 11  # 11 rows dropped => last train target ends at first val origin
    tr, va = train_val_split(300, gap=embargo("paper"))
    assert va[0] == tr[-1] + 1


# ---- metric fidelity vs. the authors' code -----------------------------------------------
def _authors_r2oos(y_true, y_forecast):  # verbatim logic of ModelComparison_Rolling.R2OOS
    y_condmean = np.divide(y_true.cumsum(), (np.arange(y_true.size) + 1))
    y_condmean = np.insert(y_condmean, 0, np.nan)[:-1]
    y_condmean[np.isnan(y_forecast)] = np.nan
    return 1 - np.nansum(np.square(y_true - y_forecast)) / np.nansum(np.square(y_true - y_condmean))


@needs_data
def test_r2oos_matches_authors_function(ds):
    Y = ds[XR_COLS].to_numpy()
    blocks = {"fwd": ds[FWD_COLS].to_numpy()}
    origins = np.arange(int(np.argmax(ds.index == REPLICATION["oos_start"])), len(ds))
    fc = run_recursive(OLS(), blocks, Y, ds.index, origins, "paper")
    for m in range(Y.shape[1]):
        full = np.full(len(ds), np.nan)
        full[origins] = fc[f"f{m}"].to_numpy()
        ours = r2oos(fc[f"y{m}"], fc[f"f{m}"], fc[f"b{m}"])
        assert ours == pytest.approx(_authors_r2oos(Y[:, m].copy(), full), abs=1e-10)


def test_newey_west_zero_lags_is_sample_variance():
    rng = np.random.default_rng(0)
    u = rng.standard_normal(500)
    u -= u.mean()
    assert newey_west_var(u, 0) == pytest.approx(np.mean(u**2))


def test_clark_west_detects_good_forecast():
    rng = np.random.default_rng(1)
    signal = rng.standard_normal(400)
    y = signal + 0.5 * rng.standard_normal(400)
    assert clark_west(y, signal, np.zeros(400)) < 0.01
    assert r2oos(y, signal, np.zeros(400)) > 0.5


def test_tranche_strategy_shapes():
    from brp.portfolio import tranche_strategy

    w = np.ones(30)
    R = np.full((30, 12), 0.001)
    out = tranche_strategy(w, R, cost_bp=0)
    assert len(out) == 19 and np.allclose(out.gross, 0.001)
    assert pd.Series(out.turnover).iloc[:-1].eq(0).all()


def test_cer_dm_pvalue_small_when_model_beats_eh():
    """CER test direction: a near-perfect forecast must beat EH with p < 0.05."""
    from brp.portfolio import cer_table

    rng = np.random.default_rng(0)
    T, M = 300, 2
    y = 0.01 + 0.05 * rng.standard_normal((T, M))
    cols = {}
    for m in range(M):
        f = y[:, m] + 0.01 * rng.standard_normal(T)
        cols[f"f{m}"], cols[f"b{m}"], cols[f"y{m}"] = f, np.full(T, 0.01), y[:, m]
    fc = pd.DataFrame(cols)
    res = cer_table({"oracle": fc}, fallback=np.full((M, M), 0.05 ** 2), cases=(("All", None),))
    assert res.CER_gain_pct.iloc[0] > 0
    assert res.p_DM.iloc[0] < 0.05


def test_realtime_lag1_keeps_last_vintage_observation():
    # a vintage labelled t ends at t-1; the origin row t must carry that value, not 0
    from brp.data.realtime import panel_lag1

    dates = pd.date_range("2000-01-31", periods=6, freq="ME")
    vint = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=dates[:5])
    X = panel_lag1(vint, dates)
    assert X[5, 0] == 5.0 and X[1, 0] == 1.0 and X[0, 0] == 0.0
    # history before the first sample date still feeds the first row
    X2 = panel_lag1(vint, dates[2:])
    assert X2[0, 0] == 2.0
