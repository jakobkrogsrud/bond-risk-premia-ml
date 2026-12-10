# Bond Risk Premiums with Machine Learning: replication and extension

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jakobkrogsrud/bond-risk-premia-ml/blob/main/notebooks/colab_run.ipynb)

Replication of **Bianchi, Büchner & Tamoni (2021), "Bond Risk Premiums with Machine Learning",
*Review of Financial Studies* 34(2), 1046–1089**, a look-ahead critique and three extensions:

1. **No look-ahead.** The authors' code trains each model on targets that are only realised up
   to 11 months after the forecast date. We rerun the models with only realised targets
   (`realised`) and with an added train/validation embargo (`strict`).
2. **Post-publication sample.** The paper's sample ends in 2018. We extend the US data to 2025,
   covering COVID, the 2022 bond crash and the hiking cycle.
3. **Real-time macro data.** FRED-MD as it was published at each forecast origin (317 monthly
   vintages), against the final vintage with and without a one-month publication lag.
4. **German Bunds.** The same design applied to the Bundesbank zero curve, 1972–2026.

**Headline result.** Under the authors' design we reproduce the paper's ranking: networks and
forests far ahead of linear models. Under the strict design none of the 24 forward-rate models
and 1 of 14 macro models beats the historical mean, and the economic gains turn negative.

The economic evaluation also adds an implementable trading version: 12 overlapping tranches,
monthly returns, turnover, transaction costs, Sharpe ratio and drawdowns.

## Quick start

```bash
# Python 3.11
pip install -e .                 # or: uv sync
python run_all.py                # downloads data, rebuilds all outputs from the shipped forecasts
python run_all.py --fast         # smoke test of the estimation pipeline (*_fast files), ~15 min
python -m pytest -q              # unit tests
```

`run_all.py` reuses the forecasts in `outputs/forecasts` (about 25 MB), so the default run only
recomputes the economic evaluation, tables, figures, `outputs/tables/numbers.json` and the Word
manuscript. To re-estimate everything, delete `outputs/forecasts/*.csv.gz`: about 200
model-hours, roughly a day on 8 cores. On Google Colab, open `notebooks/colab_run.ipynb`.

## Data

| Data | Source | Access |
|---|---|---|
| US zero-coupon yields, 1–360 months, monthly 1961–2025 | Liu & Wu (2021, JFE), author website | automatic |
| FRED-MD macro panel, 2019-02 vintage (127 series) + all vintages 1999-08–2025-12 | McCracken & Ng (2016), St. Louis Fed | automatic |
| NBER recession indicator (USREC) | FRED | automatic |
| GSW yield curve (robustness) | Federal Reserve | automatic |
| German zero-coupon yields 1–10y, month-end, 1972–2026 | Deutsche Bundesbank (Svensson) | automatic |

`data/raw/checksums.txt` records the SHA-256 of the exact files behind the reported results.

## Design (and how it maps to the authors' code)

| Element | Implementation | Where |
|---|---|---|
| Target | 1-year log excess return on 2, 3, 4, 5, 7, 10-year zeros, plus the equally weighted (EW) portfolio | `src/brp/data/yields.py` |
| Predictors | 1-year yield + 9 forward rates; FRED-MD transformed with McCracken–Ng codes, 8 groups | `yields.py`, `fredmd.py` |
| OOS scheme | Expanding window, forecast origins 1989:01–2017:12, refit every month | `src/brp/engine.py` |
| Conventions | `paper` = authors' code (train on rows < t); `realised` = only targets realised by t; `strict` = realised plus an 11-row embargo between training and validation | `src/brp/splits.py` |
| Neural nets | 100 seeds; average of the 10 best by validation loss; per-seed grid (dropout × L1L2) searched every 48 months; monthly warm-start retraining; SGD-Nesterov with Keras decay; early stopping (patience 20); BatchNorm before a linear multi-output layer | `src/brp/models/nn.py` |
| Linear / trees | PCA, PLS, ridge/lasso/elastic net (85/15 time-ordered validation), GBRT/RF/extra trees | `src/brp/models/` |
| Evaluation | Campbell–Thompson R²_oos, Clark–West (HAC 12), DM/HLN | `src/brp/evaluate.py` |
| Economic value | Mean-variance γ = 5, EWMA covariance of forecast errors (decay 0.05), weights in [−1, 2], CER gains; tranche strategy with costs | `src/brp/portfolio.py` |

The neural networks are trained as one *batched* ensemble: the 100 seeds share a tensor with a
leading "member" axis. Each member keeps its own initialisation, dropout masks, hyperparameters,
BatchNorm statistics and early stopping. This is equivalent to the authors' 100 separate Keras
models, but makes the monthly-refit design feasible on a laptop CPU.

### Deviations from the paper (all deliberate, all documented)

- **Look-ahead** (see above): the replication uses the authors' convention, and the strict variant
  is reported alongside it.
- **Yield data vintage:** the paper used the 2019 working-paper version of the Liu–Wu curve; we
  use the current file. Linear-model R²_oos differ by about 2–3 pp on average for this reason.
- **Target units for the networks:** the authors' code does not say what units the excess
  returns are in. The Keras L1/L2 penalty is not scale-free. With returns in decimals the
  penalty dominates the MSE and every network collapses to the historical mean (EW
  R²_oos ≈ −2%). With returns in percent, the networks reach the published range (EW R²_oos
  12–21% vs. 8–23% in the paper). Networks are therefore fitted on percent returns
  (`NNConfig.y_scale = 100`). The decimal runs are kept as a sensitivity check. This shows that
  an undocumented units choice switches the paper's headline result on or off.
- **Mini-batch order** is shared across the 100 ensemble members; everything else is
  member-specific.
- **Tree specifications** are not published. Random forest and extreme trees are fully grown
  multi-output forests (leaf size 5), which come closest to the published numbers. A
  validation-searched grid picks shallow trees and loses about 20 pp of R²_oos. The reason is
  informative: deep trees act as nearest-neighbour smoothers that pick up the overlapping,
  not-yet-realised targets in the paper design (`scripts/tree_sensitivity.py`). Gradient
  boosting uses the grid in `src/brp/models/trees.py`.
- **FRED-MD outliers:** after the stationarity transforms, McCracken–Ng's own rule (more than
  10 IQR from the median → previous value) is applied. Without it, a non-borrowed-reserves spike
  in 2008-02 destroys the ridge results.
- **FRED-MD groups** follow McCracken–Ng's own list (20 price series). The paper reports 16, plus
  4 unclassified series.

## Repository map

```
scripts/download_data.py   public data + checksums
scripts/run_models.py      recursive forecasts for any model / application / convention (cached)
scripts/queue_pool.py      every reported forecast in one worker pool, then all outputs
scripts/econ.py            Tables 3, 5, 6 + tranche strategy
scripts/extension.py       2018-2025 and German Bunds, subperiods
scripts/realtime.py        real-time FRED-MD vintages
scripts/tree_sensitivity.py, scripts/ridge_sensitivity.py   specification sensitivity
scripts/make_tables.py     replication tables (ours vs paper; paper vs realised vs strict)
scripts/make_figures.py    manuscript figures
scripts/make_numbers.py    every number quoted in the manuscript -> outputs/tables/numbers.json
scripts/make_manuscript.py manuscript/manuscript.md + numbers -> Word document
run_all.py                 runs everything in order
tests/                     identities, look-ahead guards, metric fidelity vs. the authors' code
```

## Tests

```bash
python -m pytest -q
```

These cover:
- **Data identities:** forward rates add up to yields, and monthly tranche returns add up to the
  annual excess return.
- **Look-ahead guards:** the strict split never uses a target realised after *t*, and the paper
  split uses exactly 11 such targets.
- **Agreement with the authors' code:** our R²_oos matches the authors' `R2OOS` function.
- **Economic value and real-time data:** the CER test has the right direction, and the real-time
  panel keeps each vintage's last observation.

## Use of generative AI

Claude Code (Anthropic, https://claude.com/claude-code) was used to plan the project, write and
debug most of the code and tests, read the authors' replication code, and draft the manuscript
and slides. Its output was cross-checked against the published paper, the authors' code and the
unit tests. The full acknowledgement, with the prompts used, is in the manuscript's "Use of
Generative AI" section. The author reviewed and is responsible for all code, results and
interpretation.
