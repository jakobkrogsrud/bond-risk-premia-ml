# Bond Risk Premia with Machine Learning: A Replication, a Look-Ahead Critique and Three Extensions

**Jakob Krogsrud**

Capstone Project · Type B: Replication & Extension

AI for Finance · BBA · December 2026

Word count (main text, excluding abstract, tables, figures, references and annexes): {{word_count}}

Code: https://github.com/jakobkrogsrud/bond-risk-premia-ml

## Abstract

I replicate Bianchi, Büchner and Tamoni (2021, *Review of Financial Studies*), who report that neural networks forecast one-year excess returns on US Treasury bonds with out-of-sample R² of up to 34% when they combine forward rates with a large macroeconomic panel. Using only public data and the authors' published code as a guide, I reproduce the linear models of their Table 1 to within {{t1_mad_lin}} percentage points (pp) on average, and their tree and neural-network results under the authors' estimation design. The authors' code, however, trains each model on twelve-month returns that are not yet realised at the forecast date. Removing this look-ahead lowers the R²_oos of the linear models by {{la_t1_lin_drop_min}} to {{la_t1_lin_drop_max}} pp and turns the random forest from {{t1_paper_rf_EW}}% to {{t1_realised_rf_EW}}%. I then test three new contexts: the post-publication period 2018–2025, real-time FRED-MD vintages, and German Bunds. Under a strict real-time design, none of the {{t1_n_common}} forward-rate models and only one of {{t2_n_common}} macro models (the group-ensemble network, {{t2_strict_m_grp1_fwdnet_EW}}%) beats the historical mean, and the networks' certainty-equivalent gains turn negative. The same holds on German Bunds over 1990–2025, and the one positive macro network fails after publication.

## 1. Introduction and Business Problem

The expectations hypothesis (EH) says that the expected excess return from holding a long-term government bond for one year, rather than a one-year bill, is constant. If it is, the shape of the yield curve only reflects expected future short rates, and bond risk premia cannot be forecast. A large literature disagrees: forward-rate spreads (Fama and Bliss, 1987; Cochrane and Piazzesi, 2005) and macroeconomic factors (Ludvigson and Ng, 2009) predict bond excess returns in sample. Whether they do so out of sample, and in a way an investor can use, is the question that matters for practice. Time-varying bond risk premia drive the duration decisions of asset managers, the hedging policies of pension funds and insurers, central banks' estimates of the term premium, and the cost of government debt.

Bianchi, Büchner and Tamoni (2021, hereafter BBT) bring machine learning to this question. They compare principal components, partial least squares, penalised regressions, tree ensembles and neural networks (NNs) on two predictor sets: ten forward rates, and the forward rates plus 128 FRED-MD macro series. Their headline result is that NNs reach an out-of-sample R² (R²_oos) of 23% with forward rates alone and 34% with macro data, against small or negative values for the linear methods, and that these forecasts raise a mean-variance investor's certainty-equivalent return by up to 5% per year.

Machine learning has a clear motivation here. Classical approaches compress the data without looking at the target (PCA on yields, or Ludvigson–Ng factors of the macro panel). Supervised methods can instead select the information that predicts returns. Term-structure theory with regime switches, the lower bound on rates or habit formation also implies non-linear links between the state of the economy and risk premia, and linear regressions cannot capture these.

This project makes three contributions. First, I rebuild the full pipeline from public sources and reproduce BBT's results under their design. Second, reading the authors' code, I find that each model is trained on returns that end up to eleven months after the forecast date. I measure how much of the reported predictability depends on this. Third, I take the models to three settings the authors could not tune for: 2018–2025 (COVID, the 2022 bond crash), macro data as it was actually published, and the German government bond market.

## 2. Data and Methodology

### 2.1 Data

All data are public and are downloaded by one script that stores SHA-256 checksums (see the repository). Zero-coupon Treasury yields for maturities of 1 to 10 years come from Liu and Wu (2021), BBT's source, at monthly frequency from 1971:08. From log prices p_t^(n) I compute one-year forward rates f_t^(n) and the target, the log excess return xr_{t+1}^(n) = p_{t+1}^(n−1) − p_t^(n) − y_t^(1), for n ∈ {2, 3, 4, 5, 7, 10}, plus their equally weighted average (EW). The macro panel is the 2019-02 vintage of FRED-MD (McCracken and Ng, 2016). It has 127 series (BBT report 128; the VXO index has since been dropped), transformed to stationarity with the official codes and grouped into eight categories. NBER recession dates come from FRED. For the extensions I use the current FRED-MD file, all 317 monthly vintages from 1999-08 to 2025-12, and the Bundesbank's month-end Svensson zero-coupon yields for German Federal securities (1972:09–2026:10).

### 2.2 Forecasting design

I follow the authors' code exactly unless noted. Forecasts are recursive with an expanding window. The first forecast origin is 1989:01 and the last 2017:12, which gives 348 out-of-sample forecasts of returns realised between 1990:01 and 2018:12. The benchmark is the historical mean of the excess return (the EH forecast), computed from the same rows as each model. R²_oos = 1 − Σ(xr − x̂r)² / Σ(xr − x̄r)², and significance is tested with the one-sided Clark–West (2007) statistic using Newey–West standard errors with 12 lags. Hyperparameters are chosen on the last 15% of each training window, at the first origin and every 48 months thereafter, and all models are re-estimated every month.

The model menu matches BBT: PCA and PLS regressions, ridge, lasso and elastic net, gradient-boosted trees, random forests and extremely randomised trees, and feed-forward NNs with one to three hidden layers. For the macro application I also build the group-ensemble network, in which each of the eight macro groups feeds its own small sub-network before the outputs are combined with a separate forward-rate network. As in the authors' code, each NN configuration is an ensemble of 100 networks with different random initialisations, of which the 10 with the lowest validation loss are averaged. Networks are trained with SGD (Nesterov momentum), dropout, an L1/L2 weight penalty, batch normalisation and early stopping, and predict all maturities jointly.

### 2.3 Replication choices that matter

Three details that the paper does not document change the results a lot (Annex A lists all deviations). First, the L1/L2 penalty is not scale-free: fitted on returns in decimals, every network collapses to the historical mean, while on returns in percent, which I take to be the authors' unit, they reach the published range. Second, ridge matches the paper only with scikit-learn's default penalty grid {0.1, 1, 10}. Third, the tree grids are unpublished; validated shallow trees give R²_oos near zero, and fully grown forests (300 trees, minimum leaf 5) come closest to the published numbers, so I use them.

### 2.4 Look-ahead in the training sample

Row s of the authors' data matrix holds the predictors at s and the return from s to s+12. At origin t the code trains on every row s < t. The targets of rows t−11 to t−1 are therefore realised only between t+1 and t+11: the model is fitted on returns that an investor at t could not yet observe. These targets also overlap with the return being forecast by up to eleven months. The historical-mean benchmark is built the same way, so the problem is not visible in R²_oos as such. BBT acknowledge the timing when they describe their design as one where "economic agents know" the model, but they do not quantify it.

I therefore estimate every model under three conventions. *Paper* reproduces the authors' code. *Realised* trains only on rows s ≤ t−12, whose targets are known at t, and builds the benchmark from the same rows. *Strict* additionally leaves an 11-month gap between the training and validation samples, so that validation targets do not overlap with training targets. The difference between paper and realised is the look-ahead effect; the difference between realised and strict is the embargo effect. Only the strict convention describes a forecast an investor could have made in real time.

### 2.5 Economic evaluation and extensions

Following BBT, a mean-variance investor with risk aversion γ = 5 chooses weights w_t = Σ_t⁻¹ x̂r_t / γ, bounded to [−1, 2], with Σ_t an exponentially weighted covariance of past forecast errors. I report the annualised certainty-equivalent return (CER) gain over the EH investor with Diebold–Mariano tests. Because twelve-month holding periods overlap, I also build an implementable version: each month a new tranche holds the chosen position for twelve months, and the portfolio holds twelve tranches. This yields non-overlapping monthly returns, so Sharpe ratios, drawdowns, turnover and the break-even transaction cost are well defined.

The extensions use the same code and frozen hyperparameter grids. (i) *Post-publication*: origins to 2024:12, with returns realised to 2025:12. (ii) *Real time*: for origins 1999:08–2017:12, I compare the final 2019-02 vintage with the same data lagged one month and with the vintage actually published at each origin (series common to all vintages). (iii) *German Bunds*: the yields-only models on Bundesbank data, with forecasts from 1990:01 to 2025:10.

## 3. Empirical Results

### 3.1 Replication under the authors' design

Table @tab:display_table1_ew compares my forecasts with BBT's Table 1 (forward rates only). The deterministic linear models are close: the mean absolute gap is {{t1_mad_lin}} pp over the six maturities and the EW portfolio, and {{t1_within3_lin}} of {{t1_cells_lin}} cells are within ±3 pp. The remaining gap is consistent with revisions to the Liu–Wu yields between the version BBT used and the published 2021 file. PCA with three components gives an EW R²_oos of {{t1_paper_pca3_EW}}% (paper {{t1_ppr_pca3_EW}}%), and the lasso {{t1_paper_lasso_EW}}% (paper {{t1_ppr_lasso_EW}}%).

The non-linear models also reproduce the paper's ranking. The random forest reaches {{t1_paper_rf_EW}}% and the extreme trees {{t1_paper_et_EW}}% (paper {{t1_ppr_rf_EW}}% and {{t1_ppr_et_EW}}%). All {{t1_nn_n}} networks beat every linear model, with EW R²_oos between {{t1_nn_min}}% and {{t1_nn_max}}% (paper: {{t1_nn_ppr_min}}% to {{t1_nn_ppr_max}}%; mean absolute gap {{t1_mad_nn}} pp per cell). The best published network, one layer with three nodes, reaches {{t1_paper_nn1_3_EW}}% against {{t1_ppr_nn1_3_EW}}%. One pattern is not reproduced: in BBT, deeper networks forecast worse, falling to {{t1_ppr_nn3_543_EW}}% for the three-layer pyramid, while mine stay at {{t1_paper_nn3_543_EW}}%. With seeds and the per-layer search unpublished, this difference remains unresolved (Annex A). Gradient boosting is the one exception ({{t1_paper_gbrt_EW}}% vs. {{t1_ppr_gbrt_EW}}%); Section 3.2 explains why it is so sensitive to its specification.

[[table:display_table1_ew.csv|EW-portfolio R²_oos (%), forward rates only. "Paper" is BBT Table 1; "Mine" under the authors' design (paper), with training targets realised by t (realised), and with an additional embargo (strict). CW p: Clark–West p-value, paper convention.]]

With macro data (Table @tab:display_table2_ew), the best model in BBT is the group ensemble with a forward-rate network, with an EW R²_oos of {{t2_ppr_m_grp1_fwdnet_EW}}%. My version reaches {{t2_paper_m_grp1_fwdnet_EW}}%. The penalised linear models are close to the paper (lasso {{t2_paper_m_lasso_cp_EW}}% vs. {{t2_ppr_m_lasso_cp_EW}}%, elastic net {{t2_paper_m_enet_cp_EW}}% vs. {{t2_ppr_m_enet_cp_EW}}%; mean absolute gap over all linear cells {{t2_mad_lin}} pp). The flexible models, however, all score above the paper: all {{t2_nnall_n}} networks beat their published value, and the random forest and extreme trees reach {{t2_paper_m_rf_EW}}% and {{t2_paper_m_et_EW}}% against {{t2_ppr_m_rf_EW}}% and {{t2_ppr_m_et_EW}}%. Section 3.2 shows why.

[[table:display_table2_ew.csv|EW-portfolio R²_oos (%), forward rates and macro data (BBT Table 2).]]

### 3.2 How much of the predictability is look-ahead?

Training only on realised returns changes the picture (Table @tab:display_table1_ew, Figure @fig:fig1_lookahead). For the linear models, the EW R²_oos falls by {{la_t1_lin_drop_min}} to {{la_t1_lin_drop_max}} pp. The lasso and elastic net go from slightly positive to {{t1_strict_lasso_EW}}% and {{t1_strict_enet_EW}}% under the strict convention. The effect is largest for the trees: the random forest drops from {{t1_paper_rf_EW}}% to {{t1_strict_rf_EW}}%, and the extreme trees from {{t1_paper_et_EW}}% to {{t1_strict_et_EW}}%.

The mechanism is simple. Forward rates are very persistent, so the training rows that look most like the current one are the most recent ones. In the paper design, the targets of those rows share up to eleven of their twelve months with the return being forecast. A fully grown forest works like a nearest-neighbour smoother, so it essentially copies the partly realised future return. My leaf-size experiment tests this directly (Annex B): with leaves of 1, 5 and 20 observations, extreme trees reach {{ts_extreme_tree_leaf1_paper}}%, {{ts_extreme_tree_leaf5_paper}}% and {{ts_extreme_tree_leaf20_paper}}% under the authors' design and {{ts_extreme_tree_leaf1_realised}}%, {{ts_extreme_tree_leaf5_realised}}% and {{ts_extreme_tree_leaf20_realised}}% with realised targets. The more closely a forest can copy its nearest training rows, the more it gains from the look-ahead and the more it loses without it. The same logic explains why gradient boosting is so fragile (Annex A). The authors' design rewards memorising, and so it favours the most flexible models.

[[figure:fig1_lookahead.png|EW R²_oos under the authors' design (paper) and the strict real-time design, forward rates only.|15]]

The networks are no exception. With realised targets, the best published forward-rate network falls from {{t1_paper_nn1_3_EW}}% to {{t1_realised_nn1_3_EW}}%, and under the strict convention every network has a negative EW R²_oos (best: {{t1_strict_nn3_7_EW}}%). With macro data, the group-ensemble network falls from {{t2_paper_m_grp1_fwdnet_EW}}% to {{t2_realised_m_grp1_fwdnet_EW}}% and reaches {{t2_strict_m_grp1_fwdnet_EW}}% under the strict convention. Its gain comes only from long maturities (10-year bond {{t2_strict_m_grp1_fwdnet_10y}}%, 2-year bond {{t2_strict_m_grp1_fwdnet_2y}}%). The embargo effect has no consistent sign. In total, {{t1_n_pos_strict}} of {{t1_n_common}} forward-rate models and {{t2_n_pos_strict}} of {{t2_n_common}} macro models have a positive EW R²_oos under the strict convention, against {{t1_n_pos_paper}} and {{t2_n_pos_paper}} under the authors' design.

Clark–West p-values are below 5% for most strict macro models even when R²_oos is negative (p = {{t2_p_strict_m_nn3_direct}} for the three-layer network at {{t2_strict_m_nn3_direct_EW}}%): the test corrects for estimation noise in nested models, so it can reject while the forecast's squared error exceeds EH's.

### 3.3 Economic value

Under the authors' design, the best network raises the CER of a mean-variance investor in all maturities by {{cer_yields_paper_nn_All}}% per year (paper: 3.6%), and by {{cer_macro_paper_nn_All}}% with macro data (paper: 5.0%). Under the strict design, where the covariance matrix also uses only realised errors, the gains are {{cer_yields_strict_nn_All}}% and {{cer_macro_strict_nn_All}}%. In the implementable tranche strategy on the 10-year bond, the network's Sharpe ratio is {{tr_yields_strict_nn_10y_sharpe_c0}} before costs and {{tr_yields_strict_nn_10y_sharpe_c5}} at 5 bp per unit traded, against {{tr_yields_strict_EH_10y_sharpe_c0}} for the EH investor. The network earns {{tr_yields_strict_nn_10y_mean_c0}}% per year against {{tr_yields_strict_EH_10y_mean_c0}}% for EH, mainly by holding more duration during the long bond rally, and its maximum drawdown is {{tr_yields_strict_nn_10y_mdd}}% against {{tr_yields_strict_EH_10y_mdd}}%. A strategy based on three principal components does better (Sharpe ratio {{tr_yields_strict_pca_10y_sharpe_c0}}). The CER gains under the authors' design are smaller than BBT's and significant only with macro data (p = {{cerp_macro_paper_nn_All}}, against {{cerp_yields_paper_nn_All}} with forward rates). Transaction costs are not the binding constraint, since the break-even cost of {{tr_yields_strict_nn_10y_be}} bp is far above Treasury trading costs; forecast quality is.

[[figure:fig3_strategy.png|Implementable 12-tranche strategy on the 10-year bond (strict design, net of 2 bp per unit traded): cumulative excess return and drawdown.|15]]

### 3.4 New contexts

*Post-publication.* Over origins 2018–2024, which includes the 2022 bond crash, the forward-rate network has an EW R²_oos of {{ext_US_yields_paper_nn1_3_post_publication}}% under the authors' design and {{ext_US_yields_strict_nn1_3_post_publication}}% under the strict one. The extreme trees reach {{ext_US_yields_paper_et_post_publication}}% and {{ext_US_yields_strict_et_post_publication}}%. Under the strict design, no forward-rate model beats EH after publication. In the 2021–22 inflation shock every model does, but PCA(3) does best ({{ext_US_yields_strict_pca3_inflation_shock}}%, network {{ext_US_yields_strict_nn1_3_inflation_shock}}%). When bonds suffer their worst losses in decades, any forecast that departs from the historical mean beats it, so this is not evidence for machine learning. With macro data, the group network falls to {{ext_US_macro_strict_m_grp1_fwdnet_post_publication}}% after publication, and only the extreme trees stay positive ({{ext_US_macro_strict_m_et_post_publication}}%).

*Real-time macro data.* For the elastic net with macro data, the EW R²_oos is {{rt_final_m_enet_cp}}% with final data, {{rt_final_lag1_m_enet_cp}}% with a one-month publication lag, and {{rt_realtime_m_enet_cp}}% with the vintages actually available; the group-ensemble network gives {{rt_final_m_grp1_fwdnet}}%, {{rt_final_lag1_m_grp1_fwdnet}}% and {{rt_realtime_m_grp1_fwdnet}}%. Over these origins, no model beats EH even with final data. The publication lag costs a further 5 to 11 pp, while data revisions add almost nothing (the extreme trees: {{rt_final_lag1_m_et}}% and {{rt_realtime_m_et}}%). For an investor, the binding problem is that macro data arrive late, not that they are later revised.

*German Bunds.* On German yields the forward-rate network reaches {{ext_DE_de_yields_paper_nn1_3_full}}% under the authors' design and {{ext_DE_de_yields_strict_nn1_3_full}}% under the strict one over 1990–2025, with PCA(3) at {{ext_DE_de_yields_strict_pca3_full}}%. The pattern matches the US: the network and the extreme trees ({{ext_DE_de_yields_paper_et_full}}%) are positive under the authors' design, and every model is negative under the strict one. In the negative-rate period and after 2018 all models beat EH even under the strict design, but PCA(3) again matches the network ({{ext_DE_de_yields_strict_pca3_negative_rates}}% vs. {{ext_DE_de_yields_strict_nn1_3_negative_rates}}%), so the gain is not specific to non-linear models.

[[figure:fig5_subperiods.png|EW R²_oos by subperiod, United States and Germany, strict design.|15]]

### 3.5 Robustness and interpretability

BBT find that predictability is concentrated in recessions (their Table 3); my expansion/recession split is in Annex B. Under the authors' design I find the same: for the 10-year bond the network's R²_oos is {{reg_yields_paper_nn_10y_rec}}% in recessions and {{reg_yields_paper_nn_10y_exp}}% in expansions ({{reg_macro_paper_nn_10y_rec}}% and {{reg_macro_paper_nn_10y_exp}}% with macro data). Under the strict design the pattern holds only for forward rates ({{reg_yields_strict_nn_10y_rec}}% vs. {{reg_yields_strict_nn_10y_exp}}%) and reverses with macro data ({{reg_macro_strict_nn_10y_rec}}% vs. {{reg_macro_strict_nn_10y_exp}}%). With only {{reg_yields_paper_nn_10y_rec_n}} recession months, the split carries little information. Figure @fig:fig2_cumsse shows the cumulative squared-error difference against EH for the 10-year bond, so periods of over- and underperformance can be seen directly. Following BBT's Section 4.3, I measure input importance by the absolute gradient of the network output at the in-sample mean, averaged over ensemble members and forecast origins. In my networks the {{imp_top1_10y}} and {{imp_top2_10y}} groups carry {{imp_top2share_10y}}% of the macro importance for the 10-year bond ({{imp_top2share_2y}}% for the 2-year bond), with the stock market at only {{imp_stock_market_2y}}% (Figure @fig:fig6_importance). Unlike BBT, who find that labour and stock-market variables matter more at the short end and output and orders at the long end, my importance shares barely change with maturity. This holds for every network I fit. Part of it reflects group size: the labour-market group alone has 31 series. As in BBT, the 10-year network premium is countercyclical (Figure @fig:fig4_premium). Its correlation with year-on-year growth in industrial production is {{cyc_yields_paper}}% with forward rates and {{cyc_macro_paper}}% with macro data (BBT: −12.4% and −24.6%), but neither is significant with Newey–West standard errors (p = {{cycp_yields_paper}} and {{cycp_macro_paper}}). In total I compare about 40 models on 7 targets under three conventions, so individual significant p-values should be read with this multiple-testing burden in mind; with only about 29 non-overlapping annual returns out of sample, even large R²_oos estimates are imprecise.

[[figure:fig2_cumsse.png|Cumulative squared forecast error of EH minus model, 10-year bond. Rising lines mean the model beats EH.|15]]

[[figure:fig6_importance.png|Share of macro-input importance by FRED-MD group, best macro network, 2-year and 10-year bond (authors' design).|13]]

## 4. Conclusion and Implementation Risks

I reproduce BBT's results with public data once three undocumented choices are matched: returns measured in percent, the default ridge grid, and fully grown forests. Under the authors' design, machine-learning models forecast bond excess returns far better than linear factor models. But that design trains on returns that are realised only after the forecast date, and the most flexible models gain the most from it. Once training is limited to realised returns, the linear and tree-based forecasts no longer beat the historical mean. The same holds for the networks: under the strict design no forward-rate network beats EH, and the best macro network's EW R²_oos of {{t2_strict_m_grp1_fwdnet_EW}}% comes from long maturities only and turns negative after publication. German Bunds show the same pattern. Once the forecast uses only information available at the time, I find no robust evidence that machine learning predicts bond risk premia better than the historical mean. The large gains in BBT depend on a training design that uses returns not yet observed.

For an investor or a risk manager, four risks follow. First, *overfitting and look-ahead*: when targets overlap, a forecast must be tested with an explicit gap between training and evaluation data; otherwise flexible models look best precisely because they memorise. Second, *data*: macro data are revised and published with a lag, and FRED-MD itself changes composition over time, so results built on final data overstate what was knowable. Third, *inference*: about 29 independent annual observations and many model comparisons make even large R²_oos estimates fragile. Fourth, *cost and governance*: a full replication needs about a hundred thousand network fits, and an ensemble of a thousand networks is hard to explain under model-risk rules such as the Fed's SR 11-7 or the EU AI Act's documentation requirements. Gradient-based importance helps, but it shows sensitivities at one point, not the reasons for a trading decision. A sensible use in practice is therefore as one input to duration management, tested in real time and monitored against a simple benchmark, rather than as a stand-alone trading signal.

## References

Bianchi, D., Büchner, M., and Tamoni, A. (2021). Bond risk premiums with machine learning. *Review of Financial Studies*, 34(2), 1046–1089.

Campbell, J. Y., and Thompson, S. B. (2008). Predicting excess stock returns out of sample: Can anything beat the historical average? *Review of Financial Studies*, 21(4), 1509–1531.

Clark, T. E., and West, K. D. (2007). Approximately normal tests for equal predictive accuracy in nested models. *Journal of Econometrics*, 138(1), 291–311.

Cochrane, J. H., and Piazzesi, M. (2005). Bond risk premia. *American Economic Review*, 95(1), 138–160.

Fama, E. F., and Bliss, R. R. (1987). The information in long-maturity forward rates. *American Economic Review*, 77(4), 680–692.

Gu, S., Kelly, B., and Xiu, D. (2020). Empirical asset pricing via machine learning. *Review of Financial Studies*, 33(5), 2223–2273.

Liu, Y., and Wu, J. C. (2021). Reconstructing the yield curve. *Journal of Financial Economics*, 142(3), 1395–1425.

Ludvigson, S. C., and Ng, S. (2009). Macro factors in bond risk premia. *Review of Financial Studies*, 22(12), 5027–5067.

McCracken, M. W., and Ng, S. (2016). FRED-MD: A monthly database for macroeconomic research. *Journal of Business & Economic Statistics*, 34(4), 574–589.

Thornton, D. L., and Valente, G. (2012). Out-of-sample predictions of bond excess returns and forward rates: An asset allocation perspective. *Review of Financial Studies*, 25(10), 3141–3168.

## Annex A: Deviations from the paper

- **Data vintage.** Liu–Wu yields from the current published file rather than the 2019 working-paper version; FRED-MD vintage 2019-02 with 127 series (VXO no longer included). Series that start late (ACOGNO in 1992, TWEXMMTH in 1973) are set to 0 before their first observation; interior gaps are forward-filled in levels. After the stationarity transforms I apply FRED-MD's own outlier rule (McCracken and Ng, 2016): a value more than ten interquartile ranges from the series median is replaced by the previous month's value (87 of about 70,000 values, mostly in 1980–81 and 2008–09). Without it, non-borrowed reserves jump to more than 300 standard deviations in February 2008, and the ridge forecasts for that single month reach −220%, which turns the Table 2 ridge R²_oos to about −110% and −240%. For real-time vintages the rule uses each vintage's own data.
- **Units.** Networks are fitted on returns in percent and forecasts are converted back to decimals. With decimal returns the L1/L2 penalty dominates and all networks collapse to the mean (sensitivity result kept in the repository).
- **Ridge.** Penalty grid {0.1, 1, 10} (scikit-learn default), which reproduces BBT's Table 1 and, after the outlier rule, the Table 2 ridge rows (EW {{t2_paper_m_ridge_cp_EW}}% and {{t2_paper_m_ridge_fw_EW}}% vs. {{t2_ppr_m_ridge_cp_EW}}% and {{t2_ppr_m_ridge_fw_EW}}%). A wide grid does not (Table 2 ridge: +12% and +21%; `scripts/ridge_sensitivity.py`). PLS with eight components remains well below the paper ({{t2_paper_m_pls8_EW}}% vs. {{t2_ppr_m_pls8_EW}}%).
- **Trees.** Random forest and extreme trees are fully grown multi-output forests (300 trees, minimum leaf 5, all predictors), refitted monthly without a search. Gradient boosting uses per-maturity models with a validated grid (depth {1, 2, 3}, learning rate {0.01, 0.05, 0.1}, {100, 300} trees, subsampling 0.8). An unvalidated depth-3 booster with 300 trees reaches an EW R²_oos of about 30% on every twelfth origin under the authors' design (paper: 8.9%), so its result depends heavily on the grid, which the paper does not publish.
- **Networks.** A batched PyTorch implementation of the authors' Keras setup (100 members, 10 best averaged, search every 48 months over dropout {0.1, 0.3, 0.5} × L1/L2 {0.01, 0.001}, warm-started monthly refits). Shallow networks come close to the paper, but my deeper networks do not lose accuracy as BBT's do (three-layer pyramid: {{t1_paper_nn3_543_EW}}% vs. {{t1_ppr_nn3_543_EW}}%). With seeds and the exact search unpublished, I cannot attribute this gap.
- **Out of scope.** BBT Tables 4, 7 and 8 need survey-forecast and risk-aversion data that are not public.

[[table:display_table1_full.csv|Full replication of BBT Table 1 (authors' design), R²_oos in %.]]

[[table:display_table2_full.csv|Full replication of BBT Table 2 (authors' design), R²_oos in %.]]

## Annex B: Additional results

[[table:tree_sensitivity.csv|Tree leaf-size sensitivity: EW and per-maturity R²_oos (%) under the paper and realised conventions (every sixth origin).]]

[[table:econ_yields_rep_paper_regimes.csv|R²_oos and Sharpe ratio in NBER expansions and recessions (BBT Tables 3 and 6), forward rates, authors' design.|model,maturity,regime,n,R2oos,Sharpe|2]]

[[figure:fig4_premium.png|10-year risk premium forecast of the group-ensemble network (macro data, authors' design) and the realised excess return, with NBER recessions shaded.|15]]

## Annex C: Code, data and reproducibility

The repository (https://github.com/jakobkrogsrud/bond-risk-premia-ml) contains the full pipeline. `python run_all.py` downloads all data, checks their checksums and reproduces every table, figure and number in this document; `python run_all.py --fast` runs a reduced version in minutes, and a Colab notebook runs the same steps. All numbers in the text are written by `scripts/make_numbers.py` from the result files, and this Word document is generated by `scripts/make_manuscript.py`.

## Use of Generative AI

I acknowledge the use of Claude Code (Anthropic, https://claude.com/claude-code; model Claude Opus 5.5), an AI assistant that worked in my code editor with access to the project folder. I used it to:

- plan the project: choose the replication target from the approved list, write the project specification, schedule and scope cuts;
- write and debug most of the Python code (data download, model estimation, evaluation, tables, figures, the Colab notebook) and the unit tests;
- read the authors' replication code and Internet Appendix and compare them with the paper. While doing so, it flagged that the authors' training samples contain twelve-month returns that are not yet realised at the forecast date; I checked this in their code and the project then quantified it;
- draft and edit the text of this manuscript and the presentation slides;
- explain the methods and results to me in plain language and prepare answers for the defense.

The prompts were mostly short instructions and questions. Summarised (not quoted), they asked Claude Code to: select a paper from the approved list and plan a Type B replication; build the data pipeline and the estimation code; diagnose why individual results differed from the published tables; explain why the authors' training design uses twelve-month returns not yet realised at the forecast date and whether this was intended; assess whether the extensions meet the requirement to apply the model to a new financial context; check the code against the course's reproducibility standard (clean, documented, executable) and make it run end to end in Google Colab; draft the manuscript; and build a three-slide presentation that contrasts the authors' design with the strict real-time design.

The output of these prompts was used as follows. The code produced every forecast, table, figure and number in this document; no number was typed by hand (`scripts/make_numbers.py` writes them from the result files). The output was not taken at face value. It was cross-checked against the published paper (Tables 1 and 2 are reproduced under the authors' design), against the authors' own code (my R²_oos matches their `R2OOS` function in a unit test), and with tests of data identities and of the absence of look-ahead in the strict design. Errors found through these checks, among them a reversed sign in the Diebold–Mariano test, a bug in the real-time data panel and an outlier in the FRED-MD data, were fixed and are documented in the repository. I reviewed the code, text and slides and am responsible for any errors or omissions.
