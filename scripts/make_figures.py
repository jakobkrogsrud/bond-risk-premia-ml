"""Manuscript figures (skips any figure whose inputs are not yet computed).

F1  paper vs strict EW R2_oos for every Table 1 (and Table 2) model         fig1_lookahead.png
F2  cumulative SSE difference (EH minus model), 10-year bond, over time     fig2_cumsse.png
F3  tranche strategy: cumulative excess return and drawdown, 10-year bond   fig3_strategy.png
F4  NN-implied 10y risk premium vs realised excess return, NBER shading     fig4_premium.png
F5  extension: EW R2_oos by subperiod (US, DE)                              fig5_subperiods.png
F6  macro-group importance of the best macro NN, 2y vs 10y (BBT Sec. 4.3)   fig6_importance.png
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from brp import registry  # noqa: E402
from brp.config import LW_FILE  # noqa: E402
from brp.data.fredmd import GROUP_NAMES  # noqa: E402
from brp.data.yields import load_liu_wu  # noqa: E402
from brp.engine import load  # noqa: E402
from brp.paths import DATA_RAW, FIGURES, FORECASTS, TABLES  # noqa: E402

plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
C_PAPER, C_STRICT, C_EH, C_ALT = "#1f4e79", "#c0504d", "#7f7f7f", "#4f9a5c"
NICE = {"EH": "EH", "et": "Extreme trees", "nn": "NN (1 layer, 3 nodes)", "pca": "PCA(3)",
        "nn1_3": "NN (1 layer, 3 nodes)", "pca3": "PCA(3)", "enet": "Elastic net"}


def recessions():
    rec = pd.read_csv(DATA_RAW / "USREC.csv", parse_dates=["observation_date"])
    s = rec.set_index(rec["observation_date"] + pd.offsets.MonthEnd(0))["USREC"]
    return s


def shade(ax, start, end):
    s = recessions().loc[start:end]
    on = s[s == 1].index
    if len(on) == 0:
        return
    blocks, cur = [], [on[0], on[0]]
    for d in on[1:]:
        if (d - cur[1]).days < 40:
            cur[1] = d
        else:
            blocks.append(cur)
            cur = [d, d]
    blocks.append(cur)
    for a, b in blocks:
        ax.axvspan(a, b, color="grey", alpha=0.15, lw=0)


def fig1():
    for table, fname in (("table1", "fig1_lookahead.png"), ("table2", "fig1b_lookahead_macro.png")):
        p, s = TABLES / f"{table}_paper.csv", TABLES / f"{table}_strict.csv"
        if not (p.exists() and s.exists()):
            continue
        m = pd.read_csv(p).merge(pd.read_csv(s), on=["model", "label"], suffixes=("_p", "_s"))
        m = m.iloc[::-1]
        y = np.arange(len(m))
        fig, ax = plt.subplots(figsize=(6.5, 0.28 * len(m) + 1.2))
        ax.barh(y + 0.2, m["EW_p"], 0.4, color=C_PAPER, label="Paper convention (look-ahead)")
        ax.barh(y - 0.2, m["EW_s"], 0.4, color=C_STRICT, label="Strict (real-time feasible)")
        ax.scatter(m["paper_EW_p"], y + 0.2, marker="|", color="k", s=60, zorder=3,
                   label="Published value")
        ax.set_yticks(y, m["label"].str.replace(" nodes", "").str.slice(0, 48))
        ax.axvline(0, color="k", lw=0.8)
        ax.set_xlabel("Out-of-sample R² (%), equally weighted bond portfolio")
        lo = max(-40, min(m[["EW_p", "EW_s"]].min().min() - 3, 0))
        ax.set_xlim(lo, None)
        # bars cut off at the left edge: print their value inside the bar
        for col, dy in (("EW_p", 0.2), ("EW_s", -0.2)):
            for yi, v in zip(y, m[col]):
                if v < lo:
                    ax.text(lo + 0.5, yi + dy, f"{v:.0f}", va="center", ha="left",
                            fontsize=6.5, color="white", fontweight="bold")
        ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.06 - 0.6 / len(m)), ncol=3,
                  fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(FIGURES / fname, bbox_inches="tight")  # keep the legend below the axis
        plt.close(fig)
        print("wrote", fname)


def _cumsse(fc, m=5):
    e_b = (fc[f"y{m}"] - fc[f"b{m}"]) ** 2
    e_f = (fc[f"y{m}"] - fc[f"f{m}"]) ** 2
    return pd.Series(np.cumsum(e_b - e_f).to_numpy(), index=pd.DatetimeIndex(fc["date"]))


def fig2():
    specs = [("yields_ext_{c}_nn1_3", "NN 1 layer (3)"), ("yields_ext_{c}_et", "Extreme trees"),
             ("yields_ext_{c}_pca3", "PCA (3)")]
    have = [(t, lab) for t, lab in specs if load(t.format(c="paper")) is not None]
    if not have:
        specs = [(t.replace("_ext_", "_rep_"), lab) for t, lab in specs]
        have = [(t, lab) for t, lab in specs if load(t.format(c="paper")) is not None]
    if not have:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.0), sharey=True)
    for ax, conv in zip(axes, ("paper", "strict")):
        for (t, lab), col in zip(have, (C_PAPER, C_ALT, C_EH)):
            fc = load(t.format(c=conv))
            if fc is None:
                continue
            cs = _cumsse(fc)
            ax.plot(cs.index, cs.values, color=col, lw=1.2, label=lab)
        shade(ax, "1989", "2025")
        ax.axvline(pd.Timestamp("2018-01-31"), color="k", ls=":", lw=0.8)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title({"paper": "Paper convention", "strict": "Strict (real-time)"}[conv])
        ax.xaxis.set_major_locator(mdates.YearLocator(8, month=1, day=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[0].set_ylabel("Cumulative SSE(EH) − SSE(model), 10y bond")
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig2_cumsse.png")
    plt.close(fig)
    print("wrote fig2_cumsse.png")


def fig3():
    for tag in ("yields_ext_strict", "yields_rep_strict", "yields_rep_paper"):
        p = TABLES / f"econ_{tag}_tranche_series.csv"
        if p.exists():
            break
    else:
        return
    df = pd.read_csv(p, parse_dates=["date"])
    df = df[df.maturity == "10y"]
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 4.2), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1]})
    for (model, g), col in zip(df.groupby("model"), (C_EH, C_ALT, C_PAPER, C_STRICT)):
        w = g["net_2bp"].cumsum()
        axes[0].plot(g["date"], 100 * w, label=NICE.get(model, model), color=col, lw=1.2)
        axes[1].plot(g["date"], -100 * (w.cummax() - w), color=col, lw=1.0)
    axes[0].set_ylabel("Cumulative excess log return (%)")
    axes[1].set_ylabel("Drawdown (%)")
    axes[0].legend(fontsize=7, frameon=False, ncol=4)
    for ax in axes:
        shade(ax, "1990", "2026")
        ax.set_xlim(df["date"].min(), df["date"].max())
    fig.tight_layout()
    fig.savefig(FIGURES / "fig3_strategy.png")
    plt.close(fig)
    print("wrote fig3_strategy.png")


def fig4():
    for t in ("macro_rep_paper_m_grp1_fwdnet", "yields_ext_paper_nn1_3", "yields_rep_paper_nn1_3"):
        fc = load(t)
        if fc is not None:
            break
    else:
        return
    d = pd.DatetimeIndex(fc["date"])
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    ax.plot(d, 100 * fc["y5"], color=C_EH, lw=0.8, label="Realised 10y excess return (next 12m)")
    ax.plot(d, 100 * fc["f5"], color=C_PAPER, lw=1.4, label="NN forecast (group ensemble, macro)" if "grp1" in t else "NN forecast (1 layer, 3 nodes)")
    shade(ax, str(d[0].year), str(d[-1].year + 1))
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("%")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig4_premium.png")
    plt.close(fig)
    print("wrote fig4_premium.png")


def fig5():
    p = TABLES / "extension_subperiods.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    df = df[(df.target == "EW") & (df.convention == "strict")]
    regions = df.region.unique()
    fig, axes = plt.subplots(1, len(regions), figsize=(3.6 * len(regions), 3.2), squeeze=False)
    for ax, reg in zip(axes[0], regions):
        g = df[(df.region == reg) & (df.app != "macro")]
        piv = g.pivot_table(index="period", columns="model", values="R2oos", sort=False)
        piv = piv.rename(columns=NICE)
        piv.plot.barh(ax=ax, width=0.8, legend=False)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_title(f"{reg}: strict EW R² (%)")
        ax.set_ylabel("")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(lab), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIGURES / "fig5_subperiods.png")
    plt.close(fig)
    print("wrote fig5_subperiods.png")


def fig6():
    """Relative importance of the eight FRED-MD groups: absolute input gradients averaged over
    ensemble members and forecast origins, summed within group, scaled to 100% per maturity."""
    for name in ("m_grp1_fwdnet", "m_nn3_direct", "m_nn1_direct"):
        p = FORECASTS / f"macro_rep_paper_{name}_importance.npz"
        if p.exists():
            break
    else:
        return
    z = np.load(p)
    g = z["groups"]
    imp = np.abs(z["macro"]).mean(axis=0)  # [series, maturity]
    labels = [GROUP_NAMES.get(k, "Other") for k in sorted(set(g))]
    share = np.array([imp[g == k].sum(axis=0) for k in sorted(set(g))])
    share = 100 * share / share.sum(axis=0, keepdims=True)  # [group, maturity]
    mats = ["2y", "3y", "4y", "5y", "7y", "10y"]
    out = pd.DataFrame(share, index=labels, columns=mats).round(1)
    out.index.name = "group"
    out.attrs["model"] = name
    out.to_csv(TABLES / "importance_groups.csv")
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    y = np.arange(len(labels))
    ax.barh(y + 0.2, out["2y"], height=0.4, color=C_ALT, label="2-year bond")
    ax.barh(y - 0.2, out["10y"], height=0.4, color=C_PAPER, label="10-year bond")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("share of macro-input importance (%)")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig6_importance.png")
    plt.close(fig)
    print(f"wrote fig6_importance.png ({name})")


if __name__ == "__main__":
    _ = (registry, load_liu_wu, LW_FILE)
    for f in (fig1, fig2, fig3, fig4, fig5, fig6):
        f()
