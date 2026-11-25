"""Build replication tables (R2_oos and Clark-West p-values) from cached forecasts.

    python scripts/make_tables.py            # all available apps / conventions

Writes outputs/tables/<table>_<convention>.csv and a combined markdown file
outputs/tables/replication.md (ours vs. paper, and the paper-vs-strict gap).
Models whose forecasts are missing are skipped (and listed).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from brp import paper_values as pv  # noqa: E402
from brp import registry  # noqa: E402
from brp.data.yields import XR_COLS  # noqa: E402
from brp.engine import load, summarize  # noqa: E402
from brp.paths import TABLES  # noqa: E402

APPS = {"table1": ("yields", list(registry.TABLE1) + list(registry.NN_TABLE1), pv.TABLE1),
        "table2": ("macro", list(registry.TABLE2_LINEAR) + list(registry.NN_TABLE2), pv.TABLE2)}


def build(table: str, convention: str, sample: str = "rep"):
    app, names, paper = APPS[table]
    rows, missing = [], []
    for n in names:
        fc = load(f"{app}_{sample}_{convention}_{n}")
        if fc is None:
            missing.append(n)
            continue
        s = summarize(fc, list(XR_COLS))
        row = {"model": n, "label": registry.LABELS[n]}
        for c in pv.COLS:
            row[c] = s.loc[c, "R2oos"]
            row[f"p_{c}"] = s.loc[c, "p_CW"]
        row.update({f"paper_{c}": v for c, v in zip(pv.COLS, paper[n])})
        rows.append(row)
    return pd.DataFrame(rows), missing


def fmt_table(df: pd.DataFrame, with_paper: bool) -> str:
    lines = ["| Model | " + " | ".join(c.replace("xr", "") + "y" if c != "EW" else "EW"
                                       for c in pv.COLS) + " | CW p (EW) |",
             "|---|" + "---|" * (len(pv.COLS) + 1)]
    for _, r in df.iterrows():
        cells = []
        for c in pv.COLS:
            v = f"{r[c]:.1f}"
            if with_paper:
                v += f" ({r[f'paper_{c}']:.1f})"
            cells.append(v)
        lines.append(f"| {r['label']} | " + " | ".join(cells) + f" | {r['p_EW']:.3f} |")
    return "\n".join(lines)


def display(table: str, res: dict):
    """Compact CSVs rendered in the manuscript: EW summary and the full paper-convention grid."""
    if "paper" not in res:
        return
    base = res["paper"][["model", "label", "paper_EW", "EW", "p_EW"]].rename(
        columns={"label": "Model", "paper_EW": "Paper", "EW": "Ours (paper conv.)",
                 "p_EW": "CW p"})
    for conv, col in (("realised", "Ours (realised)"), ("strict", "Ours (strict)")):
        if conv in res:
            base = base.merge(res[conv][["model", "EW"]].rename(columns={"EW": col}),
                              on="model", how="left")
    base["CW p"] = base["CW p"].map(lambda v: "<0.001" if v < 0.001 else f"{v:.3f}")
    base.drop(columns="model").to_csv(TABLES / f"display_{table}_ew.csv", index=False,
                                      float_format="%.1f")
    full = res["paper"][["label"] + pv.COLS].rename(
        columns={"label": "Model", **{c: c.replace("xr", "") + "y" for c in pv.COLS if c != "EW"}})
    full.to_csv(TABLES / f"display_{table}_full.csv", index=False, float_format="%.1f")


def main():
    md = ["# Replication tables", "",
          "R2_oos in %, vs. the historical-mean (EH) benchmark. In parentheses: the paper's value.",
          "OOS origins 1989:01-2017:12 (returns realised 1990:01-2018:12).", ""]
    for table in APPS:
        res = {}
        for conv in ("paper", "realised", "strict"):
            df, missing = build(table, conv)
            if df.empty:
                continue
            res[conv] = df
            if conv == "realised":
                df.to_csv(TABLES / f"{table}_{conv}.csv", index=False, float_format="%.4f")
                continue
            df.to_csv(TABLES / f"{table}_{conv}.csv", index=False, float_format="%.4f")
            title = {"paper": "paper convention (authors' design, replication)",
                     "strict": "strict real-time convention (no unrealised targets)"}[conv]
            md += [f"## {table.title()} - {title}", "", fmt_table(df, conv == "paper"), ""]
            if conv == "paper":
                gaps = np.abs(df[pv.COLS].to_numpy() - df[[f"paper_{c}" for c in pv.COLS]].to_numpy())
                md += [f"Mean absolute gap vs. paper: {gaps.mean():.1f} pp "
                       f"(median {np.median(gaps):.1f} pp) over {gaps.size} cells.", ""]
            if missing:
                md += [f"_Not yet computed: {', '.join(missing)}_", ""]
        display(table, res)
        if "paper" in res and "strict" in res:
            m = res["paper"].merge(res["strict"], on=["model", "label"], suffixes=("_pap", "_str"))
            rl = res.get("realised")
            if rl is not None:
                m = m.merge(rl[["model", "EW"]].rename(columns={"EW": "EW_rl"}), on="model",
                             how="left")
            else:
                m["EW_rl"] = np.nan
            md += [f"## {table.title()} - effect of removing look-ahead (EW R2_oos)", "",
                   "Decomposition: paper -> realised (train only on targets realised by t) -> "
                   "strict (+ 11-month train/validation embargo).", "",
                   "| Model | Paper | Realised | Strict | Look-ahead effect | Embargo effect | "
                   "Total |", "|---|---|---|---|---|---|---|"]
            for _, r in m.iterrows():
                la = r["EW_rl"] - r["EW_pap"]
                em = r["EW_str"] - r["EW_rl"]
                fmt = lambda v: "n/a" if pd.isna(v) else f"{v:+.1f}"  # noqa: E731
                rl_s = "n/a" if pd.isna(r["EW_rl"]) else f"{r['EW_rl']:.1f}"
                md.append(f"| {r['label']} | {r['EW_pap']:.1f} | {rl_s} | {r['EW_str']:.1f} | "
                          f"{fmt(la)} | {fmt(em)} | {r['EW_str'] - r['EW_pap']:+.1f} |")
            md.append("")
    (TABLES / "replication.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
