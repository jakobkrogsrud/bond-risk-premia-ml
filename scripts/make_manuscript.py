"""Build the Word manuscript from manuscript/manuscript.md + outputs/.

    python scripts/make_manuscript.py      -> manuscript/Capstone_Bond_Risk_Premia_ML.docx

Markdown subset:
  # Title / ## Section / ### Subsection, blank-line separated paragraphs,
  "- " bullets, **bold**, *italic* and `code` inline,
  [[table:<csv in outputs/tables>|<caption>|<col1,col2,...>|<decimals>]]  (columns optional)
  [[figure:<png in outputs/figures>|<caption>|<width cm>]]
  {{key}} placeholders, filled from outputs/tables/numbers.json (written by make_numbers.py)
  @fig:<png stem> / @tab:<csv stem> cross-references, numbered in order of appearance
Sections whose heading starts with "Abstract", "Annex", "Appendix" or "References" are
excluded from the word count, as are tables and figure captions (course rules). The cover
(everything before the first "## " heading) is not main text and is not counted either.
{{word_count}} on the cover is filled with the resulting count.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.shared import Cm, Pt, RGBColor  # noqa: E402

from brp.paths import FIGURES, TABLES  # noqa: E402

SRC = ROOT / "manuscript" / "manuscript.md"
OUT = ROOT / "manuscript" / "Capstone_Bond_Risk_Premia_ML.docx"
EXCLUDED = ("abstract", "annex", "appendix", "references", "use of generative")


def fill(text: str, nums: dict) -> str:
    def rep(m):
        k = m.group(1).strip()
        if k not in nums:
            print(f"WARNING: missing number {{{{{k}}}}}")
            return f"[{k}?]"
        return str(nums[k])

    return re.sub(r"\{\{([^}]+)\}\}", rep, text)


def number_refs(text: str) -> str:
    """Replace @fig:<png stem> / @tab:<csv stem> by the number the figure/table gets in order
    of appearance, e.g. "Figure @fig:fig2_cumsse" -> "Figure 4"."""
    order = {"figure": [], "table": []}
    for kind, name in re.findall(r"\[\[(figure|table):([^|\]]+)", text):
        order[kind].append(Path(name).stem)

    def rep(m):
        kind = "figure" if m.group(1) == "fig" else "table"
        stem = m.group(2)
        if stem not in order[kind]:
            print(f"WARNING: unknown reference @{m.group(1)}:{stem}")
            return f"[?{stem}]"
        return str(order[kind].index(stem) + 1)

    return re.sub(r"@(fig|tab):([A-Za-z0-9_]+)", rep, text)


def add_inline(par, text: str):
    for tok in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", text):
        if tok.startswith("`") and tok.endswith("`") and len(tok) > 1:
            par.add_run(tok[1:-1]).font.name = "Consolas"
        elif tok.startswith("**") and tok.endswith("**"):
            par.add_run(tok[2:-2]).bold = True
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 1:
            par.add_run(tok[1:-1]).italic = True
        elif tok:
            par.add_run(tok)


# readable headings and labels for the raw result tables (display_*.csv are already formatted)
COL_NAMES = {"model": "Model", "min_samples_leaf": "Min. leaf size", "convention": "Design",
             "xr2": "2y", "xr3": "3y", "xr4": "4y", "xr5": "5y", "xr7": "7y", "xr10": "10y",
             "maturity": "Maturity", "regime": "Regime", "n": "Months", "R2oos": "R²_oos (%)",
             "Sharpe": "Sharpe ratio"}
CELL_NAMES = {"pca": "PCA (3)", "et": "Extreme tree", "nn": "NN 1 layer (3)",
              "Exp": "Expansion", "Rec": "Recession"}
TEXT_WIDTH_CM = 16.0


def set_widths(t, first_cm: float):
    """Wide first (label) column, the rest share the remaining text width."""
    n = len(t.columns)
    rest = (TEXT_WIDTH_CM - first_cm) / max(n - 1, 1)
    t.autofit = False
    for row in t.rows:
        for j, c in enumerate(row.cells):
            c.width = Cm(first_cm if j == 0 else rest)


def add_table(doc, spec: str, counter: list):
    parts = spec.split("|")
    name, caption = parts[0], parts[1] if len(parts) > 1 else ""
    cols = [c.strip() for c in parts[2].split(",")] if len(parts) > 2 and parts[2] else None
    dec = int(parts[3]) if len(parts) > 3 and parts[3] else 1
    path = TABLES / name
    counter[0] += 1
    cap = doc.add_paragraph()
    r = cap.add_run(f"Table {counter[0]}. ")
    r.bold = True
    add_inline(cap, caption)
    if not path.exists():
        doc.add_paragraph(f"[missing table {name}]")
        return
    # display_*.csv are pre-formatted by make_tables.py: keep their text as written
    if name.startswith("display_"):
        df = pd.read_csv(path, dtype=str).fillna("–")
    else:
        df = pd.read_csv(path)
    if cols:
        df = df[[c for c in cols if c in df.columns]]
    if not name.startswith("display_"):
        df = df.replace(CELL_NAMES).rename(columns=COL_NAMES)
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = "Light Grid Accent 1"
    for j, c in enumerate(df.columns):
        t.rows[0].cells[j].text = str(c)
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for j, v in enumerate(row):
            cells[j].text = f"{v:.{dec}f}" if isinstance(v, float) else str(v)
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(8)
    set_widths(t, 4.6 if name.startswith("display_") else 2.6)


def add_figure(doc, spec: str, counter: list):
    parts = spec.split("|")
    name, caption = parts[0], parts[1] if len(parts) > 1 else ""
    width = float(parts[2]) if len(parts) > 2 and parts[2] else 15.0
    counter[0] += 1
    path = FIGURES / name
    if path.exists():
        doc.add_picture(str(path), width=Cm(width))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    else:
        doc.add_paragraph(f"[missing figure {name}]")
    cap = doc.add_paragraph()
    r = cap.add_run(f"Figure {counter[0]}. ")
    r.bold = True
    add_inline(cap, caption)
    cap.runs[-1].font.size = Pt(9)


def count_words(text: str) -> tuple[int, dict]:
    """Main-text words: paragraphs and bullets after the first "## " heading, outside
    excluded sections; tables, figures and headings are not counted."""
    counted, per_section, current, excluded = 0, {}, None, True
    for block in re.split(r"\n\s*\n", text.strip()):
        b = block.strip()
        if b.startswith(("[[table:", "[[figure:", "# ", "### ")):
            continue
        if b.startswith("## "):
            current = b[3:].strip()
            excluded = current.lower().startswith(EXCLUDED)
            continue
        if current is not None and not excluded:
            n = len(re.sub(r"[*_#]", "", b).split())
            counted += n
            per_section[current] = per_section.get(current, 0) + n
    return counted, per_section


def main():
    nums_path = TABLES / "numbers.json"
    nums = json.loads(nums_path.read_text()) if nums_path.exists() else {}
    raw = SRC.read_text(encoding="utf-8")
    counted, per_section = count_words(number_refs(fill(raw, {**nums, "word_count": "0"})))
    nums["word_count"] = f"{counted:,}"
    text = number_refs(fill(raw, nums))
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name, st.font.size = "Calibri", Pt(11)
    tables, figs = [0], [0]
    for block in re.split(r"\n\s*\n", text.strip()):
        b = block.strip()
        if b.startswith("[[table:"):
            add_table(doc, b[8:-2], tables)
            continue
        if b.startswith("[[figure:"):
            add_figure(doc, b[9:-2], figs)
            continue
        if b.startswith("# "):
            h = doc.add_heading(b[2:], level=0)
            continue
        if b.startswith("## ") or b.startswith("### "):
            lvl = 1 if b.startswith("## ") else 2
            title = b.lstrip("#").strip()
            h = doc.add_heading(title, level=lvl)
            for run in h.runs:
                run.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
            continue
        lines = b.splitlines()
        if all(ln.startswith("- ") for ln in lines):
            for ln in lines:
                add_inline(doc.add_paragraph(style="List Bullet"), ln[2:])
        else:
            add_inline(doc.add_paragraph(), " ".join(ln.strip() for ln in lines))
    OUT.parent.mkdir(exist_ok=True)
    doc.save(OUT)
    print(f"wrote {OUT}")
    print(f"word count (excl. abstract, tables, figures, annexes): {counted}")
    for k, v in per_section.items():
        print(f"  {v:5d}  {k}")
    if not 2000 <= counted <= 3000:
        print("WARNING: outside the 2,000-3,000 word range")


if __name__ == "__main__":
    main()
