"""Reproduce every table and figure of the manuscript.

    python run_all.py                 # rebuild everything (minutes with the shipped forecasts)
    python run_all.py --fast          # smoke test (minutes): tiny ensembles, every 12th origin
    python run_all.py --jobs 7        # parallel model estimation (default: cpu_count - 1)
    python run_all.py --skip-macro    # forward-rate models only

Steps (each forecast is cached; re-running only computes what is missing):
  1. download public data (Liu-Wu yields, FRED-MD + vintages, NBER, Bundesbank), verify checksums
  2. tree leaf-size and ridge-grid sensitivity (skipped when their CSV exists)
  3. scripts/queue_pool.py: every reported forecast (Tables 1-2 under the paper, realised and
     strict conventions, lagged macro, 2018-2025 and Bund extensions, real-time vintages) in
     one worker pool, then economic value, tables, figures, numbers and the Word manuscript
With the forecasts shipped in outputs/forecasts, step 3 only rebuilds the outputs. Deleting
them recomputes everything: about 200 model-hours (roughly a day on 8 cores).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable


def sh(*args):
    print("\n$", " ".join(args), flush=True)
    subprocess.run([PY, *args], cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--skip-macro", action="store_true")
    a = ap.parse_args()
    jobs = ["--jobs", str(a.jobs)]
    skip = ["--skip-macro"] if a.skip_macro else []

    sh("scripts/download_data.py")
    if a.fast:  # smoke test: writes *_fast forecasts, never touches the reported results
        for app in ["yields"] + ([] if a.skip_macro else ["macro"]):
            for conv in ("paper", "strict"):
                sh("scripts/run_models.py", "--app", app, "--convention", conv, "--models", "all",
                   *jobs, "--fast")
        print("\nDone (smoke test; *_fast forecasts are not the reported results).")
        return
    if not (ROOT / "outputs/tables/tree_sensitivity.csv").exists():
        sh("scripts/tree_sensitivity.py")
    if not a.skip_macro and not (ROOT / "outputs/tables/ridge_sensitivity.csv").exists():
        sh("scripts/ridge_sensitivity.py")
    sh("scripts/queue_pool.py", *jobs, *skip)
    print("\nDone. Tables in outputs/tables, figures in outputs/figures, "
          "manuscript in manuscript/.")


if __name__ == "__main__":
    main()
