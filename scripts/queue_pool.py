"""Run every remaining forecast job in ONE worker pool, longest first, then rebuild all outputs.

    python scripts/queue_pool.py --jobs 7            (from the repo root)

Replaces the step-by-step scripts/queue_main.sh: there, each step waited for its slowest
model (a group-ensemble network, 7-9 h) while most workers sat idle. Here all jobs share
one pool, so total time is close to (total model-hours / workers). Every job is cached, so
the script can be stopped and restarted. Afterwards it tabulates the extension and
real-time results and rebuilds tables, figures, numbers and the Word manuscript.
"""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from joblib import Parallel, delayed  # noqa: E402

from brp import registry  # noqa: E402
from brp.engine import load  # noqa: E402


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# measured run times (s) of the 24 Nov runs at 7 parallel workers, used only for ordering
EST = {"m_grp3_fwdnet": 34800, "m_grp2_fwdnet": 32100, "m_grp1_fwdnet": 26400,
       "m_nn3_fwdnet": 24900, "m_nn3_direct": 24100, "m_enet_fw": 15600, "m_nn2_fwdnet": 15200,
       "m_nn2_direct": 14000, "m_nn1_fwdnet": 13300, "m_enet_cp": 11900, "m_grp1_direct": 11500,
       "m_nn1_direct": 11200, "nn1_7_lag": 9200, "m_lasso_fw": 7400, "nn3_5": 6500,
       "nn3_7": 6500, "nn3_3": 5800, "nn2_7": 5800, "nn3_543": 5500, "m_gbrt": 5000,
       "nn2_5": 5200, "nn2_3": 4700, "nn1_7": 4500, "m_rf": 3800, "nn1_5": 3800, "nn1_3": 3300,
       "m_lasso_cp": 1300, "gbrt": 1200, "m_et": 600, "enet": 300, "lasso": 300}
SCALE = {"ext": 1.25, "realtime": 0.65}  # longer sample / fewer origins


def jobs():
    """(kind, args, estimate) for every forecast the reported results need."""
    J = []

    def rm(app, sample, conv, names):
        for n in names:
            J.append(("model", (app, sample, conv, n),
                      EST.get(n, 200) * SCALE.get(sample, 1.0)))

    t1 = list(registry.TABLE1) + list(registry.NN_TABLE1)
    t2 = list(registry.TABLE2_LINEAR) + list(registry.NN_TABLE2)
    rm("yields", "rep", "paper", t1)
    rm("macro", "rep", "paper", t2)  # stale (pre-outlier-rule) files were moved away
    rm("yields", "rep", "strict", t1)
    rm("macro", "rep", "strict", ["m_pca8", "m_pca_ln", "m_pls8", "m_ridge_cp", "m_lasso_cp",
                                  "m_enet_cp", "m_ridge_fw", "m_lasso_fw", "m_enet_fw", "m_gbrt",
                                  "m_rf", "m_et", "m_nn3_direct", "m_grp1_fwdnet"])
    rm("yields", "rep", "realised", ["et", "nn1_3"])
    rm("macro", "rep", "realised", ["m_et", "m_grp1_fwdnet"])
    rm("macro_lag", "rep", "paper", ["m_et", "m_nn3_direct", "m_grp1_fwdnet"])
    ext = _script("extension").KEY
    for conv in ("paper", "strict"):
        rm("yields", "ext", conv, ext["yields"])
        rm("de_yields", "rep", conv, ext["de_yields"])
        rm("macro", "ext", conv, ext["macro"])
    for n in _script("realtime").MODELS:
        for p in ("final", "final_lag1", "realtime"):
            J.append(("realtime", (p, n), EST.get(n, 200) * SCALE["realtime"]))
    return J


def is_cached(kind, args):
    if kind == "realtime":
        return load(f"realtime_{args[0]}_{args[1]}") is not None
    app, sample, conv, n = args
    return load(f"{app}_{sample}_{conv}_{n}") is not None


def work(kind, args):
    t = time.time()
    if kind == "realtime":
        tag, msg = _script("realtime").run(*args)
        return tag, msg, time.time() - t
    return _script("run_models").run_one(*args, fast=False, force=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=7)
    ap.add_argument("--no-post", action="store_true", help="skip the output rebuild")
    ap.add_argument("--skip-macro", action="store_true", help="forward-rate models only")
    ap.add_argument("--list", action="store_true", help="only list the missing jobs")
    a = ap.parse_args()
    todo = [j for j in jobs() if not is_cached(j[0], j[1])]
    if a.skip_macro:
        todo = [j for j in todo if j[0] == "model" and not j[1][0].startswith("macro")]
    todo.sort(key=lambda j: -j[2])
    hours = sum(j[2] for j in todo) / 3600
    print(f"=== {time.strftime('%H:%M')} pool: {len(todo)} jobs, ~{hours:.0f} model-hours, "
          f"{a.jobs} workers", flush=True)
    for kind, args, est in todo:
        print(f"    {kind:8s} {' '.join(args):45s} ~{est / 3600:.1f} h", flush=True)
    if a.list:
        return
    failed = False
    if todo:
        res = Parallel(n_jobs=a.jobs, backend="loky", batch_size=1, pre_dispatch="n_jobs",
                       return_as="generator_unordered")(delayed(work)(k, args) for k, args, _ in todo)
        for tag, msg, dt in res:
            failed |= "FAILED" in msg
            print(f"{time.strftime('%H:%M')} {tag:55s} {dt:8.0f}s  {msg}", flush=True)
    print(f"=== {time.strftime('%H:%M')} pool finished{' WITH FAILURES' if failed else ''}",
          flush=True)
    if a.no_post or failed:
        return
    py = sys.executable
    apps = ("yields",) if a.skip_macro else ("yields", "macro")
    steps = [["scripts/extension.py", "--no-run", *(["--skip-macro"] if a.skip_macro else [])]]
    if not a.skip_macro:
        steps.append(["scripts/realtime.py", "--jobs", "1"])
    steps += [["scripts/econ.py", "--app", app, "--convention", conv]
              for app in apps for conv in ("paper", "strict")]
    steps += [["scripts/make_tables.py"], ["scripts/make_figures.py"],
              ["scripts/make_numbers.py"], ["scripts/make_manuscript.py"]]
    for s in steps:
        print(f"=== {time.strftime('%H:%M')} {' '.join(s)}", flush=True)
        subprocess.run([py, *s], cwd=ROOT, check=False)
    print(f"=== {time.strftime('%H:%M')} all done", flush=True)


if __name__ == "__main__":
    main()
