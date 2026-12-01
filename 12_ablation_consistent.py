"""
12_ablation_consistent.py -- consolidated slice-count and spatial-standardisation
ablation for BOTH cohorts (ADNI and OASIS-3) from one run, single seed 42, so the
shared three-slice fully-registered baseline is a single value reused in both the
slice-count table and the standardisation table and the two tables agree by
construction. Reuses 11_experiments.py for training and metrics. Replaces the two
earlier scripts 12_ablation_slicecount.py and 13_ablation_spatialstd.py.

Cells, per cohort and model, all at seed 42 on the base configuration:
    A = three slices, registered pipeline   (the shared baseline)
    B = one slice,    registered pipeline    (slice-count variant, for Table 9)
    C = three slices, light pipeline         (standardisation variant, for Table 10)

Attach the four slice datasets and the code (08_models.py + 11_experiments.py):
    registered: ad-adni-3class-slices-v2, oasis3-slices-v2
    light:      ad-adni-3class-slices-light-v2, oasis3-slices-light-v2
Output: ablation_consistent.csv (cohort, model, cell, n_slices, pipeline, metrics).
Resumable: a finished (cohort, model, cell) is skipped on a re-run.

Build the tables from this one file:
    Table 9  (slice-count):     per cohort and model, cell B (1 slice) vs cell A (3 slices).
    Table 10 (standardisation): per cohort and model, cell C (light)   vs cell A (registered).
"""
import importlib.util, os, glob, pandas as pd

def _find(n):
    for p in glob.glob(f"/kaggle/input/**/{n}", recursive=True) + [n, os.path.join(os.getcwd(), n)]:
        if p and os.path.exists(p):
            return p
    raise FileNotFoundError(n)

spec = importlib.util.spec_from_file_location("exp", _find("11_experiments.py"))
E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)
OUT = E.OUT; MODELS = ["convnext", "mambad", "vil", "vrwkv"]; SEED = 42

def find_slices(slug):
    for base in ("/kaggle/input", "/kaggle/working", "."):
        if not os.path.isdir(base):
            continue
        for dp, _, _ in os.walk(base):
            if os.path.basename(dp) == "slices" and slug in dp.lower() and os.path.isdir(os.path.join(dp, "train")):
                return dp
    return None

SLUGS = {
    "adni":  {"registered": "ad-adni-3class-slices-v2", "light": "ad-adni-3class-slices-light-v2"},
    "oasis": {"registered": "oasis3-slices-v2",          "light": "oasis3-slices-light-v2"},
}

out = os.path.join(OUT, "ablation_consistent.csv")
rows = []; done = set()
if os.path.exists(out):
    prev = pd.read_csv(out); rows = prev.to_dict("records")
    done = {(r["cohort"], r["model"], r["cell"]) for r in rows}
    print("resume: already have", len(done), "cells")

def record(cohort, model, cell, nsl, pipe, m, mins):
    rows.append(dict(cohort=cohort, model=model, cell=cell, n_slices=nsl, pipeline=pipe,
                     balanced_accuracy=round(m["balanced_accuracy"], 4),
                     f1_macro=round(m["f1_macro"], 4),
                     mcc=round(m["mcc"], 4),
                     macro_auc=round(m.get("macro_auc", float("nan")), 4),
                     minutes=round(mins, 1)))
    pd.DataFrame(rows).to_csv(out, index=False)

for cohort, sl in SLUGS.items():
    reg = find_slices(sl["registered"]); light = find_slices(sl["light"])
    assert reg and light, f"attach {sl['registered']} and {sl['light']}"
    print(f"\n[{cohort}] registered={reg}\n[{cohort}] light={light}")
    E.DATA_DIRS[cohort] = reg
    idxA = E.index_slices(cohort, 3)      # 3-slice registered (shared baseline)
    idxB = E.index_slices(cohort, 1)      # 1-slice registered
    E.DATA_DIRS[cohort] = light
    idxC = E.index_slices(cohort, 3)      # 3-slice light
    for name in MODELS:
        if (cohort, name, "A") not in done:
            m, mins = E.run_one(name, idxA, SEED); record(cohort, name, "A", 3, "registered", m, mins)
            print(f"  {cohort} {name} A (3-slice registered, baseline) done")
        if (cohort, name, "B") not in done:
            m, mins = E.run_one(name, idxB, SEED); record(cohort, name, "B", 1, "registered", m, mins)
            print(f"  {cohort} {name} B (1-slice registered) done")
        if (cohort, name, "C") not in done:
            m, mins = E.run_one(name, idxC, SEED); record(cohort, name, "C", 3, "light", m, mins)
            print(f"  {cohort} {name} C (3-slice light) done")

print("\nDONE ->", out)
print("Cell A is the single shared three-slice registered baseline, reused in Table 9 and Table 10.")
