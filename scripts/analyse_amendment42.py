"""
AMENDMENT 42 - DOES THE FEATURE SOURCE CHANGE VQC - MATCHED AT n = 5? Exploratory.

    python scripts/analyse_amendment42.py --workers 7 --cache-dir <drive>/stage3/stats_cache/a42/recorded
    python scripts/analyse_amendment42.py --workers 7 --unclipped --cache-dir <drive>/stage3/stats_cache/a42/unclipped

Written on 16 December 2026, after Amendment 42 was approved (16 December, 10:13 IST) and BEFORE any of its runs.

WHY
---
Amendment 40 part A compared the original 40 seeds with Amendment 35's fresh 40 seeds. The two sets differ in
the seeds AND in where their features were extracted: the original seeds trained on the 10 October cache (built
on the study's first machine), the fresh seeds on caches built on Colab, which Amendment 37's gate showed
bit-identical to the gate bank. The two sources differ by up to about 2e-3 (record of 16 December 2026). Here
the original seeds are trained again with the gate bank's features and nothing else changed, so the feature
source is measured on its own.

THE RUNS (namespace 54_feature_source; notebook role A42r)
-----------------------------------------------------------
The original seeds' two sides of Amendment 40 part A (analyse_amendment33.Sides.default), at n = 5, the 40
confirmatory seeds, all four datasets, d = 4, with the same command-line settings as the runs they repeat:
    VQC      31_entangling_range's:  --lr-head 1e-2 --lr-quantum 1e-2
    matched  32_squash's:            --lr-head 1e-2 --with-tanh
plus --backbone resnet18_l3 --imgsize 28 (the gate bank; keys bb, img). Colab CPU (AMD EPYC 7B12), circuits 2
threads, classical heads 1 (Amendment 33's defaults check reproduced both sources with these thread counts).
Every run is re-executed and must be IDENTICAL (C_54_feature_source); the clipped ones are run again without
clipping (CU_54_feature_source). The defaults check: this commit's code re-executes seed 42's runs of 31 (VQC)
and 32 (matched) on the 10 October cache, every one IDENTICAL, so the code is the same on both sides and the
features are the only change.

WHAT IS COMPUTED
----------------
One cell per dataset at n = 5, holding four arms on the same 40 seeds:
    vb, mb   VQC and matched, gate bank        (54_feature_source)
    vc, mc   VQC and matched, 10 October cache (31_entangling_range, 32_squash: the original runs)
For each nested-bootstrap draw (13_family_table's: test images and seed positions resampled within the cell;
B = 2000; one draw serves all four arms, so everything is paired by seed and image):
    delta_bank   mean over seeds of AUC(vb) - AUC(mb)
    delta_cache  mean over seeds of AUC(vc) - AUC(mc)
    D            mean over seeds of [AUC(vb) - AUC(mb)] - [AUC(vc) - AUC(mc)]
Pooled with equal weight over the four cells (13's pool rule). Percentile 95% intervals, +1-corrected p.
The random seed of each cell is 13_family_table.cell_seed("a42_feature_source", cell); the analysis without
clipping uses the same cells and seeds, so the same draws. delta_cache is the quantity Amendment 40 reported
as +0.0155 [+0.0044, +0.0270]; its point estimate must agree (the interval comes from other draws).
Descriptive: each cell's D with its interval; per arm and dataset, the per-run AUC difference bank - cache
(same seed): mean, SD and largest absolute value.

PREDICTION (fixed in the amendment)
    F-P1  D(5)'s 95% interval contains 0.
READING (fixed in the amendment)
    contains 0  -> "changing only the feature source gave no detectable change in VQC - matched at n = 5
                    (D = x [lo, hi])"; A1 is read as a comparison of seed sets, within D's precision.
    excludes 0  -> "A1 compares the seeds together with the feature source, and the two cannot be separated";
                    the sentence is added wherever A1 is reported.
    Either way, Amendment 40's pooled wording does not change.
"""
import argparse
import importlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
ft = importlib.import_module("13_family_table")

VQC, MATCHED = "quantum_vqc", "matched_param_fullrank"
NS54, NS31, NS32 = "54_feature_source", "31_entangling_range", "32_squash"
BANK = {"bb": "resnet18_l3", "img": "28"}
RATE = "1e-02"
REGIME = "5"
GROUP = "a42_feature_source"
ARMS = ("vb", "mb", "vc", "mc")
OUTPUTS = ("delta_bank", "delta_cache", "D")
SEEDS = 40
REFERENCE = "+0.0155 [+0.0044, +0.0270] (Amendment 40, part A: the original seeds, recorded)"


# ------------------------------------------------------------------ the sides
def _rate(k, key):
    return key in k and f"{float(k[key]):.0e}" == RATE


def bank_want(arm):
    """Predicate on 54's keys: the arm with its original settings, on the gate bank, nothing else set."""
    extra = {"wd", "dropout", "fpen", "bn", "L", "as", "rank"}

    def want(k):
        if k["arm"] != arm or any(str(k.get(a)) != v for a, v in BANK.items()) or extra & set(k):
            return False
        if arm == VQC:
            return _rate(k, "lrh") and _rate(k, "lrq") and "notanh" not in k
        return _rate(k, "lrh") and str(k.get("notanh")) == "0"
    return want


def cache_want(arm):
    """The original runs: analyse_amendment33.Sides.default's predicates (Amendment 40 part A's original side)."""
    def no_reg(k):
        return not any(x in k for x in ("wd", "dropout", "fpen"))

    def no_bank(k):
        return "bb" not in k and "img" not in k
    if arm == VQC:
        return lambda k: k["arm"] == VQC and _rate(k, "lrh") and _rate(k, "lrq") and no_reg(k) and no_bank(k)
    return lambda k: k["arm"] == MATCHED and str(k.get("notanh")) == "0" and no_reg(k) and no_bank(k)


def view(ns, unclipped):
    return "X_" + ns if unclipped else ns


def sides(unclipped):
    """arm tag -> (namespace, predicate)."""
    return {"vb": (view(NS54, unclipped), bank_want(VQC)), "mb": (view(NS54, unclipped), bank_want(MATCHED)),
            "vc": (view(NS31, unclipped), cache_want(VQC)), "mc": (view(NS32, unclipped), cache_want(MATCHED))}


def pick(records, want):
    """dataset -> seed -> record, at n = 5, d = 4. Two matching runs for one (dataset, seed) stop the script."""
    out = {}
    for r in records:
        k = r["keys"]
        if str(k["regime"]) != REGIME or int(k["dim"]) != 4 or not want(k):
            continue
        d = out.setdefault(k["dataset"], {})
        s = int(k["seed"])
        if s in d:
            raise RuntimeError(f"two runs for {k['dataset']} n={REGIME} seed {s} under one selection")
        d[s] = r
    return out


def load_cells(ctx, unclipped, seeds):
    """One cell per dataset with the four arms on the same seeds. Every seed must be on every side."""
    S = sides(unclipped)
    picked, loaded = {}, {}
    for tag, (ns, want) in S.items():
        if ns not in loaded:
            loaded[ns] = ctx.shards.load_all(ns)
            if not loaded[ns]:
                raise SystemExit(f"{ns}: no records")
        picked[tag] = pick(loaded[ns], want)
    cells = []
    for ds in sorted(picked["vb"]):
        have = [set(picked[t].get(ds, {})) for t in ARMS]
        common = sorted(set.intersection(*have))
        if common != sorted(seeds):
            raise SystemExit(f"{ds}: the four sides do not all hold the 40 confirmatory seeds "
                             f"({[len(h) for h in have]} runs; {len(common)} in common)")
        arms, y = {}, None
        for t in ARMS:
            P, yt = ft._stack(ctx, S[t][0], picked[t][ds], common)
            if P is None:
                raise SystemExit(f"{S[t][0]}: predictions missing at {ds}")
            if y is None:
                y = yt
            elif not np.array_equal(y, yt):
                raise RuntimeError(f"test labels differ between the sides at {ds}")
            arms[t] = P
        cells.append(ft._cell(ds, REGIME, common, y, arms))
    if len(cells) != 4:
        raise SystemExit(f"{len(cells)} datasets, need 4")
    return cells


# ------------------------------------------------------------------ the statistic
def stat_dd(cell, idx, ss):
    """[delta_bank, delta_cache, D] on one draw: the same images and seeds for all four arms."""
    y = cell["y"][idx]
    a = {t: ft.auc_batch(y, cell["arms"][t][ss][:, idx]) for t in ARMS}
    db, dc = a["vb"] - a["mb"], a["vc"] - a["mc"]
    return np.array([ft._nanmean(db), ft._nanmean(dc), ft._nanmean(db - dc)])


def cell_job(job):
    """13_family_table._cell_job with stat_dd: observed value plus B nested-bootstrap replicates."""
    cell, B, seed = job
    N, S = len(cell["y"]), cell["n_seeds"]
    obs = stat_dd(cell, np.arange(N), np.arange(S))
    reps = np.full((B, obs.size), np.nan)
    rng = np.random.default_rng(seed)
    for b in range(B):
        idx = rng.integers(0, N, N)
        if np.unique(cell["y"][idx]).size < 2:       # degenerate draw
            continue
        reps[b] = stat_dd(cell, idx, rng.integers(0, S, S))
    return obs, reps


def compute(cells, B, workers, cache_path):
    """(obs, reps) per cell; cached on disk with the cells' identity, so a rerun reads it."""
    meta = json.dumps({"group": GROUP, "B": B, "stat": "dd",
                       "cells": [[c["dataset"], c["regime"], list(map(int, c["seeds"]))] for c in cells]})
    if cache_path and os.path.exists(cache_path):
        z = np.load(cache_path, allow_pickle=False)
        if str(z["meta"]) == meta:
            print(f"  {GROUP}: cached ({len(cells)} cells)")
            return list(z["obs"]), list(z["reps"])
    t0 = time.time()
    jobs = [(c, B, ft.cell_seed(GROUP, c)) for c in cells]
    if workers > 1:
        with ProcessPoolExecutor(min(workers, len(jobs))) as ex:
            res = list(ex.map(cell_job, jobs))
    else:
        res = [cell_job(j) for j in jobs]
    obs, reps = [r[0] for r in res], [r[1] for r in res]
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.savez(cache_path, obs=np.stack(obs), reps=np.stack(reps), meta=meta)
    print(f"  {GROUP}: computed ({len(cells)} cells) in {time.time() - t0:.0f}s")
    return obs, reps


def pooled_rows(cells, obs, reps, B):
    """The pooled rows (equal weight per cell, 13's pool rule) and each cell's D (descriptive)."""
    o = ft._nanmean(np.stack(obs), 0)
    r = ft._nanmean(np.stack(reps), 0)
    rows = []
    for j, name in enumerate(OUTPUTS):
        st = ft.ci_p(o[j], r[:, j], B)
        rows.append({"row": name, "n": REGIME, "subset": "all", **(st or {"status": "too few valid replicates"})})
    for c, ob, rp in zip(cells, obs, reps):
        st = ft.ci_p(ob[2], rp[:, 2], B)
        rows.append({"row": "D", "n": REGIME, "subset": c["dataset"], "descriptive": True,
                     **(st or {"status": "too few valid replicates"})})
    return rows


def per_run(cells):
    """Per arm and dataset: the per-run AUC difference bank - cache (same seed), on the full test set."""
    out = []
    for c in cells:
        a = {t: ft.auc_batch(c["y"], c["arms"][t]) for t in ARMS}
        for arm, (b, k) in ((VQC, ("vb", "vc")), (MATCHED, ("mb", "mc"))):
            d = a[b] - a[k]
            out.append({"dataset": c["dataset"], "arm": arm, "mean": float(np.nanmean(d)),
                        "sd": float(np.nanstd(d, ddof=1)), "max_abs": float(np.nanmax(np.abs(d))),
                        "runs": int(np.isfinite(d).sum())})
    return out


def verdict(rows):
    r = next((x for x in rows if x["row"] == "D" and x["subset"] == "all"), None)
    if not r or "ci_lo" not in r:
        return {"F-P1": "not computed"}
    holds = bool(r["ci_lo"] <= 0 <= r["ci_hi"])
    x = f"D = {r['estimate']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]"
    text = (f"changing only the feature source gave no detectable change in VQC - matched at n = 5 ({x})"
            if holds else
            f"A1 compares the seeds together with the feature source, and the two cannot be separated ({x})")
    return {"F-P1": "HOLDS" if holds else "FAILS", "reading": text}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--B", type=int, default=ft.B_DEFAULT)
    ap.add_argument("--unclipped", action="store_true")
    ap.add_argument("--cache-dir", default=None)
    args = ap.parse_args()
    if args.B != ft.B_DEFAULT:
        print(f"!!! B={args.B}: TESTING ONLY - do not quote these numbers !!!")
    ctx = ft.Ctx()
    seeds = list(map(int, ctx.config.CONFIRMATORY_SEEDS))
    assert len(seeds) == SEEDS
    tag = " WITHOUT CLIPPING" if args.unclipped else ""
    print(f"AMENDMENT 42{tag} (exploratory) | B={args.B} | sha={ctx.config.git_sha()[:8]}", flush=True)
    cells = load_cells(ctx, args.unclipped, seeds)
    for c in cells:                                         # integrity, every run (13's self-check)
        for t, P in c["arms"].items():
            ft.selfcheck_metrics(c["y"], P, f"{GROUP}/{c['dataset']}/{t}")
    cache = os.path.join(args.cache_dir, f"{GROUP}.npz") if args.cache_dir else None
    obs, reps = compute(cells, args.B, args.workers, cache)
    rows = pooled_rows(cells, obs, reps, args.B)
    runs = per_run(cells)
    v = verdict(rows)
    print(f"\nn = 5, 40 seeds, 4 datasets; equal weight per dataset; B = {args.B}")
    for r in rows:
        if "ci_lo" in r:
            lab = r["row"] if r["subset"] == "all" else f"  D, {r['subset']} (descriptive)"
            print(f"  {lab:34s} {r['estimate']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]  p={r['p']:.4f}")
        else:
            print(f"  {r['row']} {r['subset']}: {r.get('status')}")
    print(f"  reference for delta_cache: {REFERENCE}")
    print("\nPer-run AUC, bank - cache, same seed (descriptive):")
    for x in runs:
        print(f"  {x['dataset']:15s} {x['arm']:24s} mean {x['mean']:+.4f}  sd {x['sd']:.4f}  "
              f"largest |diff| {x['max_abs']:.4f}  ({x['runs']} runs)")
    print(f"\nF-P1 (D's interval contains 0): {v['F-P1']}")
    if "reading" in v:
        print(f"Reading: {v['reading']}")
    print("Exploratory. Amendment 40's pooled wording does not change either way.")
    out = os.path.join(ctx.config.ARTIFACT_ROOT, f"amendment42{'_unclipped' if args.unclipped else ''}.json")
    with open(out + ".tmp", "w") as f:
        json.dump({"rows": rows, "per_run": runs, "verdict": v, "B": args.B, "reference": REFERENCE,
                   "cells": [[c["dataset"], c["regime"], c["n_seeds"]] for c in cells],
                   "git_sha": ctx.config.git_sha(), "unclipped": args.unclipped,
                   "note": "exploratory (Amendment 42)"}, f, indent=1,
                  default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
    os.replace(out + ".tmp", out)
    print(f"\nWritten: {out}")


if __name__ == "__main__":
    main()
