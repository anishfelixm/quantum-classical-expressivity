"""
CLINICAL METRICS (Amendment 38). Descriptive and exploratory; no new training.

    python scripts/clinical_metrics.py --source main --cache-dir <drive>/clinical_cache
    python scripts/clinical_metrics.py --source a35  --cache-dir <drive>/clinical_cache
    python scripts/clinical_metrics.py --source E6   --cache-dir <drive>/clinical_cache --selection-dir <drive>/selections

Written on 12 December 2026, with Amendment 38, before any of these numbers was
computed.

WHY
---
Medical-imaging readers expect more than AUC. Every run saved its test
probabilities, so these metrics need no new run. Some of the AUC results have
been seen, so nothing here is a test: estimates and 95% intervals only, no
p-values, no BH, no prediction.

METRICS (each run's test split; predicted class = arg-max, no threshold tuned)
    sensitivity, specificity   BreastMNIST, PneumoniaMNIST only; positive class =
                               the disease ("malignant", "pneumonia"), found by
                               name in medmnist.INFO and checked
    balanced accuracy          mean of the per-class recalls
    macro F1                   mean of the per-class F1 scores
    ECE                        top-label confidence, 15 equal-width bins,
                               weighted by bin size
    Brier score                mean over images of the squared error between
                               the probability vector and the one-hot label

CONTRASTS: the same cells as the AUC analyses (the same loaders):
    main  VQC - matched, 01_frozen_tuned (13_family_table's primary group)
    a35   Amendment 35 Part A's three contrasts (44_fresh_seeds)
    E6, E1, E2, E5   the six contrasts of the setting (analyse_stage3.py)

STATISTICS: the study's nested bootstrap design (within each dataset and n:
seeds resampled, then test images; the same draws for both arms; equal weight
per cell; B = 2000; percentile intervals). Per cell, a metric is the mean over
seeds of arm a minus arm b. Sensitivity and specificity pool the two binary
datasets only. Also printed: each arm's own level, pooled the same way.
"""
import argparse
import importlib
import json
import multiprocessing
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

import fast_stats as fs  # noqa: E402

METRICS = ("sensitivity", "specificity", "balanced_accuracy", "macro_f1", "ece", "brier")
N_BINS = 15
DISEASE = {"breastmnist": "malignant", "pneumoniamnist": "pneumonia"}
POS = {}                                         # dataset -> positive label index, set by positives()


def positives():
    """The disease label of each binary dataset, found by name in medmnist.INFO."""
    import medmnist
    out = {}
    for ds, word in DISEASE.items():
        lab = medmnist.INFO[ds]["label"]
        hits = [int(k) for k, v in lab.items() if word in v.lower()]
        if len(hits) != 1 or len(lab) != 2:
            raise SystemExit(f"{ds}: cannot find the single '{word}' class in {lab}")
        out[ds] = hits[0]
    return out


def _nanmean(x, axis=None):
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(x, axis=axis)


def metrics(y, P, dataset, pos=None):
    """P [S, N, C] probabilities, y [N] labels -> [S, 6] in METRICS order."""
    pos = POS if pos is None else pos
    S, N, C = P.shape
    pred = P.argmax(-1)
    onehot = np.eye(C, dtype=np.float64)[y]
    brier = ((P.astype(np.float64) - onehot) ** 2).sum(-1).mean(-1)
    conf = P.max(-1).astype(np.float64)
    correct = pred == y
    bins = np.minimum((conf * N_BINS).astype(int), N_BINS - 1)
    ece = np.zeros(S)
    for b in range(N_BINS):
        m = bins == b
        ece += np.abs((correct & m).sum(1) - (conf * m).sum(1)) / N
    rec = np.full((S, C), np.nan)
    f1 = np.full((S, C), np.nan)
    for c in range(C):
        is_c = y == c
        pc = pred == c
        if is_c.any():
            rec[:, c] = pc[:, is_c].mean(1)
        tp = (pc & is_c).sum(1)
        fp = (pc & ~is_c).sum(1)
        fn = (~pc & is_c).sum(1)
        den = 2 * tp + fp + fn
        f1[:, c] = np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), np.nan)
    sens = spec = np.full(S, np.nan)
    if dataset in pos:
        p = pos[dataset]
        sens, spec = rec[:, p], rec[:, 1 - p]
    return np.stack([sens, spec, _nanmean(rec, 1), _nanmean(f1, 1), ece, brier], axis=1)


def stat(cell, idx, ss):
    """[3, 6]: a - b, a, b; each the mean over the resampled seeds."""
    y = cell["y"][idx]
    A = metrics(y, cell["arms"]["a"][ss][:, idx], cell["dataset"])
    B = metrics(y, cell["arms"]["b"][ss][:, idx], cell["dataset"])
    return np.stack([_nanmean(A - B, 0), _nanmean(A, 0), _nanmean(B, 0)])


def _job(job):
    cell, B, seed, pos = job
    POS.update(pos)
    N, S = len(cell["y"]), cell["n_seeds"]
    obs = stat(cell, np.arange(N), np.arange(S))
    reps = np.full((B,) + obs.shape, np.nan)
    rng = np.random.default_rng(seed)
    fast = {t: fs.FastClinical(cell["y"], cell["arms"][t], cell["dataset"], POS, N_BINS) for t in ("a", "b")}

    def quick(idx, ss):
        A, B_ = (fast[t].draw(idx, ss, _nanmean) for t in ("a", "b"))
        return np.stack([_nanmean(A - B_, 0), _nanmean(A, 0), _nanmean(B_, 0)])

    if not fs.same(quick(np.arange(N), np.arange(S)), obs):
        raise RuntimeError(f"{cell['dataset']} n={cell['regime']}: the fast metrics differ from the original - send this")
    checked = 0
    for b in range(B):
        idx = rng.integers(0, N, N)
        if np.unique(cell["y"][idx]).size < 2:          # degenerate draw, as in 13_family_table
            continue
        ss = rng.integers(0, S, S)
        reps[b] = quick(idx, ss)
        if checked < fs.N_CHECK:                        # the same numbers, faster: see fast_stats.py
            checked += 1
            if not fs.same(reps[b], stat(cell, idx, ss)):
                raise RuntimeError(f"{cell['dataset']} n={cell['regime']}, draw {b}: the fast metrics differ from the "
                                   f"original - send this")
    return obs, reps


def cell_seed(group, cell):
    return 20261212 + zlib.crc32(f"clinical|{group}|{cell['dataset']}|{cell['regime']}".encode())


def groups_of(source, selection_dir, ft):
    """name -> (experiment, loader, planned seeds, label), the AUC analyses' own loaders."""
    if source == "main":
        e, loader, _, _, planned = ft.GROUPS["primary"]
        return {"main_vqc_vs_matched": (e, loader, planned, "VQC - matched, 01_frozen_tuned (the main result)")}
    if source == "a35":
        a35 = importlib.import_module("analyse_amendment35")
        return {name: (g[0], g[1], g[4], g[5]) for name, g in a35.make_groups(False).items()}
    a3 = importlib.import_module("analyse_stage3")
    S = a3.setting(source)
    rates, _ = a3.load_rates(S, selection_dir)
    return {name: (g[0], g[1], g[4], g[5]) for name, g in a3.make_groups(S, rates, False).items()}


def run_group(ctx, ft, name, g, B, workers, cache_dir, pos):
    experiment, loader, planned, label = g
    cells = loader(ctx, experiment)
    why = ft.completeness(cells, True, planned)
    if why:
        print(f"  {name:32s} NOT COMPUTED - {why}")
        return None
    meta = json.dumps({"experiment": experiment, "B": B, "metrics": METRICS, "bins": N_BINS, "pos": pos,
                       "cells": [[c["dataset"], c["regime"], c["seeds"]] for c in cells]})
    path = os.path.join(cache_dir, f"clinical_{name}.npz")
    if os.path.exists(path):
        z = np.load(path, allow_pickle=False)
        if str(z["meta"]) == meta:
            print(f"  {name:32s} cached")
            return cells, list(z["obs"]), list(z["reps"]), label
    t0 = time.time()
    jobs = [(c, B, cell_seed(name, c), pos) for c in cells]
    if workers > 1:
        with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=multiprocessing.get_context("fork")) as ex:
            res = list(ex.map(_job, jobs))
    else:
        res = [_job(j) for j in jobs]
    obs, reps = [r[0] for r in res], [r[1] for r in res]
    os.makedirs(cache_dir, exist_ok=True)
    np.savez(path + ".tmp.npz", obs=np.stack(obs), reps=np.stack(reps), meta=meta)
    os.replace(path + ".tmp.npz", path)
    print(f"  {name:32s} computed ({len(cells)} cells) in {time.time() - t0:.0f}s", flush=True)
    return cells, obs, reps, label


def summarise(ft, name, result, B):
    cells, obs, reps, label = result
    out = []
    print(f"\n--- {name}: {label}   (descriptive; a - b, then the level of each arm)")
    print(f"    {'metric':18s} {'n':>4s} {'a - b':>9s} {'95% interval':>21s} {'a':>7s} {'b':>7s}")
    for n in ft.REGIMES:
        ix = [i for i, c in enumerate(cells) if int(c["regime"]) == n]
        if not ix:
            continue
        o = _nanmean(np.stack([obs[i] for i in ix]), 0)          # [3, 6]
        r = _nanmean(np.stack([reps[i] for i in ix]), 0)         # [B, 3, 6]
        for j, m in enumerate(METRICS):
            d = r[:, 0, j]
            d = d[np.isfinite(d)]
            lo, hi = (np.percentile(d, [2.5, 97.5]) if d.size >= B // 2 else (np.nan, np.nan))
            row = {"analysis": name, "metric": m, "n": n, "estimate": float(o[0, j]),
                   "ci_lo": float(lo), "ci_hi": float(hi), "level_a": float(o[1, j]), "level_b": float(o[2, j]),
                   "b_valid": int(d.size)}
            out.append(row)
            if np.isfinite(row["estimate"]):
                print(f"    {m:18s} {n:4d} {row['estimate']:+9.4f} [{lo:+.4f},{hi:+.4f}] "
                      f"{row['level_a']:7.4f} {row['level_b']:7.4f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=["main", "a35", "E6", "E1", "E2", "E5"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--selection-dir", default=None, help="stage-3 sources: folder of <tuning namespace>.json")
    args = ap.parse_args()
    a33 = importlib.import_module("analyse_amendment33")
    ft = a33.ft
    ctx = ft.Ctx()
    root = ctx.config.ARTIFACT_ROOT
    pos = positives()
    POS.update(pos)
    print(f"CLINICAL METRICS | {args.source} | B={args.B} | sha={ctx.config.git_sha()[:8]} | positive class "
          + ", ".join(f"{d} label {i} ({DISEASE[d]})" for d, i in pos.items()), flush=True)
    if args.B != 2000:
        print(f"!!! B={args.B}: TESTING ONLY - do not quote these numbers !!!")
    groups = groups_of(args.source, args.selection_dir or os.path.join(root, "selections"), ft)
    cache = args.cache_dir or os.path.join(root, "clinical_cache")
    rows, missing = [], []
    for name, g in groups.items():
        r = run_group(ctx, ft, name, g, args.B, args.workers, cache, pos)
        if r is None:
            missing.append(name)
            continue
        rows += summarise(ft, name, r, args.B)
    out = os.path.join(root, f"clinical_{args.source}.json")
    with open(out, "w") as f:
        json.dump({"source": args.source, "rows": rows, "not_computed": missing, "B": args.B,
                   "positive_class": pos, "bins": N_BINS, "note": "descriptive (Amendment 38)",
                   "git_sha": ctx.config.git_sha()}, f, indent=1)
    print(f"\nWritten: {out}" + (f"   NOT COMPUTED: {missing}" if missing else ""))


if __name__ == "__main__":
    main()
