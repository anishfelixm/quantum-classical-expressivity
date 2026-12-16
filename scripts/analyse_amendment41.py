"""
AMENDMENT 41 - DOES INPUT SATURATION GO WITH THE NO-CNOT RESULT? Exploratory, every part. No training.

    python scripts/analyse_amendment41.py --sat-dir <drive>/stage3/saturation --selection-dir <drive>/stage3/selections

Written on 15 December 2026, after Amendment 41 was approved (15 December, 17:59 IST) and BEFORE any of its
analyses was computed. The question was raised by the saturation outputs of E6 and E1 (Amendment 37, descriptive):
the CNOT circuit's learned projection is often stuck at the ends of the squash, the no-CNOT circuit's is not,
and the no-CNOT circuit scores higher in every setting so far.

WHAT CAN AND CANNOT BE LEARNED
-----------------------------
Saturation is measured after training. A link between being stuck and scoring lower can mean that saturation
costs accuracy, or that a run which fits worse ends up saturated. These analyses measure how far the data agree
with the story; they cannot show a cause. That needs runs which change saturation and nothing else (a separate
amendment, with its prediction written before any run).

THE DATA
--------
Per run, at n = 5 and n = 100:
    n_active  from scripts/stage3_saturation.py's per-run files (the four angles of the trained model, rebuilt
              from the weights its re-execution saved and checked against its stored predictions to 1e-5; the
              main setting's runs on the 10 October cache they trained on - record of 16 December 2026);
    test AUC  macro one-vs-rest, from the run's stored test predictions (13_family_table.auc_batch).
The arms, each at the rate the existing analyses use:
    main  VQC default (31_entangling_range; Amendment 33's reference VQC) and no-CNOT (43_new_arms, its selected
          rate) - the same runs as Amendment 33's E3 contrast;
    E6, E1, E2, E5  the learned-projection VQC and no-CNOT at the setting's tuned rates (analyse_stage3.want).
Runs are paired by seed within each (setting, dataset, n) cell.

A  Within an arm: in each cell, the Spearman correlation between a run's n_active and its test AUC over the
   seeds; the mean over the cells of a setting and n (and over all settings). A cell where n_active does not
   vary has no correlation and is left out (counted).
B  Between the arms: across every (setting, dataset, n) cell, the Spearman correlation between the cell's mean
   no-CNOT - VQC AUC difference and its mean no-CNOT - VQC n_active difference.
Intervals: B = 2000 resamples of the seeds within every cell (the same draw for both arms of a pair), the
statistic recomputed each time, percentile 95% intervals. Nothing is decided by a threshold.

READING (fixed in the amendment)
    A shows no link and B shows no link -> "saturation does not account for the no-CNOT result".
    A negative-AUC link within the VQC (A's interval for the VQC below 0 at a given n), or a link in B (B's
    interval excluding 0) -> "saturation is associated with the no-CNOT result (exploratory; not shown to be
    its cause)".
    Either way: saturation is measured after training, so the direction is unknown.
Section 1 of the amendment (the main study's angle-scale, tanh and E8 results) is quoted from their recorded
outputs beside these numbers; nothing is recomputed for it.
"""
import argparse
import glob
import importlib
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

VQC, NOCNOT = "quantum_vqc", "quantum_vqc_nocnot"
REGIMES = ("5", "100")
SETTINGS = ("main", "E6", "E1", "E2", "E5")
B_DEFAULT = 2000


ORIG_FEATURES = "10 October cache"     # stage3_saturation.FEATURES_ORIG (record of 16 December 2026)


def sat_entries(sat_dir, ns, need_features=None):
    """name -> per-run saturation entry, from every part file of the namespace (status ok only). For the main
    setting's runs, only entries rebuilt from the 10 October cache they trained on (need_features)."""
    out = {}
    for p in sorted(glob.glob(os.path.join(sat_dir, f"stage3_saturation_{ns}.part*of*.json"))):
        with open(p) as f:
            for name, e in json.load(f).items():
                if e.get("status") == "ok" and (need_features is None or e.get("features") == need_features):
                    out[name] = e
    return out


def sides(setting, selection_dir, root):
    """[(arm, namespace, predicate on keys)] for the VQC and the no-CNOT circuit of one setting."""
    import config
    if setting == "main":
        a33 = importlib.import_module("analyse_amendment33")
        with open(os.path.join(root, a33.LR_SELECTION)) as f:
            lr = json.load(f)["selected"]
        s = a33.Sides.__new__(a33.Sides)            # default() and new() read only these two fields
        s.u, s.lr = False, lr
        out = []
        for arm, fn in ((VQC, s.default), (NOCNOT, s.new)):
            ns, want = fn(arm)(5)
            out.append((arm, ns, lambda k, w=want: w(k) and int(k.get("dim", 4)) == 4
                        and str(k.get("fp", "all")) == "all" and int(k["seed"]) in config.CONFIRMATORY_SEEDS))
        return out
    a3 = importlib.import_module("analyse_stage3")
    S = a3.setting(setting)
    rates, _ = a3.load_rates(S, selection_dir)
    return [(arm, S["runs"], a3.want(arm, False, rates[arm], S)) for arm in (VQC, NOCNOT)]


def collect(ctx, setting, sat_dir, selection_dir, root):
    """(dataset, n) -> arm -> seed -> (n_active, auc). Runs without a saturation entry are counted, not used."""
    import shards
    ft = importlib.import_module("13_family_table")
    cells = defaultdict(lambda: defaultdict(dict))
    missing = defaultdict(int)
    for arm, ns, want in sides(setting, selection_dir, root):
        sat = sat_entries(sat_dir, ns, ORIG_FEATURES if setting == "main" else None)
        for r in ctx.shards.load_all(ns):
            k = r["keys"]
            if str(k["regime"]) not in REGIMES or not want(k):
                continue
            name = shards.shard_name(ns, **k)
            e = sat.get(name)
            if e is None:
                missing[arm] += 1
                continue
            P, y = shards.load_predictions(ns, **k)
            if P is None:
                missing[arm] += 1
                continue
            auc = float(ft.auc_batch(np.asarray(y), np.asarray(P, dtype=np.float64)[None])[0])
            cell = cells[(k["dataset"], str(k["regime"]))][arm]
            if int(k["seed"]) in cell:
                raise RuntimeError(f"{ns}: two {arm} runs for {k['dataset']} n={k['regime']} seed {k['seed']}")
            cell[int(k["seed"])] = (int(e["n_active"]), auc)
    return cells, dict(missing)


def _rho(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return np.nan
    return float(spearmanr(x, y).correlation)


def within_arm(cells, arm, n, B, rng):
    """A: mean over cells of rho(n_active, AUC) over seeds; bootstrap over seeds within cells."""
    data = []
    for (ds, reg), arms in sorted(cells.items()):
        if reg != n or arm not in arms:
            continue
        seeds = sorted(arms[arm])
        a = np.array([arms[arm][s][0] for s in seeds], float)
        u = np.array([arms[arm][s][1] for s in seeds], float)
        data.append((ds, a, u))
    rhos = [_rho(a, u) for _, a, u in data]
    used = [i for i, r in enumerate(rhos) if not np.isnan(r)]
    if not used:
        return None
    est = float(np.mean([rhos[i] for i in used]))
    reps = []
    for _ in range(B):
        vals = []
        for i in used:
            _, a, u = data[i]
            idx = rng.integers(0, len(a), len(a))
            r = _rho(a[idx], u[idx])
            if not np.isnan(r):
                vals.append(r)
        if vals:
            reps.append(np.mean(vals))
    lo, hi = np.percentile(reps, [2.5, 97.5]) if reps else (np.nan, np.nan)
    return {"estimate": est, "ci_lo": float(lo), "ci_hi": float(hi), "cells_used": len(used),
            "cells_without_variation": len(data) - len(used),
            "per_dataset": {data[i][0]: rhos[i] for i in range(len(data))}}


def pair_cells(all_cells):
    """[(setting, dataset, n, d_nactive[seeds], d_auc[seeds])] for cells with both arms, paired by seed."""
    out = []
    for setting, cells in all_cells.items():
        for (ds, reg), arms in sorted(cells.items()):
            if VQC not in arms or NOCNOT not in arms:
                continue
            seeds = sorted(set(arms[VQC]) & set(arms[NOCNOT]))
            if not seeds:
                continue
            dn = np.array([arms[NOCNOT][s][0] - arms[VQC][s][0] for s in seeds], float)
            du = np.array([arms[NOCNOT][s][1] - arms[VQC][s][1] for s in seeds], float)
            out.append((setting, ds, reg, dn, du))
    return out


def between_arms(pairs, B, rng):
    """B: Spearman over cells of mean d_auc vs mean d_nactive; bootstrap over seeds within cells."""
    if len(pairs) < 3:
        return None
    x = [p[3].mean() for p in pairs]
    y = [p[4].mean() for p in pairs]
    est = _rho(x, y)
    reps = []
    for _ in range(B):
        xb, yb = [], []
        for _, _, _, dn, du in pairs:
            idx = rng.integers(0, len(dn), len(dn))
            xb.append(dn[idx].mean())
            yb.append(du[idx].mean())
        r = _rho(xb, yb)
        if not np.isnan(r):
            reps.append(r)
    lo, hi = np.percentile(reps, [2.5, 97.5]) if reps else (np.nan, np.nan)
    return {"estimate": est, "ci_lo": float(lo), "ci_hi": float(hi), "cells": len(pairs),
            "points": [{"setting": s, "dataset": d, "n": n, "d_nactive": float(dn.mean()), "d_auc": float(du.mean()),
                        "seeds": len(dn)} for s, d, n, dn, du in pairs]}


def reading(A, Bres):
    vqc_neg = [k for k, v in A.items() if k[1] == VQC and v and v["ci_hi"] < 0]
    b_link = bool(Bres and (Bres["ci_lo"] > 0 or Bres["ci_hi"] < 0))
    if not vqc_neg and not b_link:
        text = "saturation does not account for the no-CNOT result"
    else:
        text = "saturation is associated with the no-CNOT result (exploratory; not shown to be its cause)"
    return {"text": text, "vqc_negative_link": [f"{s} n={n}" for s, _, n in vqc_neg], "between_arms_link": b_link,
            "always": "saturation is measured after training, so the direction of the link is unknown"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sat-dir", required=True)
    ap.add_argument("--selection-dir", default=None)
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=SETTINGS)
    ap.add_argument("--B", type=int, default=B_DEFAULT)
    args = ap.parse_args()
    ft = importlib.import_module("13_family_table")
    ctx = ft.Ctx()
    root = ctx.config.ARTIFACT_ROOT
    sel = args.selection_dir or os.path.join(root, "selections")
    if args.B != B_DEFAULT:
        print(f"!!! B={args.B}: TESTING ONLY - do not quote these numbers !!!")
    print(f"AMENDMENT 41 (exploratory) | B={args.B} | sha={ctx.config.git_sha()[:8]}", flush=True)
    rng = np.random.default_rng(41)
    all_cells, skipped, missing = {}, {}, {}
    for st in args.settings:
        try:
            cells, miss = collect(ctx, st, args.sat_dir, sel, root)
        except (SystemExit, FileNotFoundError, KeyError) as e:
            skipped[st] = str(e)
            print(f"  {st}: skipped - {e}")
            continue
        if not cells:
            skipped[st] = "no runs with saturation entries"
            print(f"  {st}: skipped - no runs with saturation entries")
            continue
        all_cells[st], missing[st] = cells, miss
        print(f"  {st}: {sum(len(a.get(VQC, {})) for a in cells.values())} VQC and "
              f"{sum(len(a.get(NOCNOT, {})) for a in cells.values())} no-CNOT runs with saturation; "
              f"without a saturation entry: {miss}")
    print("\nDESCRIPTIVE: mean n_active (of 4) and mean test AUC, per setting and n")
    desc = []
    for st, cells in all_cells.items():
        for n in REGIMES:
            row = {"setting": st, "n": n}
            for arm in (VQC, NOCNOT):
                vals = [v for (ds, reg), arms in cells.items() if reg == n for v in arms.get(arm, {}).values()]
                if vals:
                    row[arm] = {"n_active": float(np.mean([v[0] for v in vals])),
                                "auc": float(np.mean([v[1] for v in vals])), "runs": len(vals)}
            desc.append(row)
            if VQC in row and NOCNOT in row:
                print(f"  {st:5s} n={n:<4s} VQC n_active {row[VQC]['n_active']:.2f} AUC {row[VQC]['auc']:.4f}   "
                      f"no-CNOT n_active {row[NOCNOT]['n_active']:.2f} AUC {row[NOCNOT]['auc']:.4f}")
    print("\nA  within an arm: mean over cells of Spearman(n_active, test AUC) over seeds  [95% interval]")
    A = {}
    for st, cells in list(all_cells.items()) + [("all", None)]:
        for arm in (VQC, NOCNOT):
            for n in REGIMES:
                if st == "all":
                    merged = {(s, ds, reg): arms for s, c in all_cells.items() for (ds, reg), arms in c.items()}
                    res = within_arm({(f"{k[0]}:{k[1]}", k[2]): v for k, v in merged.items()}, arm, n, args.B, rng)
                else:
                    res = within_arm(cells, arm, n, args.B, rng)
                A[(st, arm, n)] = res
                if res:
                    print(f"  {st:5s} {arm:20s} n={n:<4s} {res['estimate']:+.3f} [{res['ci_lo']:+.3f},{res['ci_hi']:+.3f}]"
                          f"  ({res['cells_used']} cells; {res['cells_without_variation']} without variation)")
    print("\nB  between the arms: Spearman over cells of (no-CNOT - VQC AUC) vs (no-CNOT - VQC n_active)")
    Bres = between_arms(pair_cells(all_cells), args.B, rng)
    if Bres:
        print(f"  rho {Bres['estimate']:+.3f} [{Bres['ci_lo']:+.3f},{Bres['ci_hi']:+.3f}] over {Bres['cells']} cells")
        for p in Bres["points"]:
            print(f"    {p['setting']:5s} {p['dataset']:15s} n={p['n']:<4s} d_n_active {p['d_nactive']:+.2f}  "
                  f"d_AUC {p['d_auc']:+.4f}  ({p['seeds']} seeds)")
    R = reading({k: v for k, v in A.items() if k[0] != "all"}, Bres)
    print("\nREADING (Amendment 41): " + R["text"] + ".")
    print("ALWAYS: " + R["always"] + ".")
    out = os.path.join(root, "amendment41.json")
    with open(out + ".tmp", "w") as f:
        json.dump({"descriptive": desc, "A": [{"setting": k[0], "arm": k[1], "n": k[2], **(v or {})} for k, v in A.items()],
                   "B": Bres, "reading": R, "skipped": skipped, "missing_saturation": missing, "B_resamples": args.B,
                   "git_sha": ctx.config.git_sha()}, f, indent=1)
    os.replace(out + ".tmp", out)
    print(f"\nWritten: {out}")


if __name__ == "__main__":
    main()
