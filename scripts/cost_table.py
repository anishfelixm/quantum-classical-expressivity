"""
COST OF EACH MODEL (Amendment 38, section 2). Descriptive; no new training.

    python scripts/cost_table.py --namespaces 51_e6_tune 45_e1_tune 47_e2_tune 49_e5_tune 42_lr_new_arms

Written on 12 December 2026, with Amendment 38.

WHAT
----
Training time per run is the `wall_time` field. The study's main runs
(01_frozen_backbone_ablation.py) do not record it; the tuning runs
(09_lr_selection.py) do, for every arm they tune, at n = 5, 20 and 100. So the
table is built from tuning namespaces: for each arm, the median wall time per
run, per dataset and n, and over all its runs, with the head's and the whole
model's trainable parameter counts.

WHY ONLY WITHIN A NAMESPACE
---------------------------
One namespace ran on one device type with one thread rule. In the stage-3
namespaces and 42_lr_new_arms that is Colab CPU (AMD EPYC 7B12), circuit arms
with 2 threads and classical arms with 1 (Amendments 33 and 37); the thread
count is the protocol's, not a recorded field, so core-seconds (time x
threads) are printed beside the wall time. Times from different namespaces
are never compared. Each run is a whole training (its epochs, early stopping
included), on cached features: the backbone's cost, the same for every arm,
is not in it.
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import config                                                    # noqa: E402

THREADS = {True: 2, False: 1}        # circuit arms, classical arms (Amendments 33, 37)


def is_circuit(arm):
    return arm.startswith("quantum")


def params(arm, k):
    from models.registry import build_arm
    kw = {"feature_dim": config.FEATURE_DIMS[str(k["bb"])]} if "bb" in k else {}
    m = build_arm(arm, d=int(k.get("dim", 4)), num_classes=2, seed=0, build_backbone=False, **kw)
    c = m.capacity_report()
    return int(c["head"]), int(c["total"])


def table(ns):
    import shards
    rows = [r for r in shards.load_all(ns) if r.get("wall_time") is not None]
    if not rows:
        print(f"\n{ns}: no runs with wall_time here")
        return None
    by = defaultdict(list)
    for r in rows:
        k = r["keys"]
        by[(k["arm"], k["dataset"], str(k["regime"]))].append(float(r["wall_time"]))
    arms = sorted({a for a, _, _ in by})
    any_keys = {r["keys"]["arm"]: r["keys"] for r in rows}
    out = {"namespace": ns, "arms": {}}
    print(f"\n{ns}: median training time per run (s); core-s = time x threads (2 circuit, 1 classical)")
    print(f"  {'arm':24s} {'head':>5s} {'total':>6s} {'all runs':>9s} {'core-s':>7s} "
          + " ".join(f"{d[:5]}{n:>4s}" for d in config.DATASETS for n in ("5", "100")))
    for a in arms:
        allt = [t for (aa, _, _), ts in by.items() if aa == a for t in ts]
        h, tot = params(a, any_keys[a])
        cells = {f"{d} n={n}": float(np.median(by[(a, d, n)])) for d in config.DATASETS
                 for n in ("5", "20", "100") if by.get((a, d, n))}
        med = float(np.median(allt))
        out["arms"][a] = {"head_params": h, "total_params": tot, "runs": len(allt), "median_s": med,
                          "median_core_s": med * THREADS[is_circuit(a)], "cells": cells}
        print(f"  {a:24s} {h:5d} {tot:6d} {med:9.1f} {med * THREADS[is_circuit(a)]:7.1f} "
              + " ".join(f"{cells.get(f'{d} n={n}', float('nan')):9.1f}" for d in config.DATASETS for n in ("5", "100")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--namespaces", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    print(f"COST (descriptive, Amendment 38) | sha {config.git_sha()[:8]}")
    res = [t for t in (table(ns) for ns in args.namespaces) if t]
    out = args.out or os.path.join(config.ARTIFACT_ROOT, "cost_table.json")
    with open(out, "w") as f:
        json.dump({"tables": res, "threads_rule": "circuit 2, classical 1 (protocol, not recorded)",
                   "note": "descriptive (Amendment 38); times compared only within a namespace",
                   "git_sha": config.git_sha()}, f, indent=1)
    print(f"\nWritten: {out}")


if __name__ == "__main__":
    main()
