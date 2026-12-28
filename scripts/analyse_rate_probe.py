"""
AMENDMENT 50: ONE RATE BEYOND THE END OF THE GRID. Exploratory, descriptive; validation AUC on the tuning
seeds only. No training here, and nothing here feeds a confirmatory run.

    python scripts/analyse_rate_probe.py --list --selection-dir <drive>/selections      (the labels to probe)
    python scripts/analyse_rate_probe.py --selection-dir <drive>/selections             (recorded runs)
    python scripts/analyse_rate_probe.py --selection-dir <drive>/selections --unclipped (views X_)

Written on 23 December 2026, after role S44's selections and before any run of 65_rate_probe and before any
selection of Amendments 46, 47 and 49 A existed. The reading below is the plan's (Amendment 50).

WHY
---
The record of 22 December 2026 says a selection at the end of the extended grid (1 above, 3e-5 below) is
used, and reported as "at the end of the extended grid"; the true optimum may lie beyond it. S44 then put
every one of its 15 VQC labels at 1, with validation AUC still rising there. An arm run below its own
optimum is at a disadvantage in every contrast it enters, by an unknown amount. One more rate - 3 beyond 1,
1e-5 beyond 3e-5 - shows whether the curve turns down there or keeps rising, and by how much.

WHAT IS COMPARED, AND WHY IT IS THE FAIR COMPARISON
-------------------------------------------------
Every label a batch selection file lists under "end_of_grid" (S44, S46, S47, S49; a missing file stops the
script: a role does not start before what it needs exists). For each, the probe runs are the tuning runs
again with only the rate changed: the same arm, projection, setting and feature source (09_lr_selection.py's
run_cell, its keys; main from the gate bank, or the 10 October cache where the label was tuned on it), the
same tuning seeds 90001-90005, n = 5, 20, 100, four datasets - 60 cells. Each probe cell is paired with the
same cell at the selected rate in the label's tuning namespace, so seed, split, initialisation and data are
identical on both sides of every difference; only the rate differs. The mean at the selected rate is checked
against the selection file's own value (1e-9): the rows read here are the rows the selection was made on.

THE READING (fixed before any probe run; read on TEST AUC by Amendment 54, 23 December 2026)
-----------------------------------------------------------------------------------------
The tuning score (a run's best validation AUC over its epochs) is the maximum of a noisy series, inflated more
for noisier training - and rate 3 trains more noisily than rate 1. So the reading uses the test AUC of each
run's validation-selected checkpoint (stored in the same records, maximised over nothing); the validation score
is printed beside.
  probe mean lower   -> "turns down": the selected rate is the highest of the rates tried, the next point
                         lower. The END OF GRID flag is reported with that.
  probe mean not lower -> "still rising": the arm's optimum lies at or beyond the probe rate.
                         Every confirmatory result of that arm is reported as from an arm run below its
                         validation optimum, by at least this difference: its contrasts are conservative
                         against it.
No selection, rate, run, prediction or verdict changes. The probe rate is never used for a confirmatory run:
that would be a selection made on one more point than the plan's grid, chosen after seeing where the curve
went. No prediction: the curves give no basis (the VQC's last increments shrink in some cells, e.g. E1 pca,
and grow in others, e.g. E5 pca). No p-value, no interval: five tuning seeds and 10-20 validation images per
cell support a description, not a test.
"""
import argparse
import importlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

PROBE_NS = "65_rate_probe"
SETTINGS = ("main", "E6", "E1", "E2", "E5")
E_SETTINGS = ("E6", "E1", "E2", "E5")
# The batch's tuning namespaces: the settings each was tuned in, and the main setting's feature source
# (b43_colab.ipynb's TUNE; a test asserts the two agree).
TUNING = {"57_pca_tune": {"settings": SETTINGS, "main": "bank"},
          "59_vqc_gain_tune": {"settings": SETTINGS, "main": "bank"},
          "61_sine_elem_tune": {"settings": SETTINGS, "main": "cache"},
          "63_bounded_tune": {"settings": E_SETTINGS, "main": None},
          # Amendment 55 (24 December 2026, before any probe run)
          "70_nohead_tune": {"settings": SETTINGS, "main": "cache"},
          "71_nohead_pca_tune": {"settings": SETTINGS, "main": "bank"},
          "72_unmixed_tune": {"settings": SETTINGS, "main": "cache"},
          # Amendment 57 (24 December 2026, before any probe run); 82 exists only if its extension rule was met
          "78_start_tune": {"settings": ("main",), "main": "cache"},
          "80_start_pca_tune": {"settings": ("main",), "main": "bank"},
          "82_start_ext_tune": {"settings": E_SETTINGS, "main": None, "optional": True},
          # Amendment 59 (28 December 2026, before any probe run); 86 exists only if its extension rule was met
          "84_like_start_tune": {"settings": ("main",), "main": "cache"},
          "86_like_start_ext_tune": {"settings": E_SETTINGS, "main": None, "optional": True}}
# One point beyond each end of the grid the plan defines (record of 22 December 2026).
BEYOND = {"1e+00": 3.0, "3e-05": 1e-5}
TUNE_SEEDS = (90001, 90002, 90003, 90004, 90005)
TUNE_REGIMES = (5, 20, 100)
DATASETS = ("breastmnist", "pneumoniamnist", "bloodmnist", "pathmnist")
CELLS = len(TUNE_SEEDS) * len(TUNE_REGIMES) * len(DATASETS)          # 60
OTHER_KEYS = ("rank", "notanh")                                     # absent from every batch tuning run
MAIN_BANK = {"backbone": "resnet18_l3", "imgsize": 28}


def setting_keys(name, kind):
    """bb and img of a setting as the tuning runs carry them (None = key absent)."""
    if name == "main":
        return dict(MAIN_BANK) if kind == "bank" else {"backbone": None, "imgsize": None}
    import config
    s = config.STAGE3_SETTINGS[name]
    return {"backbone": s["backbone"], "imgsize": s["imgsize"]}


def in_setting(k, S):
    if S["backbone"] is None:
        if "bb" in k:
            return False
    elif str(k.get("bb")) != S["backbone"]:
        return False
    if S["imgsize"] is None:
        return "img" not in k
    return str(k.get("img")) == str(S["imgsize"])


def sel_file(seldir, ns, name):
    return os.path.join(seldir, f"lr_selection_{ns}_{name}.json")


def probe_labels(seldir):
    """Every end-of-grid label of the batch's selections, with the rate one point beyond."""
    out = []
    for ns, T in TUNING.items():
        have = [os.path.exists(sel_file(seldir, ns, name)) for name in T["settings"]]
        if T.get("optional") and any(have) and not all(have):
            raise SystemExit(f"{ns}: selection files for some settings only - finish its S role first")
        for name in T["settings"]:
            p = sel_file(seldir, ns, name)
            if not os.path.exists(p):
                if T.get("optional"):
                    continue
                raise SystemExit(f"{ns} {name}: selection file missing ({p}) - run its S role first")
            sel = json.load(open(p))
            if "end_of_grid" not in sel:
                raise SystemExit(f"{p}: no end_of_grid field - written before the record of 22 December")
            for label in sel["end_of_grid"]:
                r = float(sel["selected"][label])
                key = f"{r:.0e}"
                if key not in BEYOND:
                    raise SystemExit(f"{ns} {name} {label}: end_of_grid at {key}, not an end of the grid")
                arm, bn = label.split("@") if "@" in label else (label, None)
                out.append({"tune_ns": ns, "setting": name, "label": label, "arm": arm, "bn": bn,
                            "kind": T["main"] if name == "main" else "bank",
                            "selected": r, "probe": BEYOND[key],
                            "selected_mean_in_file": float(sel["full_sweep"][label][key])})
    return out


def cells(rows, item, lr):
    """(dataset, n, seed) -> validation AUC for one label at one rate; every cell exactly once."""
    S = setting_keys(item["setting"], item["kind"])
    want = f"{float(lr):.0e}"
    out = {}
    for r in rows:
        k = r["keys"]
        if k["arm"] != item["arm"] or f"{float(k['lr']):.0e}" != want or int(k["dim"]) != 4:
            continue
        if (str(k.get("bn")) != item["bn"]) if item["bn"] else ("bn" in k):
            continue
        if not in_setting(k, S) or any(x in k for x in OTHER_KEYS):
            continue
        if int(k["seed"]) not in TUNE_SEEDS or int(k["regime"]) not in TUNE_REGIMES:
            continue
        c = (k["dataset"], int(k["regime"]), int(k["seed"]))
        if c in out:
            raise RuntimeError(f"{item['setting']} {item['label']} {want}: two runs for {c}")
        if r.get("val_auc") is None or (r.get("test_metrics") or {}).get("auc") is None:
            raise RuntimeError(f"{item['setting']} {item['label']} {want}: no validation or test AUC for {c}")
        out[c] = (float(r["val_auc"]), float(r["test_metrics"]["auc"]))
    if len(out) != CELLS:
        raise SystemExit(f"{item['setting']} {item['label']} at {want}: {len(out)} of {CELLS} cells")
    return out


def describe(item, at_sel, at_probe, check_file=True):
    """The paired description of one label, and its reading."""
    assert set(at_sel) == set(at_probe)
    keys = sorted(at_sel)
    # [0] validation score (the tuning criterion), [1] test AUC of the validation-selected checkpoint (the reading)
    d = np.array([at_probe[c][1] - at_sel[c][1] for c in keys])
    m_sel = float(np.mean([at_sel[c][1] for c in keys]))
    m_probe = float(np.mean([at_probe[c][1] for c in keys]))
    v_sel = float(np.mean([at_sel[c][0] for c in keys]))
    v_probe = float(np.mean([at_probe[c][0] for c in keys]))
    if check_file and abs(v_sel - item["selected_mean_in_file"]) > 1e-9:
        raise SystemExit(f"{item['setting']} {item['label']}: validation mean at the selected rate {v_sel:.6f} differs from "
                         f"the selection file's {item['selected_mean_in_file']:.6f} - not the selection's rows")
    by = {}
    for dim, pos in (("dataset", 0), ("n", 1)):
        groups = {}
        for c, x in zip(keys, d):
            groups.setdefault(str(c[pos]), []).append(x)
        by[dim] = {g: float(np.mean(v)) for g, v in groups.items()}
    lower = m_probe < m_sel
    # Amendment 58: the five tuning seeds are the units; a difference within their noise is not read either way
    by_seed = {}
    for c, x in zip(keys, d):
        by_seed.setdefault(c[2], []).append(x)
    ci = importlib.import_module("analyse_amendment51").seed_ci([np.mean(v) for v in by_seed.values()])
    unclear = ci[0] <= 0 <= ci[1]
    first = ("turns down: the selected rate is the highest of the rates tried, the next point lower" if lower else
             f"still rising: the optimum lies at or beyond {item['probe']:.0e}; every confirmatory result of this arm "
             f"is from an arm run below its optimum, by at least {float(np.mean(d)):+.4f} test AUC on the tuning seeds "
             f"(its contrasts are conservative against it)")
    return {"setting": item["setting"], "label": item["label"], "tune_ns": item["tune_ns"],
            "selected": item["selected"], "probe": item["probe"], "cells": len(keys),
            "statistic": "test AUC of the validation-selected checkpoint (Amendment 54)",
            "mean_selected": m_sel, "mean_probe": m_probe, "mean_difference": float(np.mean(d)),
            "val_selected": v_sel, "val_probe": v_probe, "val_difference": v_probe - v_sel,
            "cells_higher": int(np.sum(d > 0)), "cells_lower": int(np.sum(d < 0)), "cells_equal": int(np.sum(d == 0)),
            "by_dataset": by["dataset"], "by_n": by["n"],
            "seed_ci": ci,
            "reading_first_rule": first,
            "reading": "not resolved: the two rates are not told apart by the tuning seeds" if unclear else first}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection-dir", required=True)
    ap.add_argument("--list", action="store_true", help="print the labels to probe (for the notebook's P50 roles)")
    ap.add_argument("--unclipped", action="store_true", help="read the views X_ of both namespaces")
    args = ap.parse_args()
    items = probe_labels(args.selection_dir)
    if args.list:
        for it in items:
            print(f"  {it['setting']:5s} {it['label']:36s} selected {it['selected']:.0e} -> probe {it['probe']:.0e}")
        print(f"{len(items)} labels, {len(items) * CELLS} runs")
        print("PROBE_LABELS " + json.dumps(items))
        return

    import config
    import shards
    pre = "X_" if args.unclipped else ""
    print(f"AMENDMENT 50 | one rate beyond the end of the grid | {'WITHOUT CLIPPING' if args.unclipped else 'recorded'}"
          f" | sha={config.git_sha()[:8]} (exploratory; validation AUC, tuning seeds)")
    cache = {}

    def rows(ns):
        if ns not in cache:
            cache[ns] = shards.load_all(pre + ns)
            if not cache[ns]:
                raise SystemExit(f"{pre + ns}: no records in {config.SHARD_DIR}")
        return cache[ns]

    result = {"amendment": 50, "unclipped": args.unclipped, "git_sha": config.git_sha(), "labels": []}
    for it in items:
        e = describe(it, cells(rows(it["tune_ns"]), it, it["selected"]), cells(rows(PROBE_NS), it, it["probe"]),
                     check_file=not args.unclipped)
        result["labels"].append(e)
        print(f"  {e['setting']:5s} {e['label']:36s} test {e['selected']:.0e} {e['mean_selected']:.4f} -> "
              f"{e['probe']:.0e} {e['mean_probe']:.4f}  diff {e['mean_difference']:+.4f} "
              f"(validation beside {e['val_difference']:+.4f}) "
              f"(higher in {e['cells_higher']} of {e['cells']})  {e['reading'].split(':')[0].upper()}")
    if not items:
        print("  no label at the end of the grid: nothing to probe")
    out = os.path.join(config.ARTIFACT_ROOT, f"rate_probe{'_unclipped' if args.unclipped else ''}.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    print(f"\nWritten: {out}")


if __name__ == "__main__":
    main()
