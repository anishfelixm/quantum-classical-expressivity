"""
AMENDMENT 54: THE TUNING SCORE AND THE TEST SCORE, SIDE BY SIDE. Exploratory, descriptive; saved tuning records
only. No training, and nothing here changes a selection, a rate or a run.

    python scripts/analyse_amendment54.py --selection-dir <drive>/selections

Written on 23 December 2026, after role S44's selections and before any run of this amendment.

WHY
---
Every rate in this study is selected on a run's BEST validation AUC over its epochs (train_model's best_val_auc:
the maximum of the per-epoch validation AUC, on 2 x n images per class - 20 for a binary task at n = 5). The
maximum of a noisy series is biased upward, and more so the noisier the series. A high rate trains noisily, so
its validation score is inflated more than a low rate's: the criterion can favour a noisy rate that is not
better. S44 put every frozen-projection VQC label at rate 1, still rising, and Amendment 50 compares 1 with 3:
the two places where this bias acts most.
The same records hold the TEST AUC of the checkpoint chosen on validation. Nothing is maximised over on the
test set, so it carries no such inflation: it is the fair measure of how good the chosen checkpoint is.

WHAT IS REPORTED
----------------
For every tuning namespace present - the batch's (57, 59, 61, 63), Amendment 50's probe (65, merged into its
label's curve as one more rate), the stage-3 settings' (45, 47, 49, 51) and the study's main tuning
(09_lr_selection) - per setting, label and rate: the mean validation score (the selection criterion) and the
mean test AUC over the same tuning cells, pooled and per n; the rate at which each curve peaks; and the
selected rate. Same cells on both sides of every comparison.
  Reading per label: "same peak" - the test curve peaks at the selected rate; "test peaks lower" - the
  validation score favoured a higher rate than the test AUC does (the confirmatory arm may run above its test
  optimum: a disadvantage to it); "test peaks higher" - the reverse.

The test images are MedMNIST's fixed test set, which the confirmatory runs are also scored on. That is why
nothing is chosen from this table: it describes the tuning criterion, it does not replace it. Tuning seeds only.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
a51 = __import__("analyse_amendment51")

BATCH_TUNE = ("57_pca_tune", "59_vqc_gain_tune", "61_sine_elem_tune", "63_bounded_tune",
              "70_nohead_tune", "71_nohead_pca_tune", "72_unmixed_tune",          # Amendment 55
              "78_start_tune", "80_start_pca_tune", "82_start_ext_tune",          # Amendment 57
              "84_like_start_tune", "86_like_start_ext_tune")                     # Amendment 59
PROBE_NS = "65_rate_probe"
MAIN_TUNE = "09_lr_selection"


def stage3_tune():
    import config
    return [s["tune"] for s in config.STAGE3_SETTINGS.values()]


def curves(rows):
    """(setting, label) -> rate -> n -> [(val, test)]; tuning records only (no lrq, rank or notanh)."""
    out = {}
    for r in rows:
        k = r["keys"]
        if int(k.get("dim", 4)) != 4 or any(x in k for x in ("lrq", "rank", "notanh")):
            continue
        if r.get("val_auc") is None or (r.get("test_metrics") or {}).get("auc") is None:
            continue
        rate = f"{float(k['lr']):.0e}"
        out.setdefault((a51.setting_of(k), a51.label_of(k)), {}).setdefault(rate, {}).setdefault(
            int(k["regime"]), []).append((float(r["val_auc"]), float(r["test_metrics"]["auc"]), int(k["seed"])))
    return out


def peak(means):
    return max(sorted(means), key=means.get)


def describe(name, label, c, selected):
    """Pooled and per-n means of both scores per rate; peaks; the reading."""
    counts = {rate: sum(len(v) for v in by_n.values()) for rate, by_n in c.items()}
    if len(set(counts.values())) != 1:
        raise SystemExit(f"{name} {label}: unequal cells per rate {counts} - not the same cells on every side")
    val = {r: float(np.mean([v for x in by_n.values() for v, _, _ in x])) for r, by_n in c.items()}
    tst = {r: float(np.mean([t for x in by_n.values() for _, t, _ in x])) for r, by_n in c.items()}
    per_n = {}
    for n in sorted({n for by_n in c.values() for n in by_n}):
        vn = {r: float(np.mean([v for v, _, _ in by_n[n]])) for r, by_n in c.items() if n in by_n}
        tn = {r: float(np.mean([t for _, t, _ in by_n[n]])) for r, by_n in c.items() if n in by_n}
        per_n[str(n)] = {"val": vn, "test": tn, "val_peak": peak(vn), "test_peak": peak(tn)}
    vp, tp = peak(val), peak(tst)
    sel = f"{float(selected):.0e}" if selected is not None else vp
    if tp == sel:
        reading = "same peak"
    elif float(tp) < float(sel):
        reading = "test peaks lower: the validation score favoured a higher rate than the test AUC does"
    else:
        reading = "test peaks higher: the validation score favoured a lower rate than the test AUC does"
    first, ci = reading, None
    if tp != sel and sel in c:
        # Amendment 58: a peak elsewhere is a finding only if its lead over the selected rate is more than seed noise
        by = {r: {} for r in (tp, sel)}
        for r in by:
            for x in c[r].values():
                for _, t, s in x:
                    by[r].setdefault(s, []).append(t)
        ci = a51.seed_ci([np.mean(by[tp][s]) - np.mean(by[sel][s]) for s in sorted(by[sel])])
        if ci[0] <= 0:
            reading = "not resolved: the test AUC at the two rates is not told apart by the tuning seeds"
    return {"reading_first_rule": first, "test_peak_minus_selected_ci": ci,
            "setting": name, "label": label, "cells_per_rate": next(iter(counts.values())), "val": val, "test": tst,
            "val_peak": vp, "test_peak": tp, "selected": sel, "per_n": per_n, "reading": reading}


def selected_rate(seldir, ns, name, label):
    """The rate the plan's selection used: the batch's selection files; stage 3's; the study's (main, 1e-2)."""
    if ns in BATCH_TUNE:
        p = os.path.join(seldir, f"lr_selection_{ns}_{'main' if name == 'main_cache' else name}.json")
    elif ns == MAIN_TUNE:
        return 1e-2 if label in ("quantum_vqc", "matched_param_fullrank") else None
    else:
        p = os.path.join(seldir, f"{ns}.json")
    if not os.path.exists(p):
        return None
    return json.load(open(p))["selected"].get(label)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection-dir", required=True)
    args = ap.parse_args()
    import config
    import shards
    print(f"AMENDMENT 54 | validation score vs test AUC per rate | sha={config.git_sha()[:8]} (exploratory; tuning seeds)")
    probe = curves(shards.load_all(PROBE_NS)) if shards.load_all(PROBE_NS) else {}
    result = {"amendment": 54, "git_sha": config.git_sha(), "labels": []}
    for ns in BATCH_TUNE + tuple(stage3_tune()) + (MAIN_TUNE,):
        rows = shards.load_all(ns)
        if not rows:
            print(f"  {ns}: no records here (not run yet)")
            continue
        print(f"\n=== {ns} ===")
        for (name, label), c in sorted(curves(rows).items()):
            if ns in BATCH_TUNE and (name, label) in probe:
                c = dict(c, **probe[(name, label)])                      # Amendment 50's rate beyond the grid
            try:
                e = describe(name, label, c, selected_rate(args.selection_dir, ns, name, label))
            except SystemExit as err:
                if ns in BATCH_TUNE:
                    raise
                print(f"  {name:10s} {label:36s} not compared: {err}")   # an older namespace's extra arms
                continue
            e["namespace"] = ns
            result["labels"].append(e)
            print(f"  {name:10s} {label:36s} selected {e['selected']}  val peak {e['val_peak']}  test peak "
                  f"{e['test_peak']}  -> {e['reading'].split(':')[0].upper()}")
            print("      " + "  ".join(f"{r}: {e['val'][r]:.4f}/{e['test'][r]:.4f}" for r in sorted(e["val"], key=float)))
    out = os.path.join(config.ARTIFACT_ROOT, "batch_a54.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    print(f"\n(val/test per rate: mean validation score / mean test AUC over the same cells)\nWritten: {out}")


if __name__ == "__main__":
    main()
