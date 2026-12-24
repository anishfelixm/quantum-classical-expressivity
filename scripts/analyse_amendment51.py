"""
AMENDMENT 51: RATE OR STEPS? Exploratory, descriptive. No training here.

    python scripts/analyse_amendment51.py --part a --selection-dir <drive>/selections   (best epochs; the C list)
    python scripts/analyse_amendment51.py --part c --selection-dir <...> --a51a <batch>/batch_a51a.json
    python scripts/analyse_amendment51.py --part b --selection-dir <...> [--unclipped]

Written on 23 December 2026, after role S44's selections (Amendment 44 B) and BEFORE any run or analysis of
this amendment. Every threshold and reading below is the plan's (docs/analysis_plan.md, Amendment 51).

THE QUESTION
------------
S44 found the frozen-projection VQC selecting rate 1, 100-1000 times the rate Amendment 39's runs used, and the
matched head 3e-2 to 3e-1. Training is capped at 100 epochs (patience 30; config.MAX_EPOCHS, PATIENCE), and at
n = 5 an epoch is one batch: at most 100 Adam steps, each moving a parameter by about the rate. So a low rate
may simply leave an arm short of steps. Amendments 19 and 20 measured the cap for the learned projection at
the study's rate; it did not bind there. The frozen projection, at Amendment 39's rates, was never measured.

PART A - WHERE DOES THE BEST EPOCH FALL? (saved runs)
----------------------------------------------------
Per tuning namespace of the batch (57, 59, 61, 63, 65, 67 - whichever exist), setting, label, rate and n, and
for the confirmatory frozen-PCA runs (53 at Amendment 39's rates, 58 at the retuned rates, once they exist):
runs, median best epoch, share that ran all 100 epochs, and "at the end": the share whose AUC-selected epoch is
among the last 10 of the 100 allowed (best_epoch >= 90, counted from 0) in a run that used all 100. A run whose
best epoch is that late was still improving when the cap stopped it.
  THE C LIST (fixed now): an Amendment 44 B label (setting, arm, projection) enters part C if, at its old rate
  (Amendment 39's), n = 5, at least 25% of its 20 tuning runs end at the end. Basis: with patience 30, a run
  that reaches epoch 100 has its best epoch at 70 or later; a cap that does not bind leaves about a third of
  those in the last ten epochs, so 25% of ALL runs is well above what a non-binding cap gives at n = 5
  (Amendment 19: best epochs 13-65). The list depends on 57 only; a second run of part A must reproduce it.

PART C - THE SAME RUNS WITH 1,000 EPOCHS (replay.py --budget 1000:200 -> B_57_pca_tune)
-------------------------------------------------------------------------------------
For each label on the C list, at its old rate and at its selected rate: n = 5, the 20 tuning runs, re-executed
by the code that recorded them with MAX_EPOCHS 1,000 and PATIENCE 200 (Amendment 20's budget), nothing else
changed. The first epochs repeat the 100-epoch run step for step (every step norm against the C_
re-execution's); a run that does not is stopped as PREFIX DIFFERENT and the part does not report.
  Statistic: TEST AUC of the validation-selected checkpoint, mean over the 20 cells. Not validation AUC: a run
  10 times longer has 10 times more epochs to land on a lucky score on 10-20 validation images, so its
  validation maximum is biased upward by the longer search itself. Validation AUC is printed beside.
  g_rate  = T100(selected) - T100(old)        what the rate gave, at the cap
  g_steps = T1000(old)     - T100(old)        what more steps gave at the old rate
  share   = g_steps / g_rate                  (when g_rate >= 0.005)
  ample   = T1000(selected) - T1000(old)      the rates compared when neither is short of steps
  Reading: g_rate < 0.005 "no rate effect at n = 5"; share >= 0.8 "steps: the old rate reaches the selected
  rate's level given more steps"; share <= 0.2 "rate: more steps at the old rate do not close the gap";
  otherwise "both".

PART B - WHICH PART NEEDED THE RATE? (namespace 67_group_rates; the VQC only)
---------------------------------------------------------------------------
Under a frozen projection the VQC trains two things: the circuit's 24 angles (head.q_layer, the circuit's rate)
and the classifier (every other trainable parameter, the head's rate). For each of the 15 VQC labels, a 2 x 2
on the same 60 tuning cells: both at the old rate and both at the selected rate (57's runs), circuit at the
selected rate with the classifier at the old one, and the reverse (67's runs, --lr-quantum). Validation AUC,
the tuning criterion, with test AUC beside; recorded and without clipping.
  gain = both_new - both_old;  share_circuit = (circuit_new - both_old) / gain;
  share_classifier = (classifier_new - both_old) / gain;  interaction = both_new - circuit_new - classifier_new
  + both_old.
  Reading: gain < 0.005 "no rate effect to split"; one share >= 0.8 with the other <= 0.2 "that part"; both
  >= 0.8 "either part alone"; both <= 0.2 "neither alone: the two together"; otherwise "both parts".
  No prediction: the angles are radians with gradients bounded by 1, and the classifier reads four values in
  [-1, 1]; each could need large steps, and the curves give no basis to choose. The matched head has no second
  group and is not split.

No p-values, no intervals: five tuning seeds support a description. No rate, run or verdict changes.
"""
import argparse
import json
import os
import statistics
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

TUNE_NS = ("57_pca_tune", "59_vqc_gain_tune", "61_sine_elem_tune", "63_bounded_tune", "65_rate_probe",
           "67_group_rates")
RUN_NS = ("53_pca_scaled", "58_pca_retuned")
A44B_NS = "57_pca_tune"
LONG_NS = "B_57_pca_tune"
GROUP_NS = "67_group_rates"
VQC, MATCHED = "quantum_vqc", "matched_param_fullrank"
BNS = ("pca", "pca_scaled", "pca_common")
SETTINGS = ("main", "E6", "E1", "E2", "E5")
TUNE_SEEDS = (90001, 90002, 90003, 90004, 90005)
DATASETS = ("breastmnist", "pneumoniamnist", "bloodmnist", "pathmnist")
CAP = 100                     # config.MAX_EPOCHS of every run read here (asserted)
LAST = 10                     # "at the end": the AUC-selected epoch among the last 10 of the 100
BINDS = 0.25                  # part A: share at the end that puts a label on the C list
MIN_GAIN = 0.005              # parts B and C: a smaller rate effect is not split
HI, LO = 0.8, 0.2


# ------------------------------------------------------------------ records
def epochs(r):
    """(best epoch counted from 0, epochs run) of a tuning record (09) or a run record (01)."""
    m = r if "best_epoch" in r else (r.get("metrics") or {})
    b, e = m.get("best_epoch"), m.get("epochs_run")
    return (None if b is None else int(b)), (None if e is None else int(e))


def setting_of(k):
    """The setting a record belongs to, from bb and img (main: the gate bank, or the 10 October cache)."""
    import config
    bb, img = k.get("bb"), (None if k.get("img") is None else int(k["img"]))
    if (bb, img) == ("resnet18_l3", 28):
        return "main"
    if bb is None and img is None:
        return "main_cache"
    for name, s in config.STAGE3_SETTINGS.items():
        if (s["backbone"], s["imgsize"]) == (bb, img):
            return name
    return f"bb={bb},img={img}"


def label_of(k):
    return k["arm"] + (f"@{k['bn']}" if k.get("bn") else "")


def rate_of(k):
    """The rate of a record: lr (tuning) or lrh (runs); lrq beside it when the circuit had its own."""
    r = k.get("lr", k.get("lrh"))
    q = k.get("lrq")
    return f"{float(r):.0e}" + (f"/q{float(q):.0e}" if q is not None and "lrh" not in k else "")


def at_end(b, e):
    return e == CAP and b is not None and b >= CAP - LAST


def summarise_epochs(rows):
    """Per (setting, label, rate, n): runs, median best epoch (1-based), share all 100, share at the end."""
    groups = {}
    for r in rows:
        k = r["keys"]
        b, e = epochs(r)
        if e is not None and e > CAP:
            raise SystemExit(f"a run of {e} epochs: not the 100-epoch protocol ({k})")
        if not str(k.get("regime")).isdigit():
            continue                                    # full-data runs: no n-shot cap question here
        groups.setdefault((setting_of(k), label_of(k), rate_of(k), int(k["regime"])), []).append((b, e))
    out = {}
    for g, v in sorted(groups.items()):
        bs = [b + 1 for b, _ in v if b is not None]
        out[g] = {"runs": len(v), "median_best_epoch": float(statistics.median(bs)) if bs else None,
                  "share_all_100": float(np.mean([e == CAP for _, e in v])),
                  "share_at_end": float(np.mean([at_end(b, e) for b, e in v]))}
    return out


# ------------------------------------------------------------------ the A44 B labels and their two rates
def a44b_labels(seldir):
    """The 30 labels of Amendment 44 B: old rate (Amendment 39's) and selected rate (S44's)."""
    ab = __import__("analyse_batch")
    import config
    rates = ab.Rates(seldir, config.ARTIFACT_ROOT)
    out = []
    for name in SETTINGS:
        for arm in (VQC, MATCHED):
            for bn in BNS:
                label = f"{arm}@{bn}"
                out.append({"setting": name, "arm": arm, "bn": bn, "label": label,
                            "old": rates.pca(name, arm), "selected": rates.batch(A44B_NS, name, label)})
    return out


def c_list(table, labels):
    """Part A's rule: the old rate binds at n = 5 in at least 25% of the label's tuning runs."""
    out = []
    for it in labels:
        e = table.get((it["setting"], it["label"], f"{it['old']:.0e}", 5))
        if e is None or e["runs"] != len(TUNE_SEEDS) * len(DATASETS):
            raise SystemExit(f"{it['setting']} {it['label']} at {it['old']:.0e}, n = 5: "
                             f"{None if e is None else e['runs']} runs, not 20")
        if e["share_at_end"] >= BINDS:
            out.append(dict(it, share_at_end_old=e["share_at_end"], rates=[it["old"], it["selected"]]))
    return out


# ------------------------------------------------------------------ cells
def in_cell(k, it, lr, lrq=None, n=None):
    """The record is the label's, in its setting, at this rate (and circuit rate), on a tuning seed."""
    if k["arm"] != it["arm"] or str(k.get("bn")) != it["bn"] or int(k["dim"]) != 4:
        return False
    if setting_of(k) != it["setting"] or int(k["seed"]) not in TUNE_SEEDS:
        return False
    if n is not None and int(k["regime"]) != n:
        return False
    if f"{float(k['lr']):.0e}" != f"{float(lr):.0e}":
        return False
    if lrq is None:
        return "lrq" not in k
    return "lrq" in k and f"{float(k['lrq']):.0e}" == f"{float(lrq):.0e}"


def cells(rows, it, lr, lrq=None, n=None, want=None):
    out = {}
    for r in rows:
        k = r["keys"]
        if not in_cell(k, it, lr, lrq, n) or any(x in k for x in ("rank", "notanh")):
            continue
        c = (k["dataset"], int(k["regime"]), int(k["seed"]))
        if c in out:
            raise RuntimeError(f"{it['setting']} {it['label']} {lr}: two runs for {c}")
        out[c] = r
    if want is not None and len(out) != want:
        raise SystemExit(f"{it['setting']} {it['label']} lr={float(lr):.0e} lrq={lrq} n={n}: "
                         f"{len(out)} of {want} cells")
    return out


def val(r):
    return float(r["val_auc"])


def test(r):
    return float((r.get("test_metrics") or {})["auc"])


def mean(d, f):
    return float(np.mean([f(r) for r in d.values()]))


# ------------------------------------------------------------------ Amendment 58: what five seeds can tell
def seed_means(d, f):
    """{seed: mean of f over the seed's cells}; the cells are the same for every seed."""
    by = {}
    for (_, _, s), r in d.items():
        by.setdefault(s, []).append(f(r))
    return {s: float(np.mean(v)) for s, v in by.items()}


def seed_ci(per_seed):
    """95% t interval of the mean over the tuning seeds. The seeds are the units: the cells of a seed share its
    training images' draw, so counting cells would make five seeds look like sixty independent runs."""
    from scipy.stats import t
    x = np.asarray(per_seed, float)
    h = float(t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return float(x.mean()) - h, float(x.mean()) + h


def share_class(part, whole):
    """'hi', 'lo', 'mid' or None for a share part / whole, from {seed: value}. The point estimate gives the class, as
    in Amendment 51; it stands only if the interval rules out the opposite class (hi: the share is above LO;
    lo: below HI; mid: both). Linear in the seeds, so no ratio of noisy numbers is resampled."""
    s = sorted(whole)
    share = np.mean([part[i] for i in s]) / np.mean([whole[i] for i in s])
    above_lo = seed_ci([part[i] - LO * whole[i] for i in s])[0] > 0
    below_hi = seed_ci([part[i] - HI * whole[i] for i in s])[1] < 0
    c, ok = (("hi", above_lo) if share >= HI else ("lo", below_hi) if share <= LO else ("mid", above_lo and below_hi))
    return c if ok else None


# ------------------------------------------------------------------ part C
def part_c_label(it, rec, long_):
    """One label of the C list: its two rates at 100 and at 1,000 epochs on the same 20 cells."""
    out = {"setting": it["setting"], "label": it["label"], "old": it["old"], "selected": it["selected"]}
    T, V, S = {}, {}, {}
    for tag, lr in (("old", it["old"]), ("selected", it["selected"])):
        a = cells(rec, it, lr, n=5, want=20)
        b = cells(long_, it, lr, n=5, want=20)
        assert set(a) == set(b)
        bad = {c: (r.get("replay_check") or {}).get("verdict") for c, r in b.items()
               if not str((r.get("replay_check") or {}).get("verdict", "")).startswith("PREFIX IDENTICAL")}
        if bad:
            raise SystemExit(f"{it['setting']} {it['label']} {lr:.0e}: long runs not PREFIX IDENTICAL: {bad}")
        T[tag] = (mean(a, test), mean(b, test))
        V[tag] = (mean(a, val), mean(b, val))
        S[tag] = (seed_means(a, test), seed_means(b, test))
        be = [epochs(r) for r in b.values()]
        out[f"{tag}_long_median_epochs"] = float(statistics.median(e for _, e in be))
        out[f"{tag}_long_median_best_epoch"] = float(statistics.median(x + 1 for x, _ in be))
    g_rate = T["selected"][0] - T["old"][0]
    g_steps = T["old"][1] - T["old"][0]
    share = g_steps / g_rate if g_rate >= MIN_GAIN else None
    out.update(test_auc={k: {"100": v[0], "1000": v[1]} for k, v in T.items()},
               val_auc={k: {"100": v[0], "1000": v[1]} for k, v in V.items()},
               g_rate=g_rate, g_steps=g_steps, share=share,
               ample=T["selected"][1] - T["old"][1], g_steps_selected=T["selected"][1] - T["selected"][0])
    if share is None:
        out["reading"] = "no rate effect at n = 5 (test AUC)"
    elif share >= HI:
        out["reading"] = "steps: the old rate reaches the selected rate's level given more steps"
    elif share <= LO:
        out["reading"] = "rate: more steps at the old rate do not close the gap"
    else:
        out["reading"] = "both: more steps close part of the gap"
    out["reading_first_rule"] = out["reading"]
    if share is not None and share_class({s: S["old"][1][s] - S["old"][0][s] for s in S["old"][0]},
                                         {s: S["selected"][0][s] - S["old"][0][s] for s in S["old"][0]}) is None:
        out["reading"] = "not resolved: five seeds cannot tell steps from rate here"
    return out


# ------------------------------------------------------------------ part B
def part_b_label(it, rec, grp, f=val):
    cell_n = len(TUNE_SEEDS) * len(DATASETS) * 3
    sides = {"both_old": cells(rec, it, it["old"], want=cell_n),
             "both_new": cells(rec, it, it["selected"], want=cell_n),
             # 09's --lrs is the classifier's rate, --lr-quantum the circuit's
             "circuit_new": cells(grp, it, it["old"], lrq=it["selected"], want=cell_n),
             "classifier_new": cells(grp, it, it["selected"], lrq=it["old"], want=cell_n)}
    keys = set(sides["both_old"])
    assert all(set(s) == keys for s in sides.values())
    m = {k: mean(s, f) for k, s in sides.items()}
    gain = m["both_new"] - m["both_old"]
    sc = (m["circuit_new"] - m["both_old"]) / gain if gain >= MIN_GAIN else None
    sl = (m["classifier_new"] - m["both_old"]) / gain if gain >= MIN_GAIN else None
    out = {"setting": it["setting"], "label": it["label"], "old": it["old"], "selected": it["selected"],
           "means": m, "gain": gain, "share_circuit": sc, "share_classifier": sl,
           "interaction": m["both_new"] - m["circuit_new"] - m["classifier_new"] + m["both_old"]}
    if gain < MIN_GAIN:
        out["reading"] = "no rate effect to split"
    elif sc >= HI and sl <= LO:
        out["reading"] = "the circuit"
    elif sl >= HI and sc <= LO:
        out["reading"] = "the classifier"
    elif sc >= HI and sl >= HI:
        out["reading"] = "either part alone"
    elif sc <= LO and sl <= LO:
        out["reading"] = "neither alone: the two together"
    else:
        out["reading"] = "both parts"
    out["reading_first_rule"] = out["reading"]
    if gain >= MIN_GAIN:
        sm = {k: seed_means(s, f) for k, s in sides.items()}
        d = lambda k: {s: sm[k][s] - sm["both_old"][s] for s in sm[k]}
        if None in (share_class(d("circuit_new"), d("both_new")), share_class(d("classifier_new"), d("both_new"))):
            out["reading"] = "not resolved with five seeds"
    return out


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["a", "b", "c"], required=True)
    ap.add_argument("--selection-dir", required=True)
    ap.add_argument("--a51a", default=None, help="part c: the json part a wrote (its C list)")
    ap.add_argument("--unclipped", action="store_true", help="part b: views X_ of 57 and 67")
    args = ap.parse_args()
    import config
    import shards
    root = config.ARTIFACT_ROOT
    print(f"AMENDMENT 51 | part {args.part}{' WITHOUT CLIPPING' if args.unclipped else ''} | "
          f"sha={config.git_sha()[:8]} (exploratory)", flush=True)
    labels = a44b_labels(args.selection_dir)
    result = {"amendment": 51, "part": args.part, "git_sha": config.git_sha(), "unclipped": args.unclipped}

    if args.part == "a":
        assert config.MAX_EPOCHS == CAP, "part A reads 100-epoch runs"
        tables = {}
        for ns in TUNE_NS + RUN_NS:
            rows = shards.load_all(ns)
            if not rows:
                print(f"  {ns}: no records (not run yet)")
                continue
            t = summarise_epochs(rows)
            tables[ns] = {f"{s} | {l} | {r} | n={n}": e for (s, l, r, n), e in t.items()}
            print(f"\n=== {ns}: best epoch (1-based median), share that ran all 100, share AT THE END ===")
            for (s, l, r, n), e in t.items():
                flag = "   <-- at the end in >= 25%" if e["share_at_end"] >= BINDS else ""
                print(f"  {s:10s} {l:36s} {r:12s} n={n:<3d} runs {e['runs']:4d}  best {e['median_best_epoch']:6.1f}"
                      f"  all-100 {e['share_all_100']:.2f}  at end {e['share_at_end']:.2f}{flag}")
            if ns == A44B_NS:
                tune = t
        if A44B_NS not in tables:
            raise SystemExit(f"{A44B_NS}: no records")
        cl = c_list(tune, labels)
        out = os.path.join(root, "batch_a51a.json")
        if os.path.exists(out):
            prev = json.load(open(out)).get("c_list")
            if prev is not None and prev != json.loads(json.dumps(cl)):
                raise SystemExit("the C list differs from the one part A wrote before: send this output")
        print(f"\nC LIST (old rate, n = 5, >= {BINDS:.0%} of runs at the end): {len(cl)} of {len(labels)} labels")
        for it in cl:
            print(f"  {it['setting']:5s} {it['label']:36s} old {it['old']:.0e} ({it['share_at_end_old']:.2f})"
                  f"  selected {it['selected']:.0e}")
        result.update(tables=tables, c_list=cl)

    elif args.part == "c":
        cl = json.load(open(args.a51a))["c_list"]
        rec, long_ = shards.load_all(A44B_NS), shards.load_all(LONG_NS)
        rows = [part_c_label(it, rec, long_) for it in cl]
        def share_txt(x):
            return "-" if x is None else f"{x:.2f}"
        print("\n=== part C: test AUC (validation-selected checkpoint), n = 5, 100 vs 1,000 epochs ===")
        for e in rows:
            t = e["test_auc"]
            print(f"  {e['setting']:5s} {e['label']:36s} old {e['old']:.0e}: {t['old']['100']:.4f} -> "
                  f"{t['old']['1000']:.4f} | selected {e['selected']:.0e}: {t['selected']['100']:.4f} -> "
                  f"{t['selected']['1000']:.4f} | g_rate {e['g_rate']:+.4f} g_steps {e['g_steps']:+.4f} "
                  f"share {share_txt(e['share'])}"
                  f" ample {e['ample']:+.4f}  {e['reading'].split(':')[0].upper()}")
        if not cl:
            print("  the C list is empty: the 100-epoch cap did not bind at the old rates")
        result["labels"] = rows

    else:
        pre = "X_" if args.unclipped else ""
        rec, grp = shards.load_all(pre + A44B_NS), shards.load_all(pre + GROUP_NS)
        rows = []
        for it in [x for x in labels if x["arm"] == VQC]:
            e = part_b_label(it, rec, grp)
            e["test_beside"] = part_b_label(it, rec, grp, f=test)
            rows.append(e)
        print("\n=== part B: validation AUC; circuit and classifier rates apart (VQC) ===")
        for e in rows:
            m = e["means"]
            sh = lambda x: "-" if x is None else f"{x:.2f}"
            print(f"  {e['setting']:5s} {e['label']:22s} both old {m['both_old']:.4f}  circuit new {m['circuit_new']:.4f}"
                  f"  classifier new {m['classifier_new']:.4f}  both new {m['both_new']:.4f} | shares circuit "
                  f"{sh(e['share_circuit'])} classifier {sh(e['share_classifier'])} | {e['reading'].upper()}")
        result["labels"] = rows

    suffix = "_unclipped" if args.unclipped else ""
    out = os.path.join(root, f"batch_a51{args.part}{suffix}.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=1, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
    print(f"\nWritten: {out}")


if __name__ == "__main__":
    main()
