"""
AMENDMENT 40 - FOUR FOLLOW-UP ANALYSES OF SAVED PREDICTIONS. Exploratory, every part. No training.

    python scripts/analyse_amendment40.py a      --workers 7 --cache-dir <drive>/stats_cache/a40/recorded \
                                                 --seed-caches <a33 cache> <a35 cache>
    python scripts/analyse_amendment40.py a      --unclipped --cache-dir <...>/unclipped --reuse-from <...>/recorded \
                                                 --seed-caches <a33 unclipped cache> <a35 unclipped cache>
    python scripts/analyse_amendment40.py blood  --families main a35 E6 E1 E2 E5 --sat-dir <drive>/stage3/saturation
    python scripts/analyse_amendment40.py dups   --families a35 E6 E1 E2 E5
    python scripts/analyse_amendment40.py rates  --families main E6 E1 E2 E5
    python scripts/analyse_amendment40.py ledger

Written on 14 December 2026, after Amendment 40 was approved (13 December, 23:40 IST) and BEFORE any of its
analyses was computed. Every question here was raised by a result already seen (Amendment 35 Part A; stage 1;
the E1 rate tuning), so nothing here can confirm or overturn a prespecified verdict, and nothing replaces one.
H3's verdict (FAILS) stands as recorded.

THE CONTRASTS ("families")
--------------------------
Each family is three contrasts, taken from the script that defined them, so the runs, the pairing and the
bootstrap draws are exactly those already reported (a group's draws depend only on its name and its cells):
    main  (28 px, ResNet-18; analyse_amendment33.py's CPU groups)
          reference_vqc_vs_matched  VQC default - matched default (31_entangling_range, 32_squash)
          sine_vs_matched           sine matched (43_new_arms) - matched default
          vqc_vs_sine               VQC default - sine matched
    a35   (fresh seeds, 44_fresh_seeds; analyse_amendment35.py)
          a35_vqc_vs_matched, a35_sine_vs_matched, a35_vqc_vs_sine
    E6, E1, E2, E5  (analyse_stage3.py, learned projection, the setting's tuned rates)
          s3_<s>_learned, s3_<s>_sine_vs_matched, s3_<s>_vqc_vs_sine
--seed-caches copies a group's finished replicates from the cache of the script that first computed it when the
cache's record of cells matches (14_exploratory_table checks it), so nothing already computed is computed again.

A. HOW LARGE IS VQC - MATCHED AT n = 5? (main setting)
    The two independent seed sets, both on Colab CPU at the study's rate 1e-2:
        original  reference_vqc_vs_matched (Amendment 33's CPU reference row: 31_entangling_range and 32_squash;
                  the plan's text names 41_reg_main, see the Record of 14 December 2026)
        fresh     a35_vqc_vs_matched (Amendment 35, H3)
    A1  original - fresh at every n, all datasets and without BloodMNIST. The interval combines the two groups'
        replicates as independent draws. Both sets are scored on the same test images, so the exact interval
        would be narrower: this one is conservative.
    A2  VQC - matched over all 80 seeds, as one group: the two sets' cells joined seed by seed (the original seeds
        first), so every seed's VQC run stays paired with its own matched run. With the per-dataset rows and the
        pooled rows without BloodMNIST.
    Wording rule (fixed in the amendment): A1's n = 5 interval contains 0 -> the two sets are consistent and A2
    is the best estimate of the size; it excludes 0 -> inconsistent, A2 is not a summary, both are shown side by
    side. Either way the text says "the gain at n = 5 is small (about X AUC) and, on its own seed set, did not
    replicate", and the original +0.0155 is never cited alone.

B. WHY BLOODMNIST? (descriptive; no cause is claimed)
    B1  per dataset and n, every contrast of every family: the per-dataset rows of the existing engine.
    B2  per class, BloodMNIST (8 classes) and PathMNIST (9), n = 5 and n = 100: the one-vs-rest AUC difference of
        each class. A class's cell is the contrast's cell with every probability matrix replaced by
        [1 - p_c, p_c] and the label by (y == c), so 13_family_table's binary AUC is exactly the one-vs-rest AUC
        of class c (the self-check against scikit-learn runs on it too), and the nested bootstrap is unchanged.
    B3  headroom: over all (family, dataset, n) cells, the matched head's mean test AUC against each contrast's
        cell estimate. A scatter (written as data) and a Spearman correlation; no p-value.
    B4  input geometry at n = 5 and n = 100, per dataset: the learned projection's mean n_active and share of
        images near the boundary, from the saturation outputs that exist (main: E8's shards,
        28_latent_saturation, first 10 seeds; stage 3: scripts/stage3_saturation.py's per-run files). Beside
        VQC - matched of the same cell.

C. DUPLICATE IMAGES: the C1 sensitivity of the Record of 11 December 2026, unchanged, applied to
        a35  all three contrasts; duplicates at 28 px, for the FRESH seeds' subsets (computed here with the same
             hashes and rule as checks_amendment33.c1; checked first by reproducing that file's subsets for the
             confirmatory seeds exactly)
        E6   learned VQC - matched and sine - matched; duplicates at 28 px (c1_duplicates_28.json: E6 uses the
             same images, upsampled)
        E1, E2, E5  the same two; duplicates at 224 px (c1_duplicates_224.json, Amendment 33 section 10)
    In each (dataset, n) cell the removed test images are those with an exact or near duplicate in the
    training subset of ANY of the cell's seeds. The all-images group is the existing one (same name, same draws).
    Rule: if removal moves the n = 5 estimate by more than half its own interval's half-width, the results text
    says so.

D. ONE RATE PER ARM: HOW MUCH DOES IT MATTER AT n = 5? (validation, tuning seeds 90001-90005)
    The validation AUC at n = 5 (mean over the 4 datasets x 5 tuning seeds), for VQC - matched, sine - matched
    and VQC - sine: (i) each arm at its pooled choice (09_lr_selection.choose_lr's rule, recomputed here and
    checked against the stored selection); (ii) each arm at its own best rate at n = 5 - chosen on the same
    numbers, so optimistic for both arms alike: a bound, not an estimate. The main setting's VQC and matched come
    from 09_lr_selection, its sine head from 42_lr_new_arms (a different device and day): said beside the row.

E. ledger: every prediction name in docs/analysis_plan.md with the heading it first appears under, as a CSV
   skeleton for the supplement's table. The verdicts are filled in and checked by the PI.
"""
import argparse
import csv
import importlib
import json
import multiprocessing
import os
import re
import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
a33 = importlib.import_module("analyse_amendment33")
ex, ft = a33.ex, a33.ft

VQC, MATCHED, SINE = "quantum_vqc", "matched_param_fullrank", "matched_sine"
SHORTS = ("vqc_vs_matched", "sine_vs_matched", "vqc_vs_sine")
FAMILIES = ("main", "a35", "E6", "E1", "E2", "E5")
LEAVE_OUT = "bloodmnist"
CLASS_DATASETS = ("bloodmnist", "pathmnist")
CLASS_REGIMES = ("5", "100")
SEEDS = 40


def _a35():
    return importlib.import_module("analyse_amendment35")


def _a3():
    return importlib.import_module("analyse_stage3")


# ------------------------------------------------------------------ families
def family(name, unclipped, selection_dir, root):
    """short -> (group name, 14_exploratory_table group tuple, expected seeds)."""
    import config
    if name == "main":
        path = os.path.join(root, a33.LR_SELECTION)
        if not os.path.exists(path):
            raise SystemExit(f"main: {path} missing (the rate of the sine head, Amendment 33)")
        with open(path) as f:
            lr = json.load(f)["selected"]
        s = a33.Sides.__new__(a33.Sides)          # default() and new() read only these two fields
        s.u, s.lr = unclipped, lr
        vd, md, si = s.default(VQC), s.default(MATCHED), s.new(SINE)

        def g(a, b, label):
            return ("a33", lambda c, e, a=a, b=b: a33.pair_by_n(c, a, b), "diff", True, SEEDS, label)
        seeds = list(config.CONFIRMATORY_SEEDS)
        return {"vqc_vs_matched": ("reference_vqc_vs_matched",
                                   g(vd, md, "VQC default - matched default (CPU primary; reference)"), seeds),
                "sine_vs_matched": ("sine_vs_matched", g(si, md, "R5: sine matched - GELU matched"), seeds),
                "vqc_vs_sine": ("vqc_vs_sine", g(vd, si, "R5: VQC - sine matched"), seeds)}
    if name == "a35":
        a35 = _a35()
        gs = a35.make_groups(unclipped)
        seeds = a35.fresh_seeds()
        return {"vqc_vs_matched": ("a35_vqc_vs_matched", gs["a35_vqc_vs_matched"], seeds),
                "sine_vs_matched": ("a35_sine_vs_matched", gs["a35_sine_vs_matched"], seeds),
                "vqc_vs_sine": ("a35_vqc_vs_sine", gs["a35_vqc_vs_sine"], seeds)}
    a3 = _a3()
    S = a3.setting(name)
    rates, _ = a3.load_rates(S, selection_dir)
    gs = a3.make_groups(S, rates, unclipped)
    seeds = a3.confirmatory_seeds()
    out = {}
    for short, s3 in (("vqc_vs_matched", "learned"), ("sine_vs_matched", "sine_vs_matched"),
                      ("vqc_vs_sine", "vqc_vs_sine")):
        gname = a3.group_name(S, s3)
        out[short] = (gname, gs[gname], seeds)
    return out


def seed_cache(cache_dir, name, sources):
    """Copy a finished group's replicates from an earlier script's cache (run_group then checks its cells)."""
    dst = os.path.join(cache_dir, f"{name}.npz")
    if os.path.exists(dst):
        return
    for d in sources or ():
        src = os.path.join(d, f"{name}.npz")
        if os.path.exists(src):
            os.makedirs(cache_dir, exist_ok=True)
            shutil.copy(src, dst)
            return


def run(ctx, name, tup, args, cache_dir, rec_tup=None):
    ex.GROUPS[name] = tup
    seed_cache(cache_dir, name, args.seed_caches)
    if getattr(args, "unclipped", False) and args.reuse_from and rec_tup is not None:
        return a33.run_group_reusing(ctx, name, rec_tup[1], args.B, args.workers, cache_dir, args.reuse_from)
    return ex.run_group(ctx, name, args.B, args.workers, cache_dir, False)


def check_seeds(result, name, seeds):
    want = sorted(map(int, seeds))
    bad = [(c["dataset"], c["regime"]) for c in result[0] if sorted(map(int, c["seeds"])) != want]
    if bad:
        raise SystemExit(f"{name}: cells without exactly the expected seeds: {bad}")


def pooled_by_n(result, exclude=None):
    """n -> (estimate, replicates): the equal-weight mean over the cells of each n (13's pool rule)."""
    cells, obs, reps = result[0], result[1], result[2]
    out = {}
    for n in ft.REGIMES:
        ix = [i for i, c in enumerate(cells) if int(c["regime"]) == n and c["dataset"] != exclude]
        if ix:
            out[n] = (ft._nanmean(np.stack([obs[i] for i in ix]), 0)[0],
                      ft._nanmean(np.stack([reps[i] for i in ix]), 0)[:, 0])
    return out


def _dump(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
    os.replace(path + ".tmp", path)
    print(f"\nWritten: {path}")


# ------------------------------------------------------------------ A
def join_seed_sets(cells_o, cells_f):
    """One cell per (dataset, n) holding both seed sets: original seeds first, then fresh; arms joined alike."""
    F = {(c["dataset"], str(c["regime"])): c for c in cells_f}
    out = []
    for c in cells_o:
        key = (c["dataset"], str(c["regime"]))
        if key not in F:
            continue
        f = F[key]
        if not np.array_equal(c["y"], f["y"]):
            raise RuntimeError(f"test labels differ between the seed sets at {key}")
        if set(map(int, c["seeds"])) & set(map(int, f["seeds"])):
            raise RuntimeError(f"the seed sets overlap at {key}")
        if set(c["arms"]) != set(f["arms"]):
            raise RuntimeError(f"different arms at {key}")
        arms = {k: np.concatenate([c["arms"][k], f["arms"][k]], 0) for k in c["arms"]}
        out.append(ft._cell(c["dataset"], c["regime"], list(c["seeds"]) + list(f["seeds"]), c["y"], arms))
    return out


def pooled_tuple(t_orig, t_fresh):
    def loader(c, e):
        return join_seed_sets(t_orig[1](c, t_orig[0]), t_fresh[1](c, t_fresh[0]))
    return ("a40_pooled", loader, "diff", True, 2 * SEEDS, "VQC - matched over both seed sets (80 seeds)")


def difference_rows(r_orig, r_fresh, B):
    rows = []
    for subset, excl in (("all", None), (f"without_{LEAVE_OUT}", LEAVE_OUT)):
        po, pf = pooled_by_n(r_orig, excl), pooled_by_n(r_fresh, excl)
        for n in ft.REGIMES:
            if n in po and n in pf:
                st = ft.ci_p(po[n][0] - pf[n][0], po[n][1] - pf[n][1], B)
                if st:
                    rows.append({"analysis": "A1_original_minus_fresh", "row": f"n={n}", "subset": subset,
                                 "original": float(po[n][0]), "fresh": float(pf[n][0]), **st})
    return rows


def part_a(ctx, args):
    root = ctx.config.ARTIFACT_ROOT
    suffix = "_unclipped" if args.unclipped else ""
    cache = args.cache_dir or os.path.join(root, "a40_cache" + suffix)
    sel_dir = args.selection_dir or os.path.join(root, "selections")
    fm, fa = family("main", args.unclipped, sel_dir, root), family("a35", args.unclipped, sel_dir, root)
    rm = family("main", False, sel_dir, root) if args.unclipped else None
    ra = family("a35", False, sel_dir, root) if args.unclipped else None
    (n_o, t_o, s_o), (n_f, t_f, s_f) = fm["vqc_vs_matched"], fa["vqc_vs_matched"]
    print(f"AMENDMENT 40, PART A{' WITHOUT CLIPPING' if args.unclipped else ''} (exploratory) | B={args.B} | "
          f"sha={ctx.config.git_sha()[:8]}", flush=True)
    r_o = run(ctx, n_o, t_o, args, cache, rm["vqc_vs_matched"][1] if rm else None)
    r_f = run(ctx, n_f, t_f, args, cache, ra["vqc_vs_matched"][1] if ra else None)
    if not (r_o and r_f):
        raise SystemExit("a seed set is incomplete: nothing computed")
    check_seeds(r_o, n_o, s_o)
    check_seeds(r_f, n_f, s_f)
    rows = ex.summarise(n_o, r_o, args.B) + ex.summarise(n_f, r_f, args.B)
    a1 = difference_rows(r_o, r_f, args.B)
    print("\nA1  original - fresh seed set (conservative interval: the sets share the test images)")
    for r in a1:
        print(f"    {r['subset']:22s} {r['row']:6s} original {r['original']:+.4f}  fresh {r['fresh']:+.4f}  "
              f"difference {a33._show(r)}")
    pname = "a40_pooled_vqc_vs_matched"
    rec_p = pooled_tuple(rm["vqc_vs_matched"][1], ra["vqc_vs_matched"][1]) if args.unclipped else None
    r_p = run(ctx, pname, pooled_tuple(t_o, t_f), args, cache, rec_p)
    if not r_p:
        raise SystemExit("the pooled group could not be built")
    check_seeds(r_p, pname, list(s_o) + list(s_f))
    a2 = ex.summarise(pname, r_p, args.B) + a33.sensitivities(pname, r_p, args.B)
    first = next(r for r in a1 if r["row"] == "n=5" and r["subset"] == "all")
    p5 = next(r for r in a2 if r["row"] == "n=5" and "subset" not in r)
    consistent = bool(first["ci_lo"] <= 0 <= first["ci_hi"])
    print("\n" + "=" * 78 + "\nPART A, n = 5 (exploratory)\n" + "=" * 78)
    print(f"original {first['original']:+.4f}   fresh {first['fresh']:+.4f}   difference {a33._show(first)}")
    print(f"pooled over 80 seeds {a33._show(p5)}")
    if consistent:
        print("RULE: the difference's interval contains 0 -> the two seed sets are CONSISTENT; the pooled estimate "
              "is the best estimate of the size.")
    else:
        print("RULE: the difference's interval excludes 0 -> the two seed sets are INCONSISTENT; the pooled estimate "
              "is NOT used as a summary; both sets are reported side by side.")
    size = p5["estimate"] if consistent else None
    about = (f"{size:+.4f} AUC over both seed sets" if consistent else
             f"{first['original']:+.4f} AUC on the original seeds and {first['fresh']:+.4f} on the fresh ones")
    print(f"WORDING: the gain at n = 5 is small (about {about}) and, on its own seed set, did not replicate. "
          "The original +0.0155 is never cited alone.")
    _dump(os.path.join(root, f"amendment40_A{suffix}.json"),
          {"rows": rows, "A1": a1, "A2": a2, "consistent": consistent, "B": args.B, "git_sha": ctx.config.git_sha()})


# ------------------------------------------------------------------ B
def class_cells(cell):
    """The one-vs-rest version of a cell, one per class."""
    C = next(iter(cell["arms"].values())).shape[2]
    out = []
    for c in range(C):
        yc = (cell["y"] == c).astype(int)
        arms = {k: np.stack([1.0 - P[..., c], P[..., c]], axis=-1).astype(np.float32) for k, P in cell["arms"].items()}
        out.append((c, ft._cell(f"{cell['dataset']}:class{c}", cell["regime"], cell["seeds"], yc, arms)))
    return out


def _class_job(job):
    return ex._job(job)


def per_class(results, B, workers):
    jobs, meta = [], []
    for (fam, short, gname), res in results.items():
        for cell in res[0]:
            if cell["dataset"] not in CLASS_DATASETS or str(cell["regime"]) not in CLASS_REGIMES:
                continue
            for c, cc in class_cells(cell):
                for k, P in cc["arms"].items():
                    ft.selfcheck_metrics(cc["y"], P, f"{gname}/{cc['dataset']}/n={cc['regime']}/{k}")
                jobs.append((cc, "diff", B, ft.cell_seed("a40_class_" + gname, cc)))
                meta.append((fam, short, cell["dataset"], str(cell["regime"]), c, int(cc["y"].sum())))
    if not jobs:
        return []
    if workers > 1:
        with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=multiprocessing.get_context("fork")) as pool:
            res = list(pool.map(_class_job, jobs))
    else:
        res = [_class_job(j) for j in jobs]
    rows = []
    for (fam, short, ds, n, c, npos), (obs, reps) in zip(meta, res):
        st = ft.ci_p(obs[0], reps[:, 0], B)
        if st:
            rows.append({"family": fam, "contrast": short, "dataset": ds, "n": n, "class": c,
                         "test_positives": npos, **st})
    return rows


def headroom(results):
    """Per (family, dataset, n): the matched head's mean test AUC and each contrast's cell estimate."""
    from scipy.stats import spearmanr
    matched = {}
    for (fam, short, gname), res in results.items():
        if short != "vqc_vs_matched":
            continue
        for cell in res[0]:
            matched[(fam, cell["dataset"], str(cell["regime"]))] = float(
                ft._nanmean(ft.auc_batch(cell["y"], cell["arms"]["b"])))
    pts = []
    for (fam, short, gname), res in results.items():
        for cell, o in zip(res[0], res[1]):
            key = (fam, cell["dataset"], str(cell["regime"]))
            if key in matched:
                pts.append({"family": fam, "contrast": short, "dataset": cell["dataset"], "n": key[2],
                            "matched_auc": matched[key], "delta": float(o[0])})
    corr = {}
    for short in SHORTS:
        p = [x for x in pts if x["contrast"] == short]
        if len(p) >= 5:
            corr[short] = {"spearman": float(spearmanr([x["matched_auc"] for x in p],
                                                       [x["delta"] for x in p]).correlation), "cells": len(p)}
    return pts, corr


def geometry(ctx, fams, sat_dir):
    """Mean n_active and near-boundary share of the learned projection, per family, arm, dataset, n."""
    out = []
    if "main" in fams:
        try:
            recs = ctx.shards.load_all("28_latent_saturation")
        except Exception:
            recs = []
        agg = defaultdict(list)
        for r in recs or ():
            k, s = r["keys"], r.get("stats") or {}
            if "n_active" in s:
                agg[(k["arm"], k["dataset"], str(k["regime"]))].append(s)
        for (arm, ds, n), ss in sorted(agg.items()):
            out.append({"family": "main", "arm": arm, "dataset": ds, "n": n, "runs": len(ss),
                        "mean_n_active": float(np.mean([s["n_active"] for s in ss])),
                        "mean_near_boundary": float(np.mean([np.mean(s["near_boundary"]) for s in ss])),
                        "source": "28_latent_saturation (E8; first 10 seeds)"})
        if not agg:
            print("  B4 main: 28_latent_saturation not found here; skipped")
    if sat_dir:
        import glob
        a3 = _a3()
        for fam in fams:
            if fam not in ("E6", "E1", "E2", "E5"):
                continue
            S = a3.setting(fam)
            agg = defaultdict(list)
            for p in sorted(glob.glob(os.path.join(sat_dir, f"stage3_saturation_{S['runs']}.part*of*.json"))):
                with open(p) as f:
                    for e in json.load(f).values():
                        if e.get("status") != "ok":
                            continue
                        m = re.match(r"^(\S+) n=(\d+)$", e["label"])       # learned projection only
                        if m:
                            agg[(m.group(1), e["dataset"], m.group(2))].append(e)
            for (arm, ds, n), es in sorted(agg.items()):
                out.append({"family": fam, "arm": arm, "dataset": ds, "n": n, "runs": len(es),
                            "mean_n_active": float(np.mean([e["n_active"] for e in es])),
                            "mean_near_boundary": float(np.mean([np.mean(e["near_boundary"]) for e in es])),
                            "mean_std": float(np.mean([np.mean(e["std"]) for e in es])),
                            "source": "stage3_saturation"})
            if not agg:
                print(f"  B4 {fam}: no saturation files in {sat_dir}; skipped")
    return out


def part_b(ctx, args):
    root = ctx.config.ARTIFACT_ROOT
    cache = args.cache_dir or os.path.join(root, "a40_cache")
    sel_dir = args.selection_dir or os.path.join(root, "selections")
    print(f"AMENDMENT 40, PART B (descriptive, recorded runs) | B={args.B} | sha={ctx.config.git_sha()[:8]}", flush=True)
    results, b1, skipped = {}, [], {}
    for fam in args.families:
        try:
            F = family(fam, False, sel_dir, root)
        except SystemExit as e:
            skipped[fam] = str(e)
            print(f"  {fam}: skipped - {e}")
            continue
        for short, (gname, tup, seeds) in F.items():
            r = run(ctx, gname, tup, args, cache)
            if not r:
                skipped[f"{fam}/{short}"] = "incomplete data"
                continue
            check_seeds(r, gname, seeds)
            results[(fam, short, gname)] = r
            for row in ex.summarise(gname, r, args.B) + a33.sensitivities(gname, r, args.B):
                b1.append(dict(row, family=fam, contrast=short))
    print("\nB2  per class, one-vs-rest AUC difference (BloodMNIST, PathMNIST; n = 5 and 100)")
    b2 = per_class(results, args.B, args.workers)
    for r in b2:
        print(f"    {r['family']:4s} {r['contrast']:16s} {r['dataset']:11s} n={r['n']:<4s} class {r['class']} "
              f"({r['test_positives']} test images) {a33._show(r)}")
    pts, corr = headroom(results)
    print("\nB3  headroom: Spearman correlation of the matched head's AUC with each contrast's cell estimate "
          "(descriptive; no p-value)")
    for short, c in corr.items():
        print(f"    {short:16s} rho {c['spearman']:+.3f} over {c['cells']} cells")
    b4 = geometry(ctx, args.families, args.sat_dir)
    print("\nB4  learned-projection geometry (descriptive)")
    for g in b4:
        print(f"    {g['family']:4s} {g['arm']:24s} {g['dataset']:15s} n={g['n']:<4s} n_active {g['mean_n_active']:.2f} "
              f"near boundary {g['mean_near_boundary']:.2f}  ({g['runs']} runs)")
    print("\nREADING (Amendment 40): descriptive only. The paper may say that the effect is concentrated in "
          "BloodMNIST and give this pattern; it may not state a cause unless a later, prespecified test checks it. "
          "Both multi-class datasets are present, so the number of classes cannot be separated from the dataset.")
    _dump(os.path.join(root, "amendment40_B.json"),
          {"B1": b1, "B2": b2, "B3_points": pts, "B3_spearman": corr, "B4": b4, "skipped": skipped,
           "B": args.B, "git_sha": ctx.config.git_sha()})


# ------------------------------------------------------------------ C
def test_dup_sets(ds, size):
    """For every test image, the training indices that are its exact or near duplicates (checks_amendment33.c1)."""
    import config
    import medmnist
    c1m = importlib.import_module("checks_amendment33")
    info = medmnist.INFO[ds]
    DataClass = getattr(medmnist, info["python_class"])
    kw = {} if size == 28 else {"size": size}
    sp = {s: DataClass(split=s, download=True, root=config.DATA_CACHE, **kw) for s in ("train", "val", "test")}
    tr, te = np.asarray(sp["train"].imgs), np.asarray(sp["test"].imgs)
    near = c1m.near_pairs(c1m.phash(te), c1m.phash(tr))
    e_tr, e_te = c1m.exact_ids(tr), c1m.exact_ids(te)
    ea = {}
    for i, x in enumerate(e_tr):
        ea.setdefault(x, []).append(i)
    sets = []
    for j, x in enumerate(e_te):
        s = set(map(int, near[j]))
        s.update(ea.get(x, []))
        sets.append(s)
    labels = {s: np.asarray(sp[s].labels).ravel() for s in ("train", "val")}
    return sets, labels


def affected_for(ds, sets, labels, seeds):
    """(n) -> the union, over seeds, of test images with a duplicate in that seed's n-shot training subset."""
    from data import medmnist_loader as ml
    has = [j for j, s in enumerate(sets) if s]
    out = {}
    for n in ft.REGIMES:
        u = set()
        for seed in seeds:
            idx = set(map(int, ml.split_indices(labels, ds, n, seed)["train"]))
            u.update(j for j in has if sets[j] & idx)
        out[str(n)] = u
    return out


def drop_from_file(path):
    with open(path) as f:
        affected = json.load(f)["affected_test_images"]
    drop = defaultdict(set)
    for key, idx in affected.items():
        ds, n, _ = key.split("|")
        drop[(ds, str(n))].update(int(i) for i in idx)
    return drop


def fresh_drop(root):
    """The fresh seeds' removal sets at 28 px, after reproducing the stored confirmatory ones exactly."""
    import config
    stored = drop_from_file(os.path.join(root, "c1_duplicates_28.json"))
    drop = {}
    for ds in config.DATASETS:
        sets, labels = test_dup_sets(ds, 28)
        conf = affected_for(ds, sets, labels, config.CONFIRMATORY_SEEDS)
        for n, u in conf.items():
            if u != stored.get((ds, n), set()):
                raise SystemExit(f"STOP: the duplicate sets of {ds} n={n} (confirmatory seeds) do not reproduce "
                                 f"c1_duplicates_28.json: {len(u)} vs {len(stored.get((ds, n), set()))} images")
        for n, u in affected_for(ds, sets, labels, config.FRESH_SEEDS).items():
            drop[(ds, n)] = u
        print(f"  {ds}: the confirmatory sets reproduce c1_duplicates_28.json; fresh-seed sets computed", flush=True)
    return drop


def masked_tuple(tup, drop, size):
    def loader(c, e):
        out = []
        for cell in tup[1](c, e):
            d = drop.get((cell["dataset"], str(cell["regime"])), set())
            keep = np.array([i for i in range(len(cell["y"])) if i not in d])
            out.append(ft._cell(cell["dataset"], cell["regime"], cell["seeds"], cell["y"][keep],
                                {a: P[:, keep] for a, P in cell["arms"].items()}))
        return out
    return (tup[0], loader, tup[2], tup[3], tup[4], tup[5] + f" - without test images duplicated in training ({size} px)")


def moves_materially(full, nodup):
    """Amendment 40 C: the shift exceeds half of the full estimate's interval half-width."""
    half_width = (full["ci_hi"] - full["ci_lo"]) / 2
    return bool(abs(nodup["estimate"] - full["estimate"]) > half_width / 2)


def part_c(ctx, args):
    root = ctx.config.ARTIFACT_ROOT
    cache = args.cache_dir or os.path.join(root, "a40_cache")
    sel_dir = args.selection_dir or os.path.join(root, "selections")
    print(f"AMENDMENT 40, PART C (exploratory, recorded runs) | B={args.B} | sha={ctx.config.git_sha()[:8]}", flush=True)
    drops, out_rows, flags, skipped = {}, [], [], {}
    for fam in args.families:
        if fam == "a35":
            if "a35" not in drops:
                drops["a35"] = (fresh_drop(root), 28)
        elif fam == "E6":
            drops[fam] = (drop_from_file(os.path.join(root, "c1_duplicates_28.json")), 28)
        else:
            p = os.path.join(root, "c1_duplicates_224.json")
            if not os.path.exists(p):
                skipped[fam] = "c1_duplicates_224.json missing (run C1 at 224 first)"
                print(f"  {fam}: skipped - {skipped[fam]}")
                continue
            drops[fam] = (drop_from_file(p), 224)
        try:
            F = family(fam, False, sel_dir, root)
        except SystemExit as e:
            skipped[fam] = str(e)
            print(f"  {fam}: skipped - {e}")
            continue
        drop, size = drops[fam]
        print(f"\n{fam}: test images removed per cell (union over the seeds), {size} px:")
        for (ds, n), d in sorted(drop.items(), key=lambda x: (x[0][0], int(x[0][1]))):
            print(f"   {ds:16s} n={n:<4s} {len(d)}")
        shorts = SHORTS if fam == "a35" else ("vqc_vs_matched", "sine_vs_matched")
        for short in shorts:
            gname, tup, seeds = F[short]
            r_all = run(ctx, gname, tup, args, cache)
            r_nd = run(ctx, gname + "_nodup", masked_tuple(tup, drop, size), args, cache)
            if not (r_all and r_nd):
                skipped[f"{fam}/{short}"] = "incomplete data"
                continue
            check_seeds(r_all, gname, seeds)
            check_seeds(r_nd, gname + "_nodup", seeds)
            rows_all = ex.summarise(gname, r_all, args.B)
            rows_nd = ex.summarise(gname + "_nodup", r_nd, args.B)
            for r in rows_all + rows_nd:
                out_rows.append(dict(r, family=fam, contrast=short))
            fa = next((r for r in rows_all if r["row"] == "n=5"), None)
            fn = next((r for r in rows_nd if r["row"] == "n=5"), None)
            if fa and fn:
                m = moves_materially(fa, fn)
                flags.append({"family": fam, "contrast": short, "all": fa, "without_duplicates": fn, "material": m})
    print("\n" + "=" * 78 + "\nPART C, n = 5: all test images vs without duplicated ones (exploratory)\n" + "=" * 78)
    for f in flags:
        print(f"{f['family']:4s} {f['contrast']:16s} all {a33._show(f['all'])}   without {a33._show(f['without_duplicates'])}"
              + ("   -> MOVES BY MORE THAN HALF ITS HALF-WIDTH: said in the results text" if f["material"] else ""))
    _dump(os.path.join(root, "amendment40_C.json"),
          {"rows": out_rows, "n5": flags, "removed": {fam: {f"{k[0]}|{k[1]}": len(v) for k, v in d[0].items()}
                                                      for fam, d in drops.items()},
           "skipped": skipped, "B": args.B, "git_sha": ctx.config.git_sha()})


# ------------------------------------------------------------------ D
def val_table(records, keep):
    """arm -> lr -> regime -> [val AUCs], for records passing keep(keys)."""
    t = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in records:
        k = r["keys"]
        if r.get("val_auc") is None or int(k.get("dim", 4)) != 4 or not keep(k):
            continue
        t[k["arm"]][f"{float(k['lr']):.0e}"][str(k["regime"])].append(float(r["val_auc"]))
    return t


def pooled_choice(t, arm):
    """09_lr_selection.choose_lr's rule: the rate with the highest mean over every tuning record of the arm."""
    means = {lr: float(np.mean([v for reg in t[arm][lr].values() for v in reg])) for lr in t[arm]}
    return max(means, key=means.get)


def best_at(t, arm, n="5"):
    means = {lr: float(np.mean(t[arm][lr][n])) for lr in t[arm] if t[arm][lr].get(n)}
    return max(means, key=means.get)


def rate_rows(t_by_arm, stored=None):
    """(i) pooled choices, (ii) each arm's best n = 5 rate; differences of the n = 5 validation means."""
    rows = []
    choice = {a: pooled_choice(t, a) for a, t in t_by_arm.items()}
    if stored:
        for a, lr in choice.items():
            if a in stored and f"{float(stored[a]):.0e}" != lr:
                raise SystemExit(f"STOP: the recomputed pooled choice for {a} ({lr}) differs from the stored "
                                 f"selection ({float(stored[a]):.0e})")
    for a, b in ((VQC, MATCHED), (SINE, MATCHED), (VQC, SINE)):
        if a not in t_by_arm or b not in t_by_arm:
            continue
        ta, tb = t_by_arm[a], t_by_arm[b]
        la, lb = choice[a], choice[b]
        ba, bb = best_at(ta, a), best_at(tb, b)
        va, vb = float(np.mean(ta[a][la]["5"])), float(np.mean(tb[b][lb]["5"]))
        wa, wb = float(np.mean(ta[a][ba]["5"])), float(np.mean(tb[b][bb]["5"]))
        rows.append({"pair": f"{a} - {b}", "pooled_rates": [la, lb], "at_pooled": va - vb,
                     "best_n5_rates": [ba, bb], "at_best_n5": wa - wb, "change": (wa - wb) - (va - vb),
                     "runs_per_mean": [len(ta[a][la]["5"]), len(tb[b][lb]["5"])]})
    return rows, choice


def part_d(ctx, args):
    root = ctx.config.ARTIFACT_ROOT
    sel_dir = args.selection_dir or os.path.join(root, "selections")
    print(f"AMENDMENT 40, PART D (descriptive; VALIDATION AUC at n = 5, tuning seeds) | sha={ctx.config.git_sha()[:8]}")
    out = {}
    for fam in args.families:
        if fam == "main":
            def keep(k):
                return not any(x in k for x in ("rank", "notanh", "bb", "img"))
            recs = {}
            for ns in ("09_lr_selection", "42_lr_new_arms"):
                try:
                    recs[ns] = ctx.shards.load_all(ns)
                except Exception:
                    recs[ns] = []
            if not recs["09_lr_selection"] or not recs["42_lr_new_arms"]:
                print(f"  main: tuning records not found here ({ {k: len(v) for k, v in recs.items()} }); skipped")
                continue
            t09, t42 = val_table(recs["09_lr_selection"], keep), val_table(recs["42_lr_new_arms"], keep)
            tables = {VQC: t09, MATCHED: t09, SINE: t42}
            note = "VQC and matched from 09_lr_selection; the sine head from 42_lr_new_arms (another device and day)"
            stored = None
        elif fam in ("E6", "E1", "E2", "E5"):
            a3 = _a3()
            S = a3.setting(fam)
            try:
                recs = ctx.shards.load_all(S["tune"])
            except Exception:
                recs = []
            if not recs:
                print(f"  {fam}: {S['tune']} not found here; skipped")
                continue
            t = val_table(recs, lambda k, S=S: a3.setting_keys_ok(k, S))
            tables = {VQC: t, MATCHED: t, SINE: t}
            note = S["tune"]
            stored = a3.load_rates(S, sel_dir)[0]
        else:
            continue
        rows, choice = rate_rows({a: tables[a] for a in tables}, stored)
        out[fam] = {"rows": rows, "pooled_choice": choice, "source": note}
        print(f"\n{fam} ({note})")
        for r in rows:
            print(f"    {r['pair']:42s} at pooled rates {r['pooled_rates']}: {r['at_pooled']:+.4f}   "
                  f"at best n=5 rates {r['best_n5_rates']}: {r['at_best_n5']:+.4f}   change {r['change']:+.4f}")
    print("\n(ii) is chosen on the same validation numbers it reports, so it is optimistic for both arms alike: a "
          "bound, not an estimate. Neither is a test result. The rate rule is unchanged.")
    _dump(os.path.join(root, "amendment40_D.json"), {"settings": out, "git_sha": ctx.config.git_sha()})


# ------------------------------------------------------------------ E
PRED = re.compile(r"\b(?:[A-Z]{1,3}\d?-P\d+[a-z]?|H-S\d+[a-z]?|H\d[a-z]?(?=[\s:,.)]))")
HEAD = re.compile(r"^#{2,3}\s+(.*)$")


def ledger(plan_text):
    """Every prediction name with the first heading it appears under and its first line there."""
    seen, rows, head = set(), [], ""
    for line in plan_text.splitlines():
        m = HEAD.match(line)
        if m:
            head = m.group(1).strip()
            continue
        for p in PRED.findall(line):
            if p not in seen:
                seen.add(p)
                rows.append({"prediction": p, "first_heading": head[:160], "first_line": line.strip()[:240]})
    return rows


def part_e(ctx, args):
    root = ctx.config.ARTIFACT_ROOT
    with open(os.path.join(HERE, "..", "docs", "analysis_plan.md"), encoding="utf-8") as f:
        rows = ledger(f.read())
    path = os.path.join(root, "amendment40_ledger.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["prediction", "first_heading", "first_line", "confirmatory_or_exploratory",
                                          "verdict", "reported_where"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"{len(rows)} prediction names found. Written: {path}")
    print("The last three columns are for the PI to fill in from the plan's records.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["a", "blood", "dups", "rates", "ledger"])
    ap.add_argument("--families", nargs="+", default=list(FAMILIES), choices=FAMILIES)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--B", type=int, default=ft.B_DEFAULT)
    ap.add_argument("--unclipped", action="store_true", help="part a only")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--reuse-from", default=None, help="part a, unclipped: the recorded pass's cache")
    ap.add_argument("--seed-caches", nargs="*", default=[], help="earlier scripts' caches to take finished groups from")
    ap.add_argument("--selection-dir", default=None)
    ap.add_argument("--sat-dir", default=None, help="part blood: stage3_saturation's output folder")
    args = ap.parse_args()
    if args.B != ft.B_DEFAULT:
        print(f"!!! B={args.B}: TESTING ONLY - do not quote these numbers !!!")
    ctx = ft.Ctx()
    {"a": part_a, "blood": part_b, "dups": part_c, "rates": part_d, "ledger": part_e}[args.part](ctx, args)


if __name__ == "__main__":
    main()
