"""
AMENDMENT 35, PART A - THE FRESH-SEED REPLICATION AT 28 PX. Confirmatory for H1 and H3.

    python scripts/analyse_amendment35.py --workers 7 --cache-dir <drive>/stats_cache/recorded
    python scripts/analyse_amendment35.py --unclipped --workers 7 --cache-dir <drive>/stats_cache/unclipped \
        --reuse-from <drive>/stats_cache/recorded

Written on 11 December 2026, after Amendment 35 was committed (84a89aa) and
before any Part A run existed.

WHAT IS COMPARED
----------------
Every run is in 44_fresh_seeds: the 40 fresh seeds 70001-70040 (config.FRESH_SEEDS),
4 datasets, n = 5, 10, 20, 50, 100, d = 4, Colab CPU (AMD EPYC 7B12), learning
rate 1e-2, weight decay 1e-4, the squash, no other option. Three arms:

    quantum_vqc              (lrh = lrq = 1e-02)
    matched_param_fullrank   (lrh = 1e-02)
    matched_sine             (lrh = 1e-02)

All three are new runs of the same commit, on the same feature caches, so a
contrast differs only in the head. A side is picked by an explicit predicate on
the run's keys; a second run matching one (dataset, n, seed) stops the script;
every cell must hold exactly the 40 fresh seeds on both sides.

GROUPS (BH within each over n = 5..100, m = 5; the n = 5 rows feed the hypotheses)
    a35_sine_vs_matched   matched_sine - matched_param_fullrank       (H1)
    a35_vqc_vs_matched    quantum_vqc - matched_param_fullrank        (H3)
    a35_vqc_vs_sine       quantum_vqc - matched_sine                  (H2)

HYPOTHESES (Amendment 35, fixed before any run)
    H1  sine - matched > 0 at n = 5.            Confirmatory family {H1, H3}:
    H3  VQC - matched > 0 at n = 5.             BH over m = 2, two-sided alpha = 0.05.
        A hypothesis holds when its estimate is above zero AND its BH-adjusted
        p-value is below 0.05. The p-value is the study's +1-corrected two-sided
        bootstrap p of the pooled n = 5 row (13_family_table.ci_p).
    H2  non-inferiority, outside the family: the upper end of the 95% interval
        of VQC - sine at n = 5 is below +0.005.
    Predictions: H1 holds; H3 holds, with real risk; H2 holds.

WHICH PASS DECIDES (fixed 11 December 2026, before any Part A run). The
hypotheses are decided on the recorded runs (the study's protocol, clip 20),
as every confirmatory test of the study is. The pass without clipping is
reported beside them with the same draws; if the two disagree on any
hypothesis, both are reported and the disagreement is stated.

SECONDARY (descriptive, never a criterion): every n with BH within its group,
per-dataset rows, the pooled contrast without BloodMNIST (the same bootstrap
draws), slopes.

METHOD
------
The engine of 14_exploratory_table.py, unchanged (nested bootstrap over test
images and seeds within each cell, equal weight per cell, B = 2000), through
the helpers of analyse_amendment33.py: the same pairing, the same
sensitivities, the same per-group cache on Drive and, for --unclipped, the same
exact reuse of every cell identical to the recorded pass. The unclipped view is
X_44_fresh_seeds (scripts/build_unclipped_view.py --build 44_fresh_seeds).
Group names fix the bootstrap seeds, so both passes use identical draws.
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
a33 = importlib.import_module("analyse_amendment33")
ex, ft = a33.ex, a33.ft

NS = "44_fresh_seeds"
RATE = "1e-02"
VQC, MATCHED, SINE = "quantum_vqc", "matched_param_fullrank", "matched_sine"
ARMS = (VQC, MATCHED, SINE)
SEEDS = 40
ALPHA = 0.05
MARGIN = 0.005
REG_KEYS = ("wd", "dropout", "fpen", "notanh", "rank", "bn", "L", "as")


def fresh_seeds():
    import config
    s = list(config.FRESH_SEEDS)
    assert len(s) == SEEDS and len(set(s)) == SEEDS, "config.FRESH_SEEDS must hold 40 distinct seeds"
    return s


def want(arm):
    """The predicate of one side: the arm at the study's rate, d = 4, a fresh seed, no other option."""
    seeds = set(fresh_seeds())

    def f(k):
        if k["arm"] != arm or not a33.is_rate(k, "lrh", RATE) or int(k["seed"]) not in seeds:
            return False
        if str(k.get("aug")) != "0":
            return False
        if arm == VQC and not a33.is_rate(k, "lrq", RATE):
            return False
        return not any(x in k for x in REG_KEYS)
    return f


def make_groups(unclipped):
    ns = a33.view(NS, unclipped)

    def side(arm):
        w = want(arm)
        return lambda n: (ns, w)

    def g(a, b, label):
        return (NS, lambda c, e, a=a, b=b: a33.pair_by_n(c, a, b), "diff", True, SEEDS, label)

    return {
        "a35_sine_vs_matched": g(side(SINE), side(MATCHED), "H1: sine matched - GELU matched (fresh seeds)"),
        "a35_vqc_vs_matched": g(side(VQC), side(MATCHED), "H3: VQC - matched (fresh seeds)"),
        "a35_vqc_vs_sine": g(side(VQC), side(SINE), "H2: VQC - sine matched (fresh seeds)"),
    }


def check_seeds(result, name):
    """Every cell of a group must hold exactly the 40 fresh seeds."""
    cells = result[0]
    want_seeds = sorted(fresh_seeds())
    bad = [(c["dataset"], c["regime"]) for c in cells if sorted(map(int, c["seeds"])) != want_seeds]
    if bad:
        raise SystemExit(f"{name}: cells without exactly the 40 fresh seeds: {bad}")


def evaluate(rows):
    """H1, H3 (BH over m = 2) and H2, from the pooled n = 5 rows."""
    pooled = {(r["analysis"], r["row"]): r for r in rows if "subset" not in r}
    h1, h3 = pooled.get(("a35_sine_vs_matched", "n=5")), pooled.get(("a35_vqc_vs_matched", "n=5"))
    h2 = pooled.get(("a35_vqc_vs_sine", "n=5"))
    out = {}
    if h1 and h3:
        adj = ft.benjamini_hochberg([h1["p"], h3["p"]], 2)
        for key, r, a in (("H1", h1, adj[0]), ("H3", h3, adj[1])):
            out[key] = {"row": r, "p_adj_family": float(a),
                        "holds": bool(r["estimate"] > 0 and a < ALPHA)}
    if h2:
        out["H2"] = {"row": h2, "margin": MARGIN, "holds": bool(h2["ci_hi"] < MARGIN)}
    return out


def report(ev):
    print("\n" + "=" * 78)
    print("AMENDMENT 35, PART A: HYPOTHESES (H1, H3 confirmatory, BH over m = 2; H2 non-inferiority)")
    print("=" * 78)
    for key, text in (("H1", "sine - matched > 0 at n = 5"), ("H3", "VQC - matched > 0 at n = 5")):
        h = ev.get(key)
        if not h:
            print(f"{key}  {text}: not computed")
            continue
        print(f"{key}  {text}: {a33._show(h['row'])}, p {h['row']['p']:.4f}, "
              f"p_adj (family) {h['p_adj_family']:.4f} -> {'HOLDS' if h['holds'] else 'FAILS'}")
    h = ev.get("H2")
    if h:
        print(f"H2  upper bound of VQC - sine at n = 5 below +{MARGIN}: {a33._show(h['row'])} -> "
              f"{'HOLDS' if h['holds'] else 'FAILS'}")
    if "H1" in ev:
        print("\nWORDING (Amendment 35): " + (
            "replicated on fresh seeds: a 24-parameter classical head with a sine activation outperforms "
            "the GELU matched head at n = 5." if ev["H1"]["holds"] else
            "the periodic-head result did not replicate on fresh seeds; it stays exploratory."))
    if "H3" in ev:
        print("H3 is reported either way, beside the original Delta(5) = +0.0142 [+0.0025, +0.0256] (GPU, "
              "01_frozen_tuned) and its CPU counterpart +0.0155 [+0.0044, +0.0270] (Amendment 33, reference row).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--B", type=int, default=ft.B_DEFAULT, help=f"testing only; reported analyses use {ft.B_DEFAULT}")
    ap.add_argument("--unclipped", action="store_true")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--reuse-from", default=None,
                    help="unclipped only: the recorded pass's cache; identical cells are taken from it")
    ap.add_argument("--recompute", action="store_true")
    args = ap.parse_args()
    ctx = ft.Ctx()
    root = ctx.config.ARTIFACT_ROOT
    suffix = "_unclipped" if args.unclipped else ""
    groups = make_groups(args.unclipped)
    ex.GROUPS.update(groups)
    rec_groups = make_groups(False) if args.unclipped else None
    print(f"AMENDMENT 35 PART A{' WITHOUT CLIPPING' if args.unclipped else ''} | workers={args.workers} | "
          f"B={args.B} | sha={ctx.config.git_sha()[:8]} | seeds {fresh_seeds()[0]}-{fresh_seeds()[-1]}", flush=True)
    if args.B != ft.B_DEFAULT:
        print(f"!!! B={args.B}: TESTING ONLY - do not quote these numbers !!!")
    cache_dir = args.cache_dir or os.path.join(root, "amendment35_cache" + suffix)
    results, rows = {}, []
    for g in groups:
        if args.unclipped and args.reuse_from and not args.recompute:
            r = a33.run_group_reusing(ctx, g, rec_groups[g][1], args.B, args.workers, cache_dir, args.reuse_from)
        else:
            r = ex.run_group(ctx, g, args.B, args.workers, cache_dir, args.recompute)
        if r:
            check_seeds(r, g)
            results[g] = r
    not_done = [g for g in groups if g not in results]
    for g in groups:
        if g in results:
            rows += ex.summarise(g, results[g], args.B)
            rows += a33.sensitivities(g, results[g], args.B)
    ev = evaluate(rows)
    report(ev)
    if not_done:
        print(f"\nNOT COMPUTED (incomplete data): {not_done}")
    if args.unclipped:
        a33.side_by_side(rows, os.path.join(root, "amendment35.json"))
    out = os.path.join(root, f"amendment35{suffix}.json")
    with open(out, "w") as f:
        json.dump({"rows": rows, "evaluation": ev, "not_computed": not_done, "B": args.B,
                   "seeds": fresh_seeds(), "git_sha": ctx.config.git_sha()}, f, indent=1,
                  default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
    print(f"\nWritten: {out}")


if __name__ == "__main__":
    main()
