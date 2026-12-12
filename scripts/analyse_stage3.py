"""
STAGE 3 - THE ANALYSIS OF ONE GENERALITY SETTING (Amendments 33, 35, 36, 37). Exploratory.

    python scripts/analyse_stage3.py --setting E6 --workers 7 --cache-dir <drive>/stats_cache/E6/recorded \
        --selection-dir <drive>/selections --bank-dir <drive>/feature_bank
    python scripts/analyse_stage3.py --setting E6 --unclipped --workers 7 \
        --cache-dir <drive>/stats_cache/E6/unclipped --reuse-from <drive>/stats_cache/E6/recorded ...

Written on 12 December 2026, after Amendment 37 was approved and before any
stage-3 run existed.

WHAT IS COMPARED
----------------
One setting at a time (config.STAGE3_SETTINGS): E6 DenseNet-121 at 28 px,
E1 ResNet-18 at 224 px, E2 ViT-B/16 at 224 px, E5 DenseNet-121 at 224 px. Every
run is in the setting's run namespace, at the rate its tuning selected
(selections/<tuning namespace>.json, written by the notebook's role TS; the
frozen-PCA arms at the rate of their learned arm), the 40 confirmatory seeds,
4 datasets, n = 5-100, d = 4, Colab CPU. A side is picked by an explicit
predicate on the run's keys: the arm, its selected rate (lrh, and lrq for the
circuit arms), the setting's keys (bb, img) exactly, bn=pca or no bn, and no
other option. A second run matching one (dataset, n, seed) stops the script;
every cell must hold exactly the 40 confirmatory seeds on both sides.

THE SIX CONTRASTS (Amendment 37, section 4; BH within each over n, m = 5)
    learned          quantum_vqc - matched_param_fullrank              (Delta(n))
    pca              the same two, both with the frozen PCA projection
    vqc_vs_fourier   quantum_vqc - fourier_rff                         (the sine-cosine model)
    sine_vs_matched  matched_sine - matched_param_fullrank
    nocnot_vs_vqc    quantum_vqc_nocnot - quantum_vqc
    vqc_vs_sine      quantum_vqc - matched_sine

PREDICTIONS (fixed before any stage-3 run; Amendment 33's reading)
    G-P1 / D-P1  pca, n = 5: not positive            -> lower bound <= 0
    G-P2 / D-P2  vqc_vs_fourier, n = 50 and n = 100: negative, intervals below zero
                                                     -> upper bound < 0 at both
    G-P3 / D-P3  learned, n = 5: positive point estimate
    G-P4 / D-P4  sine_vs_matched, n = 5: interval above zero -> lower bound > 0
    G-P5 / D-P5  nocnot_vs_vqc: at no n is the interval below zero
                                                     -> upper bound >= 0 at every n
    G-P6         (E1, E2; descriptive) vqc_vs_sine, n = 5: point estimate <= 0
    E6 uses the names D-P1..D-P5 (Amendment 36); E1, E2 and E5 use G-P1..G-P5.

Decided on the recorded runs. --unclipped repeats everything on the view in
which every clipped run is replaced by its unclipped re-execution
(build_unclipped_view.py), with the same bootstrap draws (group names fix the
seeds), and prints both side by side. All stage-3 results are exploratory.

ALSO PRINTED (descriptive, decide nothing)
    - pairing: whether the same-image gate of each dataset passed (224 px);
    - the selection check: the learning rates the tuning would select if its
      clipped runs were replaced by their unclipped re-executions;
    - saturation (Amendment 37): the frozen PCA projection's n_active per
      dataset (pca_saturation.json) and, if computed, the learned projection's
      mean n_active per arm at n = 5 and 100 (stage3_saturation.py).

METHOD
------
The engine of 14_exploratory_table.py, unchanged (nested bootstrap over test
images and seeds within each cell, equal weight per cell, B = 2000), through
the helpers of analyse_amendment33.py: the same pairing, sensitivities, cache
and exact reuse of identical cells in the unclipped pass.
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

VQC, MATCHED, FOURIER = "quantum_vqc", "matched_param_fullrank", "fourier_rff"
SINE, NOCNOT = "matched_sine", "quantum_vqc_nocnot"
SEEDS = 40
OTHER_KEYS = ("wd", "dropout", "fpen", "notanh", "rank", "L", "as")
CONTRASTS = (                                   # (short name, a, a_pca, b, b_pca, label)
    ("learned", VQC, False, MATCHED, False, "VQC - matched, learned projection (Delta(n))"),
    ("pca", VQC, True, MATCHED, True, "VQC - matched, frozen PCA projection"),
    ("vqc_vs_fourier", VQC, False, FOURIER, False, "VQC - sine-cosine model"),
    ("sine_vs_matched", SINE, False, MATCHED, False, "sine matched - GELU matched"),
    ("nocnot_vs_vqc", NOCNOT, False, VQC, False, "no-CNOT VQC - VQC"),
    ("vqc_vs_sine", VQC, False, SINE, False, "VQC - sine matched"),
)


def setting(name):
    import config
    s = config.STAGE3_SETTINGS[name]
    return dict(s, name=name)


def confirmatory_seeds():
    import config
    s = list(config.CONFIRMATORY_SEEDS)
    assert len(s) == SEEDS and len(set(s)) == SEEDS, "config.CONFIRMATORY_SEEDS must hold 40 distinct seeds"
    return s


def load_rates(S, selection_dir):
    path = os.path.join(selection_dir, f"{S['tune']}.json")
    if not os.path.exists(path):
        raise SystemExit(f"no selection for {S['name']}: {path} (the notebook's role TS writes it)")
    with open(path) as f:
        sel = json.load(f)
    rates = {a: float(v) for a, v in sel["selected"].items()}
    missing = {VQC, MATCHED, FOURIER, SINE, NOCNOT} - set(rates)
    if missing:
        raise SystemExit(f"{path}: no rate for {sorted(missing)}")
    return rates, sel


def setting_keys_ok(k, S):
    if S["backbone"] is None:
        if "bb" in k:
            return False
    elif str(k.get("bb")) != S["backbone"]:
        return False
    if S["imgsize"] is None:
        return "img" not in k
    return str(k.get("img")) == str(S["imgsize"])


def want(arm, pca, rate, S):
    """The predicate of one side: the arm at its selected rate, in this setting, a confirmatory seed, no option."""
    seeds = set(confirmatory_seeds())

    def f(k):
        if k["arm"] != arm or not a33.is_rate(k, "lrh", rate) or int(k["seed"]) not in seeds:
            return False
        if str(k.get("aug")) != "0" or not setting_keys_ok(k, S):
            return False
        if arm.startswith("quantum") and not a33.is_rate(k, "lrq", rate):
            return False
        if pca != (str(k.get("bn")) == "pca") or (not pca and "bn" in k):
            return False
        return not any(x in k for x in OTHER_KEYS)
    return f


def group_name(S, short):
    return f"s3_{S['name'].lower()}_{short}"


def make_groups(S, rates, unclipped):
    ns = a33.view(S["runs"], unclipped)

    def side(arm, pca):
        w = want(arm, pca, rates[arm], S)
        return lambda n: (ns, w)

    out = {}
    for short, a, ap, b, bp, label in CONTRASTS:
        out[group_name(S, short)] = (S["runs"], lambda c, e, x=side(a, ap), y=side(b, bp): a33.pair_by_n(c, x, y),
                                     "diff", True, SEEDS, f"{S['name']}: {label}")
    return out


def check_seeds(result, name):
    cells = result[0]
    want_seeds = sorted(confirmatory_seeds())
    bad = [(c["dataset"], c["regime"]) for c in cells if sorted(map(int, c["seeds"])) != want_seeds]
    if bad:
        raise SystemExit(f"{name}: cells without exactly the 40 confirmatory seeds: {bad}")


# ------------------------------------------------------------------ predictions
def prefix(S):
    return "D" if S["name"] == "E6" else "G"


def evaluate(rows, S):
    """Each prediction of this setting, from the pooled rows (no subset)."""
    pooled = {(r["analysis"], r["row"]): r for r in rows if "subset" not in r}

    def row(short, n):
        return pooled.get((group_name(S, short), f"n={n}"))

    P = prefix(S)
    out = {}
    r = row("pca", 5)
    if r:
        out[f"{P}-P1"] = {"text": "frozen PCA: VQC - matched at n = 5 not positive (lower bound <= 0)",
                          "rows": [r], "holds": bool(r["ci_lo"] <= 0)}
    r50, r100 = row("vqc_vs_fourier", 50), row("vqc_vs_fourier", 100)
    if r50 and r100:
        out[f"{P}-P2"] = {"text": "VQC - sine-cosine below zero at n = 50 and n = 100 (upper bounds < 0)",
                          "rows": [r50, r100], "holds": bool(r50["ci_hi"] < 0 and r100["ci_hi"] < 0)}
    r = row("learned", 5)
    if r:
        out[f"{P}-P3"] = {"text": "learned projection: Delta(5) has a positive point estimate",
                          "rows": [r], "holds": bool(r["estimate"] > 0)}
    r = row("sine_vs_matched", 5)
    if r:
        out[f"{P}-P4"] = {"text": "sine - matched at n = 5: interval above zero (lower bound > 0)",
                          "rows": [r], "holds": bool(r["ci_lo"] > 0)}
    rs = [row("nocnot_vs_vqc", n) for n in ft.REGIMES]
    if all(rs):
        out[f"{P}-P5"] = {"text": "no-CNOT - VQC: at no n is the interval below zero (upper bound >= 0 at every n)",
                          "rows": rs, "holds": bool(all(x["ci_hi"] >= 0 for x in rs))}
    if S["name"] in ("E1", "E2"):
        r = row("vqc_vs_sine", 5)
        if r:
            out["G-P6"] = {"text": "(descriptive) VQC - sine at n = 5: point estimate <= 0",
                           "rows": [r], "holds": bool(r["estimate"] <= 0), "descriptive": True}
    return out


def wording(S, ev):
    """The outcome sentences fixed in Amendments 33 and 36, for this setting."""
    P = prefix(S)
    lines = []
    p3, p1, p4 = ev.get(f"{P}-P3"), ev.get(f"{P}-P1"), ev.get(f"{P}-P4")
    if S["name"] == "E6":
        if p3 and p4 and p3["holds"] and p4["holds"]:
            lines.append("the 28-px results hold with a second backbone")
        if p3 and not p3["holds"]:
            lines.append("the VQC's gain at 28 px is specific to the ResNet-18 features")
        if p4 and not p4["holds"]:
            lines.append("the sine result is specific to the ResNet-18 features")
    else:
        if p3:
            lines.append(f"{S['name']}: the gain " + ("appears" if p3["holds"] else "does not appear")
                         + " in this setting (Amendment 33: across E1 and E2, both -> 'the gain appears with "
                           "native-resolution images and a transformer backbone'; neither -> 'the gain is "
                           "specific to the 28-pixel setting'; mixed -> stated per setting)")
    if p1 and not p1["holds"]:
        lines.append(f"{P}-P1 FAILS: the dependence on a learned projection is setting-specific - the most "
                     "important generality result; reported in the abstract either way (Amendment 33)")
    p5 = ev.get(f"{P}-P5")
    if p5:
        lines.append(f"{P}-P5 (entanglement): " + ("holds" if p5["holds"] else "fails")
                     + ", reported as G-P5 is")
    return lines


def report(S, ev):
    print("\n" + "=" * 78)
    print(f"STAGE 3, {S['name']} ({S['backbone'] or 'resnet18_l3'}, {S['imgsize'] or 28} px): PREDICTIONS "
          f"(exploratory)")
    print("=" * 78)
    for key in sorted(ev):
        e = ev[key]
        shown = "; ".join(f"{r['row']} {a33._show(r)}" for r in e["rows"])
        print(f"{key}  {e['text']}: {shown} -> {'HOLDS' if e['holds'] else 'FAILS'}")
    for line in wording(S, ev):
        print("WORDING: " + line)


# ------------------------------------------------------------------ descriptive extras
def pairing(S, bank_dir):
    if S["imgsize"] != 224:
        print(f"\nPAIRING: {S['name']} uses the study's 28-px images; paired with the main study by construction")
        return {"paired": True, "reason": "28-px images"}
    import config
    out = {}
    for ds in config.DATASETS:
        p = os.path.join(bank_dir or config.FEATURE_BANK, f"image_gate_{ds}.json")
        if os.path.exists(p):
            with open(p) as f:
                out[ds] = bool(json.load(f)["passes"])
        else:
            out[ds] = None
    paired = all(v is True for v in out.values())
    print(f"\nPAIRING ({S['name']}): same-image gate per dataset {out} -> "
          + ("paired with the main study" if paired else "REPORTED UNPAIRED (Amendment 33); the reason is in the gate files"))
    return {"paired": paired, "gate": out}


def selection_check(S, sel, root):
    p = os.path.join(root, f"lr_selection_X_{S['tune']}.json")
    if not os.path.exists(p):
        print(f"\n(selection check not run: 09 --summary-only --experiment X_{S['tune']} writes {p})")
        return None
    with open(p) as f:
        unc = json.load(f)["selected"]
    print(f"\nSELECTION CHECK ({S['name']}): rate selected (the procedure) vs without clipping (descriptive)")
    out = {}
    for arm, v in sel["selected"].items():
        a, b = f"{float(v):.0e}", (f"{float(unc[arm]):.0e}" if arm in unc else "-")
        out[arm] = [a, b]
        print(f"  {arm:24s} {a:8s} {b:8s}" + ("   CHANGED" if a != b else ""))
    return out


def saturation(S, bank_dir, sat_dir):
    import config
    out = {}
    p = os.path.join(bank_dir or config.FEATURE_BANK, "pca_saturation.json")
    if os.path.exists(p):
        with open(p) as f:
            rows = [r for r in json.load(f)["rows"] if r["setting"] in (S["name"], "gate")]
        print("\nSATURATION, frozen PCA projection (descriptive; n_active of 4, per dataset):")
        for r in rows:
            print(f"  {r['setting']:5s} {r['dataset']:15s} n_active {r['n_active']}  near-boundary "
                  + " ".join(f"{v:.2f}" for v in r["near_boundary"]))
        out["pca"] = rows
    q = os.path.join(sat_dir, f"stage3_saturation_{S['runs']}.json")
    if os.path.exists(q):
        with open(q) as f:
            summ = json.load(f).get("summary", {})
        print("\nSATURATION, learned projection (descriptive; mean n_active of 4 over runs):")
        for key, v in sorted(summ.items()):
            print(f"  {key:48s} {v['mean_n_active']:.2f}  ({v['runs']} runs)")
        out["learned"] = summ
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=["E6", "E1", "E2", "E5"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--B", type=int, default=ft.B_DEFAULT, help=f"testing only; reported analyses use {ft.B_DEFAULT}")
    ap.add_argument("--unclipped", action="store_true")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--reuse-from", default=None)
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--selection-dir", default=None, help="folder of <tuning namespace>.json (role TS)")
    ap.add_argument("--bank-dir", default=None, help="folder of the same-image gate and PCA saturation files")
    ap.add_argument("--saturation-dir", default=None, help="folder of stage3_saturation_<runs>.json")
    args = ap.parse_args()
    ctx = ft.Ctx()
    root = ctx.config.ARTIFACT_ROOT
    S = setting(args.setting)
    rates, sel = load_rates(S, args.selection_dir or os.path.join(root, "selections"))
    suffix = "_unclipped" if args.unclipped else ""
    groups = make_groups(S, rates, args.unclipped)
    ex.GROUPS.update(groups)
    rec_groups = make_groups(S, rates, False) if args.unclipped else None
    print(f"STAGE 3 {S['name']}{' WITHOUT CLIPPING' if args.unclipped else ''} | {S['runs']} | workers={args.workers} "
          f"| B={args.B} | sha={ctx.config.git_sha()[:8]} | rates "
          + ", ".join(f"{a} {float(v):.0e}" for a, v in sorted(rates.items())), flush=True)
    if args.B != ft.B_DEFAULT:
        print(f"!!! B={args.B}: TESTING ONLY - do not quote these numbers !!!")
    cache_dir = args.cache_dir or os.path.join(root, f"stage3_cache_{S['name']}{suffix}")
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
    ev = evaluate(rows, S)
    report(S, ev)
    extras = {"pairing": pairing(S, args.bank_dir),
              "selection_check": selection_check(S, sel, root) if not args.unclipped else None,
              "saturation": saturation(S, args.bank_dir, args.saturation_dir or root)}
    if not_done:
        print(f"\nNOT COMPUTED (incomplete data): {not_done}")
    if args.unclipped:
        a33.side_by_side(rows, os.path.join(root, f"stage3_{S['name']}.json"))
    out = os.path.join(root, f"stage3_{S['name']}{suffix}.json")
    with open(out, "w") as f:
        json.dump({"setting": S, "rates": rates, "rows": rows, "evaluation": ev, "extras": extras,
                   "not_computed": not_done, "B": args.B, "git_sha": ctx.config.git_sha()}, f, indent=1,
                  default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
    print(f"\nWritten: {out}")


if __name__ == "__main__":
    main()
