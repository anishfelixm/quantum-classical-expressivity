"""
AMENDMENT 39 - THE FROZEN PCA PROJECTION AT A USABLE SCALE. Exploratory.

    python scripts/analyse_amendment39.py --setting main --workers 7 --cache-dir <drive>/stats_cache/a39/main/recorded
    python scripts/analyse_amendment39.py --setting E6 --selection-dir <drive>/selections ...
    ... --unclipped --cache-dir <...>/unclipped --reuse-from <...>/recorded

Written on 13 December 2026, with Amendment 39, before any of its runs.

THE QUESTION
------------
The study's most distinctive result: with the projection frozen at the top
principal directions, the VQC's small-data gain disappears; it needs a
projection trained with the head. But the frozen PCA coordinates of ResNet-18
features have spreads of 0.1-0.4, so the angles (pi/2) tanh(z) use a small
part of the circuit's range, and a learned projection can set its own scale.
So the result could be about input SCALE, not about training the projection
with the head. "pca_scaled" keeps the same frozen directions and scales each
coordinate to spread 1 on the same pool (models/registry.py).

WHAT IS COMPARED (namespace 53_pca_scaled; 40 confirmatory seeds; n = 5-100)
    every setting   scaled        VQC - matched, both frozen PCA scaled to spread 1
    main only       unscaled      VQC - matched, both frozen PCA unscaled (the
                                  study's control, re-run here on CPU, same seeds)
                    vqc_scaling   VQC scaled - VQC unscaled
                    mat_scaling   matched scaled - matched unscaled
    E6, E1, E2, E5  vqc_scaling, mat_scaling against the unscaled PCA runs of
                    the setting's own run namespace (same seeds and images)
"main" is the study's setting: ResNet-18 at 28 px, read from its bank (keys
bb=resnet18_l3, img=28). The bank gate showed the bank bit-identical to Amendment
35's Colab-built caches; the 10 October caches of the original runs differ from it
by up to about 2e-3 (record of 16 December 2026). Every main-setting comparison
here is within 53_pca_scaled, so both of its sides read the bank, and its
"unscaled" row is a re-run on the bank, not the study's original frozen-PCA runs. Rates: main, the study's tuned 1e-2 for both arms; E-settings, the
rate their tuning selected for the learned arm (Amendment 16(a)).

PREDICTIONS (fixed now; Amendment 33's reading; BH within each analysis, m = 5)
    S-P1  (each setting) scaled, n = 5: not positive (lower bound <= 0).
          Basis: the study's claim that the gain needs a projection trained
          with the head. Fails (lower bound > 0) -> "the frozen-PCA result was,
          at least in part, a scale effect: a fixed projection at a usable
          scale also gives the gain" - reported in the abstract if it fails in
          the main setting.
    S-P2  (main; descriptive) vqc_scaling at n = 5 has a positive point
          estimate. Basis: unscaled angles stay near zero, where the circuit
          is close to linear.
Every result here is exploratory. Decided on the recorded runs; the analysis
without clipping is printed beside, with the same draws.

METHOD: as analyse_stage3.py (the engine of 14_exploratory_table.py through
analyse_amendment33.py).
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
a3 = importlib.import_module("analyse_stage3")
ex, ft = a33.ex, a33.ft

VQC, MATCHED = "quantum_vqc", "matched_param_fullrank"
SEEDS = 40


def setting(name):
    import config
    if name == "main":
        m = config.A39_MAIN
        return {"name": "main", "backbone": m["backbone"], "imgsize": m["imgsize"], "runs": None}
    return a3.setting(name)


def rates_of(S, selection_dir):
    import config
    if S["name"] == "main":
        return dict(config.A39_MAIN["rates"])
    r, _ = a3.load_rates(S, selection_dir)
    return {VQC: r[VQC], MATCHED: r[MATCHED]}


def want(arm, bn, rate, S):
    """arm at its rate, in this setting, bn exactly ('pca' or 'pca_scaled'), a confirmatory seed, no option."""
    seeds = set(a3.confirmatory_seeds())

    def f(k):
        if k["arm"] != arm or not a33.is_rate(k, "lrh", rate) or int(k["seed"]) not in seeds:
            return False
        if str(k.get("aug")) != "0" or str(k.get("bn")) != bn or not a3.setting_keys_ok(k, S):
            return False
        if arm.startswith("quantum") and not a33.is_rate(k, "lrq", rate):
            return False
        return not any(x in k for x in a3.OTHER_KEYS)
    return f


def gname(S, short):
    return f"a39_{S['name'].lower()}_{short}"


def make_groups(S, rates, unclipped):
    import config
    ns39 = a33.view(config.A39_NS, unclipped)
    own = a33.view(S["runs"], unclipped) if S["runs"] else ns39

    def side(ns, arm, bn):
        w = want(arm, bn, rates[arm], S)
        return lambda n: (ns, w)

    spec = [("scaled", (ns39, VQC, "pca_scaled"), (ns39, MATCHED, "pca_scaled"),
             "VQC - matched, frozen PCA scaled to spread 1")]
    if S["name"] == "main":
        spec.append(("unscaled", (ns39, VQC, "pca"), (ns39, MATCHED, "pca"),
                     "VQC - matched, frozen PCA unscaled (the study's control, CPU)"))
    spec += [("vqc_scaling", (ns39, VQC, "pca_scaled"), (own, VQC, "pca"), "VQC: scaled - unscaled PCA"),
             ("mat_scaling", (ns39, MATCHED, "pca_scaled"), (own, MATCHED, "pca"), "matched: scaled - unscaled PCA")]
    out = {}
    for short, a, b, label in spec:
        out[gname(S, short)] = (config.A39_NS,
                                lambda c, e, x=side(*a), y=side(*b): a33.pair_by_n(c, x, y),
                                "diff", True, SEEDS, f"{S['name']}: {label}")
    return out


def evaluate(rows, S):
    pooled = {(r["analysis"], r["row"]): r for r in rows if "subset" not in r}
    out = {}
    r = pooled.get((gname(S, "scaled"), "n=5"))
    if r:
        out["S-P1"] = {"text": "scaled PCA: VQC - matched at n = 5 not positive (lower bound <= 0)",
                       "rows": [r], "holds": bool(r["ci_lo"] <= 0)}
    r = pooled.get((gname(S, "vqc_scaling"), "n=5"))
    if r and S["name"] == "main":
        out["S-P2"] = {"text": "(descriptive) VQC: scaled - unscaled at n = 5, positive point estimate",
                       "rows": [r], "holds": bool(r["estimate"] > 0), "descriptive": True}
    return out


def wording(S, ev):
    p1 = ev.get("S-P1")
    if not p1:
        return []
    if p1["holds"]:
        return [f"{S['name']}: with the frozen projection at a usable scale the gain is still absent - input "
                "scale does not explain the frozen-PCA result"]
    return [f"{S['name']}: S-P1 FAILS - the frozen-PCA result was, at least in part, a scale effect: a fixed "
            "projection at a usable scale also gives the gain"
            + (" (main setting: reported in the abstract)" if S["name"] == "main" else "")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=["main", "E6", "E1", "E2", "E5"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--B", type=int, default=ft.B_DEFAULT)
    ap.add_argument("--unclipped", action="store_true")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--reuse-from", default=None)
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--selection-dir", default=None)
    args = ap.parse_args()
    ctx = ft.Ctx()
    root = ctx.config.ARTIFACT_ROOT
    S = setting(args.setting)
    rates = rates_of(S, args.selection_dir or os.path.join(root, "selections"))
    suffix = "_unclipped" if args.unclipped else ""
    groups = make_groups(S, rates, args.unclipped)
    ex.GROUPS.update(groups)
    rec = make_groups(S, rates, False) if args.unclipped else None
    print(f"AMENDMENT 39 {S['name']}{' WITHOUT CLIPPING' if args.unclipped else ''} | workers={args.workers} "
          f"| B={args.B} | sha={ctx.config.git_sha()[:8]} | rates "
          + ", ".join(f"{a} {float(v):.0e}" for a, v in sorted(rates.items())), flush=True)
    if args.B != ft.B_DEFAULT:
        print(f"!!! B={args.B}: TESTING ONLY - do not quote these numbers !!!")
    cache = args.cache_dir or os.path.join(root, f"a39_cache_{S['name']}{suffix}")
    results, rows = {}, []
    for g in groups:
        if args.unclipped and args.reuse_from and not args.recompute:
            r = a33.run_group_reusing(ctx, g, rec[g][1], args.B, args.workers, cache, args.reuse_from)
        else:
            r = ex.run_group(ctx, g, args.B, args.workers, cache, args.recompute)
        if r:
            a3.check_seeds(r, g)
            results[g] = r
            rows += ex.summarise(g, r, args.B)
            rows += a33.sensitivities(g, r, args.B)
    ev = evaluate(rows, S)
    print("\n" + "=" * 78 + f"\nAMENDMENT 39, {S['name']}: PREDICTIONS (exploratory)\n" + "=" * 78)
    for key in sorted(ev):
        e = ev[key]
        print(f"{key}  {e['text']}: " + "; ".join(f"{r['row']} {a33._show(r)}" for r in e["rows"])
              + f" -> {'HOLDS' if e['holds'] else 'FAILS'}")
    for line in wording(S, ev):
        print("WORDING: " + line)
    missing = [g for g in groups if g not in results]
    if missing:
        print(f"\nNOT COMPUTED (incomplete data): {missing}")
    if args.unclipped:
        a33.side_by_side(rows, os.path.join(root, f"amendment39_{S['name']}.json"))
    out = os.path.join(root, f"amendment39_{S['name']}{suffix}.json")
    with open(out, "w") as f:
        json.dump({"setting": S, "rates": rates, "rows": rows, "evaluation": ev, "not_computed": missing,
                   "B": args.B, "git_sha": ctx.config.git_sha()}, f, indent=1,
                  default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
    print(f"\nWritten: {out}")


if __name__ == "__main__":
    main()
