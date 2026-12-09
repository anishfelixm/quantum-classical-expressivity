"""
AMENDMENT 33, R2 AND R3 (9 December 2026): EACH HEAD WITH ITS OWN TUNED
REGULARISATION.

THE QUESTION
------------
The VQC head beats the parameter-matched head at n = 5 (H-P1, +0.0142). The
manuscript calls this "consistent with regularisation by a small head trained
with its projection" and says it is not established. In the main study every
arm got the SAME regularisation - weight decay 1e-4, never tuned - so the
classical heads were never given the regularisation the circuit might get for
free. Identical weight decay is not identical regularisation: it acts on
periodic rotation angles differently from linear weights.

This script gives every head the SAME menu of regularisers and lets each pick
its own best setting, independently, on the tuning seeds. If the VQC's lead is
regularisation, a well-regularised matched head should close it.

THE MENU (Amendment 33, section 3; fixed before any run)
---------------------------------------------------------
    default   weight decay 1e-4, no dropout              the study's setting
    wd0       weight decay 0
    wd3       weight decay 1e-3
    wd2       weight decay 1e-2
    wd1       weight decay 1e-1
    do1       dropout 0.10 on the 256 features, weight decay 1e-4
    do2       dropout 0.25
    do5       dropout 0.50
  sine-cosine head only (R3):
    fp4 .. fp1  frequency-weighted penalty 1e-4, 1e-3, 1e-2, 1e-1

Weight decay is Adam's coupled L2, exactly as in the main study, so only the
strength changes, not the optimiser. Dropout sits BEFORE the projection, on the
backbone features, so it is the same operation for every head (on the four
latent coordinates it would be destructive and head-specific). Its masks come
from their own seeded generator, so batch order and initial weights equal the
default run of the same seed.

EDGE RULE (Amendment 3a, carried into Amendment 33). If an arm selects the edge
of a family - wd1, do5 or fp1 - the family is extended by ONE point in that
direction (weight decay 1.0, dropout 0.70, penalty 1.0) with the same seeds,
and selection is repeated over the enlarged menu. No further extension.

THE RULE, AND WHY EACH PIECE IS THERE
-------------------------------------
- Arms: quantum_vqc, matched_param_fullrank, fourier_rff, each at its tuned
  learning rate (1e-2 for all three; Amendment 3a). The rate is not re-tuned
  with the regulariser; that interaction is a stated limitation.
- Tuning seeds 90001-90005, disjoint from the confirmatory seeds. No test
  metric is read: selection uses each run's best validation AUC only.
- PER n. Regularisation needs differ with data size, so each arm picks one
  setting per n, by mean validation AUC over 4 datasets x 5 seeds (20 runs).
  This differs from the learning-rate rule (pooled over n) and is stated as
  such. At n = 5 the choice may be noisy; it cannot be optimistic about test.
- Ties go to the study's default, then to the earlier setting in the menu.
- A cell is selected only when all 20 of its runs exist.

PREDICTIONS (written before any run; Amendment 33)
---------------------------------------------------
Regularisation account:
  R2-P1  the regularised matched head closes the gap at n = 5: it gains at least
         +0.0071 (half of +0.0142) with an interval above zero, and VQC at
         default - matched at its best is at most +0.005;
  R2-P2  VQC at its best - matched at its best at n = 5 is at most +0.005;
  R2-P3  the VQC gains less from tuning than the matched head does.
  R3-P1  the regularised sine-cosine model gains at n = 5 (interval above zero)
         and is at least level with the VQC at default.
Feature-map account: R2-P1 fails (regularising a GELU head cannot supply
periodic features). The analyses run in scripts/analyse_amendment33.py, not
here: this script only tunes, selects and runs.

NAMESPACES
----------
    40_reg_tuning   the tuning runs (validation only; no predictions stored)
    41_reg_main     the 40-seed runs at each selected non-default setting
    40_reg_quick    --quick (never analysed)
Where an arm selects `default` at some n, its existing CPU runs are its runs
there (31_entangling_range, 32_squash, 39_fourier_cpu).

USAGE
    python src/18_regularisation_selection.py --quick
    python src/18_regularisation_selection.py --arms quantum_vqc --seeds 90001 90002
    python src/18_regularisation_selection.py --summary-only      # writes reg_selection.json
    python src/18_regularisation_selection.py --extend            # edge points, if asked for
    python src/18_regularisation_selection.py --main --arms matched_param_fullrank \
        --seeds 42 123
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config                                                    # noqa: E402
import shards                                                    # noqa: E402

EXPERIMENT_TUNE = "40_reg_tuning"
EXPERIMENT_MAIN = "41_reg_main"
EXPERIMENT_QUICK = "40_reg_quick"
SELECTION_FILE = os.path.join(config.ARTIFACT_ROOT, "reg_selection.json")

# Tuned learning rates of the three arms (Amendment 3a; docs/RESULTS.md 8.3).
RATES = {"quantum_vqc": 1e-2, "matched_param_fullrank": 1e-2, "fourier_rff": 1e-2}
ARMS = list(RATES)
REGIMES = [5, 10, 20, 50, 100]
TUNING_SEEDS = [90001, 90002, 90003, 90004, 90005]     # == 09_lr_selection.TUNING_SEEDS
DIM = 4

# name -> keyword arguments of 01.run_cell. Order is the tie-break order.
MENU = {
    "default": {},
    "wd0": {"weight_decay": 0.0},
    "wd3": {"weight_decay": 1e-3},
    "wd2": {"weight_decay": 1e-2},
    "wd1": {"weight_decay": 1e-1},
    "do1": {"input_dropout": 0.10},
    "do2": {"input_dropout": 0.25},
    "do5": {"input_dropout": 0.50},
}
FOURIER_MENU = {
    "fp4": {"freq_penalty": 1e-4},
    "fp3": {"freq_penalty": 1e-3},
    "fp2": {"freq_penalty": 1e-2},
    "fp1": {"freq_penalty": 1e-1},
}
# Edge setting -> (its one-point extension). Applied only with --extend.
EDGES = {
    "wd1": ("wdX", {"weight_decay": 1.0}),
    "do5": ("doX", {"input_dropout": 0.70}),
    "fp1": ("fpX", {"freq_penalty": 1.0}),
}

_overlap = set(TUNING_SEEDS) & set(config.CONFIRMATORY_SEEDS)
if _overlap:
    raise RuntimeError(f"tuning seeds overlap confirmatory seeds {sorted(_overlap)}")


def _load_01():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "01_frozen_backbone_ablation.py")
    spec = importlib.util.spec_from_file_location("exp01", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def menu_for(arm, extended=()):
    """The settings an arm may choose: the common menu, plus the penalty for
    the sine-cosine head, plus any edge extension already asked for."""
    m = dict(MENU)
    if arm == "fourier_rff":
        m.update(FOURIER_MENU)
    for edge in extended:
        name, kw = EDGES[edge]
        if edge in m:
            m[name] = kw
    return m


def key_signature(kw):
    """The shard-key fields a setting produces, formatted exactly as 01's
    _shard_keys formats them, so records can be matched to settings."""
    sig = {}
    if "weight_decay" in kw:
        sig["wd"] = f"{float(kw['weight_decay']):.0e}"
    if "input_dropout" in kw:
        sig["dropout"] = f"{float(kw['input_dropout']):.2f}"
    if "freq_penalty" in kw:
        sig["fpen"] = f"{float(kw['freq_penalty']):.0e}"
    return tuple(sorted(sig.items()))


def setting_of(keys, menu):
    sig = tuple(sorted((k, str(keys[k])) for k in ("wd", "dropout", "fpen") if k in keys))
    for name, kw in menu.items():
        if key_signature(kw) == sig:
            return name
    return None


# ------------------------------------------------------------------ selection
def select(experiment=EXPERIMENT_TUNE, datasets=None, seeds=None, write=True):
    """
    Per arm and n: the menu setting with the highest mean best-validation AUC
    over datasets x seeds. Only complete cells count. Returns the JSON payload.
    """
    datasets = datasets or config.DATASETS
    seeds = seeds or TUNING_SEEDS
    rows = shards.load_all(experiment)
    extended = sorted({e for e in EDGES
                       for r in rows
                       if setting_of(r["keys"], menu_for(r["keys"]["arm"], EDGES))
                       == EDGES[e][0]})
    vals = {}
    for r in rows:
        k = r["keys"]
        if k["arm"] not in ARMS or int(k["dim"]) != DIM:
            continue
        if k["dataset"] not in datasets or int(k["seed"]) not in seeds:
            continue
        name = setting_of(k, menu_for(k["arm"], extended))
        if name is None:
            continue
        v = (r.get("metrics") or {}).get("best_val_auc")
        if v is not None:
            vals.setdefault((k["arm"], int(k["regime"]), name), []).append(float(v))

    need = len(datasets) * len(seeds)
    table, selected, incomplete, edges = {}, {}, [], []
    for arm in ARMS:
        menu = menu_for(arm, extended)
        for n in REGIMES:
            row = {}
            for name in menu:
                v = vals.get((arm, n, name), [])
                if len(v) == need:
                    row[name] = float(np.mean(v))
                elif v:
                    incomplete.append(f"{arm} n={n} {name}: {len(v)}/{need}")
            table.setdefault(arm, {})[str(n)] = row
            if len(row) < len(menu):
                continue                               # not every setting complete
            best = max(row.values())
            # tie-break: default first, then menu order
            choice = next(name for name in menu if row[name] == best)
            selected.setdefault(arm, {})[str(n)] = choice
            if choice in EDGES and EDGES[choice][0] not in menu:
                edges.append(f"{arm} n={n}: {choice}")

    payload = {
        "selected": selected, "table": table, "menu": MENU,
        "fourier_menu": FOURIER_MENU, "extended": extended,
        "edge_extension_needed": edges, "incomplete": incomplete,
        "rates": RATES, "tuning_seeds": seeds, "datasets": datasets,
        "criterion": "mean best validation AUC over datasets x tuning seeds, per arm and n",
        "experiment": experiment, "git_sha": config.git_sha(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    _print(payload)
    if write and selected:
        with open(SELECTION_FILE, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"\nWritten to {SELECTION_FILE}")
    return payload


def _print(pl):
    print("\n=== Validation AUC by regularisation setting (mean over 4 datasets x 5 tuning seeds) ===")
    print("Selection on VALIDATION only, per arm and n. Every setting is shown, not just the winner.")
    for arm in ARMS:
        names = list(menu_for(arm, pl["extended"]))
        print(f"\n{arm}  (lr {RATES[arm]:.0e})")
        print(f"  {'n':>4s} " + " ".join(f"{nm:>8s}" for nm in names) + "   chosen")
        for n in REGIMES:
            row = pl["table"].get(arm, {}).get(str(n), {})
            cells = [f"{row[nm]:8.4f}" if nm in row else "       -" for nm in names]
            ch = pl["selected"].get(arm, {}).get(str(n), "-")
            print(f"  {n:>4d} " + " ".join(cells) + f"   {ch}")
    if pl["incomplete"]:
        print(f"\nINCOMPLETE cells ({len(pl['incomplete'])}); not selected until complete:")
        for line in pl["incomplete"][:20]:
            print("  " + line)
    if pl["edge_extension_needed"]:
        print("\nEDGE: these selections sit on the edge of their family. Run --extend")
        print("(one more point in that direction, same seeds), then --summary-only again:")
        for line in pl["edge_extension_needed"]:
            print("  " + line)
    else:
        print("\nNo selection needs an edge extension.")


# ------------------------------------------------------------------ running
def run_tuning(mod01, arms, datasets, regimes, seeds, experiment, names=None,
               extended=(), force=False):
    plan = []
    for ds in datasets:
        for n in regimes:
            for seed in seeds:
                for arm in arms:
                    for name, kw in menu_for(arm, extended).items():
                        if names and name not in names:
                            continue
                        plan.append((ds, n, seed, arm, name, kw))
    print(f"Regularisation tuning | {len(plan)} runs | ns={experiment} | "
          f"device={config.DEVICE} | sha={config.git_sha()[:8]}")
    t0, done = time.time(), 0
    for ds, n, seed, arm, name, kw in plan:
        done += 1
        m = mod01.run_cell(ds, str(n), DIM, seed, arm,
                           lr_head=RATES[arm], lr_quantum=RATES[arm],
                           experiment=experiment, save_predictions=False,
                           train_history=True, force=force, **kw)
        if m is None:
            continue
        eta = (time.time() - t0) / done * (len(plan) - done) / 3600
        print(f"[{done}/{len(plan)}] {ds} n={n} s={seed} {arm:24s} {name:8s} "
              f"val_auc={m.get('best_val_auc', float('nan')):.4f} ETA {eta:.1f}h", flush=True)


def run_main(mod01, arms, seeds, datasets, force=False):
    if not os.path.exists(SELECTION_FILE):
        raise SystemExit(f"{SELECTION_FILE} not found: run --summary-only after tuning first")
    sel = json.load(open(SELECTION_FILE))
    if sel.get("edge_extension_needed"):
        raise SystemExit("the selection asks for an edge extension: run --extend and "
                         "--summary-only first")
    plan = []
    for arm in arms:
        menu = menu_for(arm, sel.get("extended", ()))
        for n in REGIMES:
            name = sel["selected"].get(arm, {}).get(str(n))
            if name is None:
                raise SystemExit(f"no selection for {arm} n={n}")
            if name == "default":
                continue                      # its existing CPU runs are its runs
            for ds in datasets:
                for seed in seeds:
                    plan.append((ds, n, seed, arm, name, menu[name]))
    print(f"Regularisation main runs | {len(plan)} runs | ns={EXPERIMENT_MAIN} | "
          f"sha={config.git_sha()[:8]}")
    t0, done = time.time(), 0
    for ds, n, seed, arm, name, kw in plan:
        done += 1
        m = mod01.run_cell(ds, str(n), DIM, seed, arm,
                           lr_head=RATES[arm], lr_quantum=RATES[arm],
                           experiment=EXPERIMENT_MAIN, save_predictions=True,
                           train_history=True, force=force, **kw)
        if m is None:
            continue
        eta = (time.time() - t0) / done * (len(plan) - done) / 3600
        print(f"[{done}/{len(plan)}] {ds} n={n} s={seed} {arm:24s} {name:8s} "
              f"auc={m['auc']:.4f} ETA {eta:.1f}h", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    p.add_argument("--datasets", nargs="+", default=config.DATASETS)
    p.add_argument("--regimes", nargs="+", type=int, default=REGIMES)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--settings", nargs="+", default=None,
                   help="run only these menu settings (for splitting sessions)")
    p.add_argument("--extend", action="store_true",
                   help="run the one-point edge extension for every family asked for")
    p.add_argument("--main", action="store_true",
                   help="the 40-seed runs at each selected non-default setting")
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--quick", action="store_true",
                   help="BreastMNIST, n=5, 2 seeds, 3 settings; namespace 40_reg_quick")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    if args.summary_only:
        select()
        return

    mod01 = _load_01()

    if args.quick:
        run_tuning(mod01, args.arms, ["breastmnist"], [5], TUNING_SEEDS[:2],
                   EXPERIMENT_QUICK, names=["default", "wd2", "do2", "fp2"],
                   force=True)
        print("\nquick: done (40_reg_quick is never analysed)")
        return

    if args.main:
        run_main(mod01, args.arms, args.seeds or config.CONFIRMATORY_SEEDS,
                 args.datasets, force=args.force)
        return

    seeds = args.seeds or TUNING_SEEDS
    bad = set(seeds) - set(TUNING_SEEDS)
    if bad:
        p.error(f"tuning uses the tuning seeds only; {sorted(bad)} are not among them")

    if args.extend:
        sel = select(write=False)
        asked = sorted({line.split(": ")[1] for line in sel["edge_extension_needed"]})
        if not asked:
            print("no edge extension is needed")
            return
        names = [EDGES[e][0] for e in asked]
        print(f"extending: {asked} -> {names}")
        run_tuning(mod01, args.arms, args.datasets, args.regimes, seeds,
                   EXPERIMENT_TUNE, names=names, extended=asked, force=args.force)
        return

    run_tuning(mod01, args.arms, args.datasets, args.regimes, seeds,
               EXPERIMENT_TUNE, names=args.settings, force=args.force)


if __name__ == "__main__":
    main()
