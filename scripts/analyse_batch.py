"""
AMENDMENTS 43-49: THE AUC CONTRASTS AND THE SELECTION VERDICTS. Exploratory, every part. No training.

    python scripts/analyse_batch.py --family a43  --setting E5 --selection-dir <drive>/selections --cache-dir <...>
    python scripts/analyse_batch.py --family a43  --setting E5 ... --unclipped        (the same draws)
    families: a43 a44a a44b a44c a45 a46p1 a46p3 a47 a49a a49b

Written on 20 December 2026, after the plan text of Amendments 43-49 was committed and BEFORE any run or
analysis of them. Every prediction and reading below is the plan's; the sign of each is asserted in
tests/test_batch43_49_analysis.py (the lesson of the record of 18 December 2026 on Amendment 41).

THE ENGINE
----------
The study's nested bootstrap (13_family_table: test images and seed positions resampled within a cell,
B = 2000, per-cell generator seeded from the group and the cell), with two statistics:
    diff  [AUC(a) - AUC(b)]                                         one contrast
    dd    [AUC(a1) - AUC(b1), AUC(a0) - AUC(b0), the difference]   four sides on one draw (Amendment 42's)
A cell is one (dataset, n) with every side on the same 40 confirmatory seeds; a missing seed stops the
family. Pooled with equal weight over the four datasets at each n; BH over the n of one output (m = the
number of n); the pooled row without BloodMNIST and the per-dataset rows are printed beside. Cells are
cached by their content, so the pass without clipping (views X_) recomputes only the cells that differ,
with the same generator seeds: the same draws.

WHERE EACH SIDE COMES FROM (records of 16 and 18 December 2026)
-----------------------------------------------------------------
main, learned projection: the CPU runs of the study's main contrasts on the 10 October cache - VQC
    31_entangling_range (both rates 1e-2), matched 32_squash (with the squash), sine, no-CNOT and bounded
    matched 43_new_arms at the rates of 42_lr_new_arms. Amendment 43's per-n VQC: 55_rate_n5, the same cache.
main, frozen PCA: 53_pca_scaled (the gate bank; keys bb=resnet18_l3, img=28), rate 1e-2 for both arms.
E-settings: the setting's own namespace at its tuned rates (analyse_stage3), frozen PCA at the rate of its
    learned arm (Amendment 16(a)).
CLINICAL METRICS (--clinical; record of 20 December 2026, descriptive)
---------------------------------------------------------------------
Beside every AUC contrast of a family: sensitivity, specificity, balanced accuracy, macro F1, ECE and Brier,
with clinical_metrics.py's own definitions and nested bootstrap (B = 2000, percentile intervals, no p-value,
no BH, no prediction), as stage 3 reported them beside its contrasts (Amendment 38). The same cells as the
AUC rows; a four-side group gives its two inner contrasts. Recorded runs only, as in Amendment 38.

New arms: their batch namespaces at the rate selected for the setting (09_lr_selection.py --summary-only
    --only-bb --only-img --tag <setting>, written to selections/lr_selection_<namespace>_<setting>.json).
"""
import argparse
import hashlib
import importlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
ft = importlib.import_module("13_family_table")
fs = importlib.import_module("fast_stats")          # the same numbers, faster; every cell checks that (see there)

VQC, MATCHED, SINE, NOCNOT = "quantum_vqc", "matched_param_fullrank", "matched_sine", "quantum_vqc_nocnot"
BOUNDED, GAIN, SELEM, FOURIER = "matched_bounded", "quantum_vqc_gain", "sine_elementwise", "fourier_rff"
SETTINGS = ("main", "E6", "E1", "E2", "E5")
REGIMES = (5, 10, 20, 50, 100)
SEEDS = 40
LEAVE_OUT = "bloodmnist"
EQUIV = 0.01                      # Amendments 47 (P47-2) and 49 (P49-B1): the interval inside +-0.01
CP1_LEVEL = 3.5                   # Amendment 44 C-P1
NS31, NS32, NS43, NS53 = "31_entangling_range", "32_squash", "43_new_arms", "53_pca_scaled"
NS = {"a43": "55_rate_n5", "a45": "56_pca_common", "a44t": "57_pca_tune", "a44r": "58_pca_retuned",
      "a46t": "59_vqc_gain_tune", "a46": "60_vqc_gain", "a47t": "61_sine_elem_tune", "a47": "62_sine_elem",
      "a49t": "63_bounded_tune", "a49": "64_bounded", "a52": "68_pca_pern",
      "a53": "69_learned_pern",
      "a55at": "70_nohead_tune", "a55bt": "71_nohead_pca_tune", "a55ct": "72_unmixed_tune",   # Amendment 55
      "a55a": "73_nohead", "a55b": "74_nohead_pca", "a55c": "75_unmixed", "a55f": "76_nohead_fresh",
      "a55l": "77_logreg",
      "a57at": "78_start_tune", "a57a": "79_start", "a57pt": "80_start_pca_tune", "a57p": "81_start_pca",   # Amendment 57
      "a57et": "82_start_ext_tune", "a57e": "83_start_ext",
      "a59at": "84_like_start_tune", "a59a": "85_like_start", "a59et": "86_like_start_ext_tune",                    # Amendment 59
      "a59e": "87_like_start_ext", "a59r": "88_e5_same_rate", "a59f": "89_start_fresh",
      "a60f": "90_e1_fresh"}                                                    # Amendment 60
NOHEAD, UNMIXED, LOGREG = "linear", "quantum_vqc_unmixed", "logreg"
LOWRANK = "low_rank"              # Amendment 56: k = 2, the second head with exactly 24 parameters
NS44 = "44_fresh_seeds"           # Amendment 35 part A: VQC, matched and sine on the fresh seeds, rate 1e-2
MAIN_BANK = {"backbone": "resnet18_l3", "imgsize": 28}
MAIN_RATE = 1e-2                  # the study's rate: 31's VQC, and both arms of 53 in the main setting
LR42 = "lr_selection_42_lr_new_arms.json"
OTHER_KEYS = ("wd", "dropout", "fpen", "notanh", "rank", "L", "as")

# Amendment 43: each arm's best validation rate at n = 5 (Amendment 40 part D), where it differs from its
# pooled rate. Fixed by the plan's table; every other arm keeps its pooled runs.
A43_PERN = {("main", VQC): 3e-2, ("E1", VQC): 3e-2, ("E2", VQC): 1e-2,
            ("E5", VQC): 3e-3, ("E5", MATCHED): 3e-3, ("E6", MATCHED): 3e-3}
# RT-P1: the sign of R (VQC - matched, per-n minus pooled) predicted from part D's validation change.
RT_P1 = {"main": +1, "E6": -1, "E1": +1, "E2": +1, "E5": +1}
RT_P2 = {"sine_vs_matched": {"E6": -1, "E5": -1}, "vqc_vs_sine": {"main": +1, "E1": +1, "E2": +1, "E5": +1}}
# Amendment 46 H-P1: the direction in which scaling moved each setting's inputs (Amendment 37's spreads:
# ResNet-18 0.1-0.4, enlarged; DenseNet and ViT 2-6, shrunk). The matched head's input gain should move
# against it: log(gain_scaled / gain_unscaled) < 0 where enlarged, > 0 where shrunk.
SCALING_ENLARGES = {"main": True, "E1": True, "E6": False, "E2": False, "E5": False}


# ================================================================== settings, rates, predicates
def confirmatory_seeds():
    import config
    s = list(config.CONFIRMATORY_SEEDS)
    assert len(s) == SEEDS and len(set(s)) == SEEDS
    return s


def setting(name, cache=False):
    """Keys of a setting. main: the gate bank, or (cache=True) the 10 October cache (no bb, no img)."""
    import config
    if name == "main":
        if cache:
            return {"name": "main", "backbone": None, "imgsize": None, "runs": None, "tune": None}
        return dict(MAIN_BANK, name="main", runs=None, tune=None)
    return dict(config.STAGE3_SETTINGS[name], name=name)


def keys_in_setting(k, S):
    if S["backbone"] is None:
        if "bb" in k:
            return False
    elif str(k.get("bb")) != S["backbone"]:
        return False
    if S["imgsize"] is None:
        return "img" not in k
    return str(k.get("img")) == str(S["imgsize"])


def rate_ok(k, key, rate):
    return key in k and f"{float(k[key]):.0e}" == f"{float(rate):.0e}"


def fresh_seeds():
    import config
    s = list(config.FRESH_SEEDS)
    assert len(s) == SEEDS and len(set(s)) == SEEDS and not set(s) & set(config.CONFIRMATORY_SEEDS)
    return s


def want(arm, rate, S, bn=None, seeds=None):
    """One side: the arm at its rate (both rates for a circuit), in setting S, projection bn exactly (None =
    learned, key absent), a confirmatory seed (or one of `seeds`: Amendment 55's fresh seeds), no other option
    set. The predicate carries its seeds and its projection width for load_cells and pick."""
    seedset = tuple(sorted(seeds or confirmatory_seeds()))
    seeds = set(seedset)

    def f(k):
        if k["arm"] != arm or int(k["seed"]) not in seeds or not rate_ok(k, "lrh", rate):
            return False
        if arm.startswith("quantum") and not rate_ok(k, "lrq", rate):
            return False
        if (str(k.get("bn")) != bn) if bn else ("bn" in k):
            return False
        if not keys_in_setting(k, S) or str(k.get("aug", "0")) != "0":
            return False
        return not any(x in k for x in OTHER_KEYS)
    f.seeds = seedset
    return f


def main_legacy(arm, lr42=None):
    """The main setting's learned-projection runs on the 10 October cache: analyse_amendment33.Sides.default
    and .new, unchanged (the predicates of every reported main-setting contrast)."""
    def no_reg(k):
        return not any(x in k for x in ("wd", "dropout", "fpen"))

    def no_bank(k):
        return "bb" not in k and "img" not in k
    if arm == VQC:
        return NS31, lambda k: (k["arm"] == VQC and rate_ok(k, "lrh", MAIN_RATE) and rate_ok(k, "lrq", MAIN_RATE)
                                and no_reg(k) and no_bank(k))
    if arm == MATCHED:
        return NS32, lambda k: k["arm"] == MATCHED and str(k.get("notanh")) == "0" and no_reg(k) and no_bank(k)
    rate = lr42[arm]
    return NS43, lambda k: (k["arm"] == arm and rate_ok(k, "lrh", rate) and no_bank(k)
                            and not any(x in k for x in ("wd", "dropout", "fpen", "notanh")))


def read_json(path, what):
    if not os.path.exists(path):
        raise SystemExit(f"{what} missing: {path}")
    with open(path) as f:
        return json.load(f)


class Rates:
    """Every rate a side needs, read from the selection files on Drive (never typed in here)."""

    def __init__(self, seldir, root):
        self.seldir, self.root = seldir, root
        self._lr42 = None

    def lr42(self):
        if self._lr42 is None:
            p = os.path.join(self.root, LR42)
            if not os.path.exists(p):
                p = os.path.join(self.seldir, LR42)
            self._lr42 = {a: float(v) for a, v in read_json(p, "42_lr_new_arms selection")["selected"].items()}
        return self._lr42

    def stage3(self, S):
        sel = read_json(os.path.join(self.seldir, f"{S['tune']}.json"), f"{S['name']} selection")
        return {a: float(v) for a, v in sel["selected"].items()}

    def learned(self, name, arm):
        """The rate of an arm's learned-projection runs in setting `name` (stage 3, or the main legacy runs)."""
        if name == "main":
            return MAIN_RATE if arm in (VQC, MATCHED) else self.lr42()[arm]
        return self.stage3(setting(name))[arm]

    def pca(self, name, arm):
        """Amendment 39's rate for a frozen-PCA arm: main 1e-2; an E-setting, its learned arm's tuned rate."""
        return MAIN_RATE if name == "main" else self.stage3(setting(name))[arm]

    def batch(self, tune_ns, name, label):
        sel = read_json(os.path.join(self.seldir, f"lr_selection_{tune_ns}_{name}.json"),
                        f"{tune_ns} selection for {name}")
        if label not in sel["selected"]:
            raise SystemExit(f"{tune_ns} {name}: no rate for {label}")
        return float(sel["selected"][label])


def view(ns, unclipped):
    return "X_" + ns if unclipped else ns


# ================================================================== the engine
_SHARDS = {}


def records(ctx, ns):
    if ns not in _SHARDS:
        _SHARDS[ns] = ctx.shards.load_all(ns)
        if not _SHARDS[ns]:
            raise SystemExit(f"{ns}: no records in {ctx.config.SHARD_DIR}")
    return _SHARDS[ns]


def pick(ctx, ns, pred, n):
    out = {}
    for r in records(ctx, ns):
        k = r["keys"]
        if str(k["regime"]) != str(n) or int(k["dim"]) != getattr(pred, "dim", 4) or not pred(k):
            continue
        d = out.setdefault(k["dataset"], {})
        s = int(k["seed"])
        if s in d:
            raise RuntimeError(f"{ns}: two runs for {k['dataset']} n={n} seed {s} under one selection")
        d[s] = r
    return out


def load_cells(ctx, sides, regimes, label):
    """sides: tag -> (namespace, predicate). One cell per (dataset, n), every tag on the same 40 seeds: the
    confirmatory seeds, or the set every predicate of the group carries (Amendment 55's fresh seeds)."""
    sets = {tuple(getattr(pred, "seeds", None) or sorted(confirmatory_seeds())) for _, pred in sides.values()}
    if len(sets) != 1:
        raise SystemExit(f"{label}: the sides are on different seed sets")
    seeds = list(sets.pop())
    cells = []
    for n in regimes:
        picked = {t: pick(ctx, ns, pred, n) for t, (ns, pred) in sides.items()}
        dsets = sorted(set.union(*[set(p) for p in picked.values()]))
        for ds in dsets:
            have = {t: sorted(picked[t].get(ds, {})) for t in sides}
            bad = {t: len(v) for t, v in have.items() if v != seeds}
            if bad:
                raise SystemExit(f"{label}: {ds} n={n}: not every side holds its 40 seeds {bad}")
            arms, y = {}, None
            for t, (ns, _) in sides.items():
                P, yt = ft._stack(ctx, ns, picked[t][ds], seeds)
                if P is None:
                    raise SystemExit(f"{label}: {ns} has no predictions at {ds} n={n}")
                if y is None:
                    y = yt
                elif not np.array_equal(y, yt):
                    raise RuntimeError(f"{label}: test labels differ between the sides at {ds} n={n}")
                arms[t] = P
            cells.append(ft._cell(ds, n, seeds, y, arms))
    per_n = {}
    for c in cells:
        per_n.setdefault(int(c["regime"]), set()).add(c["dataset"])
    if sorted(per_n) != sorted(regimes) or any(len(v) != 4 for v in per_n.values()):
        raise SystemExit(f"{label}: need the four datasets at every n of {regimes}, found "
                         + str({n: sorted(v) for n, v in per_n.items()}))
    return cells


def aucs(cell, idx, ss):
    """tag -> AUC per drawn seed, by the original routine."""
    y = cell["y"][idx]
    return {t: ft.auc_batch(y, a[ss][:, idx]) for t, a in cell["arms"].items()}


# Each statistic is a function of the arms' AUCs, so that the same function serves the original and the fast routine.
def comb_diff(A):
    return np.array([ft._nanmean(A["a"] - A["b"])])


def comb_dd(A):
    d1, d0 = A["a1"] - A["b1"], A["a0"] - A["b0"]
    return np.array([ft._nanmean(d1), ft._nanmean(d0), ft._nanmean(d1 - d0)])


def stat_diff(cell, idx, ss):
    return comb_diff(aucs(cell, idx, ss))


def stat_dd(cell, idx, ss):
    return comb_dd(aucs(cell, idx, ss))


STATS = {"diff": (stat_diff, ("delta",)), "dd": (stat_dd, ("delta_1", "delta_0", "D"))}
COMB = {"diff": comb_diff, "dd": comb_dd}


def cell_job(job):
    cell, stat, B, seed = job
    f = STATS[stat][0]
    N, S = len(cell["y"]), cell["n_seeds"]
    obs = f(cell, np.arange(N), np.arange(S))
    reps = np.full((B, obs.size), np.nan)
    rng = np.random.default_rng(seed)
    fast, comb = fs.prepare_auc(cell) if stat in COMB else None, COMB.get(stat)

    def quick(idx, ss):
        return comb({t: q.draw(idx, ss) for t, q in fast.items()})

    if fast and not fs.same(quick(np.arange(N), np.arange(S)), obs):
        raise RuntimeError(f"{cell['dataset']} n={cell['regime']}: the fast AUC differs from the original - send this")
    checked = 0
    for b in range(B):
        idx = rng.integers(0, N, N)
        if np.unique(cell["y"][idx]).size < 2:
            continue
        ss = rng.integers(0, S, S)
        reps[b] = quick(idx, ss) if fast else f(cell, idx, ss)
        if fast and checked < fs.N_CHECK:
            checked += 1
            if not fs.same(reps[b], f(cell, idx, ss)):
                raise RuntimeError(f"{cell['dataset']} n={cell['regime']}, draw {b}: the fast AUC differs from the "
                                   f"original - send this")
    return obs, reps


def cell_hash(cell, stat, B, seed):
    h = hashlib.sha1(json.dumps([stat, B, seed, cell["dataset"], cell["regime"], list(map(int, cell["seeds"])),
                                 sorted(cell["arms"])]).encode())
    h.update(np.ascontiguousarray(cell["y"]).tobytes())
    for t in sorted(cell["arms"]):
        h.update(np.ascontiguousarray(cell["arms"][t]).tobytes())
    return h.hexdigest()


def compute(name, cells, stat, B, workers, cache_dir):
    """(obs, reps) per cell. Each cell's result is cached under its content: a cell identical in the pass
    without clipping is read, not recomputed; a different one is drawn with the same generator seed."""
    os.makedirs(cache_dir, exist_ok=True)
    seeds = [ft.cell_seed(name, c) for c in cells]
    paths = [os.path.join(cache_dir, f"{cell_hash(c, stat, B, s)}.npz") for c, s in zip(cells, seeds)]
    todo = [i for i, p in enumerate(paths) if not os.path.exists(p)]
    t0 = time.time()
    jobs = [(cells[i], stat, B, seeds[i]) for i in todo]
    if jobs:
        if workers > 1:
            fs.warm()
            with ProcessPoolExecutor(min(workers, len(jobs))) as ex:
                res = list(ex.map(cell_job, jobs))
        else:
            res = [cell_job(j) for j in jobs]
        for i, (o, r) in zip(todo, res):
            np.savez(paths[i], obs=o, reps=r)
    obs, reps = [], []
    for p in paths:
        z = np.load(p)
        obs.append(z["obs"])
        reps.append(z["reps"])
    print(f"  {name:34s} computed {len(todo)} of {len(cells)} cells, {len(cells) - len(todo)} read from the "
          f"cache, in {time.time() - t0:.0f}s", flush=True)
    return obs, reps


def summarise(name, label, cells, obs, reps, stat, B):
    """Pooled rows per n and output (equal weight per dataset), BH over the n of each output, the pooled row
    without BloodMNIST, and per-dataset rows (descriptive)."""
    outs = STATS[stat][1]
    ns = sorted({int(c["regime"]) for c in cells})
    rows = []
    print(f"\n--- {name}: {label}")
    for j, out in enumerate(outs):
        for subset, keep in (("all", lambda c: True), (f"without_{LEAVE_OUT}", lambda c: c["dataset"] != LEAVE_OUT)):
            got = []
            for n in ns:
                ix = [i for i, c in enumerate(cells) if int(c["regime"]) == n and keep(c)]
                o = ft._nanmean(np.stack([obs[i] for i in ix]), 0)
                r = ft._nanmean(np.stack([reps[i] for i in ix]), 0)
                st = ft.ci_p(o[j], r[:, j], B)
                if st:
                    got.append((n, st))
            adj = ft.benjamini_hochberg([st["p"] for _, st in got], len(ns))
            for (n, st), a in zip(got, adj):
                rows.append({"analysis": name, "output": out, "row": f"n={n}", "subset": subset, **st,
                             "p_adj_within": float(a)})
                if subset == "all":
                    flag = "CI excludes 0" if st["ci_lo"] > 0 or st["ci_hi"] < 0 else ""
                    print(f"    {out:8s} n={n:<4d} {st['estimate']:+.4f} [{st['ci_lo']:+.4f},{st['ci_hi']:+.4f}]"
                          f"  p {st['p']:.4f}  p_adj {a:.4f}  {flag}")
                else:
                    print(f"      without {LEAVE_OUT}: {out:8s} n={n:<4d} {st['estimate']:+.4f} "
                          f"[{st['ci_lo']:+.4f},{st['ci_hi']:+.4f}] p_adj {a:.4f}")
        for n in ns:
            parts = []
            for i, c in enumerate(cells):
                if int(c["regime"]) != n:
                    continue
                st = ft.ci_p(obs[i][j], reps[i][:, j], B)
                if st:
                    parts.append(f"{c['dataset'][:-5]} {st['estimate']:+.4f}")
                    rows.append({"analysis": name, "output": out, "row": f"n={n}", "subset": c["dataset"],
                                 "descriptive": True, **st})
            print(f"      per dataset ({out}, descriptive) n={n:<4d} " + "  ".join(parts))
    return rows


def run_family_groups(ctx, groups, args):
    """groups: name -> (label, stat, sides, regimes). Returns every row."""
    rows = []
    for name, (label, stat, sides, regimes) in groups.items():
        cells = load_cells(ctx, sides, regimes, name)
        obs, reps = compute(name, cells, stat, args.B, args.workers, args.cache_dir)
        rows += summarise(name, label, cells, obs, reps, stat, args.B)
    return rows


def get(rows, analysis, output, n=5, subset="all"):
    for r in rows:
        if (r["analysis"], r["output"], r["row"], r["subset"]) == (analysis, output, f"n={n}", subset):
            return r
    return None


def show(r):
    return f"{r['estimate']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]" if r else "not computed"


def excludes0(r):
    return bool(r and (r["ci_lo"] > 0 or r["ci_hi"] < 0))


def inside(r, m):
    return bool(r and -m <= r["ci_lo"] and r["ci_hi"] <= m)


# ================================================================== Amendment 58: when a change is a finding
def change_reading(d1, d0, D):
    """Two versions of one contrast (delta_1, delta_0) and their difference on the same draws (D). The first rule
    (Amendment 43) compared the two verdicts only: two verdicts can differ by noise when nothing changed. A change
    is now called one only if D's interval excludes 0."""
    same = bool(np.sign(d1["estimate"]) == np.sign(d0["estimate"]) and excludes0(d1) == excludes0(d0))
    if excludes0(D):
        return "same verdict, different size" if same else "depends"
    return "no change shown" if same else "not resolved"


CHANGE_TEXT = {"depends": "the result depends on {x}: the change is shown and the verdict changes",
               "same verdict, different size": "same verdict; its size changes with {x}",
               "no change shown": "same verdict; no effect of {x} is shown",
               "not resolved": "not resolved: the verdict changes, but no effect of {x} is shown"}


def change_text(d1, d0, D, x):
    return CHANGE_TEXT[change_reading(d1, d0, D)].format(x=x)


# ================================================================== Amendment 43
def a43_groups(name, rates, u):
    """Three contrasts at n = 5, each as dd: (per-n) - (pooled) on one draw. R = output D."""
    S = setting(name)
    seeds_main_cache = setting("main", cache=True)

    def pooled(arm):
        if name == "main":
            ns, pred = main_legacy(arm, rates.lr42() if arm == SINE else None)
            return view(ns, u), pred
        return view(S["runs"], u), want(arm, rates.learned(name, arm), S)

    def pern(arm):
        r = A43_PERN.get((name, arm))
        if r is None:
            return pooled(arm)
        SS = seeds_main_cache if name == "main" else S
        return view(NS["a43"], u), want(arm, r, SS)
    out = {}
    for short, a, b in (("vqc_vs_matched", VQC, MATCHED), ("sine_vs_matched", SINE, MATCHED),
                        ("vqc_vs_sine", VQC, SINE)):
        if (name, a) not in A43_PERN and (name, b) not in A43_PERN:
            continue                                       # neither rate changes: R is 0 by construction
        out[f"a43_{name.lower()}_{short}"] = (
            f"{name}: {short.replace('_vs_', ' - ')}; delta_1 per-n rates, delta_0 one rate (reported), D = R",
            "dd", {"a1": pern(a), "b1": pern(b), "a0": pooled(a), "b0": pooled(b)}, (5,))
    return out


def a43_evaluate(name, rows):
    ev = {}
    for g in sorted({r["analysis"] for r in rows}):
        short = g.split("_", 2)[2]
        d1, d0, R = (get(rows, g, o) for o in ("delta_1", "delta_0", "D"))
        if not (d1 and d0 and R):
            continue
        same_side = ((np.sign(d1["estimate"]) == np.sign(d0["estimate"]))
                     and (excludes0(d1) == excludes0(d0))
                     and (not excludes0(d1) or (d1["ci_lo"] > 0) == (d0["ci_lo"] > 0)))
        reading = (f"{name}: the n = 5 result is robust to the rate rule in this setting ({short})" if same_side
                   else f"{name}: the n = 5 result in this setting depends on the rate rule ({short})")
        e = {"delta_pern": d1, "delta_pooled": d0, "R": R, "reading": change_text(d1, d0, R, "the rate rule"),
             "reading_first_rule": reading}
        if short == "vqc_vs_matched":
            want_sign = RT_P1[name]
            e["RT-P1"] = {"predicted_sign": want_sign, "holds": bool(np.sign(R["estimate"]) == want_sign)}
        elif name in RT_P2.get(short, {}):
            want_sign = RT_P2[short][name]
            e["RT-P2"] = {"predicted_sign": want_sign, "agrees": bool(np.sign(R["estimate"]) == want_sign),
                          "descriptive": True}
        ev[g] = e
    return ev


# ================================================================== Amendment 44
def a44a_groups(name, rates, u):
    S = setting(name)
    if name == "main":
        lr = rates.lr42()
        nc, si = main_legacy(NOCNOT, lr), main_legacy(SINE, lr)
        m = main_legacy(MATCHED)
        side = {NOCNOT: (view(nc[0], u), nc[1]), SINE: (view(si[0], u), si[1]), MATCHED: (view(m[0], u), m[1])}
    else:
        side = {a: (view(S["runs"], u), want(a, rates.learned(name, a), S)) for a in (NOCNOT, SINE, MATCHED)}
    return {f"a44a_{name.lower()}_nocnot_vs_matched": (f"{name}: no-CNOT - matched", "diff",
                                                       {"a": side[NOCNOT], "b": side[MATCHED]}, REGIMES),
            f"a44a_{name.lower()}_nocnot_vs_sine": (f"{name}: no-CNOT - sine", "diff",
                                                    {"a": side[NOCNOT], "b": side[SINE]}, REGIMES)}


A44B_LABELS = [f"{a}@{bn}" for a in (VQC, MATCHED) for bn in ("pca", "pca_scaled", "pca_common")]


def a44b_verdicts(rates):
    """B-P1 per arm, projection and setting: the selected rate equals the rate used (Amendment 39's)."""
    out, reruns = {}, []
    for name in SETTINGS:
        for label in A44B_LABELS:
            arm, bn = label.split("@")
            sel = rates.batch(NS["a44t"], name, label)
            used = rates.pca(name, arm)
            holds = f"{sel:.0e}" == f"{used:.0e}"
            out[f"{name} {label}"] = {"selected": sel, "used": used, "B-P1": "HOLDS" if holds else "FAILS",
                                      "reading": ("the rate is excluded as a reason for this arm's result"
                                                  if holds else "re-run at the selected rate (58_pca_retuned); "
                                                  "reported beside the original as a sensitivity analysis")}
            if not holds:
                reruns.append({"setting": name, "arm": arm, "bn": bn, "rate": sel})
    return out, reruns


def a44c_verdicts(sat_dir):
    """C-P1: mean n_active of the scaled projection >= 3.5 of 4, per setting (descriptive input:
    stage3_saturation.py --ns 53_pca_scaled summaries)."""
    out = {}
    for name in SETTINGS:
        p = os.path.join(sat_dir, f"stage3_saturation_53_pca_scaled_{name}.json")
        if not os.path.exists(p):
            out[name] = {"C-P1": "not computed", "file": p}
            continue
        summ = read_json(p, "saturation summary")["summary"]
        ent = [(v["mean_n_active"], v["runs"]) for lab, v in summ.items() if "(frozen PCA, scaled)" in lab]
        if not ent:
            out[name] = {"C-P1": "no scaled entries"}
            continue
        m = float(sum(a * n for a, n in ent) / sum(n for _, n in ent))
        holds = m >= CP1_LEVEL
        out[name] = {"mean_n_active": m, "runs": int(sum(n for _, n in ent)), "C-P1": "HOLDS" if holds else "FAILS",
                     "reading": ("scaling gives usable inputs: Amendment 39 tests what it meant to" if holds else
                                 "inputs still stuck at the ends: no scale conclusion is drawn in this setting")}
    return out


# ================================================================== Amendment 44 B: the re-runs, reported beside
def a44r_groups(name, rates, u):
    """Amendment 44 B's reading: where B-P1 fails, the arm is re-run at its selected rate (58_pca_retuned) and
    Amendment 39's and 45's contrasts are reported again, beside the original, as a sensitivity analysis.
    Every contrast that has a re-run arm on a side is recomputed with that side replaced by its re-run; the other
    side stays the run the original contrast used. Contrasts with no re-run side are left out (they equal the
    original). No prediction is re-scored and no wording changes; S-P1's criterion is printed beside, descriptive.

    Contrasts (as the originals): Amendment 39 - VQC - matched under pca_scaled (every setting) and under pca
    (main), and each arm's pca_scaled - pca; Amendment 45 - pca_scaled - pca_common, pca_common - pca, and
    VQC - matched under pca_common. Also VQC - matched under pca in the E-settings (Amendment 33 G-P1's frozen-PCA
    contrast, whose arms are the same runs; record of 23 December 2026)."""
    _, reruns = a44b_verdicts(rates)
    rr = {(r["setting"], r["arm"], r["bn"]): float(r["rate"]) for r in reruns}
    S = setting(name)

    def side(arm, bn):
        if (name, arm, bn) in rr:
            return view(NS["a44r"], u), want(arm, rr[(name, arm, bn)], S, bn=bn), True
        if bn == "pca":
            v = unscaled_side(name, arm, rates, u)
        elif bn == "pca_scaled":
            v = scaled_side(name, arm, rates, u)
        else:
            v = common_side(name, arm, rates, u)
        return v[0], v[1], False

    pairs = [("vqc_vs_matched_scaled", "VQC - matched, pca_scaled (A39)", (VQC, "pca_scaled"), (MATCHED, "pca_scaled")),
             ("vqc_vs_matched_unscaled", "VQC - matched, pca (A39 main; A33 G-P1 in an E-setting)",
              (VQC, "pca"), (MATCHED, "pca")),
             ("vqc_scaling", "VQC pca_scaled - pca (A39)", (VQC, "pca_scaled"), (VQC, "pca")),
             ("mat_scaling", "matched pca_scaled - pca (A39)", (MATCHED, "pca_scaled"), (MATCHED, "pca")),
             ("vqc_vs_matched_common", "VQC - matched, pca_common (A45)", (VQC, "pca_common"), (MATCHED, "pca_common"))]
    for arm, tag in ((VQC, "vqc"), (MATCHED, "mat")):
        pairs += [(f"{tag}_equalisation", f"{tag}: pca_scaled - pca_common (A45)", (arm, "pca_scaled"), (arm, "pca_common")),
                  (f"{tag}_size", f"{tag}: pca_common - pca (A45)", (arm, "pca_common"), (arm, "pca"))]
    g = {}
    for short, label, a, b in pairs:
        sa, sb = side(*a), side(*b)
        if not (sa[2] or sb[2]):
            continue
        g[f"a44r_{name.lower()}_{short}"] = (
            f"{name}: {label}; re-run side(s): " + ", ".join(f"{x[0]} {x[1]}" for x, y in ((a, sa), (b, sb)) if y[2]),
            "diff", {"a": sa[:2], "b": sb[:2]}, REGIMES)
    return g


def a44r_evaluate(name, rows):
    """Descriptive: S-P1's criterion (lower bound <= 0 at n = 5) on the re-run version; nothing is re-scored."""
    r = get(rows, f"a44r_{name.lower()}_vqc_vs_matched_scaled", "delta")
    if not r:
        return {}
    return {name: {"vqc_vs_matched_scaled_retuned": r,
                   "S-P1 criterion on the re-run (descriptive)": "lower bound <= 0" if r["ci_lo"] <= 0 else
                   "lower bound > 0", "note": "Amendment 39's verdict and wording are unchanged (Amendment 44 B)"}}


# ================================================================== Amendment 52
A52_N = (5, 20, 100)              # the tuned n: the only n with a per-n validation optimum


def a52_table(ctx, rates):
    """Amendment 52's rule, computed from 57_pca_tune before any of its runs: for every Amendment 44 B label and
    tuned n, the rate with the highest mean validation AUC over that n's 20 tuning cells (4 datasets x 5 tuning
    seeds), among every rate tried for the label. Where it differs from the pooled selection (S44's, the rate
    of 58_pca_retuned) the label is re-run at that n at its per-n rate (68_pca_pern). The validation gain of the
    per-n rate over the pooled one is kept: it fixes P52's predicted sign before any run (as part D did for
    Amendment 43). Ties go to the first rate in sorted order of the key, so the table is deterministic."""
    rows = records(ctx, NS["a44t"])
    out = []
    for name in SETTINGS:
        S = setting(name)
        for label in A44B_LABELS:
            arm, bn = label.split("@")
            pooled = rates.batch(NS["a44t"], name, label)
            for n in A52_N:
                by = {}
                for r in rows:
                    k = r["keys"]
                    if (k["arm"] != arm or str(k.get("bn")) != bn or int(k["regime"]) != n or int(k["dim"]) != 4
                            or not keys_in_setting(k, S) or any(x in k for x in ("rank", "notanh", "lrq"))):
                        continue
                    if r.get("val_auc") is None:
                        raise SystemExit(f"{name} {label} n={n} {k['lr']}: a tuning run without validation AUC")
                    by.setdefault(f"{float(k['lr']):.0e}", []).append(float(r["val_auc"]))
                if not by or any(len(v) != 20 for v in by.values()):
                    raise SystemExit(f"{name} {label} n={n}: cells per rate {[(a, len(v)) for a, v in by.items()]}")
                m = {lr: float(np.mean(v)) for lr, v in by.items()}
                pk = f"{pooled:.0e}"
                if pk not in m:
                    raise SystemExit(f"{name} {label} n={n}: the pooled rate {pk} was not tried")
                best = max(sorted(m), key=m.get)
                out.append({"setting": name, "arm": arm, "bn": bn, "n": n, "pooled": pooled, "pern": float(best),
                            "differs": best != pk, "val_pooled": m[pk], "val_pern": m[best],
                            "val_gain": m[best] - m[pk]})
    return out


def a52_predictions(table):
    """P52 per (setting, projection, n) where either arm's rate changes: the sign of R (VQC - matched with per-n
    rates, minus with pooled rates) is the sign of the VQC's validation gain minus the matched head's."""
    t = {(e["setting"], e["arm"], e["bn"], e["n"]): e for e in table}
    out = {}
    for name in SETTINGS:
        for bn in ("pca", "pca_scaled", "pca_common"):
            for n in A52_N:
                v, m = t[(name, VQC, bn, n)], t[(name, MATCHED, bn, n)]
                if not (v["differs"] or m["differs"]):
                    continue
                g = v["val_gain"] - m["val_gain"]
                out[f"{name} {bn} n={n}"] = {"vqc_gain": v["val_gain"], "matched_gain": m["val_gain"],
                                             "predicted_sign": int(np.sign(g))}
    return out


def a52_load(rates):
    p = os.path.join(rates.root, "batch_a52t.json")
    return read_json(p, "Amendment 52's table (role Z52T)")["table"]


def a52_groups(name, rates, u):
    """VQC - matched at each tuned n where either arm's per-n rate differs from its pooled one, as dd:
    delta_1 with per-n rates (68_pca_pern for a changed arm, 58_pca_retuned for an unchanged one), delta_0
    with the pooled rates (58_pca_retuned), D = R. One group per projection and n."""
    t = {(e["setting"], e["arm"], e["bn"], e["n"]): e for e in a52_load(rates) if e["setting"] == name}
    S = setting(name)

    def pooled(arm, bn, n):
        return view(NS["a44r"], u), want(arm, t[(name, arm, bn, n)]["pooled"], S, bn=bn)

    def pern(arm, bn, n):
        e = t[(name, arm, bn, n)]
        if not e["differs"]:
            return pooled(arm, bn, n)
        return view(NS["a52"], u), want(arm, e["pern"], S, bn=bn)
    out = {}
    for bn in ("pca", "pca_scaled", "pca_common"):
        for n in A52_N:
            if not (t[(name, VQC, bn, n)]["differs"] or t[(name, MATCHED, bn, n)]["differs"]):
                continue                                  # neither rate changes: R is 0 by construction
            out[f"a52_{name.lower()}_{bn}_n{n}"] = (
                f"{name}: VQC - matched, {bn}, n = {n}; delta_1 per-n rates, delta_0 pooled rates, D = R",
                "dd", {"a1": pern(VQC, bn, n), "b1": pern(MATCHED, bn, n),
                       "a0": pooled(VQC, bn, n), "b0": pooled(MATCHED, bn, n)}, (n,))
    return out


def a52_evaluate(name, rows, rates):
    """Amendment 43's reading at each n (robust / depends), and P52's sign."""
    pred = a52_predictions(a52_load(rates))
    ev = {}
    for g in sorted({r["analysis"] for r in rows}):
        _, _, rest = g.split("_", 2)
        bn, n = rest.rsplit("_n", 1)
        n = int(n)
        d1, d0, R = (get(rows, g, o, n=n) for o in ("delta_1", "delta_0", "D"))
        if not (d1 and d0 and R):
            continue
        same_side = ((np.sign(d1["estimate"]) == np.sign(d0["estimate"]))
                     and (excludes0(d1) == excludes0(d0))
                     and (not excludes0(d1) or (d1["ci_lo"] > 0) == (d0["ci_lo"] > 0)))
        p = pred[f"{name} {bn} n={n}"]
        ev[g] = {"delta_pern": d1, "delta_pooled": d0, "R": R,
                 "reading": change_text(d1, d0, R, "the rate rule"),
                 "reading_first_rule": (f"{name} {bn} n = {n}: the result is robust to the rate rule" if same_side else
                                        f"{name} {bn} n = {n}: the result depends on the rate rule"),
                 "P52": {"predicted_sign": p["predicted_sign"],
                         "holds": (bool(np.sign(R["estimate"]) == p["predicted_sign"])
                                   if p["predicted_sign"] != 0 else None)}}
    return ev


# ================================================================== Amendment 53
A53_N = (20, 100)                 # Amendment 43 covers n = 5 for the learned projection
A53_TUNE_MAIN = "09_lr_selection" # the study's tuning runs (main; 10 October cache features, no bb, no img)


def _per_n_means(rows, arm, S, n, bn=None):
    """Mean validation AUC per rate over the 20 tuning cells of one arm, projection, setting and n."""
    by = {}
    for r in rows:
        k = r["keys"]
        if (k["arm"] != arm or int(k["regime"]) != n or int(k["dim"]) != 4 or not keys_in_setting(k, S)
                or ((str(k.get("bn")) != bn) if bn else ("bn" in k))
                or any(x in k for x in ("rank", "notanh", "lrq"))):
            continue
        if r.get("val_auc") is None:
            raise SystemExit(f"{arm} n={n} {k['lr']}: a tuning run without validation AUC")
        by.setdefault(f"{float(k['lr']):.0e}", []).append(float(r["val_auc"]))
    if not by or any(len(v) != 20 for v in by.values()):
        raise SystemExit(f"{S['name']} {arm} n={n}: cells per rate {[(a, len(v)) for a, v in by.items()]}")
    return {lr: float(np.mean(v)) for lr, v in by.items()}


def a53_table(ctx, rates):
    """Amendment 52's rule for the learned projection at n = 20 and 100: per setting, arm (VQC, matched) and n,
    the rate with the highest mean validation AUC over that n's 20 tuning cells in the setting's own tuning runs
    (main: 09_lr_selection on the 10 October cache; an E-setting: its stage-3 tuning namespace). Where it
    differs from the arm's pooled rate (the rate of its reported runs), the arm is re-run at that n
    (69_learned_pern). Ties go to the first rate in sorted order."""
    out = []
    for name in SETTINGS:
        S = setting(name, cache=(name == "main"))
        rows = records(ctx, A53_TUNE_MAIN if name == "main" else S["tune"])
        for arm in (VQC, MATCHED):
            pooled = rates.learned(name, arm)
            for n in A53_N:
                m = _per_n_means(rows, arm, S, n)
                pk = f"{pooled:.0e}"
                if pk not in m:
                    raise SystemExit(f"{name} {arm} n={n}: the pooled rate {pk} was not tried")
                best = max(sorted(m), key=m.get)
                out.append({"setting": name, "arm": arm, "n": n, "pooled": pooled, "pern": float(best),
                            "differs": best != pk, "val_pooled": m[pk], "val_pern": m[best],
                            "val_gain": m[best] - m[pk]})
    return out


def a53_predictions(table):
    t = {(e["setting"], e["arm"], e["n"]): e for e in table}
    out = {}
    for name in SETTINGS:
        for n in A53_N:
            v, m = t[(name, VQC, n)], t[(name, MATCHED, n)]
            if v["differs"] or m["differs"]:
                out[f"{name} n={n}"] = {"vqc_gain": v["val_gain"], "matched_gain": m["val_gain"],
                                        "predicted_sign": int(np.sign(v["val_gain"] - m["val_gain"]))}
    return out


def a53_load(rates):
    return read_json(os.path.join(rates.root, "batch_a53t.json"), "Amendment 53's table (role Z53T)")["table"]


def a53_pern_pred(arm, rate, name):
    """The re-run's predicate. Main: the 10 October cache with 31's (VQC) or 32's (matched, --with-tanh, key
    notanh=0) arguments, the rate only changed; an E-setting: the setting's bank, as its stage-3 runs."""
    if name != "main":
        return want(arm, rate, setting(name))
    if arm == VQC:
        return want(VQC, rate, setting("main", cache=True))
    seeds = set(confirmatory_seeds())
    return lambda k: (k["arm"] == MATCHED and str(k.get("notanh")) == "0" and rate_ok(k, "lrh", rate)
                      and int(k["seed"]) in seeds and "bb" not in k and "img" not in k
                      and not any(x in k for x in ("wd", "dropout", "fpen", "rank", "L", "as")))


def a53_groups(name, rates, u):
    """VQC - matched, learned projection, at n = 20 and 100 where either arm's per-n rate differs; dd as a43."""
    t = {(e["setting"], e["arm"], e["n"]): e for e in a53_load(rates) if e["setting"] == name}
    S = setting(name)

    def pooled(arm):
        if name == "main":
            ns, pred = main_legacy(arm)
            return view(ns, u), pred
        return view(S["runs"], u), want(arm, rates.learned(name, arm), S)

    def pern(arm, n):
        e = t[(name, arm, n)]
        return (view(NS["a53"], u), a53_pern_pred(arm, e["pern"], name)) if e["differs"] else pooled(arm)
    out = {}
    for n in A53_N:
        if not (t[(name, VQC, n)]["differs"] or t[(name, MATCHED, n)]["differs"]):
            continue
        out[f"a53_{name.lower()}_n{n}"] = (
            f"{name}: VQC - matched, learned projection, n = {n}; delta_1 per-n rates, delta_0 pooled, D = R",
            "dd", {"a1": pern(VQC, n), "b1": pern(MATCHED, n), "a0": pooled(VQC), "b0": pooled(MATCHED)}, (n,))
    return out


def a53_evaluate(name, rows, rates):
    pred = a53_predictions(a53_load(rates))
    ev = {}
    for g in sorted({r["analysis"] for r in rows}):
        n = int(g.rsplit("_n", 1)[1])
        d1, d0, R = (get(rows, g, o, n=n) for o in ("delta_1", "delta_0", "D"))
        if not (d1 and d0 and R):
            continue
        same_side = ((np.sign(d1["estimate"]) == np.sign(d0["estimate"]))
                     and (excludes0(d1) == excludes0(d0))
                     and (not excludes0(d1) or (d1["ci_lo"] > 0) == (d0["ci_lo"] > 0)))
        p = pred[f"{name} n={n}"]
        ev[g] = {"delta_pern": d1, "delta_pooled": d0, "R": R,
                 "reading": change_text(d1, d0, R, "the rate rule"),
                 "reading_first_rule": (f"{name} n = {n}: the result is robust to the rate rule" if same_side else
                                        f"{name} n = {n}: the result depends on the rate rule"),
                 "P53": {"predicted_sign": p["predicted_sign"],
                         "holds": (bool(np.sign(R["estimate"]) == p["predicted_sign"])
                                   if p["predicted_sign"] != 0 else None)}}
    return ev


# ================================================================== Amendment 45
def unscaled_side(name, arm, rates, u):
    """Unscaled frozen PCA: main 53 (bank); an E-setting, its own namespace (bn=pca)."""
    if name == "main":
        return view(NS53, u), want(arm, MAIN_RATE, setting("main"), bn="pca")
    S = setting(name)
    return view(S["runs"], u), want(arm, rates.pca(name, arm), S, bn="pca")


def scaled_side(name, arm, rates, u):
    return view(NS53, u), want(arm, rates.pca(name, arm), setting(name), bn="pca_scaled")


def common_side(name, arm, rates, u):
    return view(NS["a45"], u), want(arm, rates.pca(name, arm), setting(name), bn="pca_common")


def a45_groups(name, rates, u):
    g = {}
    for arm, tag in ((VQC, "vqc"), (MATCHED, "mat")):
        g[f"a45_{name.lower()}_{tag}_equalisation"] = (
            f"{name}: {tag}: pca_scaled - pca_common (equalisation)", "diff",
            {"a": scaled_side(name, arm, rates, u), "b": common_side(name, arm, rates, u)}, REGIMES)
        g[f"a45_{name.lower()}_{tag}_size"] = (
            f"{name}: {tag}: pca_common - pca (overall size)", "diff",
            {"a": common_side(name, arm, rates, u), "b": unscaled_side(name, arm, rates, u)}, REGIMES)
    g[f"a45_{name.lower()}_common_vqc_vs_matched"] = (
        f"{name}: VQC - matched, pca_common", "diff",
        {"a": common_side(name, VQC, rates, u), "b": common_side(name, MATCHED, rates, u)}, REGIMES)
    return g


A45_READINGS_58 = {(True, False): "an effect of equalising the coordinates is shown; none of their overall size is shown",
                   (False, True): "an effect of the inputs' overall size is shown; none of equalising them is shown",
                   (True, True): "both the overall size and the equalisation matter",
                   (False, False): "neither part alone is resolved at this sample size"}
# the first rule: it read "contains 0" as "no effect"
A45_READINGS = {(True, False): "the scaling effect comes from equalising the coordinates, not from their overall size",
                (False, True): "the scaling effect comes from the overall size of the inputs",
                (True, True): "both the overall size and the equalisation matter",
                (False, False): "neither part alone is resolved at this sample size"}


def a45_evaluate(name, rows):
    ev = {}
    for tag in ("vqc", "mat"):
        e = get(rows, f"a45_{name.lower()}_{tag}_equalisation", "delta")
        s = get(rows, f"a45_{name.lower()}_{tag}_size", "delta")
        if e and s:
            ev[f"{name} {tag}"] = {"equalisation": e, "size": s,
                                   "reading": A45_READINGS_58[(excludes0(e), excludes0(s))],
                                   "reading_first_rule": A45_READINGS[(excludes0(e), excludes0(s))]}
    return ev


# ================================================================== Amendment 46
def tuned_side(name, arm, bn, rates, u):
    """A frozen-PCA arm at its own tuned rate: Amendment 44 B's re-run (58_pca_retuned) at S44's selection.
    Record of 23 December 2026: Amendment 46 compares arms each at its own tuned rate, as the study does
    everywhere else; Amendment 39's runs (untuned rates) are reported beside."""
    return view(NS["a44r"], u), want(arm, rates.batch(NS["a44t"], name, f"{arm}@{bn}"), setting(name), bn=bn)


def a46p1_groups(name, rates, u):
    """I with every arm at its tuned rate (primary; record of 23 December 2026), and as first written, on
    Amendment 39's runs at their untuned rates (beside, descriptive)."""
    return {f"a46p1_{name.lower()}_I": (
                f"{name}: I = (VQC scaled - unscaled) - (matched scaled - unscaled), tuned rates; D = I", "dd",
                {"a1": tuned_side(name, VQC, "pca_scaled", rates, u), "b1": tuned_side(name, VQC, "pca", rates, u),
                 "a0": tuned_side(name, MATCHED, "pca_scaled", rates, u),
                 "b0": tuned_side(name, MATCHED, "pca", rates, u)}, REGIMES),
            f"a46p1_{name.lower()}_I_oldrates": (
                f"{name}: I as first written, Amendment 39's runs (untuned rates); beside", "dd",
                {"a1": scaled_side(name, VQC, rates, u), "b1": unscaled_side(name, VQC, rates, u),
                 "a0": scaled_side(name, MATCHED, rates, u), "b0": unscaled_side(name, MATCHED, rates, u)}, REGIMES)}


def a46p1_evaluate(name, rows):
    r = get(rows, f"a46p1_{name.lower()}_I", "D")
    vqc = get(rows, f"a46p1_{name.lower()}_I", "delta_1")
    if not (r and vqc):
        return {}
    established = excludes0(r) and np.sign(r["estimate"]) == np.sign(vqc["estimate"])
    old = get(rows, f"a46p1_{name.lower()}_I_oldrates", "D")
    return {name: {"I": r, "vqc_scaling": vqc, "established": bool(established),
                   "I_at_amendment_39_rates (beside)": old,
                   "reading": ("the VQC responds more to input scale than the matched head" if established
                               else "no difference in scale response is established")}}


def a46p3_groups(name, rates, u):
    S = setting(name)
    g_s = (view(NS["a46"], u), want(GAIN, rates.batch(NS["a46t"], name, f"{GAIN}@pca_scaled"), S, bn="pca_scaled"))
    g_u = (view(NS["a46"], u), want(GAIN, rates.batch(NS["a46t"], name, f"{GAIN}@pca"), S, bn="pca"))
    # Record of 23 December 2026: the gain head is at its tuned rate, so the VQC it is compared with must be too
    # (primary); the version first written, with Amendment 39's untuned VQC, is reported beside.
    return {f"a46p3_{name.lower()}_J": (
                f"{name}: J = (gain scaled - gain unscaled) - (VQC scaled - VQC unscaled), tuned rates; D = J", "dd",
                {"a1": g_s, "b1": g_u, "a0": tuned_side(name, VQC, "pca_scaled", rates, u),
                 "b0": tuned_side(name, VQC, "pca", rates, u)}, REGIMES),
            f"a46p3_{name.lower()}_J_oldrates": (
                f"{name}: J as first written, the VQC from Amendment 39's runs (untuned rates); beside", "dd",
                {"a1": g_s, "b1": g_u, "a0": scaled_side(name, VQC, rates, u), "b0": unscaled_side(name, VQC, rates, u)},
                REGIMES)}


def a46_unexplained(J, vqc, I):
    """H-P2 fails. "Explains less than half" needs J's interval to rule out half of the VQC's excess response (Part
    1's I, its point estimate); an interval that only contains 0 rules out nothing (Amendment 58)."""
    if not I:
        return "not resolved (Part 1's I is not in the file)"
    most = max(-np.sign(vqc["estimate"]) * J["ci_lo"], -np.sign(vqc["estimate"]) * J["ci_hi"])
    if most < 0.5 * abs(I["estimate"]):
        return "the missing input gain explains less than half of the VQC's larger response to scale"
    return "not resolved: no effect of an input gain is shown, and one that explains half or more is not ruled out"


def a46p3_evaluate(name, rows, part1):
    J = get(rows, f"a46p3_{name.lower()}_J", "D")
    vqc = get(rows, f"a46p3_{name.lower()}_J", "delta_0")
    if not (J and vqc):
        return {}
    est = bool(part1.get(name, {}).get("established"))
    hp2 = bool(excludes0(J) and np.sign(J["estimate"]) == -np.sign(vqc["estimate"]))
    e = {"J": J, "vqc_scaling": vqc, "part1_established": est,
         "J_at_amendment_39_rates (beside)": get(rows, f"a46p3_{name.lower()}_J_oldrates", "D")}
    if est:
        e["H-P2"] = "HOLDS" if hp2 else "FAILS"
        e["reading_if_H-P1_also_holds"] = ("the VQC's larger response to input scale is explained, at least in part, "
                                           "by its lack of a trainable input gain" if hp2 else
                                           a46_unexplained(J, vqc, part1[name].get("I")))
        e["reading_first_rule"] = None if hp2 else "the missing input gain does not explain the VQC's larger response to scale"
    else:
        e["H-P2"] = "descriptive (part 1 found no difference in this setting)"
    return {name: e}


# ================================================================== Amendment 47
def a47_groups(name, rates, u):
    if name == "main":
        S = setting("main", cache=True)
        lr = rates.lr42()
        others = {a: (view(main_legacy(a, lr)[0], u), main_legacy(a, lr)[1]) for a in (NOCNOT, VQC, MATCHED)}
    else:
        S = setting(name)
        others = {a: (view(S["runs"], u), want(a, rates.learned(name, a), S)) for a in (NOCNOT, VQC, MATCHED)}
    se = (view(NS["a47"], u), want(SELEM, rates.batch(NS["a47t"], name, SELEM), S))
    return {f"a47_{name.lower()}_{tag}": (f"{name}: sine_elementwise - {lab}", "diff", {"a": se, "b": others[a]},
                                          REGIMES)
            for a, tag, lab in ((NOCNOT, "vs_nocnot", "no-CNOT"), (VQC, "vs_vqc", "VQC"),
                                (MATCHED, "vs_matched", "matched"))}


def a47_evaluate(name, rows):
    r = get(rows, f"a47_{name.lower()}_vs_nocnot", "delta")
    if not r:
        return {}
    if inside(r, EQUIV):
        v, text = "HOLDS", ("an 8-parameter classical elementwise sinusoid reproduces the no-CNOT circuit; its "
                            "advantage over the VQC comes from its restricted function class, not from anything quantum")
    elif r["ci_lo"] > EQUIV:
        v, text = "FAILS", ("the classical form of the same function class does better than the circuit; the "
                            "parametrisation matters")
    elif r["ci_hi"] < -EQUIV:
        v, text = "FAILS", ("the circuit's parametrisation does better than the classical form of the same function "
                            "class; the function class alone does not explain the no-CNOT result")
    else:
        v, text = "FAILS", "equivalence is not resolved at this sample size"
    return {name: {"contrast": r, "P47-2": v, "reading": text}}


# ================================================================== Amendment 49 A
def a49a_groups(name, rates, u):
    if name == "main":
        lr = rates.lr42()
        v, b = main_legacy(VQC), main_legacy(BOUNDED, lr)
        sides = {"a": (view(v[0], u), v[1]), "b": (view(b[0], u), b[1])}
    else:
        S = setting(name)
        sides = {"a": (view(S["runs"], u), want(VQC, rates.learned(name, VQC), S)),
                 "b": (view(NS["a49"], u), want(BOUNDED, rates.batch(NS["a49t"], name, BOUNDED), S))}
    return {f"a49a_{name.lower()}_vqc_vs_bounded": (f"{name}: VQC - bounded matched (R4's contrast)", "diff",
                                                    sides, REGIMES)}


# ================================================================== Amendment 49 B
SPLIT_SEED = 20261209              # Amendment 33 C2's split, unchanged
GRID = np.round(np.arange(-3.0, 3.0 + 1e-9, 0.1), 10)
PASSES = 3


def halves(y):
    """Amendment 33 C2's split, the same function: one stratified random split of the test images into halves
    A and B (numpy.default_rng(20261209)); index arrays."""
    c33 = importlib.import_module("checks_amendment33")
    return c33.halves(y, SPLIT_SEED)


def balanced_accuracy(y, pred, C):
    rec = [np.mean(pred[y == c] == c) for c in range(C) if np.any(y == c)]
    return float(np.mean(rec))


def rechosen_rule(P, y, C):
    """The decision rule chosen on half A, maximising balanced accuracy. Binary: a threshold on p(class 1)
    over every distinct score (ties to the value closest to 0.5). Multi-class: additive per-class offsets to the
    log-probabilities, by coordinate ascent over GRID, PASSES passes, classes in index order."""
    if C == 2:
        s = P[:, 1]
        best, best_t = -1.0, 0.5
        for t in np.unique(s):
            ba = balanced_accuracy(y, (s >= t).astype(int), 2)
            if ba > best + 1e-12 or (abs(ba - best) <= 1e-12 and abs(t - 0.5) < abs(best_t - 0.5)):
                best, best_t = ba, float(t)
        return ("threshold", best_t)
    L = np.log(np.clip(P, 1e-12, 1.0))
    off = np.zeros(C)
    best = balanced_accuracy(y, np.argmax(L + off, 1), C)
    for _ in range(PASSES):
        for c in range(C):
            for g in GRID:
                trial = off.copy()
                trial[c] = g
                ba = balanced_accuracy(y, np.argmax(L + trial, 1), C)
                if ba > best + 1e-12:
                    best, off = ba, trial
    return ("offsets", off)


def apply_rule(rule, P):
    kind, v = rule
    if kind == "threshold":
        return (P[:, 1] >= v).astype(int)
    return np.argmax(np.log(np.clip(P, 1e-12, 1.0)) + v, 1)


def run_ba(P, y):
    """Balanced accuracy on half B with the argmax rule and with the rule re-chosen on half A."""
    C = P.shape[1]
    A, Bh = halves(y)                  # index arrays
    rule = rechosen_rule(P[A], y[A], C)
    return (balanced_accuracy(y[Bh], np.argmax(P[Bh], 1), C), balanced_accuracy(y[Bh], apply_rule(rule, P[Bh]), C))


def a49b_reading(rechosen, change):
    """Amendment 58. The first rule read every interval not inside +-0.01 as "persists"."""
    if inside(rechosen, EQUIV):
        return ("the VQC's advantage in thresholded metrics comes from where its default threshold falls, not from better "
                "ranking of the images")
    if rechosen["ci_lo"] > 0:
        return ("the VQC's thresholded advantage persists with a re-chosen threshold, so it is not only a threshold effect"
                + ("; part of it is" if change["ci_lo"] > 0 else ""))
    if rechosen["ci_hi"] < 0:
        return "with a re-chosen threshold the VQC is behind the matched head"
    if change["ci_lo"] > 0:
        return ("re-choosing the threshold removes at least part of the VQC's thresholded advantage, and none is shown "
                "afterwards")
    return "not resolved: neither a remaining advantage nor an effect of the threshold is shown"


def a49b(ctx, name, rates, B):
    """VQC - matched balanced accuracy at n = 5 on half B: argmax and re-chosen rule. Seed bootstrap within cells
    (B draws), pooled with equal weight over datasets."""
    if name == "main":
        sides = {"v": main_legacy(VQC), "m": main_legacy(MATCHED)}
    else:
        S = setting(name)
        sides = {"v": (S["runs"], want(VQC, rates.learned(name, VQC), S)),
                 "m": (S["runs"], want(MATCHED, rates.learned(name, MATCHED), S))}
    seeds = sorted(confirmatory_seeds())
    per = {}
    for t, (ns, pred) in sides.items():
        for ds, recs in pick(ctx, ns, pred, 5).items():
            if sorted(recs) != seeds:
                raise SystemExit(f"a49b {name}: {ns} {ds} lacks confirmatory seeds")
            for s in seeds:
                P, y = ctx.shards.load_predictions(ns, **recs[s]["keys"])
                if P is None:
                    raise SystemExit(f"a49b {name}: no predictions {ns} {ds} seed {s}")
                per[(t, ds, s)] = run_ba(np.asarray(P, np.float64), np.asarray(y).ravel().astype(int))
    dsets = sorted({k[1] for k in per})
    if len(dsets) != 4:
        raise SystemExit(f"a49b {name}: {len(dsets)} datasets")
    rng = np.random.default_rng(ft.cell_seed("a49b", {"dataset": name, "regime": "5"}))
    out = {}
    for j, rule in enumerate(("argmax", "rechosen")):
        D = np.array([[per[("v", ds, s)][j] - per[("m", ds, s)][j] for s in seeds] for ds in dsets])
        obs = float(D.mean(1).mean())
        reps = np.array([np.mean([D[i, rng.integers(0, len(seeds), len(seeds))].mean() for i in range(len(dsets))])
                         for _ in range(B)])
        st = ft.ci_p(obs, reps, B)
        out[rule] = dict(st, per_dataset={ds: float(D[i].mean()) for i, ds in enumerate(dsets)})
    # Amendment 58: the change itself (argmax rule - re-chosen rule), on common seed draws
    C = np.array([[(per[("v", ds, s)][0] - per[("m", ds, s)][0]) - (per[("v", ds, s)][1] - per[("m", ds, s)][1])
                   for s in seeds] for ds in dsets])
    rng = np.random.default_rng(ft.cell_seed("a49b-change", {"dataset": name, "regime": "5"}))
    out["change"] = ft.ci_p(float(C.mean(1).mean()), np.array(
        [np.mean([C[i, rng.integers(0, len(seeds), len(seeds))].mean() for i in range(len(dsets))]) for _ in range(B)]), B)
    r = out["rechosen"]
    if name in ("E5", "E6"):
        holds = inside(r, EQUIV)
        out["P49-B1"] = "HOLDS" if holds else "FAILS"
        out["reading"] = a49b_reading(r, out["change"])
        out["reading_first_rule"] = ("the VQC's advantage in thresholded metrics comes from where its default threshold falls, "
                          "not from better ranking of the images" if holds else
                          "the VQC's thresholded advantage persists with a re-chosen threshold, so it is not only a "
                          "threshold effect")
    else:
        out["P49-B1"] = "comparison setting (descriptive)"
    print(f"\n--- a49b {name}: VQC - matched balanced accuracy at n = 5, half B")
    for rule in ("argmax", "rechosen"):
        print(f"    {rule:9s} {show(out[rule])}  per dataset "
              + "  ".join(f"{d[:-5]} {v:+.4f}" for d, v in out[rule]["per_dataset"].items()))
    print(f"    change    {show(out['change'])}  (argmax rule - re-chosen rule)")
    print(f"    P49-B1: {out['P49-B1']}" + (f" -> {out['reading']}" if "reading" in out else ""))
    return out


# ================================================================== Amendment 55
A55_BNS = ("pca", "pca_scaled", "pca_common")
A55_FRESH = (("A-F1", "vs_vqc", 5), ("A-F2", "vs_vqc", 100), ("A-F3", "vs_matched", 5), ("A-F4", "vs_matched", 100))


def a55_learned(name, arm, rates, u):
    """A learned-projection arm's reported runs in setting `name` (main: the CPU runs on the 10 October cache)."""
    cache = setting("main", cache=True)
    if arm in (NOHEAD, LOWRANK):
        return view(NS["a55a"], u), want(arm, rates.batch(NS["a55at"], name, arm),
                                         cache if name == "main" else setting(name))
    if arm == UNMIXED:
        return view(NS["a55c"], u), want(UNMIXED, rates.batch(NS["a55ct"], name, UNMIXED),
                                         cache if name == "main" else setting(name))
    if arm == SELEM:
        return view(NS["a47"], u), want(SELEM, rates.batch(NS["a47t"], name, SELEM),
                                        cache if name == "main" else setting(name))
    if name == "main":
        ns, pred = main_legacy(arm, rates.lr42() if arm in (SINE, NOCNOT) else None)
        return view(ns, u), pred
    S = setting(name)
    return view(S["runs"], u), want(arm, rates.learned(name, arm), S)


def logreg_side(name):
    """The logistic regression on the setting's full features (scripts/logreg_reference.py). It has no clipping,
    so both passes read the same records; `dim` is the width of the features."""
    import config
    bb = setting(name)["backbone"] or "resnet18_l3"        # E1: None = the study's backbone
    seeds = tuple(sorted(confirmatory_seeds()))

    def f(k):
        return k["arm"] == LOGREG and k.get("st") == name and int(k["seed"]) in set(seeds)
    f.seeds, f.dim = seeds, config.FEATURE_DIMS[bb]
    return NS["a55l"], f


def a55a_groups(name, rates, u):
    """Part A: no head minus each head, learned projection; and minus the full-feature reference."""
    nh = a55_learned(name, NOHEAD, rates, u)
    g = {f"a55a_{name.lower()}_{tag}": (f"{name}: no head - {lab}", "diff",
                                        {"a": nh, "b": a55_learned(name, arm, rates, u)}, REGIMES)
         for arm, tag, lab in ((VQC, "vs_vqc", "VQC"), (MATCHED, "vs_matched", "matched"), (SINE, "vs_sine", "sine"),
                               (NOCNOT, "vs_nocnot", "no-CNOT"), (SELEM, "vs_sinelem", "elementwise sinusoid"),
                               (LOWRANK, "vs_lowrank", "low-rank k = 2"))}
    # Amendment 56: the VQC against the second 24-parameter control
    g[f"a55a_{name.lower()}_vqc_vs_lowrank"] = (f"{name}: VQC - low-rank k = 2 (24 parameters each)", "diff",
                                                {"a": a55_learned(name, VQC, rates, u),
                                                 "b": a55_learned(name, LOWRANK, rates, u)}, REGIMES)
    g[f"a55a_{name.lower()}_vs_logreg"] = (f"{name}: no head (d = 4) - logistic regression on the full features "
                                           "(reference, descriptive)", "diff", {"a": nh, "b": logreg_side(name)}, REGIMES)
    return g


def nohead_reading(r, head):
    if r["ci_lo"] > 0:
        return f"the {head} head does worse than no head"
    if r["ci_hi"] < 0:
        return f"the {head} head improves on no head"
    return f"no benefit of the {head} head over no head is shown"


def a55a_evaluate(name, rows):
    ev = {}
    for tag, head in (("vs_vqc", "VQC"), ("vs_matched", "matched"), ("vs_sine", "sine"), ("vs_nocnot", "no-CNOT"),
                      ("vs_sinelem", "elementwise sinusoid"), ("vs_lowrank", "low-rank")):
        r = get(rows, f"a55a_{name.lower()}_{tag}", "delta")
        if r:
            ev[f"{name} {tag}"] = {"contrast": r, "reading": nohead_reading(r, head)}
            if tag == "vs_vqc" and name != "main":
                ev[f"{name} {tag}"]["A-P1"] = "HOLDS" if r["ci_lo"] > 0 else "FAILS"
    r = get(rows, f"a55a_{name.lower()}_vqc_vs_lowrank", "delta")
    if r:
        ev[f"{name} vqc_vs_lowrank"] = {"contrast": r, "D-P1": "FAILS" if r["ci_lo"] > 0 else "HOLDS"}
    return ev


def a55b_groups(name, rates, u):
    """Part A, frozen projections: no head minus VQC and minus matched, each arm at its tuned rate."""
    out = {}
    for bn in A55_BNS:
        nh = (view(NS["a55b"], u), want(NOHEAD, rates.batch(NS["a55bt"], name, f"{NOHEAD}@{bn}"), setting(name), bn=bn))
        for arm, tag in ((VQC, "vs_vqc"), (MATCHED, "vs_matched")):
            out[f"a55b_{name.lower()}_{bn}_{tag}"] = (f"{name}: no head - {tag[3:]}, frozen {bn}, tuned rates", "diff",
                                                      {"a": nh, "b": tuned_side(name, arm, bn, rates, u)}, REGIMES)
    return out


def a55b_evaluate(name, rows):
    ev = {}
    for bn in A55_BNS:
        for tag, head in (("vs_vqc", "VQC"), ("vs_matched", "matched")):
            r = get(rows, f"a55b_{name.lower()}_{bn}_{tag}", "delta")
            if r:
                ev[f"{name} {bn} {tag}"] = {"contrast": r, "reading": nohead_reading(r, head)}
    return ev


def a55c_groups(name, rates, u):
    """Part B: the unmixed readout minus the VQC, the no-CNOT circuit and no head."""
    um = a55_learned(name, UNMIXED, rates, u)
    return {f"a55c_{name.lower()}_{tag}": (f"{name}: unmixed readout - {lab}", "diff",
                                           {"a": um, "b": a55_learned(name, arm, rates, u)}, REGIMES)
            for arm, tag, lab in ((VQC, "vs_vqc", "VQC"), (NOCNOT, "vs_nocnot", "no-CNOT"), (NOHEAD, "vs_nohead", "no head"))}


def a55c_evaluate(name, rows):
    v = get(rows, f"a55c_{name.lower()}_vs_vqc", "delta")
    c = get(rows, f"a55c_{name.lower()}_vs_nocnot", "delta")
    if not (v and c):
        return {}
    p1, p2 = v["ci_lo"] > 0, inside(c, EQUIV)
    return {name: {"vs_vqc": v, "vs_nocnot": c, "B-P1": "HOLDS" if p1 else "FAILS", "B-P2": "HOLDS" if p2 else "FAILS",
                   "reading": "see family a55s (Amendment 58: B-P2's margin is too narrow for the noise at n = 5)",
                   "reading_first_rule": ("the VQC's deficit against the circuit without CNOTs comes from what is measured after "
                               "the CNOTs, not from entanglement as such" if p1 and p2 else
                               "the readout explains part of the deficit" if p1 else
                               "the readout does not explain the deficit")}}


def a55s_cells(ctx, rates, u):
    """Amendment 58, B-P3: one cell per dataset at n = 5 holding the three circuits of every setting, so that the
    five settings are resampled with common seeds and common test images (they share both)."""
    sides = {f"{t}|{name}": a55_learned(name, arm, rates, u)
             for name in SETTINGS for t, arm in (("um", UNMIXED), ("vq", VQC), ("nc", NOCNOT))}
    return load_cells(ctx, sides, (5,), "a55s")


def comb_share(A):
    """Per setting, then averaged over the settings: readout = unmixed - VQC, deficit = no-CNOT - VQC, and
    half = readout - deficit / 2 (above 0: the readout explains more than half of the deficit)."""
    A = {t: ft._nanmean(a) for t, a in A.items()}
    ro = np.array([A[f"um|{x}"] - A[f"vq|{x}"] for x in SETTINGS])
    de = np.array([A[f"nc|{x}"] - A[f"vq|{x}"] for x in SETTINGS])
    ro, de = np.append(ro, ro.mean()), np.append(de, de.mean())
    return np.concatenate([ro, de, ro - de / 2])


def stat_share(cell, idx, ss):
    return comb_share(aucs(cell, idx, ss))


COMB["share"] = comb_share
STATS["share"] = (stat_share, tuple(f"{o}|{x}" for o in ("readout", "deficit", "half") for x in SETTINGS + ("all five",)))


def share_reading(readout, deficit, half, remaining):
    if not deficit["ci_lo"] > 0:
        return "no deficit of the VQC against the circuit without CNOTs is shown here: nothing to explain"
    if half["ci_lo"] > 0:
        return ("more than half of the VQC's deficit against the circuit without CNOTs comes from what is measured after "
                "the CNOTs, not from entanglement as such"
                + ("; no remaining deficit is shown" if remaining["ci_lo"] <= 0 else "; a smaller deficit remains"))
    part = "the readout explains part of the deficit" if readout["ci_lo"] > 0 else "no effect of the readout is shown"
    if half["ci_hi"] < 0:
        return part + ", and less than half of it"
    return part + "; whether it explains more than half is not resolved"


def a55s_evaluate(obs, reps, B):
    """obs, reps: per dataset. Pooled with equal weight over the datasets, as every other contrast."""
    o, r = ft._nanmean(np.stack(obs), 0), ft._nanmean(np.stack(reps), 0)
    k = len(SETTINGS) + 1
    ev = {}
    for i, x in enumerate(SETTINGS + ("all five",)):
        ro, de, ha = (ft.ci_p(o[j * k + i], r[:, j * k + i], B) for j in range(3))
        rem = ft.ci_p(o[k + i] - o[i], r[:, k + i] - r[:, i], B)
        e = {"readout (unmixed - VQC)": ro, "deficit (no-CNOT - VQC)": de, "readout - deficit/2": ha,
             "remaining (no-CNOT - unmixed)": rem, "B-P3": "HOLDS" if de["ci_lo"] > 0 and ha["ci_lo"] > 0 else "FAILS",
             "reading": share_reading(ro, de, ha, rem)}
        if de["ci_lo"] > 0:
            q = r[:, i] / r[:, k + i]
            e["share explained"] = f"{o[i] / o[k + i]:.2f} [{np.nanquantile(q, .025):.2f}, {np.nanquantile(q, .975):.2f}]"
        ev[x] = e
    return ev


def a55f_groups(name, rates, u):
    """Part A on the fresh seeds, main setting only: the confirmatory part."""
    if name != "main":
        raise SystemExit("a55f: the fresh seeds exist in the main setting only")
    S, seeds = setting("main", cache=True), fresh_seeds()
    nh = (view(NS["a55f"], u), want(NOHEAD, rates.batch(NS["a55at"], "main", NOHEAD), S, seeds=seeds))
    lr = (view(NS["a55f"], u), want(LOWRANK, rates.batch(NS["a55at"], "main", LOWRANK), S, seeds=seeds))
    vqc = (view(NS44, u), want(VQC, MAIN_RATE, S, seeds=seeds))
    extra = {"a55f_main_vqc_vs_lowrank": ("fresh seeds: VQC - low-rank k = 2 (24 parameters each; Amendment 56)",
                                          "diff", {"a": vqc, "b": lr}, REGIMES),
             "a55f_main_vs_lowrank": ("fresh seeds: no head - low-rank k = 2", "diff", {"a": nh, "b": lr}, REGIMES)}
    return {**extra, **{f"a55f_main_{tag}": (f"fresh seeds: no head - {lab}", "diff",
                                 {"a": nh, "b": (view(NS44, u), want(arm, MAIN_RATE, S, seeds=seeds))}, REGIMES)
            for arm, tag, lab in ((VQC, "vs_vqc", "VQC"), (MATCHED, "vs_matched", "matched"), (SINE, "vs_sine", "sine"))}}


def a55f_evaluate(rows):
    got = [(k, get(rows, f"a55f_main_{tag}", "delta", n=n)) for k, tag, n in A55_FRESH]
    if any(r is None for _, r in got):
        return {}
    adj = ft.benjamini_hochberg([r["p"] for _, r in got], len(got))
    ev = {k: {"contrast": r, "p_adj_family_of_4": float(a),
              "verdict": "SUPPORTED" if r["estimate"] > 0 and r["ci_lo"] > 0 and a < 0.05 else "NOT SUPPORTED"}
          for (k, r), a in zip(got, adj)}
    r = get(rows, "a55f_main_vqc_vs_lowrank", "delta")
    if r:                                   # Amendment 56: a non-inferiority check, outside the family of four
        holds = r["ci_hi"] < EQUIV
        ev["A-F5"] = {"contrast": r, "margin": EQUIV, "verdict": "HOLDS" if holds else "FAILS",
                      "reading": ("the VQC's lead over a parameter-matched head at five images per class is specific to one "
                                  "design of that head; against a second design with the same 24 parameters it does not "
                                  "lead by a practically relevant amount" if holds else
                                  "the lead holds against two parameter-matched designs" if r["ci_lo"] > 0 else
                                  "not resolved")}
    return ev


# ================================================================== Amendment 57
START = "quantum_vqc_uniform"     # the VQC with its angles started uniform on [0, 2 pi) instead of N(0, 0.1^2)
NS39 = "39_fourier_cpu"           # the sine-cosine model's main-setting CPU runs (Amendment 32)
REUPLOAD = "quantum_reupload"
START_MARGIN = 0.01               # the size of change that extends the test to the other settings
A57A_CLAIMS = (("vqc_vs_matched", None, MATCHED, "VQC - matched"), ("nocnot_vs_vqc", NOCNOT, None, "no-CNOT - VQC"),
               ("sine_vs_vqc", SINE, None, "sine - VQC"), ("sinecosine_vs_vqc", FOURIER, None, "sine-cosine - VQC"))
A57B_CONTRASTS = (("vqc_vs_matched", VQC, MATCHED), ("sine_vs_matched", SINE, MATCHED), ("nocnot_vs_vqc", NOCNOT, VQC),
                  ("nohead_vs_vqc", NOHEAD, VQC), ("unmixed_vs_vqc", UNMIXED, VQC),
                  ("start_vs_vqc", START, VQC))      # every setting since Amendment 59 (written before any long run)


def a57_side(name, arm, rates, u):
    """A learned-projection side of Amendment 57: the random-start VQC, the sine-cosine model, the re-uploading
    circuit (main only), or any arm a55_learned knows."""
    cache = setting("main", cache=True)
    if arm == START:
        t, r = ("a57at", "a57a") if name == "main" else ("a57et", "a57e")
        return view(NS[r], u), want(START, rates.batch(NS[t], name, START), cache if name == "main" else setting(name))
    if name == "main" and arm in (FOURIER, REUPLOAD):
        return view(NS39 if arm == FOURIER else NS31, u), want(arm, MAIN_RATE, cache)
    if arm == REUPLOAD:
        raise SystemExit("the re-uploading circuit was run in the main setting only")
    return a55_learned(name, arm, rates, u)


def a57a_groups(name, rates, u):
    """Part A, learned projection: random start minus near-zero start; and every contrast that has the VQC in it
    with the random-start VQC (delta_1) beside the recorded one (delta_0), on the same draws."""
    new, old = a57_side(name, START, rates, u), a57_side(name, VQC, rates, u)
    g = {f"a57a_{name.lower()}_start": (f"{name}: VQC, random start - near-zero start", "diff",
                                        {"a": new, "b": old}, REGIMES)}
    for tag, a, b, lab in A57A_CLAIMS:
        A, B = (a57_side(name, x, rates, u) if x else None for x in (a, b))
        g[f"a57a_{name.lower()}_{tag}"] = (
            f"{name}: {lab}; delta_1 random start, delta_0 near-zero start (recorded), D", "dd",
            {"a1": A or new, "b1": B or new, "a0": A or old, "b0": B or old}, REGIMES)
    return g


def same_reading(d1, d0):
    return bool(np.sign(d1["estimate"]) == np.sign(d0["estimate"]) and excludes0(d1) == excludes0(d0))


def start_readings(rows, prefix, tags):
    """Per contrast and n: does it read the same with either start? (Amendment 58's rule; the first one beside)"""
    ev = {}
    for tag in tags:
        for n in REGIMES:
            d1, d0, D = (get(rows, f"{prefix}_{tag}", o, n=n) for o in ("delta_1", "delta_0", "D"))
            if d1 and d0 and D:
                ev[f"{prefix} {tag} n={n}"] = {
                    "random_start": d1, "near_zero_start": d0, "D": D,
                    "reading": change_text(d1, d0, D, "the starting angles"),
                    "reading_first_rule": "same with either start" if same_reading(d1, d0) else "depends on the starting angles"}
    return ev


def start_size(rows, analysis):
    """The plan's rule: at which n does the point estimate move by more than 0.01 AUC?"""
    got = {n: get(rows, analysis, "delta", n=n) for n in REGIMES}
    if any(r is None for r in got.values()):
        return None
    return {"moves_more_than_0.01_at_n": [n for n, r in got.items() if abs(r["estimate"]) > START_MARGIN]}


def a57a_evaluate(name, rows):
    pre = f"a57a_{name.lower()}"
    ev = {}
    r5, m100 = get(rows, f"{pre}_start", "delta", n=5), get(rows, f"{pre}_vqc_vs_matched", "delta_1", n=100)
    size = start_size(rows, f"{pre}_start")
    if r5 and size:
        ev[f"{name} random - near-zero start"] = {
            "n=5": r5, "P57-A1": "HOLDS" if r5["ci_lo"] > 0 else "FAILS",
            "P57-A1 reading": ("a random start does better at n = 5" if r5["ci_lo"] > 0 else
                               "no gain above 0.01 AUC from a random start: the readout idea loses support"
                               if r5["ci_hi"] < START_MARGIN else "not resolved"), **size}
        if name == "main":
            yes = bool(size["moves_more_than_0.01_at_n"])
            ev["extension"] = {"extend": yes, "reading": (
                "the starting angles move the VQC by more than 0.01 AUC: run T7EQ, S7E, R7EQ (the other four settings)"
                if yes else "no change above 0.01 AUC at any n: the other settings are not run (the plan's rule)")}
    if m100:
        ev[f"{name} random-start VQC - matched, n=100"] = {"contrast": m100,
                                                           "P57-A2": "FAILS" if m100["ci_lo"] > 0 else "HOLDS"}
    ev.update(start_readings(rows, pre, [t for t, _, _, _ in A57A_CLAIMS]))
    return ev


def a57p_groups(name, rates, u):
    """Part A, frozen PCA projection (main only): the same question where no projection can adapt to the start.
    Every arm at its own tuned rate: 58_pca_retuned (VQC, matched), 74_nohead_pca (no head)."""
    if name != "main":
        raise SystemExit("a57p: the frozen projection was run in the main setting only")
    S, bn = setting("main"), "pca"
    new = (view(NS["a57p"], u), want(START, rates.batch(NS["a57pt"], "main", f"{START}@{bn}"), S, bn=bn))
    old, mat = tuned_side("main", VQC, bn, rates, u), tuned_side("main", MATCHED, bn, rates, u)
    nh = (view(NS["a55b"], u), want(NOHEAD, rates.batch(NS["a55bt"], "main", f"{NOHEAD}@{bn}"), S, bn=bn))
    lab = "delta_1 random start, delta_0 near-zero start, D"
    return {"a57p_main_start": ("main, frozen PCA: VQC, random start - near-zero start", "diff", {"a": new, "b": old}, REGIMES),
            "a57p_main_vqc_vs_matched": (f"main, frozen PCA: VQC - matched; {lab}", "dd",
                                         {"a1": new, "b1": mat, "a0": old, "b0": mat}, REGIMES),
            "a57p_main_nohead_vs_vqc": (f"main, frozen PCA: no head - VQC; {lab}", "dd",
                                        {"a1": nh, "b1": new, "a0": nh, "b0": old}, REGIMES)}


def a57p_evaluate(rows):
    size = start_size(rows, "a57p_main_start")
    if size is None:
        return {}
    return {"main frozen PCA, random - near-zero start": size,
            **start_readings(rows, "a57p_main", ("vqc_vs_matched", "nohead_vs_vqc"))}


def a57c_groups(name, rates, u):
    """Part C (saved runs): the two no-head contrasts Amendment 55 left out, and no head against the random-start
    VQC wherever that was run."""
    nh = a57_side(name, NOHEAD, rates, u)
    g = {f"a57c_{name.lower()}_vs_sinecosine": (f"{name}: no head - sine-cosine", "diff",
                                                {"a": nh, "b": a57_side(name, FOURIER, rates, u)}, REGIMES)}
    if name == "main":
        g["a57c_main_vs_reupload"] = ("main: no head - re-uploading circuit", "diff",
                                      {"a": nh, "b": a57_side(name, REUPLOAD, rates, u)}, REGIMES)
    if name == "main" or os.path.exists(os.path.join(rates.seldir, f"lr_selection_{NS['a57et']}_{name}.json")):
        new, old = a57_side(name, START, rates, u), a57_side(name, VQC, rates, u)
        g[f"a57c_{name.lower()}_nohead_vs_vqc"] = (
            f"{name}: no head - VQC; delta_1 random start, delta_0 near-zero start (recorded), D", "dd",
            {"a1": nh, "b1": new, "a0": nh, "b0": old}, REGIMES)
    return g


def a57c_evaluate(name, rows):
    ev = {}
    for tag, head in (("vs_sinecosine", "sine-cosine"), ("vs_reupload", "re-uploading")):
        for n in REGIMES:
            r = get(rows, f"a57c_{name.lower()}_{tag}", "delta", n=n)
            if r:
                ev[f"{name} {tag} n={n}"] = {"contrast": r, "reading": nohead_reading(r, head)}
    ev.update(start_readings(rows, f"a57c_{name.lower()}", ("nohead_vs_vqc",)))
    return ev


def a57b_groups(name, rates, u):
    """Part B: the contrasts at n = 5 with 1,000 epochs (B_ re-executions) beside the recorded 100."""
    if u:
        raise SystemExit("a57b: the long runs exist at the study's clipping only")
    side = {a: a57_side(name, a, rates, False) for a in dict.fromkeys(x for _, *ab in A57B_CONTRASTS for x in ab)}

    def long_(a):
        return "B_" + side[a][0], side[a][1]
    return {f"a57b_{name.lower()}_{tag}": (
                f"{name}: {tag.replace('_vs_', ' - ')}, n = 5; delta_1 1,000 epochs, delta_0 100 (recorded), D", "dd",
                {"a1": long_(a), "b1": long_(b), "a0": side[a], "b0": side[b]}, (5,))
            for tag, a, b in A57B_CONTRASTS}


def a57b_evaluate(name, rows):
    ev = {}
    for tag, _, _ in A57B_CONTRASTS:
        d1, d0, D = (get(rows, f"a57b_{name.lower()}_{tag}", o) for o in ("delta_1", "delta_0", "D"))
        if not (d1 and d0 and D):
            continue
        same = same_reading(d1, d0)
        ev[f"{name} {tag}"] = {"long": d1, "recorded": d0, "D": D,
                               "reading": change_text(d1, d0, D, "the training budget"),
                               "reading_first_rule": ("robust to the training budget" if same else
                                                      "depends on the training budget")}
        if tag == "nocnot_vs_vqc":
            ev[f"{name} {tag}"]["P57-B"] = "HOLDS" if same else "FAILS"
    return ev


# ================================================================== Amendment 59
NOCNOT_U, UNMIXED_U = "quantum_vqc_nocnot_uniform", "quantum_vqc_unmixed_uniform"
A59_FRESH = (("S-F1", "nohead_vs_start", 5), ("S-F2", "nohead_vs_start", 100), ("S-F3", "start", 20),
             ("S-F4", "start_vs_matched", 20))
CONFIRMATORY = {"a55f": "confirmatory family of 4, Amendment 55", "a59f": "confirmatory family of 4, Amendment 59",
                "a60f": "confirmatory family of 4, Amendment 60"}


def a59_side(name, arm, rates, u):
    """The random-start circuits of Amendment 59, or any arm a57_side knows."""
    if arm in (NOCNOT_U, UNMIXED_U):
        t, r = ("a59at", "a59a") if name == "main" else ("a59et", "a59e")
        return view(NS[r], u), want(arm, rates.batch(NS[t], name, arm),
                                    setting("main", cache=True) if name == "main" else setting(name))
    return a57_side(name, arm, rates, u)


A59_ARMS = (("nocnot", NOCNOT_U, NOCNOT, "no-CNOT"), ("unmixed", UNMIXED_U, UNMIXED, "changed readout"))


def a59a_groups(name, rates, u):
    """Part A: each circuit against itself with the two starts; against the VQC with BOTH circuits random
    (delta_1) and both near zero (delta_0); and no head against it with either start."""
    vq1, vq0, nh = (a59_side(name, x, rates, u) for x in (START, VQC, NOHEAD))
    pre, lab, g = f"a59a_{name.lower()}", "delta_1 both random starts, delta_0 both near-zero starts, D", {}
    side = {t: (a59_side(name, new, rates, u), a59_side(name, old, rates, u)) for t, new, old, _ in A59_ARMS}
    for t, _, _, txt in A59_ARMS:
        s1, s0 = side[t]
        g[f"{pre}_{t}_start"] = (f"{name}: {txt}, random start - near-zero start", "diff", {"a": s1, "b": s0}, REGIMES)
        g[f"{pre}_{t}_vs_vqc"] = (f"{name}: {txt} - VQC; {lab}", "dd", {"a1": s1, "b1": vq1, "a0": s0, "b0": vq0}, REGIMES)
        g[f"{pre}_nohead_vs_{t}"] = (f"{name}: no head - {txt}; delta_1 random start, delta_0 near-zero start, D", "dd",
                                     {"a1": nh, "b1": s1, "a0": nh, "b0": s0}, REGIMES)
    (n1, n0), (m1, m0) = side["nocnot"], side["unmixed"]
    g[f"{pre}_nocnot_vs_unmixed"] = (f"{name}: no-CNOT - changed readout; {lab}", "dd",
                                     {"a1": n1, "b1": m1, "a0": n0, "b0": m0}, REGIMES)
    return g


def a59a_evaluate(name, rows):
    pre, ev = f"a59a_{name.lower()}", {}
    s5, size = get(rows, f"{pre}_nocnot_start", "delta"), start_size(rows, f"{pre}_nocnot_start")
    if s5 and size:
        ev[f"{name} no-CNOT, random - near-zero start"] = {"n=5": s5, **size}
        if name == "main":
            ev[f"{name} no-CNOT, random - near-zero start"]["P59-A1"] = "HOLDS" if s5["ci_hi"] < 0 else "FAILS"
    c5 = get(rows, f"{pre}_nocnot_vs_vqc", "delta_1")
    if c5:
        ev[f"{name} no-CNOT - VQC, both from random starts, n=5"] = {
            "contrast": c5, "P59-A2" if name == "main" else "P59-A5": "HOLDS" if c5["ci_lo"] > 0 else "FAILS"}
    u5 = get(rows, f"{pre}_unmixed_vs_vqc", "D")
    if u5:
        ev[f"{name} changed readout - VQC, n=5: gain from random starts - gain from near-zero starts"] = {
            "D": u5, "P59-A3" if name == "main" else "P60-B": "HOLDS" if u5["ci_hi"] < 0 else "FAILS"}
    tags = [x for t, _, _, _ in A59_ARMS for x in (f"{t}_vs_vqc", f"nohead_vs_{t}")]
    ev.update(start_readings(rows, pre, tags + ["nocnot_vs_unmixed"]))
    return ev


def a59s_sides(rates, u, name="main"):
    """n = 5, one setting: the three circuits from both starts, six sides on common draws."""
    arms = {"random": (UNMIXED_U, START, NOCNOT_U), "near zero": (UNMIXED, VQC, NOCNOT)}
    return {f"{t}|{st}": a59_side(name, a, rates, u) for st, xs in arms.items() for t, a in zip(("um", "vq", "nc"), xs)}


STARTS = ("random", "near zero")


def comb_share2(A):
    """Per start: readout = changed readout - VQC, deficit = no-CNOT - VQC, half = readout - deficit / 2."""
    A = {t: ft._nanmean(a) for t, a in A.items()}
    ro = np.array([A[f"um|{x}"] - A[f"vq|{x}"] for x in STARTS])
    de = np.array([A[f"nc|{x}"] - A[f"vq|{x}"] for x in STARTS])
    return np.concatenate([ro, de, ro - de / 2])


COMB["share2"] = comb_share2
STATS["share2"] = (lambda cell, idx, ss: comb_share2(aucs(cell, idx, ss)),
                   tuple(f"{o}|{x}" for o in ("readout", "deficit", "half") for x in STARTS))


def a59s_evaluate(obs, reps, B):
    o, r = ft._nanmean(np.stack(obs), 0), ft._nanmean(np.stack(reps), 0)
    k, ev = len(STARTS), {}
    for i, x in enumerate(STARTS):
        ro, de, ha = (ft.ci_p(o[j * k + i], r[:, j * k + i], B) for j in range(3))
        rem = ft.ci_p(o[k + i] - o[i], r[:, k + i] - r[:, i], B)
        e = {"readout (changed readout - VQC)": ro, "deficit (no-CNOT - VQC)": de, "readout - deficit/2": ha,
             "remaining (no-CNOT - changed readout)": rem, "reading": share_reading(ro, de, ha, rem)}
        if x == "random":
            e["P59-A4"] = "HOLDS" if de["ci_lo"] > 0 and ha["ci_hi"] < 0 else "FAILS"
        if de["ci_lo"] > 0:
            q = r[:, i] / r[:, k + i]
            e["share explained"] = f"{o[i] / o[k + i]:.2f} [{np.nanquantile(q, .025):.2f}, {np.nanquantile(q, .975):.2f}]"
        ev[x] = e
    e = {}
    for j, t in enumerate(("readout", "deficit")):
        e[f"{t}: random - near zero"] = ft.ci_p(o[j * k] - o[j * k + 1], r[:, j * k] - r[:, j * k + 1], B)
    ev["random against near zero"] = e
    return ev


def a59r_groups(name, rates, u):
    """Part C, E5: Amendment 57's comparison split into the start (both at the random start's rate) and the rate."""
    if name != "E5":
        raise SystemExit("a59r: E5 only, the one setting where the two starts selected different rates")
    new, old = a57_side(name, START, rates, u), a57_side(name, VQC, rates, u)
    same = view(NS["a59r"], u), want(VQC, rates.batch(NS["a57et"], name, START), setting(name))
    nh = a57_side(name, NOHEAD, rates, u)
    return {"a59r_e5_start": ("E5: VQC, random start - near-zero start, both at the random start's rate", "diff",
                              {"a": new, "b": same}, REGIMES),
            "a59r_e5_rate": ("E5: near-zero VQC, the random start's rate - its own rate", "diff",
                             {"a": same, "b": old}, REGIMES),
            "a59r_e5_nohead": ("E5: no head - near-zero VQC at the random start's rate", "diff",
                               {"a": nh, "b": same}, REGIMES)}


def a59r_check(ctx, rates):
    """n = 5 of 88_e5_same_rate repeats Amendment 43's E5 runs of the VQC (55_rate_n5): the same configuration recorded
    by another commit must give the same test AUC to the last bit. Returns (runs compared, runs that differ)."""
    side = want(VQC, rates.batch(NS["a57et"], "E5", START), setting("E5"))
    if not ctx.shards.load_all(NS["a43"]):                    # R43Q has not run yet
        return 0, 0
    x, y = pick(ctx, NS["a59r"], side, 5), pick(ctx, NS["a43"], side, 5)
    pairs = [(x[d][s], y[d][s]) for d in x for s in x[d] if d in y and s in y[d]]
    return len(pairs), sum(any(p["metrics"][m] != q["metrics"][m] for m in ("auc", "macro_f1")) for p, q in pairs)


def a59r_evaluate(name, rows):
    ev = {}
    for n in REGIMES:
        s, r = (get(rows, f"a59r_e5_{t}", "delta", n=n) for t in ("start", "rate"))
        if s and r:
            ev[f"E5 n={n}"] = {"start, same rate": s, "rate, same start": r, "reading": (
                ("an effect of the starting angles is shown at the same rate" if excludes0(s) else
                 "no effect of the starting angles is shown at the same rate")
                + ("; an effect of the rate is shown" if excludes0(r) else "; no effect of the rate is shown"))}
            if n == 100:
                ev[f"E5 n={n}"]["P59-C"] = "FAILS" if s["ci_hi"] < 0 else "HOLDS"
    return ev


def a59f_groups(name, rates, u):
    """Part B: the random-start VQC on the fresh seeds, main setting: the confirmatory part."""
    if name != "main":
        raise SystemExit("a59f: the fresh seeds exist in the main setting only")
    S, seeds = setting("main", cache=True), fresh_seeds()

    def old(arm):
        if arm in (NOHEAD, LOWRANK):
            return view(NS["a55f"], u), want(arm, rates.batch(NS["a55at"], "main", arm), S, seeds=seeds)
        return view(NS44, u), want(arm, MAIN_RATE, S, seeds=seeds)
    new = view(NS["a59f"], u), want(START, rates.batch(NS["a57at"], "main", START), S, seeds=seeds)
    return {f"a59f_main_{t}": (f"fresh seeds: {lab}", "diff", {"a": a, "b": b}, REGIMES) for t, lab, a, b in (
        ("start", "VQC, random start - near-zero start", new, old(VQC)),
        ("nohead_vs_start", "no head - random-start VQC", old(NOHEAD), new),
        ("start_vs_matched", "random-start VQC - matched", new, old(MATCHED)),
        ("start_vs_lowrank", "random-start VQC - low-rank k = 2", new, old(LOWRANK)))}


def a59f_evaluate(rows):
    got = [(k, get(rows, f"a59f_main_{tag}", "delta", n=n)) for k, tag, n in A59_FRESH]
    if any(r is None for _, r in got):
        return {}
    adj = ft.benjamini_hochberg([r["p"] for _, r in got], len(got))
    return {k: {"contrast": r, "p_adj_family_of_4": float(a),
                "verdict": "SUPPORTED" if r["estimate"] > 0 and r["ci_lo"] > 0 and a < 0.05 else "NOT SUPPORTED"}
            for (k, r), a in zip(got, adj)}



# ================================================================== Amendment 60
A60_FRESH = (("E-F1", "start_vs_matched", 5), ("E-F2", "start_vs_matched", 20), ("E-F3", "start", 20),
             ("E-F4", "nohead_vs_start", 100))
A60B_CONTRASTS = (("nocnot_vs_vqc", NOCNOT_U, START), ("unmixed_vs_vqc", UNMIXED_U, START), ("nohead_vs_vqc", NOHEAD, START),
                  ("vqc_vs_matched", START, MATCHED))
A60_WHERE = SETTINGS + ("all five",)


def a60s_sides(rates, u):
    """n = 5: the three circuits from both starts in every setting, thirty sides on common draws."""
    return {f"{k}|{name}": v for name in SETTINGS for k, v in a59s_sides(rates, u, name).items()}


def comb_share_all(A):
    """Per start and setting, then averaged over the settings: readout, deficit, and readout - deficit / 2."""
    A = {t: ft._nanmean(a) for t, a in A.items()}
    out = []
    for x in STARTS:
        ro = np.array([A[f"um|{x}|{s}"] - A[f"vq|{x}|{s}"] for s in SETTINGS])
        de = np.array([A[f"nc|{x}|{s}"] - A[f"vq|{x}|{s}"] for s in SETTINGS])
        ro, de = np.append(ro, ro.mean()), np.append(de, de.mean())
        out += [ro, de, ro - de / 2]
    return np.concatenate(out)


COMB["share_all"] = comb_share_all
STATS["share_all"] = (lambda cell, idx, ss: comb_share_all(aucs(cell, idx, ss)),
                      tuple(f"{o}|{x}|{s}" for x in STARTS for o in ("readout", "deficit", "half") for s in A60_WHERE))


def a60s_evaluate(obs, reps, B):
    o, r = ft._nanmean(np.stack(obs), 0), ft._nanmean(np.stack(reps), 0)
    at = {name: i for i, name in enumerate(STATS["share_all"][1])}
    ev = {}
    for s in A60_WHERE:
        for x in STARTS:
            i, j, h = (at[f"{q}|{x}|{s}"] for q in ("readout", "deficit", "half"))
            ro, de, ha = (ft.ci_p(o[q], r[:, q], B) for q in (i, j, h))
            rem = ft.ci_p(o[j] - o[i], r[:, j] - r[:, i], B)
            e = {"readout (changed readout - VQC)": ro, "deficit (no-CNOT - VQC)": de, "readout - deficit/2": ha,
                 "remaining (no-CNOT - changed readout)": rem, "reading": share_reading(ro, de, ha, rem)}
            if x == "random" and s == "all five":
                e["P60-A"] = "HOLDS" if de["ci_lo"] > 0 and ha["ci_hi"] < 0 else "FAILS"
            if de["ci_lo"] > 0:
                q = r[:, i] / r[:, j]
                e["share explained"] = f"{o[i] / o[j]:.2f} [{np.nanquantile(q, .025):.2f}, {np.nanquantile(q, .975):.2f}]"
            ev[f"{s}, {x} start"] = e
    return ev


def a60f_groups(name, rates, u):
    """Part B: E1 on the fresh seeds (confirmatory). Every arm at the rate already selected for it in E1."""
    if name != "E1":
        raise SystemExit("a60f: E1 only")
    S, seeds, ns = setting(name), fresh_seeds(), view(NS["a60f"], u)
    vq0, m = (want(a, rates.learned(name, a), S, seeds=seeds) for a in (VQC, MATCHED))
    nh, lr = (want(a, rates.batch(NS["a55at"], name, a), S, seeds=seeds) for a in (NOHEAD, LOWRANK))
    vq1 = want(START, rates.batch(NS["a57et"], name, START), S, seeds=seeds)
    return {f"a60f_e1_{t}": (f"E1, fresh seeds: {lab}", "diff", {"a": (ns, a), "b": (ns, b)}, REGIMES) for t, lab, a, b in (
        ("start_vs_matched", "random-start VQC - matched", vq1, m),
        ("start", "VQC, random start - near-zero start", vq1, vq0),
        ("nohead_vs_start", "no head - random-start VQC", nh, vq1),
        ("start_vs_lowrank", "random-start VQC - low-rank k = 2", vq1, lr),
        ("vqc_vs_matched", "near-zero VQC - matched", vq0, m))}


def a60f_evaluate(rows, main_rows=None):
    """The family of four; beside each, its adjusted p over the eight fresh-seed claims of Amendments 59 and 60."""
    got = [(k, get(rows, f"a60f_e1_{tag}", "delta", n=n)) for k, tag, n in A60_FRESH]
    if any(r is None for _, r in got):
        return {}
    p = [r["p"] for _, r in got]
    adj = ft.benjamini_hochberg(p, 4)
    other = [get(main_rows or [], f"a59f_main_{tag}", "delta", n=n) for _, tag, n in A59_FRESH]
    adj8 = None if any(r is None for r in other) else ft.benjamini_hochberg(p + [r["p"] for r in other], 8)
    ev = {}
    for i, (k, r) in enumerate(got):
        w = get(rows, r["analysis"], "delta", n=int(r["row"].split("=")[1]), subset=f"without_{LEAVE_OUT}")
        ev[k] = {"contrast": r, "p_adj_family_of_4": float(adj[i]),
                 "p_adj_over_8_with_Amendment_59": float(adj8[i]) if adj8 is not None else "Z9F has not run",
                 "verdict": "SUPPORTED" if r["estimate"] > 0 and r["ci_lo"] > 0 and adj[i] < 0.05 else "NOT SUPPORTED"}
        if w:
            ev[k]["without BloodMNIST (description)"] = w
    return ev


def a60b_groups(name, rates, u):
    """Part C: the random-start circuits at n = 5 with 1,000 epochs beside the recorded 100."""
    if u:
        raise SystemExit("a60b: the long runs exist at the study's clipping only")
    side = {a: a59_side(name, a, rates, False) for a in dict.fromkeys(x for _, *c in A60B_CONTRASTS for x in c)}

    def long_(a):
        return "B_" + side[a][0], side[a][1]
    return {f"a60b_{name.lower()}_{tag}": (
                f"{name}: {tag.replace('_vs_', ' - ')}, circuits from random starts, n = 5; delta_1 1,000 epochs, delta_0 100 "
                f"(recorded), D", "dd", {"a1": long_(a), "b1": long_(b), "a0": side[a], "b0": side[b]}, (5,))
            for tag, a, b in A60B_CONTRASTS}


def a60b_evaluate(name, rows):
    ev = {}
    for tag, _, _ in A60B_CONTRASTS:
        d1, d0, D = (get(rows, f"a60b_{name.lower()}_{tag}", o) for o in ("delta_1", "delta_0", "D"))
        if d1 and d0 and D:
            ev[f"{name} {tag}, random starts"] = {"long": d1, "recorded": d0, "D": D,
                                                  "reading": change_text(d1, d0, D, "the training budget")}
            if tag == "nocnot_vs_vqc":
                ev[f"{name} {tag}, random starts"]["P60-C"] = "HOLDS" if same_reading(d1, d0) else "FAILS"
    return ev


# ================================================================== clinical metrics (descriptive)
def clinical_family(ctx, groups, B, workers, cache_dir):
    """clinical_metrics.py's metrics and bootstrap on the cells of every contrast of the family."""
    cm = importlib.import_module("clinical_metrics")
    pos = cm.positives()
    cm.POS.update(pos)
    os.makedirs(cache_dir, exist_ok=True)
    rows = []
    for name, (label, stat, sides, regimes) in groups.items():
        pairs = {"": ("a", "b")} if stat == "diff" else {"[1]": ("a1", "b1"), "[0]": ("a0", "b0")}
        for suf, (ta, tb) in pairs.items():
            g = name + suf
            cells = load_cells(ctx, {"a": sides[ta], "b": sides[tb]}, regimes, g)
            seeds = [cm.cell_seed("batch|" + g, c) for c in cells]
            paths = [os.path.join(cache_dir, f"clin_{cell_hash(c, 'clinical', B, sd)}.npz")
                     for c, sd in zip(cells, seeds)]
            todo = [i for i, p in enumerate(paths) if not os.path.exists(p)]
            t0 = time.time()
            jobs = [(cells[i], B, seeds[i], pos) for i in todo]
            if jobs:
                if workers > 1:
                    with ProcessPoolExecutor(min(workers, len(jobs))) as ex:
                        res = list(ex.map(cm._job, jobs))
                else:
                    res = [cm._job(j) for j in jobs]
                for i, (o, r) in zip(todo, res):
                    np.savez(paths[i], obs=o, reps=r)
            obs, reps = [], []
            for p in paths:
                z = np.load(p)
                obs.append(z["obs"])
                reps.append(z["reps"])
            print(f"  {g:34s} clinical: computed {len(todo)} of {len(cells)} cells in {time.time() - t0:.0f}s",
                  flush=True)
            lab = label + ({"[1]": " - first inner contrast", "[0]": " - second inner contrast"}.get(suf, "")
                           + f" ({ta} - {tb})")
            rows += cm.summarise(ft, g, (cells, obs, reps, lab), B)
    return rows


# ================================================================== main
FAMILIES = {"a43": a43_groups, "a44a": a44a_groups, "a44r": a44r_groups, "a45": a45_groups, "a46p1": a46p1_groups,
            "a46p3": a46p3_groups, "a47": a47_groups, "a49a": a49a_groups, "a52": a52_groups,
            "a53": a53_groups, "a55a": a55a_groups, "a55b": a55b_groups, "a55c": a55c_groups, "a55f": a55f_groups,
            "a57a": a57a_groups, "a57p": a57p_groups, "a57c": a57c_groups, "a57b": a57b_groups,
            "a59a": a59a_groups, "a59r": a59r_groups, "a59f": a59f_groups,
            "a60f": a60f_groups, "a60b": a60b_groups}


def views_of(family, name, rates):
    """The sources whose X_ view a family reads in its pass without clipping, from the family's own groups, so the
    list cannot differ from what the analysis opens. Building a view reads every record of its source again; the
    notebook built all eight or more for every role, though a role reads only some of them."""
    if family == "a55s":
        out = set()
        for st in SETTINGS:
            out |= set(views_of("a55c", st, rates))
        return sorted(out)
    if family == "a59s":
        return sorted({ns[2:] for ns, _ in a59s_sides(rates, True).values()})
    if family == "a60s":
        return sorted({ns[2:] for ns, _ in a60s_sides(rates, True).values()})
    groups = FAMILIES[family](name, rates, True)
    return sorted({ns[2:] for _, _, sides, _ in groups.values() for ns, _ in sides.values() if ns.startswith("X_")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True,
                    choices=sorted(FAMILIES) + ["a44b", "a44c", "a49b", "a52t", "a53t", "a55s", "a59s", "a60s"])
    ap.add_argument("--setting", default=None, choices=SETTINGS)
    ap.add_argument("--selection-dir", required=True)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--sat-dir", default=None, help="a44c: where the 53_pca_scaled saturation summaries are")
    ap.add_argument("--part1", default=None, help="a46p3: the json of a46p1 for the same setting (recorded); a60f: a59f's, main")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--B", type=int, default=ft.B_DEFAULT)
    ap.add_argument("--unclipped", action="store_true")
    ap.add_argument("--clinical", action="store_true",
                    help="the clinical metrics of the family's contrasts (descriptive; recorded runs)")
    ap.add_argument("--list-views", action="store_true",
                    help="print the X_ views the family reads in its pass without clipping, and stop")
    args = ap.parse_args()
    if args.list_views:
        print("VIEWS " + " ".join(views_of(args.family, args.setting, Rates(args.selection_dir, ft.Ctx().config.ARTIFACT_ROOT))))
        return
    if args.clinical and (args.unclipped or args.family not in FAMILIES):
        raise SystemExit("--clinical: recorded runs, and a family of AUC contrasts")
    ctx = ft.Ctx()
    root = ctx.config.ARTIFACT_ROOT
    rates = Rates(args.selection_dir, root)
    suffix = "_unclipped" if args.unclipped else ""
    if args.B != ft.B_DEFAULT:
        print(f"!!! B={args.B}: TESTING ONLY - do not quote these numbers !!!")
    head = f"{args.family}{' ' + args.setting if args.setting else ''}{' WITHOUT CLIPPING' if args.unclipped else ''}"
    print(f"AMENDMENTS 43-49 | {head} | B={args.B} | sha={ctx.config.git_sha()[:8]} "
          f"({CONFIRMATORY.get(args.family, 'exploratory')})", flush=True)

    result = {"family": args.family, "setting": args.setting, "B": args.B, "git_sha": ctx.config.git_sha(),
              "unclipped": args.unclipped}
    if args.family == "a44b":
        v, reruns = a44b_verdicts(rates)
        for key, e in v.items():
            print(f"  {key:44s} selected {e['selected']:.0e}  used {e['used']:.0e}  B-P1 {e['B-P1']}")
        result.update(verdicts=v, reruns=reruns)
        print(f"  re-runs needed (58_pca_retuned): {len(reruns)}")
    elif args.family == "a52t":
        table = a52_table(ctx, rates)
        reruns = [e for e in table if e["differs"]]
        for e in table:
            print(f"  {e['setting']:5s} {e['arm']}@{e['bn']:12s} n={e['n']:<3d} pooled {e['pooled']:.0e} "
                  f"per-n {e['pern']:.0e}  val gain {e['val_gain']:+.4f}{'  RE-RUN' if e['differs'] else ''}")
        q = sum(1 for e in reruns if e["arm"] == VQC)
        print(f"  re-runs (68_pca_pern): {len(reruns)} label-n cells ({q} VQC, {len(reruns) - q} matched), "
              f"{len(reruns) * SEEDS * 4} runs")
        result.update(table=table, reruns=reruns, predictions=a52_predictions(table))
    elif args.family == "a53t":
        table = a53_table(ctx, rates)
        reruns = [e for e in table if e["differs"]]
        for e in table:
            print(f"  {e['setting']:5s} {e['arm']:24s} n={e['n']:<3d} pooled {e['pooled']:.0e} per-n {e['pern']:.0e}"
                  f"  val gain {e['val_gain']:+.4f}{'  RE-RUN' if e['differs'] else ''}")
        q = sum(1 for e in reruns if e["arm"] == VQC)
        print(f"  re-runs (69_learned_pern): {len(reruns)} arm-n cells ({q} VQC, {len(reruns) - q} matched), "
              f"{len(reruns) * SEEDS * 4} runs")
        result.update(table=table, reruns=reruns, predictions=a53_predictions(table))
    elif args.family == "a44c":
        v = a44c_verdicts(args.sat_dir or os.path.join(root, "saturation"))
        for name, e in v.items():
            print(f"  {name:5s} " + json.dumps(e))
        result["verdicts"] = v
    elif args.family == "a55s":
        args.cache_dir = args.cache_dir or os.path.join(root, "batch_stats_cache")
        cells = a55s_cells(ctx, rates, args.unclipped)
        ev = a55s_evaluate(*compute("a55s", cells, "share", args.B, args.workers, args.cache_dir), args.B)
        result["evaluation"] = ev
        print("\na55s: DOES THE READOUT EXPLAIN THE DEFICIT? n = 5 (B-P3, Amendment 58; exploratory)")
        for x, e in ev.items():
            print(f"{x}: " + json.dumps({k: (show(v) if isinstance(v, dict) else v) for k, v in e.items()}))
    elif args.family == "a59s":
        args.cache_dir = args.cache_dir or os.path.join(root, "batch_stats_cache")
        cells = load_cells(ctx, a59s_sides(rates, args.unclipped), (5,), "a59s")
        ev = a59s_evaluate(*compute("a59s", cells, "share2", args.B, args.workers, args.cache_dir), args.B)
        result["evaluation"] = ev
        print("\na59s: DOES THE READOUT EXPLAIN THE DEFICIT FROM EITHER START? main, n = 5 (Amendment 59; exploratory)")
        for x, e in ev.items():
            print(f"{x}: " + json.dumps({k: (show(v) if isinstance(v, dict) else v) for k, v in e.items()}))
    elif args.family == "a60s":
        args.cache_dir = args.cache_dir or os.path.join(root, "batch_stats_cache")
        cells = load_cells(ctx, a60s_sides(rates, args.unclipped), (5,), "a60s")
        ev = a60s_evaluate(*compute("a60s", cells, "share_all", args.B, args.workers, args.cache_dir), args.B)
        result["evaluation"] = ev
        print("\na60s: THE READOUT'S SHARE FROM EITHER START, FIVE SETTINGS, n = 5 (Amendment 60; exploratory)")
        for x, e in ev.items():
            print(f"{x}: " + json.dumps({k: (show(v) if isinstance(v, dict) else v) for k, v in e.items()}))
    elif args.family == "a49b":
        if args.unclipped:
            raise SystemExit("a49b reads stored predictions; its runs are the recorded ones (no clipping view)")
        result["result"] = a49b(ctx, args.setting, rates, args.B)
    else:
        if not args.setting:
            raise SystemExit("--setting is needed")
        if args.family == "a49a" and args.setting != "main" and args.setting not in ("E6", "E1", "E2", "E5"):
            raise SystemExit("a49a: main or an E-setting")
        args.cache_dir = args.cache_dir or os.path.join(root, "batch_stats_cache")
        groups = FAMILIES[args.family](args.setting, rates, args.unclipped)
        if args.clinical:
            rows = clinical_family(ctx, groups, args.B, args.workers, args.cache_dir + "_clinical")
            result.update(rows=rows, clinical=True)
            out = os.path.join(root, f"batch_clinical_{args.family}_{args.setting}.json")
            with open(out, "w") as f:
                json.dump(result, f, indent=1, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
            print(f"\nWritten: {out}")
            return
        rows = run_family_groups(ctx, groups, args)
        result["rows"] = rows
        ev = {}
        if args.family == "a43":
            ev = a43_evaluate(args.setting, rows)
        elif args.family == "a45":
            ev = a45_evaluate(args.setting, rows)
        elif args.family == "a44r":
            ev = a44r_evaluate(args.setting, rows)
        elif args.family == "a52":
            ev = a52_evaluate(args.setting, rows, rates)
        elif args.family == "a53":
            ev = a53_evaluate(args.setting, rows, rates)
        elif args.family == "a46p1":
            ev = a46p1_evaluate(args.setting, rows)
        elif args.family == "a46p3":
            p1 = read_json(args.part1, "a46p1 result") if args.part1 else {}
            ev = a46p3_evaluate(args.setting, rows, p1.get("evaluation", {}))
        elif args.family == "a47":
            ev = a47_evaluate(args.setting, rows)
        elif args.family in ("a55a", "a55b", "a55c"):
            ev = {"a55a": a55a_evaluate, "a55b": a55b_evaluate, "a55c": a55c_evaluate}[args.family](args.setting, rows)
        elif args.family == "a55f":
            ev = a55f_evaluate(rows)
        elif args.family == "a59f":
            ev = a59f_evaluate(rows)
        elif args.family == "a60f":
            p = (args.part1 or "").replace(".json", "_unclipped.json" if args.unclipped else ".json")
            ev = a60f_evaluate(rows, read_json(p, "a59f result")["rows"] if p else None)
        elif args.family == "a60b":
            ev = a60b_evaluate(args.setting, rows)
        elif args.family in ("a59a", "a59r"):
            ev = {"a59a": a59a_evaluate, "a59r": a59r_evaluate}[args.family](args.setting, rows)
            if args.family == "a59r" and not args.unclipped:
                k, bad = a59r_check(ctx, rates)
                ev["n=5 against 55_rate_n5 (the same configuration, another commit)"] = {
                    "runs_compared": k, "runs_that_differ": bad,
                    "note": "R43Q has not run: Z9R again after it" if not k else
                            "identical" if not bad else "STOP: send this output"}
        elif args.family == "a57p":
            ev = a57p_evaluate(rows)
        elif args.family in ("a57a", "a57b", "a57c"):
            ev = {"a57a": a57a_evaluate, "a57b": a57b_evaluate, "a57c": a57c_evaluate}[args.family](args.setting, rows)
        result["evaluation"] = ev
        print("\n" + "=" * 78 + f"\n{args.family} {args.setting}: PREDICTIONS AND READINGS "
              f"({CONFIRMATORY.get(args.family, 'exploratory')})\n" + "=" * 78)
        for key, e in ev.items():
            print(f"{key}: " + json.dumps({k: (show(v) if isinstance(v, dict) and "ci_lo" in v else v)
                                           for k, v in e.items()}))
    out = os.path.join(root, f"batch_{args.family}{'_' + args.setting if args.setting else ''}{suffix}.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=1, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
    print(f"\nWritten: {out}")


if __name__ == "__main__":
    main()
