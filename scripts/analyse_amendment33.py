"""
AMENDMENT 33 - WHAT EXPLAINS THE GAIN (R2-R5, E3, E4). Exploratory, every part.

    python scripts/analyse_amendment33.py selection-check            # selections, recorded vs unclipped
    python scripts/analyse_amendment33.py contrasts --workers 7      # recorded runs (B = 2000)
    python scripts/analyse_amendment33.py contrasts --unclipped --workers 7 --reuse-from <recorded cache>
    ... --only g1,g2   compute these groups into the cache and stop (to split a pass over sessions)
    python scripts/analyse_amendment33.py outcome                    # the outcome table of section 8
    python scripts/analyse_amendment33.py outcome --unclipped        # the same, every input without clipping

Written on 10 December 2026, after every stage-1 run and its re-execution had
finished and BEFORE any test metric of 41_reg_main or 43_new_arms was read. The
details this script fixes that the amendment leaves open are recorded in
docs/analysis_plan.md ("Record of 10 December 2026") in the same commit.

WHAT IS COMPARED
----------------
Every side of every contrast is one arm, at a learning rate of 1e-2, with the
squash, d = 4, trained on Colab CPU (AMD EPYC 7B12). The 28-px baselines are the
existing CPU runs, as the amendment fixes (section 1, "Device pairing"):

    quantum_vqc at default            31_entangling_range  (lrh = lrq = 1e-02)
    matched_param_fullrank at default 32_squash            (notanh = 0, the squash kept)
    fourier_rff at default            39_fourier_cpu       (no notanh key, lrh = 1e-02)

An arm "at its best" is, AT EACH n SEPARATELY, the setting that arm selected on
the tuning seeds (artifacts/reg_selection.json, written by
src/18_regularisation_selection.py on 10 December): its 41_reg_main runs where
the selection is not `default`, and its baseline runs above where it is. The
new arms (matched_bounded, matched_sine, quantum_vqc_frozen,
quantum_vqc_nocnot) come from 43_new_arms at the rate each selected in
42_lr_new_arms (artifacts/lr_selection_42_lr_new_arms.json).

So the two sides of a contrast differ only in the thing under test: the
regulariser (R2, R3), the head's output nonlinearity (R4, R5) or the circuit
(E3, E4). Seeds, cells, feature caches, batch order, initial weights (the new
heads are subclasses that draw the same initial weights), learning rate,
epochs, patience, clipping, checkpoint rule and device are the same.

A side is selected by an explicit predicate on the run's keys, and a selection
that matches two runs of one (dataset, n, seed) stops the script: nothing is
paired by accident. A contrast is computed only when all 20 cells have all 40
confirmatory seeds on both sides (14_exploratory_table.run_group enforces it).

GROUPS (each over n = 5, 10, 20, 50, 100; BH within each, m = 5)
------------------------------------------------------------------
    reference_vqc_vs_matched   VQC default - matched default (the CPU primary; reference only)
  R2
    reg_best_vs_best           VQC at its best - matched at its best      ("the fair contest")
    reg_sufficiency            matched at its best - matched at default
    reg_vqc_gain               VQC at its best - VQC at default
    reg_vqc_default_vs_matched_best   VQC at default - matched at its best (criterion, part 2)
  R3
    fourier_reg_vs_vqc         sine-cosine at its best - VQC at default
    fourier_reg_gain           sine-cosine at its best - sine-cosine at default
  R4
    bounded_matched_gain       bounded matched - matched (both default)
    vqc_vs_bounded             VQC - bounded matched
  R5
    sine_vs_matched            sine matched - GELU matched
    vqc_vs_sine                VQC - sine matched
  E4
    trained_vs_frozen_circuit  VQC - frozen-circuit VQC
  E3
    nocnot_vs_vqc              no-CNOT VQC - VQC
    nocnot_vs_matched          no-CNOT VQC - matched

Where an arm selected `default` at some n, "at its best" and "at default" are
the same runs there, so a contrast between them is exactly zero at that n
(estimate 0, p = 1). That is the truth, not a gap in the data.

Every group also reports (descriptive, never a criterion; Amendment 33, section 1):
  - per-dataset rows: each (dataset, n) cell alone, from the same bootstrap draws;
  - the pooled contrast WITHOUT BloodMNIST, as a stated sensitivity: the equal-
    weight mean of the other three cells, from the same draws, BH within its
    own five rows.

METHOD
------
The engine of 14_exploratory_table.py, unchanged: nested bootstrap over test
images and seeds within each cell, equal weight per cell, B = 2000,
+1-corrected two-sided p-values, the metric self-check against scikit-learn on
every run. Runs are paired on (dataset, n, seed) and the test labels are
checked equal. Group names fix the bootstrap seeds, so the recorded and the
unclipped analyses use identical draws.

RUN TIME AND THE CACHE (added 11 December 2026, before any unclipped result)
------------------------------------------------------------------------------
On Colab CPU (8 cores) one group takes about 45 minutes, so a pass is about
11 hours. Three things keep that manageable, none of which changes a number:
  --cache-dir  the per-group results (observed statistic and the B replicates
               of every cell) are written there as each group finishes; on
               Drive, a lost session loses at most one group.
  --only       computes just the named groups and stops, so a pass can be split
               across sessions; a last run with every group cached prints all.
  --reuse-from (unclipped only) a cell whose test probabilities, labels and
               seeds are identical to the same cell of the recorded pass is
               taken from the recorded cache instead of being recomputed. The
               bootstrap seed depends only on the group and the cell, so the
               replicates would be identical bit for bit; only cells that
               contain an unclipped re-execution are computed again.

--unclipped runs the same groups on the views X_<namespace>
(scripts/build_unclipped_view.py --build): every run, with its unclipped CPU
re-execution in place where clipping acted. The SELECTIONS stay those of the
procedure (made from the recorded tuning runs); `selection-check` reports
whether the unclipped tuning runs would have selected anything different.

PREDICTIONS AND CRITERIA (Amendment 33, sections 3-7, written 9 December)
-------------------------------------------------------------------------
Evaluated mechanically in `report_predictions`, from the n = 5 rows (n = 100
where stated). Each criterion is printed with the numbers it used.
"""
import argparse
import importlib
import importlib.util
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
ex = importlib.import_module("14_exploratory_table")
ft = ex.ft

NS31, NS32, NS39 = "31_entangling_range", "32_squash", "39_fourier_cpu"
NS_MAIN, NS_NEW, NS_TUNE, NS_LR = "41_reg_main", "43_new_arms", "40_reg_tuning", "42_lr_new_arms"
RATE = "1e-02"                       # the tuned rate of the three study arms (Amendment 3a)
VQC, MATCHED, FOURIER = "quantum_vqc", "matched_param_fullrank", "fourier_rff"
BOUNDED, SINE, FROZEN, NOCNOT = "matched_bounded", "matched_sine", "quantum_vqc_frozen", "quantum_vqc_nocnot"
NEW_ARMS = (BOUNDED, SINE, FROZEN, NOCNOT)
LEAVE_OUT = "bloodmnist"
SEEDS = 40

# Thresholds fixed in Amendment 33 (sections 3-7).
HALF_GAIN = 0.0071                  # half the original +0.0142
LEVEL = 0.005                       # "at most +0.005"
EQUIV = 0.01                        # E4: the 95% interval inside +-0.01

REG_SELECTION = "reg_selection.json"
LR_SELECTION = "lr_selection_42_lr_new_arms.json"


# ------------------------------------------------------------------ helpers
def _load18():
    path = os.path.join(HERE, "..", "src", "18_regularisation_selection.py")
    spec = importlib.util.spec_from_file_location("reg18", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def view(ns, unclipped):
    return "X_" + ns if unclipped else ns


_SHARDS = {}


def shards_of(ctx, ns):
    """Every record of a namespace, read once per process."""
    if ns not in _SHARDS:
        _SHARDS[ns] = ctx.shards.load_all(ns)
        if not _SHARDS[ns]:
            raise SystemExit(f"{ns}: no records in {ctx.config.SHARD_DIR}")
    return _SHARDS[ns]


def pick(ctx, ns, want, n):
    """dataset -> seed -> record, for the runs of ns at this n whose keys pass `want`.
    Two matching runs for one (dataset, n, seed) stop the script."""
    out = defaultdict(dict)
    for r in shards_of(ctx, ns):
        k = r["keys"]
        if str(k["regime"]) != str(n) or int(k["dim"]) != 4 or not want(k):
            continue
        s = int(k["seed"])
        if s in out[k["dataset"]]:
            raise RuntimeError(f"{ns}: two runs for {k['dataset']} n={n} seed {s} under one selection")
        out[k["dataset"]][s] = r
    return out


def pair_by_n(ctx, side_a, side_b):
    """side = n -> (namespace, key predicate). One cell per (dataset, n), on common seeds."""
    cells = []
    for n in ft.REGIMES:
        (ns_a, want_a), (ns_b, want_b) = side_a(n), side_b(n)
        A, B = pick(ctx, ns_a, want_a, n), pick(ctx, ns_b, want_b, n)
        for ds in sorted(set(A) & set(B)):
            seeds = sorted(set(A[ds]) & set(B[ds]))
            if len(seeds) < 2:
                continue
            PA, ya = ft._stack(ctx, ns_a, A[ds], seeds)
            PB, yb = ft._stack(ctx, ns_b, B[ds], seeds)
            if PA is None or PB is None:
                continue
            if not np.array_equal(ya, yb):
                raise RuntimeError(f"test labels differ between {ns_a} and {ns_b} at {ds} n={n}")
            cells.append(ft._cell(ds, n, seeds, ya, {"a": PA, "b": PB}))
    return cells


def is_rate(k, key, rate):
    return key in k and f"{float(k[key]):.0e}" == f"{float(rate):.0e}"


# ------------------------------------------------------------------ the sides
class Sides:
    """Each method returns n -> (namespace, predicate)."""

    def __init__(self, sel, lr, unclipped):
        self.sel, self.lr, self.u = sel, lr, unclipped
        self.r18 = _load18()
        self.menus = {a: self.r18.menu_for(a, sel.get("extended", ())) for a in (VQC, MATCHED, FOURIER)}

    def default(self, arm):
        def no_reg(k):
            return not any(x in k for x in ("wd", "dropout", "fpen"))
        if arm == VQC:
            ns, want = NS31, lambda k: (k["arm"] == VQC and is_rate(k, "lrh", RATE)
                                        and is_rate(k, "lrq", RATE) and no_reg(k))
        elif arm == MATCHED:
            ns, want = NS32, lambda k: (k["arm"] == MATCHED and str(k.get("notanh")) == "0" and no_reg(k))
        elif arm == FOURIER:
            ns, want = NS39, lambda k: (k["arm"] == FOURIER and "notanh" not in k
                                        and is_rate(k, "lrh", RATE) and no_reg(k))
        else:
            raise ValueError(arm)
        return lambda n: (view(ns, self.u), want)

    def best(self, arm):
        menu = self.menus[arm]
        default = self.default(arm)

        def side(n):
            name = self.sel["selected"][arm][str(n)]
            if name == "default":
                return default(n)
            return (view(NS_MAIN, self.u),
                    lambda k: (k["arm"] == arm and is_rate(k, "lrh", RATE)
                               and self.r18.setting_of(k, menu) == name))
        return side

    def new(self, arm):
        rate = self.lr[arm]

        def want(k):
            return (k["arm"] == arm and is_rate(k, "lrh", rate)
                    and not any(x in k for x in ("wd", "dropout", "fpen", "notanh")))
        return lambda n: (view(NS_NEW, self.u), want)


def make_groups(sel, lr, unclipped):
    s = Sides(sel, lr, unclipped)
    vd, md, fd = s.default(VQC), s.default(MATCHED), s.default(FOURIER)
    vb, mb, fb = s.best(VQC), s.best(MATCHED), s.best(FOURIER)
    bo, si, fr, nc = (s.new(a) for a in NEW_ARMS)

    def g(a, b, label):
        # 14's run_group calls loader(ctx, experiment); the experiment field is a label here.
        return ("a33", lambda c, e, a=a, b=b: pair_by_n(c, a, b), "diff", True, SEEDS, label)

    return {
        "reference_vqc_vs_matched": g(vd, md, "VQC default - matched default (CPU primary; reference)"),
        "reg_best_vs_best": g(vb, mb, "R2: VQC at its best - matched at its best"),
        "reg_sufficiency": g(mb, md, "R2: matched at its best - matched at default"),
        "reg_vqc_gain": g(vb, vd, "R2: VQC at its best - VQC at default"),
        "reg_vqc_default_vs_matched_best": g(vd, mb, "R2: VQC at default - matched at its best"),
        "fourier_reg_vs_vqc": g(fb, vd, "R3: sine-cosine at its best - VQC at default"),
        "fourier_reg_gain": g(fb, fd, "R3: sine-cosine at its best - sine-cosine at default"),
        "bounded_matched_gain": g(bo, md, "R4: bounded matched - matched (both default)"),
        "vqc_vs_bounded": g(vd, bo, "R4: VQC - bounded matched"),
        "sine_vs_matched": g(si, md, "R5: sine matched - GELU matched"),
        "vqc_vs_sine": g(vd, si, "R5: VQC - sine matched"),
        "trained_vs_frozen_circuit": g(vd, fr, "E4: VQC - frozen-circuit VQC"),
        "nocnot_vs_vqc": g(nc, vd, "E3: no-CNOT VQC - VQC"),
        "nocnot_vs_matched": g(nc, md, "E3: no-CNOT VQC - matched"),
    }


# ------------------------------------------------------------------ sensitivities
def sensitivities(name, result, B):
    """Per-dataset rows and the pooled contrast without BloodMNIST, from the same draws."""
    cells, obs, reps, _, _ = result
    rows = []
    keep = [i for i, c in enumerate(cells) if c["dataset"] != LEAVE_OUT]
    lo_rows = []
    for n in ft.REGIMES:
        ix = [i for i in keep if int(cells[i]["regime"]) == n]
        o = ft._nanmean(np.stack([obs[i] for i in ix]), 0)
        r = ft._nanmean(np.stack([reps[i] for i in ix]), 0)
        st = ft.ci_p(o[0], r[:, 0], B)
        if st:
            lo_rows.append((f"n={n}", st))
    adj = ft.benjamini_hochberg([st["p"] for _, st in lo_rows], len(lo_rows))
    print(f"    without {LEAVE_OUT} (sensitivity; BH within these {len(lo_rows)} rows):")
    for (tag, st), a in zip(lo_rows, adj):
        print(f"      {tag:8s} {st['estimate']:+.4f} [{st['ci_lo']:+.4f},{st['ci_hi']:+.4f}] p_adj {a:.4f}")
        rows.append({"analysis": name, "row": tag, "subset": f"without_{LEAVE_OUT}", **st,
                     "p_adj_within": float(a)})
    print("    per dataset (descriptive):")
    for n in ft.REGIMES:
        parts = []
        for i, c in enumerate(cells):
            if int(c["regime"]) != n:
                continue
            st = ft.ci_p(obs[i][0], reps[i][:, 0], B)
            if st:
                parts.append(f"{c['dataset'][:-5]} {st['estimate']:+.4f}")
                rows.append({"analysis": name, "row": f"n={n}", "subset": c["dataset"], **st})
        print(f"      n={n:<4d} " + "  ".join(parts))
    return rows


# ------------------------------------------------------------------ predictions
def _show(r):
    return f"{r['estimate']:+.4f} [{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}]"


def evaluate(rows):
    """Every criterion and prediction of sections 3-7, from the pooled rows. Returns a dict."""
    est = {(r["analysis"], r["row"]): r for r in rows if "subset" not in r}

    def get(a, n=5):
        return est.get((a, f"n={n}"))

    out = {}

    def crit(gain_name, level_name):
        g, v = get(gain_name), get(level_name)
        if not (g and v):
            return None
        return {"gain": g, "level": v,
                "met": bool(g["estimate"] >= HALF_GAIN and g["ci_lo"] > 0 and v["estimate"] <= LEVEL)}

    out["R2_criterion"] = crit("reg_sufficiency", "reg_vqc_default_vs_matched_best")
    out["R4_criterion"] = crit("bounded_matched_gain", "vqc_vs_bounded")
    g, v = get("fourier_reg_gain"), get("fourier_reg_vs_vqc")
    out["R3_criterion"] = ({"gain": g, "level": v, "met": bool(g["ci_lo"] > 0 and v["estimate"] >= 0)}
                           if g and v else None)
    b = get("reg_best_vs_best")
    out["R2_P2"] = {"row": b, "holds": bool(b["estimate"] <= LEVEL)} if b else None
    a, s = get("reg_vqc_gain"), get("reg_sufficiency")
    out["R2_P3"] = {"vqc_gain": a, "matched_gain": s, "holds": bool(a["estimate"] < s["estimate"])} \
        if a and s else None
    r = get("sine_vs_matched")
    out["R5_P1"] = {"row": r, "holds": bool(r["ci_lo"] > 0)} if r else None
    e5, e100 = get("trained_vs_frozen_circuit"), get("trained_vs_frozen_circuit", 100)
    out["E4_P1"] = ({"row": e5, "holds": bool(-EQUIV <= e5["ci_lo"] and e5["ci_hi"] <= EQUIV)}
                    if e5 else None)
    out["E4_P2"] = {"row": e100, "holds": bool(e100["ci_lo"] > 0)} if e100 else None
    out["E4_equivalent_at"] = [n for n in ft.REGIMES
                               if get("trained_vs_frozen_circuit", n)
                               and -EQUIV <= get("trained_vs_frozen_circuit", n)["ci_lo"]
                               and get("trained_vs_frozen_circuit", n)["ci_hi"] <= EQUIV]
    c5, c100 = get("nocnot_vs_vqc"), get("nocnot_vs_vqc", 100)
    out["E3_P1"] = {"row": c5, "holds": bool(c5["ci_hi"] >= 0)} if c5 else None
    out["E3_P2"] = {"row": c100, "holds": bool(c100["ci_hi"] < 0)} if c100 else None
    m5 = get("nocnot_vs_matched")
    out["E3_P3"] = {"row": m5, "holds": bool(m5["ci_lo"] > 0)} if m5 else None
    return out


def report_predictions(rows):
    ev = evaluate(rows)
    print("\n" + "=" * 78)
    print("CRITERIA AND PREDICTIONS (Amendment 33; all exploratory)")
    print("=" * 78)

    def yn(x):
        return "MET" if x else "NOT MET"

    for key, title in (("R2_criterion", "R2 criterion (regularised matched head closes the gap)"),
                       ("R4_criterion", "R4 criterion (bounded matched head closes the gap)")):
        c = ev[key]
        print(f"{title}:" if c else f"{title}: not evaluable")
        if c:
            print(f"    gain at n=5 {_show(c['gain'])}: needs >= +{HALF_GAIN} and lower bound > 0")
            print(f"    VQC - that head at n=5 {_show(c['level'])}: needs <= +{LEVEL}")
            print(f"    -> {yn(c['met'])}")
    c = ev["R3_criterion"]
    print("R3 criterion (function class + regularisation reproduces the circuit):" if c
          else "R3 criterion: not evaluable")
    if c:
        print(f"    fourier_reg_gain n=5 {_show(c['gain'])}: needs lower bound > 0")
        print(f"    fourier_reg_vs_vqc n=5 {_show(c['level'])}: needs estimate >= 0")
        print(f"    -> {yn(c['met'])}")
    print()
    if ev["R2_criterion"]:
        print(f"R2-P1  the R2 criterion is met                         -> "
              f"{'HOLDS' if ev['R2_criterion']['met'] else 'FAILS'}")
    if ev["R2_P2"]:
        print(f"R2-P2  reg_best_vs_best(5) {_show(ev['R2_P2']['row'])} <= +{LEVEL} -> "
              f"{'HOLDS' if ev['R2_P2']['holds'] else 'FAILS'}")
    if ev["R2_P3"]:
        p = ev["R2_P3"]
        print(f"R2-P3  VQC gain {p['vqc_gain']['estimate']:+.4f} < matched gain "
              f"{p['matched_gain']['estimate']:+.4f} -> {'HOLDS' if p['holds'] else 'FAILS'}")
    if ev["R3_criterion"]:
        print(f"R3-P1  the R3 criterion is met                         -> "
              f"{'HOLDS' if ev['R3_criterion']['met'] else 'FAILS'}")
    if ev["R4_criterion"]:
        print(f"R4-P1  the R4 criterion is NOT met                     -> "
              f"{'HOLDS' if not ev['R4_criterion']['met'] else 'FAILS'}")
    if ev["R5_P1"]:
        print(f"R5-P1  sine_vs_matched(5) {_show(ev['R5_P1']['row'])}, interval above zero -> "
              f"{'HOLDS' if ev['R5_P1']['holds'] else 'FAILS'}")
    if ev["E4_P1"]:
        print(f"E4-P1  trained_vs_frozen(5) {_show(ev['E4_P1']['row'])} inside +-{EQUIV} -> "
              f"{'HOLDS' if ev['E4_P1']['holds'] else 'FAILS'}")
    if ev["E4_P2"]:
        print(f"E4-P2  trained_vs_frozen(100) {_show(ev['E4_P2']['row'])}, interval above zero -> "
              f"{'HOLDS' if ev['E4_P2']['holds'] else 'FAILS'}")
    print(f"       E4 equivalent (interval inside +-{EQUIV}) at n = {ev['E4_equivalent_at'] or 'none'}")
    if ev["E3_P1"]:
        print(f"E3-P1  nocnot_vs_vqc(5) {_show(ev['E3_P1']['row'])} not negative -> "
              f"{'HOLDS' if ev['E3_P1']['holds'] else 'FAILS'}")
    if ev["E3_P2"]:
        print(f"E3-P2  nocnot_vs_vqc(100) {_show(ev['E3_P2']['row'])}, interval below zero -> "
              f"{'HOLDS' if ev['E3_P2']['holds'] else 'FAILS'}")
    if ev["E3_P3"]:
        print(f"E3-P3  nocnot_vs_matched(5) {_show(ev['E3_P3']['row'])}, interval above zero -> "
              f"{'HOLDS' if ev['E3_P3']['holds'] else 'FAILS'}")
    return ev


# ------------------------------------------------------------------ the outcome table (section 8)
ROWS_8 = {
    (True, True, False): "The gain is explained by regularisation: it is reproduced by regularising the "
                         "classical heads, and the VQC fits its training images less tightly.",
    (False, False, True): "The gain comes from the trigonometric feature map, not from regularisation: a "
                          "24-parameter classical head with periodic features shows it, and tuned "
                          "regularisation does not reproduce it.",
    (True, True, True): "Both regularisation and the periodic feature map reproduce the gain. The study "
                        "cannot separate them.",
    (True, False, False): "The VQC overfits less, but none of the forms of regularisation tested reproduces "
                          "the gain. The cause stays open.",
    (False, True, False): "Tuned regularisation lifts the classical head to the VQC's level, but the VQC does "
                          "not fit less tightly. The gain is closed by regularisation; its mechanism in the "
                          "circuit is not shown.",
    (False, False, False): "Neither regularisation nor periodic features, as tested, explains the gain. The "
                           "cause stays open.",
}


def outcome(ctx, unclipped=False):
    root = ctx.config.ARTIFACT_ROOT
    suffix = "_unclipped" if unclipped else ""
    paths = {"contrasts": os.path.join(root, f"amendment33{suffix}.json"),
             "r1": os.path.join(root, f"amendment33_r1{suffix}.json")}
    for k, p in paths.items():
        if not os.path.exists(p):
            sys.exit(f"{p} missing: run {'contrasts' if k == 'contrasts' else 'scripts/r1_fit_gap.py summary'}"
                     f"{' --unclipped' if unclipped else ''} first")
    with open(paths["contrasts"]) as f:
        ev = json.load(f)["evaluation"]
    with open(paths["r1"]) as f:
        r1 = json.load(f)["predictions"]
    i = bool(r1["R1_P1"]["holds"] or r1["R1_P3"]["holds"])
    ii = bool(any(ev[k] and ev[k]["met"] for k in ("R2_criterion", "R3_criterion", "R4_criterion")))
    iii = bool(ev["R5_P1"] and ev["R5_P1"]["holds"])
    print(f"OUTCOME TABLE, Amendment 33 section 8{' (contrasts without clipping)' if unclipped else ''}")
    print(f"  (i)   R1-P1 {r1['R1_P1']['holds']} or R1-P3 {r1['R1_P3']['holds']}            -> {'yes' if i else 'no'}")
    print(f"  (ii)  R2 {ev['R2_criterion'] and ev['R2_criterion']['met']}, "
          f"R3 {ev['R3_criterion'] and ev['R3_criterion']['met']}, "
          f"R4 {ev['R4_criterion'] and ev['R4_criterion']['met']} (any met) -> {'yes' if ii else 'no'}")
    print(f"  (iii) R5-P1 {ev['R5_P1'] and ev['R5_P1']['holds']}                       -> {'yes' if iii else 'no'}")
    wording = ROWS_8.get((i, ii, iii))
    if wording is None:
        wording = ("OTHER: reported as it stands, with no wording stronger than the weakest row it "
                   "touches (section 8, last row).")
    print("\nTHE PAPER SAYS (exploratory):\n  " + wording)
    e4 = ev["E4_P1"]
    if e4:
        print("\nE4, on its own: " + ("equivalent at n = 5 -> 'training the 24 angles is not needed; the "
                                     "learned projection does the work'" if e4["holds"] else
                                     "not equivalent at n = 5 (see the rows for the direction)"))
    print("E3 is reported on its own (entanglement). No outcome is a claim of quantum advantage.")
    out = os.path.join(root, f"amendment33_outcome{suffix}.json")
    with open(out, "w") as f:
        json.dump({"i": i, "ii": ii, "iii": iii, "wording": wording}, f, indent=1)
    print(f"\nWritten: {out}")


# ------------------------------------------------------------------ selection check
def selection_check(ctx):
    """
    The selections of the procedure (recorded tuning runs) beside the ones the
    unclipped tuning runs would give. Descriptive: the procedure's selections
    are the ones used, whatever this shows (as in Amendments 30-32).
    """
    root = ctx.config.ARTIFACT_ROOT
    with open(os.path.join(root, REG_SELECTION)) as f:
        rec = json.load(f)
    r18 = _load18()
    unc = r18.select(experiment=view(NS_TUNE, True), write=False)
    print("\nREGULARISATION: recorded (the procedure) vs unclipped tuning runs")
    changed = 0
    for arm in rec["selected"]:
        for n in map(str, ft.REGIMES):
            a, b = rec["selected"][arm].get(n), unc["selected"].get(arm, {}).get(n)
            changed += a != b
            print(f"  {arm:24s} n={n:<4s} {a:8s} {b or '-':8s}" + ("   CHANGED" if a != b else ""))
    print(f"{changed} selection(s) would differ without clipping (descriptive; the procedure's are used)")
    # Learning rates: 09 --summary-only --experiment X_42_lr_new_arms writes its own file.
    p_rec, p_unc = os.path.join(root, LR_SELECTION), os.path.join(root, "lr_selection_X_" + NS_LR + ".json")
    if os.path.exists(p_rec) and os.path.exists(p_unc):
        with open(p_rec) as f:
            a = json.load(f)["selected"]
        with open(p_unc) as f:
            b = json.load(f)["selected"]
        print("\nLEARNING RATES OF THE NEW ARMS: recorded (the procedure) vs unclipped tuning runs")
        for arm in NEW_ARMS:
            x, y = f"{float(a[arm]):.0e}", (f"{float(b[arm]):.0e}" if arm in b else "-")
            print(f"  {arm:24s} {x:8s} {y:8s}" + ("   CHANGED" if x != y else ""))
    else:
        print(f"\n(learning rates not compared: run 09 --summary-only --experiment X_{NS_LR} first)")


# ------------------------------------------------------------------ the engine, with exact reuse
def _same_cell(a, b):
    if (a["dataset"], str(a["regime"]), list(a["seeds"])) != (b["dataset"], str(b["regime"]), list(b["seeds"])):
        return False
    if not np.array_equal(a["y"], b["y"]) or sorted(a["arms"]) != sorted(b["arms"]):
        return False
    return all(np.array_equal(a["arms"][k], b["arms"][k]) for k in a["arms"])


def run_group_reusing(ctx, name, rec_loader, B, workers, cache_dir, reuse_dir):
    """14.run_group for one unclipped group, taking every cell identical to the recorded pass from its cache."""
    import multiprocessing
    import time
    from concurrent.futures import ProcessPoolExecutor
    experiment, loader, stat, by_regime, planned, label = ex.GROUPS[name]
    path = os.path.join(cache_dir, f"{name}.npz")
    rec_path = os.path.join(reuse_dir, f"{name}.npz") if reuse_dir else None
    if os.path.exists(path) or not rec_path or not os.path.exists(rec_path):
        return ex.run_group(ctx, name, B, workers, cache_dir, False)
    t0 = time.time()
    cells = loader(ctx, experiment)
    why = ft.completeness(cells, by_regime, planned)
    if why:
        print(f"  {name:28s} NOT COMPUTED - {why}")
        return None
    for c in cells:
        for k, P in c["arms"].items():
            ft.selfcheck_metrics(c["y"], P, f"{name}/{c['dataset']}/n={c['regime']}/{k}")
    meta = {"experiment": experiment, "stat": stat, "B": B,
            "cells": [[c["dataset"], c["regime"], c["seeds"]] for c in cells]}
    z = np.load(rec_path, allow_pickle=False)
    if str(z["meta"]) != json.dumps(meta):
        print(f"  {name:28s} recorded cache does not match this group's cells: computed in full")
        return ex.run_group(ctx, name, B, workers, cache_dir, False)
    rec_cells = rec_loader(ctx, experiment)
    same = [i for i, c in enumerate(cells) if i < len(rec_cells) and _same_cell(c, rec_cells[i])]
    todo = [i for i in range(len(cells)) if i not in same]
    obs = [None] * len(cells)
    reps = [None] * len(cells)
    for i in same:
        obs[i], reps[i] = z["obs"][i], z["reps"][i]
    jobs = [(cells[i], stat, B, ft.cell_seed("x_" + name, cells[i])) for i in todo]
    if jobs:
        if workers > 1:
            with ProcessPoolExecutor(min(workers, len(jobs)),
                                     mp_context=multiprocessing.get_context("fork")) as pool:
                res = list(pool.map(ex._job, jobs))
        else:
            res = [ex._job(j) for j in jobs]
        for i, r in zip(todo, res):
            obs[i], reps[i] = r
    os.makedirs(cache_dir, exist_ok=True)
    np.savez(path, obs=np.stack(obs), reps=np.stack(reps), meta=json.dumps(meta))
    print(f"  {name:28s} computed {len(todo)} of {len(cells)} cells, {len(same)} identical to the recorded "
          f"pass and reused, in {time.time() - t0:.0f}s", flush=True)
    return cells, obs, reps, by_regime, label


# ------------------------------------------------------------------ contrasts
def contrasts(ctx, args):
    root = ctx.config.ARTIFACT_ROOT
    p_sel, p_lr = os.path.join(root, REG_SELECTION), os.path.join(root, LR_SELECTION)
    for p in (p_sel, p_lr):
        if not os.path.exists(p):
            sys.exit(f"{p} missing")
    with open(p_sel) as f:
        sel = json.load(f)
    with open(p_lr) as f:
        lr_raw = json.load(f)["selected"]
    if sel.get("edge_extension_needed") or sel.get("incomplete"):
        sys.exit("the regularisation selection is incomplete or asks for an edge extension")
    for arm in (VQC, MATCHED, FOURIER):
        if sorted(sel["selected"].get(arm, {})) != sorted(map(str, ft.REGIMES)):
            sys.exit(f"no selection for {arm} at every n")
    missing = [a for a in NEW_ARMS if a not in lr_raw]
    if missing:
        sys.exit(f"no learning rate selected for {missing}")
    lr = {a: f"{float(lr_raw[a]):.0e}" for a in NEW_ARMS}
    groups = make_groups(sel, lr, args.unclipped)
    ex.GROUPS.update(groups)
    rec_groups = make_groups(sel, lr, False) if args.unclipped else None
    only = [g for g in (args.only or "").split(",") if g]
    unknown = [g for g in only if g not in groups]
    if unknown:
        sys.exit(f"unknown groups: {unknown}; the groups are {list(groups)}")
    suffix = "_unclipped" if args.unclipped else ""
    print(f"AMENDMENT 33{', WITHOUT CLIPPING' if args.unclipped else ''} (exploratory) | "
          f"workers={args.workers} | B={args.B} | sha={ctx.config.git_sha()[:8]}")
    print(f"  regularisation selected (per n): {json.dumps(sel['selected'])}")
    print(f"  learning rates of the new arms: {lr}", flush=True)
    if args.B != ft.B_DEFAULT:
        print(f"!!! B={args.B}: TESTING ONLY - do not quote these numbers !!!")
    cache_dir = args.cache_dir or os.path.join(root, "amendment33_cache" + suffix)
    results, rows = {}, []
    for g in (only or groups):
        if args.unclipped and args.reuse_from and not args.recompute:
            r = run_group_reusing(ctx, g, rec_groups[g][1], args.B, args.workers, cache_dir, args.reuse_from)
        else:
            r = ex.run_group(ctx, g, args.B, args.workers, cache_dir, args.recompute)
        if r:
            results[g] = r
    if only:
        print(f"\n--only: {len(results)} of {len(only)} groups in {cache_dir}. Nothing is summarised; "
              "run again without --only once every group is cached.")
        return
    not_done = [g for g in groups if g not in results]
    for g in groups:
        if g in results:
            rows += ex.summarise(g, results[g], args.B)
            rows += sensitivities(g, results[g], args.B)
    ev = report_predictions(rows)
    if not_done:
        print(f"\nNOT COMPUTED (incomplete data): {not_done}")
    if args.unclipped:
        side_by_side(rows, os.path.join(root, "amendment33.json"))
    out = os.path.join(root, f"amendment33{suffix}.json")
    with open(out, "w") as f:
        json.dump({"selection": sel["selected"], "rates_new_arms": lr, "rows": rows,
                   "evaluation": ev, "not_computed": not_done, "B": args.B,
                   "git_sha": ctx.config.git_sha()}, f, indent=1)
    print(f"\nWritten: {out}")


def side_by_side(rows, recorded_path):
    """Recorded and unclipped pooled rows, same bootstrap draws (descriptive)."""
    if not os.path.exists(recorded_path):
        print(f"\n(no {os.path.basename(recorded_path)} here: recorded side not shown)")
        return
    with open(recorded_path) as f:
        rec = {(r["analysis"], r["row"]): r for r in json.load(f)["rows"] if "subset" not in r}
    print("\nRECORDED vs UNCLIPPED (pooled rows, same bootstrap draws)")
    for r in rows:
        if "subset" in r:
            continue
        a = rec.get((r["analysis"], r["row"]))
        if a is not None:
            print(f"    {r['analysis']:32s} {r['row']:6s} recorded {_show(a)}   unclipped {_show(r)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["selection-check", "contrasts", "outcome"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--B", type=int, default=ft.B_DEFAULT,
                    help=f"testing only; reported analyses use {ft.B_DEFAULT}")
    ap.add_argument("--unclipped", action="store_true")
    ap.add_argument("--cache-dir", default=None, help="where the per-group results are kept (e.g. on Drive)")
    ap.add_argument("--only", default=None, help="comma-separated groups: compute these into the cache and stop")
    ap.add_argument("--reuse-from", default=None,
                    help="unclipped only: the recorded pass's cache; identical cells are taken from it")
    args = ap.parse_args()
    ctx = ft.Ctx()
    if args.stage == "selection-check":
        selection_check(ctx)
    elif args.stage == "contrasts":
        contrasts(ctx, args)
    else:
        outcome(ctx, args.unclipped)


if __name__ == "__main__":
    main()
