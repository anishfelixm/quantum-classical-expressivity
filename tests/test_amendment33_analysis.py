"""
AMENDMENT 33: the analysis code, checked before it reads any result (10 December 2026).

What must hold, and why:

1. EACH SIDE OF A CONTRAST IS THE RUN IT CLAIMS TO BE. The predicates that pick
   the baselines (31, 32, 39), the regularised runs (41) and the new arms (43)
   accept exactly the intended keys and refuse a run with any other
   regulariser. Two runs matching one (dataset, n, seed) stop the analysis.
2. THE CRITERIA ARE THE AMENDMENT'S. Synthetic rows just inside and just
   outside every threshold (+0.0071, lower bound > 0, +0.005, +-0.01) give the
   verdicts the amendment's wording gives.
3. THE OUTCOME TABLE has exactly the six rows of section 8; any other
   combination is "other".
4. R1 AND C2 STATISTICS: BH equals the study's; the threshold search finds the
   best macro-F1; the halves are stratified, disjoint and complete; macro-F1
   equals scikit-learn's.
5. C1: an exact copy and a lightly perturbed copy are found; an unrelated
   image is not.

Run:  python -m pytest tests/test_amendment33_analysis.py -v
"""
import importlib
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))

a33 = importlib.import_module("analyse_amendment33")
chk = importlib.import_module("checks_amendment33")
r1 = importlib.import_module("r1_fit_gap")
ft = importlib.import_module("13_family_table")


# ------------------------------------------------------------------ 1. sides
SEL = {"selected": {"quantum_vqc": {"5": "do2", "10": "wd3", "20": "wd3", "50": "wd0", "100": "default"},
                    "matched_param_fullrank": {"5": "wd2", "10": "do1", "20": "wd3", "50": "default",
                                               "100": "default"},
                    "fourier_rff": {"5": "do2", "10": "do2", "20": "do1", "50": "fp3", "100": "fp3"}},
       "extended": []}
LR = {a: "1e-02" for a in a33.NEW_ARMS}


def K(**kw):
    base = {"arm": "quantum_vqc", "dataset": "bloodmnist", "regime": "5", "seed": 42, "dim": 4,
            "aug": 0, "fp": "all"}
    base.update(kw)
    return base


def test_default_sides_accept_the_baselines_only():
    s = a33.Sides(SEL, LR, unclipped=False)
    ns, want = s.default("quantum_vqc")(5)
    assert ns == a33.NS31
    assert want(K(lrh="1e-02", lrq="1e-02"))
    assert not want(K(lrh="1e-02", lrq="1e-02", wd="1e-03"))
    assert not want(K(lrh="3e-02", lrq="3e-02"))
    assert not want(K(arm="quantum_reupload", lrh="1e-02", lrq="1e-02"))
    ns, want = s.default("matched_param_fullrank")(5)
    assert ns == a33.NS32
    assert want(K(arm="matched_param_fullrank", notanh=0))
    assert not want(K(arm="matched_param_fullrank", notanh=1))
    ns, want = s.default("fourier_rff")(5)
    assert ns == a33.NS39
    assert want(K(arm="fourier_rff", lrh="1e-02"))
    assert not want(K(arm="fourier_rff", lrh="1e-02", notanh=1))


def test_best_side_is_the_selected_setting_per_n():
    s = a33.Sides(SEL, LR, unclipped=False)
    ns, want = s.best("quantum_vqc")(5)                       # do2
    assert ns == a33.NS_MAIN
    assert want(K(lrh="1e-02", lrq="1e-02", dropout="0.25"))
    assert not want(K(lrh="1e-02", lrq="1e-02", dropout="0.10"))
    assert not want(K(lrh="1e-02", lrq="1e-02", dropout="0.25", wd="1e-03"))
    ns, _ = s.best("quantum_vqc")(100)                         # default -> the baseline
    assert ns == a33.NS31
    ns, want = s.best("fourier_rff")(50)                       # fp3
    assert ns == a33.NS_MAIN and want(K(arm="fourier_rff", lrh="1e-02", fpen="1e-03"))
    ns, want = s.best("matched_param_fullrank")(5)             # wd2
    assert want(K(arm="matched_param_fullrank", lrh="1e-02", wd="1e-02"))
    assert not want(K(arm="matched_param_fullrank", lrh="1e-02", wd="1e-01"))


def test_unclipped_sides_read_the_views():
    s = a33.Sides(SEL, LR, unclipped=True)
    assert s.default("quantum_vqc")(5)[0] == "X_" + a33.NS31
    assert s.best("quantum_vqc")(5)[0] == "X_" + a33.NS_MAIN
    assert s.new("matched_sine")(5)[0] == "X_" + a33.NS_NEW


def test_new_arm_sides():
    s = a33.Sides(SEL, LR, unclipped=False)
    ns, want = s.new("matched_sine")(5)
    assert ns == a33.NS_NEW
    assert want(K(arm="matched_sine", lrh="1e-02"))
    assert not want(K(arm="matched_sine", lrh="1e-02", wd="1e-03"))
    assert not want(K(arm="matched_bounded", lrh="1e-02"))


def test_two_runs_for_one_seed_stop_the_analysis():
    class Shards:
        @staticmethod
        def load_all(ns):
            return [{"keys": K(lrh="1e-02", lrq="1e-02")}, {"keys": K(lrh="1e-02", lrq="1e-02", L=2)}]

    class Ctx:
        shards = Shards
        config = None
    a33._SHARDS.clear()
    with pytest.raises(RuntimeError, match="two runs"):
        a33.pick(Ctx, "x", lambda k: True, 5)
    a33._SHARDS.clear()


# ------------------------------------------------------------------ 2. criteria
def row(a, n, est, lo, hi):
    return {"analysis": a, "row": f"n={n}", "estimate": est, "ci_lo": lo, "ci_hi": hi, "p": 0.5}


def test_closes_the_gap_needs_both_conditions():
    base = [row("reg_vqc_default_vs_matched_best", 5, 0.005, -0.01, 0.02)]
    ev = a33.evaluate(base + [row("reg_sufficiency", 5, 0.0071, 0.0001, 0.02)])
    assert ev["R2_criterion"]["met"]
    ev = a33.evaluate(base + [row("reg_sufficiency", 5, 0.0070, 0.0001, 0.02)])
    assert not ev["R2_criterion"]["met"]                         # gain too small
    ev = a33.evaluate(base + [row("reg_sufficiency", 5, 0.02, 0.0, 0.04)])
    assert not ev["R2_criterion"]["met"]                         # lower bound not above zero
    ev = a33.evaluate([row("reg_vqc_default_vs_matched_best", 5, 0.0051, -0.01, 0.02),
                       row("reg_sufficiency", 5, 0.02, 0.001, 0.04)])
    assert not ev["R2_criterion"]["met"]                         # VQC still ahead by more than 0.005


def test_r3_r4_r5_e3_e4():
    rows = [row("fourier_reg_gain", 5, 0.01, 0.0001, 0.02), row("fourier_reg_vs_vqc", 5, 0.0, -0.01, 0.01),
            row("bounded_matched_gain", 5, 0.001, -0.01, 0.01), row("vqc_vs_bounded", 5, 0.01, 0.0, 0.02),
            row("sine_vs_matched", 5, 0.01, 0.0001, 0.02),
            row("trained_vs_frozen_circuit", 5, 0.0, -0.01, 0.01),
            row("trained_vs_frozen_circuit", 100, 0.01, 0.0001, 0.02),
            row("nocnot_vs_vqc", 5, -0.01, -0.02, 0.0), row("nocnot_vs_vqc", 100, -0.01, -0.02, -0.0001),
            row("nocnot_vs_matched", 5, 0.01, 0.0, 0.02)]
    ev = a33.evaluate(rows)
    assert ev["R3_criterion"]["met"]
    assert not ev["R4_criterion"]["met"]
    assert ev["R5_P1"]["holds"]
    assert ev["E4_P1"]["holds"] and ev["E4_P2"]["holds"] and ev["E4_equivalent_at"] == [5]
    assert ev["E3_P1"]["holds"] and ev["E3_P2"]["holds"]
    assert not ev["E3_P3"]["holds"]                              # lower bound exactly 0 is not above zero
    ev = a33.evaluate([row("trained_vs_frozen_circuit", 5, 0.0, -0.0101, 0.0)])
    assert not ev["E4_P1"]["holds"]


def test_sensitivity_rows_are_not_used_by_criteria():
    rows = [row("sine_vs_matched", 5, -0.01, -0.02, -0.001),
            dict(row("sine_vs_matched", 5, 0.05, 0.01, 0.09), subset="bloodmnist")]
    assert not a33.evaluate(rows)["R5_P1"]["holds"]


# ------------------------------------------------------------------ 3. outcome table
def test_outcome_table_has_the_six_rows_of_section_8():
    assert len(a33.ROWS_8) == 6
    assert (False, True, True) not in a33.ROWS_8 and (True, False, True) not in a33.ROWS_8


# ------------------------------------------------------------------ 4. statistics
def test_bh_equals_the_study():
    p = [0.01, 0.04, 0.03, 0.2, 0.5]
    assert np.allclose(r1._bh(p), ft.benjamini_hochberg(p, 5))


def test_halves_stratified_disjoint_complete():
    y = np.array([0] * 31 + [1] * 17)
    A, B = chk.halves(y)
    assert len(np.intersect1d(A, B)) == 0 and len(A) + len(B) == len(y)
    assert abs(y[A].sum() - y[B].sum()) <= 1
    A2, _ = chk.halves(y)
    assert np.array_equal(A, A2)


def test_threshold_search_and_macro_f1():
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(0)
    y = (rng.random(200) < 0.3).astype(int)
    p = np.clip(0.2 + 0.3 * y + 0.2 * rng.standard_normal(200), 0, 1)
    for t in (0.3, 0.5, 0.7):
        pred = (p >= t).astype(int)
        assert abs(chk.macro_f1_binary(y, pred) - f1_score(y, pred, average="macro", zero_division=0)) < 1e-12
    t = chk.best_threshold(y, p)
    best = chk.macro_f1_binary(y, (p >= t).astype(int))
    for u in np.unique(p):
        assert chk.macro_f1_binary(y, (p >= u).astype(int)) <= best + 1e-12


# ------------------------------------------------------------------ 5. C1
def test_duplicates_found_and_unrelated_not():
    rng = np.random.default_rng(1)
    imgs = rng.integers(0, 256, (40, 28, 28), dtype=np.uint8)
    q = np.stack([imgs[3], np.clip(imgs[7].astype(int) + rng.integers(-2, 3, (28, 28)), 0, 255).astype(np.uint8),
                  rng.integers(0, 256, (28, 28), dtype=np.uint8)])
    hits = chk.near_pairs(chk.phash(q), chk.phash(imgs))
    assert 3 in hits[0] and 7 in hits[1] and len(hits[2]) == 0
    assert chk.exact_ids(q[:1])[0] == chk.exact_ids(imgs[3:4])[0]
