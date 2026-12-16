"""
AMENDMENT 40: the code, checked before any of its analyses is computed (14 December 2026).

What must hold, and why:

1. THE CHUNKED pHASH IS THE SAME pHASH. checks_amendment33.phash now converts
   images to luminance in chunks (a 224-px split does not fit in memory at
   once). Every hash must equal the one-pass version's.
2. A CLASS'S CELL GIVES THAT CLASS'S ONE-VS-REST AUC, and the mean over the
   classes of a cell's per-class differences is the cell's macro difference.
3. JOINING THE TWO SEED SETS KEEPS EVERY PAIR. The pooled cell holds both
   sets' seeds, each VQC run beside its own matched run; its estimate is the
   seed-weighted mean of the two cells' estimates.
4. PART A's DIFFERENCE is original minus fresh, from both groups' replicates.
5. REMOVING DUPLICATES removes exactly the listed test images, from every
   arm and from the labels; the "moves materially" rule is the amendment's.
6. PART D recomputes 09's pooled choice, refuses a mismatch with the stored
   selection, and takes each arm's best n = 5 rate.
7. THE LEDGER finds the plan's prediction names.
8. THE NOTEBOOK has the six roles, allowed on any CPU.

Run:  python -m pytest tests/test_amendment40.py -v
"""
import importlib
import importlib.util
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
SCRIPTS = os.path.join(HERE, "..", "scripts")
sys.path.insert(0, SRC)
sys.path.insert(0, SCRIPTS)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _a40():
    return _load(os.path.join(SCRIPTS, "analyse_amendment40.py"), "a40_t")


def _cell(ft, ds, n, seeds, y, A, B):
    return ft._cell(ds, n, seeds, y, {"a": A, "b": B})


def _probs(rng, S, N, C, y, shift):
    z = rng.normal(size=(S, N, C))
    z[:, np.arange(N), y] += shift
    p = np.exp(z)
    return (p / p.sum(2, keepdims=True)).astype(np.float32)


# ------------------------------------------------------------------ 1
def test_chunked_phash_equals_one_pass():
    pytest.importorskip("PIL")
    pytest.importorskip("scipy")
    c = _load(os.path.join(SCRIPTS, "checks_amendment33.py"), "c33_t")
    from PIL import Image
    from scipy.fft import dct
    rng = np.random.default_rng(0)
    for shape in ((37, 28, 28), (23, 28, 28, 3)):
        imgs = rng.integers(0, 256, size=shape, dtype=np.uint8)
        g = c._gray(imgs)                                      # the one-pass version, verbatim
        ref = np.empty(len(g), np.uint64)
        weights = (1 << np.arange(63, -1, -1, dtype=np.uint64))
        for i, im in enumerate(g):
            small = np.asarray(Image.fromarray(im.astype(np.float32)).resize((32, 32), Image.LANCZOS), np.float64)
            co = dct(dct(small, axis=0, norm=None), axis=1, norm=None)[:8, :8].ravel()
            ref[i] = np.bitwise_or.reduce((co > np.median(co)).astype(np.uint64) * weights)
        for chunk in (1, 5, 2048):
            assert np.array_equal(c.phash(imgs, chunk=chunk), ref)


# ------------------------------------------------------------------ 2
def test_class_cells_are_one_vs_rest_and_average_to_the_macro_difference():
    from sklearn.metrics import roc_auc_score
    a40 = _a40()
    ft = a40.ft
    rng = np.random.default_rng(1)
    S, N, C = 6, 120, 8
    y = np.concatenate([np.arange(C), rng.integers(0, C, N - C)])
    A, B = _probs(rng, S, N, C, y, 1.0), _probs(rng, S, N, C, y, 0.5)
    cell = _cell(ft, "bloodmnist", "5", list(range(S)), y, A, B)
    parts = a40.class_cells(cell)
    assert [c for c, _ in parts] == list(range(C))
    diffs = []
    for c, cc in parts:
        ref = np.mean([roc_auc_score(y == c, A[s, :, c]) - roc_auc_score(y == c, B[s, :, c]) for s in range(S)])
        got = ft.stat_diff(cc, np.arange(N), np.arange(S))[0]
        assert abs(got - ref) < 1e-6                          # float32 storage
        diffs.append(got)
    macro = ft.stat_diff(cell, np.arange(N), np.arange(S))[0]
    assert abs(np.mean(diffs) - macro) < 1e-6


# ------------------------------------------------------------------ 3, 4
def test_joining_the_seed_sets_keeps_every_pair():
    a40 = _a40()
    ft = a40.ft
    rng = np.random.default_rng(2)
    N, C = 80, 2
    y = np.r_[0, 1, rng.integers(0, 2, N - 2)]
    o = _cell(ft, "breastmnist", "5", [1, 2, 3], y, _probs(rng, 3, N, C, y, 1), _probs(rng, 3, N, C, y, .5))
    f = _cell(ft, "breastmnist", "5", [7, 8], y, _probs(rng, 2, N, C, y, .2), _probs(rng, 2, N, C, y, .4))
    j, = a40.join_seed_sets([o], [f])
    assert j["seeds"] == [1, 2, 3, 7, 8] and j["n_seeds"] == 5
    assert np.array_equal(j["arms"]["a"][3], f["arms"]["a"][0]) and np.array_equal(j["arms"]["b"][1], o["arms"]["b"][1])
    full = np.arange(N)
    est = ft.stat_diff(j, full, np.arange(5))[0]
    want = (3 * ft.stat_diff(o, full, np.arange(3))[0] + 2 * ft.stat_diff(f, full, np.arange(2))[0]) / 5
    assert abs(est - want) < 1e-12
    with pytest.raises(RuntimeError):                         # overlapping seeds are refused
        a40.join_seed_sets([o], [dict(f, seeds=[3, 8])])
    with pytest.raises(RuntimeError):                         # different labels are refused
        a40.join_seed_sets([o], [dict(f, y=1 - y)])


def test_difference_rows_are_original_minus_fresh():
    a40 = _a40()
    ft = a40.ft
    B = 200
    rng = np.random.default_rng(3)

    def result(shift):
        cells, obs, reps = [], [], []
        for ds in ("breastmnist", "pneumoniamnist", "bloodmnist", "pathmnist"):
            for n in ft.REGIMES:
                cells.append({"dataset": ds, "regime": str(n)})
                obs.append(np.array([shift]))
                reps.append(rng.normal(shift, 0.001, size=(B, 1)))
        return cells, obs, reps, True, "x"
    rows = a40.difference_rows(result(0.03), result(0.01), B)
    r5 = next(r for r in rows if r["row"] == "n=5" and r["subset"] == "all")
    assert abs(r5["estimate"] - 0.02) < 1e-12 and r5["ci_lo"] > 0
    assert {r["subset"] for r in rows} == {"all", "without_bloodmnist"} and len(rows) == 10


# ------------------------------------------------------------------ 5
def test_masking_removes_exactly_the_listed_images():
    a40 = _a40()
    ft = a40.ft
    rng = np.random.default_rng(4)
    N = 30
    y = np.r_[0, 1, rng.integers(0, 2, N - 2)]
    cell = _cell(ft, "breastmnist", "5", [1, 2], y, _probs(rng, 2, N, 2, y, 1), _probs(rng, 2, N, 2, y, 0))
    tup = ("ns", lambda c, e: [cell], "diff", True, 2, "label")
    m = a40.masked_tuple(tup, {("breastmnist", "5"): {0, 7, 29}}, 28)
    out, = m[1](None, "ns")
    keep = [i for i in range(N) if i not in (0, 7, 29)]
    assert np.array_equal(out["y"], y[keep]) and np.array_equal(out["arms"]["a"], cell["arms"]["a"][:, keep])
    assert m[0] == "ns" and m[2:5] == tup[2:5]


def test_moves_materially_is_half_of_the_half_width():
    a40 = _a40()
    full = {"estimate": 0.010, "ci_lo": 0.000, "ci_hi": 0.020}            # half-width 0.010, threshold 0.005
    assert not a40.moves_materially(full, {"estimate": 0.0149})
    assert a40.moves_materially(full, {"estimate": 0.0151})
    assert a40.moves_materially(full, {"estimate": 0.0049})


# ------------------------------------------------------------------ 6
def test_rate_rows_recompute_09s_choice_and_take_the_best_n5_rate():
    a40 = _a40()
    recs = []
    for arm, best_pooled, best5 in (("quantum_vqc", "1e-02", "3e-02"), ("matched_param_fullrank", "1e-02", "1e-02")):
        for lr in ("3e-03", "1e-02", "3e-02"):
            for n in (5, 20, 100):
                v = 0.80 if lr == best_pooled else 0.70
                if n == 5:
                    v = 0.75 if lr == best5 and lr != best_pooled else (0.74 if lr == best_pooled else 0.60)
                recs.append({"keys": {"arm": arm, "lr": lr, "regime": n, "dim": 4}, "val_auc": v})
    t = a40.val_table(recs, lambda k: True)
    rows, choice = a40.rate_rows({"quantum_vqc": t, "matched_param_fullrank": t},
                                 {"quantum_vqc": 1e-2, "matched_param_fullrank": 1e-2})
    assert choice == {"quantum_vqc": "1e-02", "matched_param_fullrank": "1e-02"}
    r = rows[0]
    assert r["best_n5_rates"] == ["3e-02", "1e-02"]
    assert abs(r["at_pooled"] - 0.0) < 1e-12 and abs(r["at_best_n5"] - 0.01) < 1e-12
    with pytest.raises(SystemExit):
        a40.rate_rows({"quantum_vqc": t, "matched_param_fullrank": t}, {"quantum_vqc": 3e-2})


# ------------------------------------------------------------------ 7, 8
def test_ledger_finds_the_prediction_names():
    a40 = _a40()
    rows = a40.ledger("## Amendment 33\n- **R5-P1.** x\nS-P1 and D-P3; H-S6 too.\n### Part A\nH3: y\nH1 holds.\n")
    names = [r["prediction"] for r in rows]
    assert names == ["R5-P1", "S-P1", "D-P3", "H-S6", "H3", "H1"]
    assert rows[0]["first_heading"] == "Amendment 33" and rows[-1]["first_heading"] == "Part A"
    with open(os.path.join(HERE, "..", "docs", "analysis_plan.md"), encoding="utf-8") as f:
        found = {r["prediction"] for r in a40.ledger(f.read())}
    assert {"H-P1", "R5-P1", "E3-P2", "G-P1", "D-P1", "S-P1", "H3", "C1-P1"} <= found


def test_notebook_roles():
    with open(os.path.join(SCRIPTS, "s3_colab.ipynb")) as f:
        nb = json.load(f)
    src = "\n".join(c["source"] for c in nb["cells"])
    for role in ("A40a", "A40b", "A40c1", "A40c", "A40d", "A40e"):
        assert f'"{role}"' in src
    assert 'assert ROLE in ("X", "CL", "PX", "A42") + A40_ROLES or cpu == "AMD EPYC 7B12"' in src   # A42: 16 Dec
    assert "tests/test_amendment40.py" in src
