"""The faster bootstrap gives the original's numbers to the last bit, and a wrong one stops the analysis."""
import importlib
import os
import sys

import numpy as np
import pytest
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", x) for x in ("scripts", "src")]
ab = importlib.import_module("analyse_batch")
cm = importlib.import_module("clinical_metrics")
fs = importlib.import_module("fast_stats")
ft = importlib.import_module("13_family_table")
POS = {"breastmnist": 0, "pneumoniamnist": 1}
SINGLE = rankdata(np.zeros((1, 2), np.float32), axis=1).dtype != np.float64
needs = pytest.mark.skipif(fs.numba is None or SINGLE, reason="needs numba and the locked SciPy (ranks in double)")
SETS = [("breastmnist", 60, 2), ("bloodmnist", 200, 8)]


def _probs(rng, y, C, S=12):
    Z = rng.normal(size=(S, len(y), C)) + np.eye(C)[y]
    P = (np.exp(Z) / np.exp(Z).sum(-1, keepdims=True)).astype(np.float32)
    P[::3] = np.round(P[::3], 1)                                       # many ties
    P[1] = P[1, :1]                                                    # one seed gives every image the same score
    return P


def _cell(ds, N, C, tags, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, C, N)
    y[:C] = range(C)
    return {"dataset": ds, "regime": "5", "seeds": list(range(12)), "n_seeds": 12, "y": y,
            "arms": {t: _probs(rng, y, C) for t in tags}}


@needs
@pytest.mark.parametrize("ds, N, C", SETS)
def test_auc_is_identical_with_ties_and_absent_classes(ds, N, C):
    c = _cell(ds, N, C, ("a",))
    P, y, rng = c["arms"]["a"], c["y"], np.random.default_rng(1)
    f = fs.FastAuc(y, P)
    for _ in range(50):
        idx, ss = rng.integers(0, N, N), rng.integers(0, 12, 12)
        assert fs.same(f.draw(idx, ss), ft.auc_batch(y[idx], P[ss][:, idx]))
    one = np.zeros(N, int)                                             # a draw with one class only
    assert np.isnan(f.draw(one, ss)).all() and np.isnan(ft.auc_batch(y[one], P[ss][:, one])).all()


@pytest.mark.parametrize("ds, N, C", SETS)
def test_clinical_metrics_are_identical(ds, N, C):
    c = _cell(ds, N, C, ("a",))
    P, y, rng = c["arms"]["a"], c["y"], np.random.default_rng(2)
    f = fs.FastClinical(y, P, ds, POS, cm.N_BINS)
    for _ in range(50):
        idx, ss = rng.integers(0, N, N), rng.integers(0, 12, 12)
        assert fs.same(f.draw(idx, ss, cm._nanmean), cm.metrics(y[idx], P[ss][:, idx], ds, POS))


@needs
@pytest.mark.parametrize("stat, tags", [("diff", ("a", "b")), ("dd", ("a1", "b1", "a0", "b0")),
                                        ("share", tuple(f"{t}|{x}" for x in ab.SETTINGS for t in ("um", "vq", "nc")))])
def test_a_whole_bootstrap_is_identical(stat, tags, monkeypatch):
    c = _cell("bloodmnist", 200, 8, tags)
    new = ab.cell_job((c, stat, 40, 5))
    monkeypatch.setattr(fs, "prepare_auc", lambda cell: None)          # the original routine
    old = ab.cell_job((c, stat, 40, 5))
    assert all(fs.same(a, b) for a, b in zip(new, old))


@needs
def test_a_difference_stops_the_analysis(monkeypatch):
    c = _cell("breastmnist", 60, 2, ("a", "b"))
    c["arms"]["b"] = 1 - c["arms"]["a"]
    draw = fs.FastAuc.draw
    monkeypatch.setattr(fs.FastAuc, "draw", lambda self, i, s: draw(self, i, s) * (1 + 1e-15))
    with pytest.raises(RuntimeError, match="differs from the original"):
        ab.cell_job((c, "diff", 5, 5))


def test_a_nan_score_uses_the_original_routine():
    c = _cell("breastmnist", 60, 2, ("a", "b"))
    c["arms"]["a"][0, 0, 0] = np.nan
    assert fs.prepare_auc(c) is None
