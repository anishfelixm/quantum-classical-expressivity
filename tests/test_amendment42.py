"""
AMENDMENT 42 and the record of 16 December 2026: the code, checked before any of its runs (16 December 2026).

1. The statistic pairs all four arms on one draw: identical bank and cache arms give D = 0 exactly; a shift in
   one side's VQC moves D by that shift's AUC effect.
2. The predicates take exactly the runs the amendment names (54: the original settings on the gate bank; 31/32:
   Amendment 40 part A's original sides) and nothing else.
3. The reading follows the amendment's fixed rule.
4. Namespace 54 is known to replay.py and build_unclipped_view.py (CPU-recorded); the notebook has the roles.
5. The A41s correction: main_orig reads the 10 October cache (--cache-dir), never the gate bank, and Amendment
   41 counts only entries rebuilt from it.

Run:  python -m pytest tests/test_amendment42.py -v
"""
import importlib
import importlib.util
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..", "scripts")
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, SCRIPTS)


def _load(name, path=None):
    spec = importlib.util.spec_from_file_location(name, path or os.path.join(SCRIPTS, name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _torch_or_skip():
    try:
        import torch
        torch.zeros(1) + 1
        return torch
    except Exception:
        pytest.skip("needs torch (runs on Colab)")


def _cell(a42, shift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    N, S, C = 400, 12, 3
    y = rng.integers(0, C, N)

    def probs(s):
        L = rng.normal(0, 1, (S, N, C))
        L[:, np.arange(N), y] += s
        P = np.exp(L)
        return (P / P.sum(-1, keepdims=True)).astype(np.float32)
    vc, mc = probs(1.0), probs(0.8)
    vb = vc.copy() if shift == 0 else probs(1.0 + shift)
    mb = mc.copy()
    return {"dataset": "d", "regime": "5", "seeds": list(range(S)), "n_seeds": S, "y": y,
            "arms": {"vb": vb, "mb": mb, "vc": vc, "mc": mc}}


def test_statistic_is_paired_and_zero_when_nothing_changes():
    a42 = _load("analyse_amendment42")
    c = _cell(a42)
    N, S = len(c["y"]), c["n_seeds"]
    db, dc, D = a42.stat_dd(c, np.arange(N), np.arange(S))
    assert db == dc and D == 0.0
    obs, reps = a42.cell_job((c, 50, 7))
    assert np.allclose(reps[:, 2][np.isfinite(reps[:, 2])], 0.0)     # every draw pairs the sides


def test_statistic_moves_with_a_shift_on_the_bank_side():
    a42 = _load("analyse_amendment42")
    c = _cell(a42, shift=1.5, seed=1)
    N, S = len(c["y"]), c["n_seeds"]
    db, dc, D = a42.stat_dd(c, np.arange(N), np.arange(S))
    assert D > 0.05 and abs(D - (db - dc)) < 1e-12


def test_predicates_take_exactly_the_named_runs():
    a42 = _load("analyse_amendment42")
    base = dict(dataset="pathmnist", regime="5", dim=4, seed=42, fp="all", aug=0)
    v54 = dict(base, arm="quantum_vqc", lrh="1e-02", lrq="1e-02", bb="resnet18_l3", img=28)
    m54 = dict(base, arm="matched_param_fullrank", lrh="1e-02", notanh=0, bb="resnet18_l3", img=28)
    bv, bm = a42.bank_want("quantum_vqc"), a42.bank_want("matched_param_fullrank")
    assert bv(v54) and bm(m54) and not bv(m54) and not bm(v54)
    assert not bv({k: v for k, v in v54.items() if k != "bb"})            # not on the bank
    assert not bm(dict(m54, notanh=1)) and not bm({k: v for k, v in m54.items() if k != "notanh"})
    assert not bv(dict(v54, wd="1e-04")) and not bv(dict(v54, lrq="1e-03")) and not bv(dict(v54, bn="pca"))
    cv, cm = a42.cache_want("quantum_vqc"), a42.cache_want("matched_param_fullrank")
    v31 = {k: v for k, v in v54.items() if k not in ("bb", "img")}
    m32 = {k: v for k, v in m54.items() if k not in ("bb", "img")}
    assert cv(v31) and cm(m32) and not cv(v54) and not cm(m54) and not cm(dict(m32, notanh=1))
    s = a42.sides(False)
    assert s["vb"][0] == s["mb"][0] == "54_feature_source"
    assert (s["vc"][0], s["mc"][0]) == ("31_entangling_range", "32_squash")
    assert a42.sides(True)["vc"][0] == "X_31_entangling_range"


def test_reading_rule():
    a42 = _load("analyse_amendment42")
    inside = [{"row": "D", "subset": "all", "estimate": 0.001, "ci_lo": -0.01, "ci_hi": 0.012}]
    outside = [{"row": "D", "subset": "all", "estimate": 0.02, "ci_lo": 0.005, "ci_hi": 0.035}]
    assert a42.verdict(inside)["F-P1"] == "HOLDS"
    assert a42.verdict(inside)["reading"].startswith("changing only the feature source")
    assert a42.verdict(outside)["F-P1"] == "FAILS"
    assert a42.verdict(outside)["reading"].startswith("A1 compares the seeds together")


def test_pooled_rows_use_equal_weight_per_cell():
    a42 = _load("analyse_amendment42")
    cells = [_cell(a42, shift=s, seed=i) for i, s in enumerate((0.0, 1.0))]
    for i, c in enumerate(cells):
        c["dataset"] = f"d{i}"
    res = [a42.cell_job((c, 300, 11 + i)) for i, c in enumerate(cells)]
    rows = a42.pooled_rows(cells, [r[0] for r in res], [r[1] for r in res], 300)
    pooled = next(r for r in rows if r["row"] == "D" and r["subset"] == "all")
    assert abs(pooled["estimate"] - np.mean([r[0][2] for r in res])) < 1e-12
    assert sum(1 for r in rows if r.get("descriptive")) == 2


def test_namespace_known_to_replay_and_views():
    _torch_or_skip()
    import config
    rp = _load("replay_a42", os.path.join(SCRIPTS, "replay.py"))
    view = _load("view_a42", os.path.join(SCRIPTS, "build_unclipped_view.py"))
    assert config.A42_NS == "54_feature_source"
    assert rp.SOURCES[config.A42_NS] == rp.SCRIPT_01 and config.A42_NS in rp.CROSS_DEVICE
    assert config.A42_NS in view.SOURCES and config.A42_NS not in view.NO_PREDICTIONS


def test_notebook_roles_and_namespace_text():
    with open(os.path.join(SCRIPTS, "s3_colab.ipynb")) as f:
        nb = "\n".join(c["source"] for c in json.load(f)["cells"])
    assert '"A42r"' in nb and '"A42"' in nb and "tests/test_amendment42.py" in nb
    assert '"54_feature_source"' in nb and "--defaults-check" in nb
    cfg = open(os.path.join(HERE, "..", "src", "config.py")).read()
    assert 'A42_NS = "54_feature_source"' in cfg
    a = open(os.path.join(SCRIPTS, "analyse_amendment42.py")).read()
    assert '"54_feature_source"' in a


def test_a41s_reads_the_10_october_cache(tmp_path):
    src = open(os.path.join(SCRIPTS, "stage3_saturation.py")).read()
    assert "--cache-dir" in src and 'FEATURES_ORIG = "10 October cache"' in src
    assert 'S.get("feat_bb")' not in src and "feat_img" not in src
    with open(os.path.join(SCRIPTS, "s3_colab.ipynb")) as f:
        nb = "\n".join(c["source"] for c in json.load(f)["cells"])
    assert "superseded_bank" in nb and "--cache-dir" in nb
    a41 = _load("analyse_amendment41")
    part = tmp_path / "stage3_saturation_31_entangling_range.part1of2.json"
    part.write_text(json.dumps({
        "a": {"status": "ok", "n_active": 3},                                          # the bank pass
        "b": {"status": "ok", "n_active": 2, "features": "10 October cache"},
        "c": {"status": "integrity check failed (1e-03 > 1e-05)", "features": "10 October cache"}}))
    assert set(a41.sat_entries(str(tmp_path), "31_entangling_range", a41.ORIG_FEATURES)) == {"b"}
    assert set(a41.sat_entries(str(tmp_path), "31_entangling_range")) == {"a", "b"}
