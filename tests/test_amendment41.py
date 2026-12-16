"""
AMENDMENT 41: the code, checked before any of its analyses is computed (15 December 2026).

1. A (within an arm) is the mean over cells of the Spearman correlation between n_active and AUC over seeds;
   cells where n_active does not vary are left out and counted.
2. B (between the arms) pairs the two arms by seed and correlates the cell means of the differences.
3. The reading follows the amendment's fixed rule.
4. stage3_saturation.py's main_orig setting filters to runs without bb/img keys and reads the 10 October cache
   the runs trained on (record of 16 December 2026; first written with the gate bank's features); the notebook
   has the two roles.

Run:  python -m pytest tests/test_amendment41.py -v
"""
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


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCRIPTS, name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _cells():
    rng = np.random.default_rng(0)
    cells = {}
    for ds in ("breastmnist", "bloodmnist"):
        for n in ("5", "100"):
            v = {}
            for s in range(40):
                na = int(rng.integers(1, 5))
                v[s] = (na, 0.6 + 0.05 * na + rng.normal(0, 0.01))      # AUC rises with n_active
            w = {s: (4, 0.85 + rng.normal(0, 0.01)) for s in range(40)}   # constant n_active
            cells[(ds, n)] = {"quantum_vqc": v, "quantum_vqc_nocnot": w}
    return cells


def test_within_arm_detects_a_link_and_skips_constant_cells():
    a41 = _load("analyse_amendment41")
    rng = np.random.default_rng(1)
    r = a41.within_arm(_cells(), "quantum_vqc", "5", 200, rng)
    assert r["estimate"] > 0.8 and r["ci_lo"] > 0.5 and r["cells_used"] == 2
    assert a41.within_arm(_cells(), "quantum_vqc_nocnot", "5", 50, rng) is None   # n_active never varies


def test_between_arms_pairs_by_seed():
    a41 = _load("analyse_amendment41")
    rng = np.random.default_rng(2)
    all_cells = {}
    for i, st in enumerate(("main", "E6", "E1")):
        c = {}
        for ds in ("breastmnist", "bloodmnist"):
            gap = i + (ds == "bloodmnist")
            c[(ds, "5")] = {"quantum_vqc": {s: (4 - gap, 0.7) for s in range(10)},
                            "quantum_vqc_nocnot": {s: (4, 0.7 + 0.01 * gap) for s in range(10)}}
        all_cells[st] = c
    pairs = a41.pair_cells(all_cells)
    assert len(pairs) == 6 and all(len(p[3]) == 10 for p in pairs)
    b = a41.between_arms(pairs, 100, rng)
    assert b["estimate"] > 0.9


def test_reading_rule():
    a41 = _load("analyse_amendment41")
    none = {("E6", "quantum_vqc", "5"): {"ci_lo": -0.1, "ci_hi": 0.2}}
    assert a41.reading(none, {"ci_lo": -0.2, "ci_hi": 0.3})["text"].startswith("saturation does not")
    neg = {("E6", "quantum_vqc", "5"): {"ci_lo": -0.4, "ci_hi": -0.1}}
    assert a41.reading(neg, None)["text"].startswith("saturation is associated")
    assert a41.reading(none, {"ci_lo": 0.1, "ci_hi": 0.6})["between_arms_link"]


def test_main_orig_setting_and_notebook_roles():
    src = open(os.path.join(SCRIPTS, "stage3_saturation.py")).read()
    assert '"main_orig"' in src and "--cache-dir" in src        # the 10 October cache (record of 16 December)
    a3 = _load("analyse_stage3")
    S = {"backbone": None, "imgsize": None}
    assert a3.setting_keys_ok({"arm": "quantum_vqc"}, S)
    assert not a3.setting_keys_ok({"arm": "quantum_vqc", "bb": "resnet18_l3", "img": 28}, S)
    with open(os.path.join(SCRIPTS, "s3_colab.ipynb")) as f:
        nb = "\n".join(c["source"] for c in json.load(f)["cells"])
    assert '"A41s"' in nb and '"A41"' in nb and "tests/test_amendment41.py" in nb
