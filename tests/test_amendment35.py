"""
AMENDMENT 35, PART A: the code, checked before any Part A run (11 December 2026).

What must hold, and why:

1. THE FRESH SEEDS ARE FRESH. 40 distinct seeds, sharing no value with any
   seed list the code defines (confirmatory, ALL_SEEDS, SEEDS_BY_DIM, the
   tuning seeds of 09 and 18, the PCA pool seed). The notebook also checks
   every seed recorded in the shards on Drive.
2. THE CACHES ARE THE STUDY'S CACHES. The builder names files exactly as
   01.get_cached_features does and builds all 4 x 5 x 40 = 800 of them.
3. THE RUNS LAND WHERE THE ANALYSIS LOOKS. A Part A run's shard keys (as 01
   writes them) pass the analysis predicate for its own arm and no other; an
   option key (wd, dropout, fpen, notanh, ...) or augmentation fails it.
4. THE HYPOTHESES ARE THE AMENDMENT'S. H1 and H3 hold only with a positive
   estimate and a BH-adjusted p (m = 2) below 0.05; H2 only with the upper
   bound below +0.005.
5. RE-EXECUTION KNOWS THE NAMESPACE. replay.py and build_unclipped_view.py
   accept 44_fresh_seeds as a CPU-recorded 01 source.

Run:  python -m pytest tests/test_amendment35.py -v
"""
import importlib
import importlib.util
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
SCRIPTS = os.path.join(HERE, "..", "scripts")
sys.path.insert(0, SRC)
sys.path.insert(0, SCRIPTS)
import config                                                   # noqa: E402


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ 1. seeds
def test_fresh_seeds_are_forty_and_new():
    bfc = _load(os.path.join(SCRIPTS, "build_fresh_caches.py"), "bfc_t")
    fresh = config.FRESH_SEEDS
    assert len(fresh) == 40 and len(set(fresh)) == 40
    lists = bfc.known_seed_lists()
    assert {"ALL_SEEDS", "CONFIRMATORY_SEEDS", "09_lr_selection.TUNING_SEEDS",
            "18_regularisation_selection.TUNING_SEEDS", "01.POOL_SEED"} <= set(lists)
    assert lists["09_lr_selection.TUNING_SEEDS"] == [90001, 90002, 90003, 90004, 90005]
    for name, seeds in lists.items():
        assert not set(fresh) & set(seeds), name
    bfc.check_fresh()                                           # the builder's own check passes


# ------------------------------------------------------------------ 2. caches
def test_cache_names_and_count():
    bfc = _load(os.path.join(SCRIPTS, "build_fresh_caches.py"), "bfc_t2")
    t = bfc.tasks()
    assert len(t) == len(set(t)) == 4 * 5 * 40
    assert bfc.tag("pathmnist", "100", 70001) == "pathmnist__r100__s70001.pt"
    src = open(os.path.join(SRC, "01_frozen_backbone_ablation.py"), encoding="utf-8").read()
    assert 'tag = f"{dataset}__r{regime}__s{seed}.pt"' in src      # the name 01 reads
    assert {d for d, _, _ in t} == set(config.DATASETS)
    assert {s for _, _, s in t} == set(config.FRESH_SEEDS)


# ------------------------------------------------------------------ 3. keys and predicates
def _keys(arm, **over):
    exp01 = _load(os.path.join(SRC, "01_frozen_backbone_ablation.py"), "exp01_a35")
    base = dict(dataset="bloodmnist", regime="5", dim=4, seed=70001, arm=arm,
                freeze_policy="all", augment=False, n_layers=None, use_tanh=True,
                angle_scale=None, lr_head=1e-2, lr_quantum=1e-2, bottleneck=None, head_rank=None)
    base.update(over)
    return exp01._shard_keys(**base)


def test_part_a_keys_pass_their_own_predicate_only():
    a35 = importlib.import_module("analyse_amendment35")
    for arm in a35.ARMS:
        k = _keys(arm)
        assert a35.want(arm)(k), arm
        for other in a35.ARMS:
            if other != arm:
                assert not a35.want(other)(k), (arm, other)
    k = _keys("quantum_vqc")
    assert set(k) == {"dataset", "regime", "dim", "seed", "arm", "fp", "aug", "lrh", "lrq"}
    assert "lrq" not in _keys("matched_sine")
    assert not a35.want("quantum_vqc")(_keys("quantum_vqc", seed=42))            # not a fresh seed
    assert not a35.want("matched_sine")(_keys("matched_sine", augment=True))
    assert not a35.want("matched_sine")(_keys("matched_sine", lr_head=3e-2))
    assert not a35.want("quantum_vqc")(_keys("quantum_vqc", lr_quantum=3e-2))
    assert not a35.want("matched_param_fullrank")(_keys("matched_param_fullrank", weight_decay=1e-2))
    assert not a35.want("matched_param_fullrank")(_keys("matched_param_fullrank", tanh_explicit=True))


# ------------------------------------------------------------------ 4. hypotheses
def _row(a, est, lo, hi, p):
    return {"analysis": a, "row": "n=5", "estimate": est, "ci_lo": lo, "ci_hi": hi, "p": p}


def test_hypotheses_follow_the_amendment():
    a35 = importlib.import_module("analyse_amendment35")
    ev = a35.evaluate([_row("a35_sine_vs_matched", 0.02, 0.01, 0.03, 0.001),
                       _row("a35_vqc_vs_matched", 0.01, -0.001, 0.02, 0.03),
                       _row("a35_vqc_vs_sine", -0.01, -0.02, 0.0049, 0.05)])
    assert ev["H1"]["holds"]
    assert abs(ev["H1"]["p_adj_family"] - 0.002) < 1e-12 and abs(ev["H3"]["p_adj_family"] - 0.03) < 1e-12
    assert ev["H3"]["holds"]                       # p_adj 0.03 < 0.05 with a positive estimate
    assert ev["H2"]["holds"]
    ev = a35.evaluate([_row("a35_sine_vs_matched", 0.02, 0.01, 0.03, 0.001),
                       _row("a35_vqc_vs_matched", 0.01, -0.001, 0.02, 0.04),
                       _row("a35_vqc_vs_sine", -0.01, -0.02, 0.005, 0.05)])
    assert ev["H3"]["holds"]                       # 0.04 stays 0.04 after BH (largest p)
    assert not ev["H2"]["holds"]                   # the bound must be strictly below +0.005
    ev = a35.evaluate([_row("a35_sine_vs_matched", 0.02, 0.01, 0.03, 0.03),
                       _row("a35_vqc_vs_matched", 0.01, -0.001, 0.02, 0.06)])
    assert ev["H1"]["holds"] is False              # 0.03 * 2 / 1 = 0.06 after BH
    ev = a35.evaluate([_row("a35_sine_vs_matched", -0.02, -0.03, -0.01, 0.001),
                       _row("a35_vqc_vs_matched", 0.01, 0.001, 0.02, 0.001)])
    assert not ev["H1"]["holds"]                   # significant but in the wrong direction
    rows = [_row("a35_sine_vs_matched", 0.02, 0.01, 0.03, 0.001),
            dict(_row("a35_sine_vs_matched", -0.05, -0.06, -0.04, 0.001), subset="bloodmnist"),
            _row("a35_vqc_vs_matched", 0.01, 0.001, 0.02, 0.001)]
    assert a35.evaluate(rows)["H1"]["holds"]       # per-dataset rows never enter a hypothesis


# ------------------------------------------------------------------ 5. re-execution
def test_replay_and_view_know_the_namespace():
    for f in ("replay.py", "build_unclipped_view.py"):
        assert '"44_fresh_seeds"' in open(os.path.join(SCRIPTS, f), encoding="utf-8").read(), f
    replay = _load(os.path.join(SCRIPTS, "replay.py"), "replay_a35")
    assert replay.SOURCES["44_fresh_seeds"] == "01_frozen_backbone_ablation.py"
    assert "44_fresh_seeds" in replay.CROSS_DEVICE
    view = _load(os.path.join(SCRIPTS, "build_unclipped_view.py"), "view_a35")
    assert "44_fresh_seeds" in view.SOURCES
    assert "44_fresh_seeds" not in view.NO_PREDICTIONS
    k = _keys("matched_sine")
    rec = {"keys": dict(k), "metrics": {}, "config": {}, "history": {"train_loss": [0.5]},
           "predictions_file": "x.npz"}
    args = replay.call_args_01(rec)
    assert args["train_history"] is True and args["save_predictions"] is True
    assert args["lr_head"] == pytest.approx(1e-2)
