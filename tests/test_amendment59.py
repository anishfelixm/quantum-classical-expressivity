"""Amendment 59 (28 December 2026): every circuit from the same random start, the random-start VQC on the fresh seeds,
E5 at one rate, and the epoch cap for the random start outside the main setting."""
import importlib
import json
import math
import os
import sys
import types

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import config                                                                          # noqa: E402
from models.registry import QUANTUM_ARMS, build_arm                                    # noqa: E402

ab = importlib.import_module("analyse_batch")
a57 = importlib.import_module("analyse_amendment57")
PAIRS = [(ab.NOCNOT_U, ab.NOCNOT), (ab.UNMIXED_U, ab.UNMIXED)]
RATES = {("78_start_tune", ab.START): 1e-2, ("82_start_ext_tune", ab.START): 3e-3, ("70_nohead_tune", ab.NOHEAD): 3e-2,
         ("70_nohead_tune", ab.LOWRANK): 3e-3}


def _build(arm, seed=42, **kw):
    torch.manual_seed(seed)
    return build_arm(arm, d=4, num_classes=2, seed=seed, build_backbone=False, **kw)


class _Rates:
    seldir = "/nonexistent"

    def lr42(self):
        return {ab.SINE: 1e-2, ab.NOCNOT: 1e-2}

    def learned(self, name, arm):
        return 1e-3 if name == "E5" else 1e-2

    def batch(self, ns, name, label):
        return RATES.get((ns, label), 1e-2)


def _row(an, n, est, lo, hi, p=0.001, out="delta"):
    return {"analysis": an, "output": out, "row": f"n={n}", "subset": "all", "estimate": est, "ci_lo": lo, "ci_hi": hi, "p": p}


# ------------------------------------------------------------------ the two arms
@pytest.mark.parametrize("seed", [42, 90001, 10007])
@pytest.mark.parametrize("new,old", PAIRS)
def test_only_the_24_angles_start_differently(new, old, seed):
    a, b, v = _build(old, seed), _build(new, seed), _build(ab.START, seed)
    sa, sb, sv = a.state_dict(), b.state_dict(), v.state_dict()
    assert [k for k in sa if not torch.equal(sa[k], sb[k])] == ["head.q_layer.weights"]
    assert all(torch.equal(sb[k], sv[k]) for k in sv)                # the random-start VQC's own angles, seed by seed
    assert sum(p.numel() for p in b.head.parameters()) == 24
    w = b.head.q_layer.weights
    assert w.requires_grad and 0 <= float(w.detach().min()) and float(w.detach().max()) <= 2 * math.pi
    x = (torch.rand(32, 4) - .5) * np.pi
    with torch.no_grad():
        assert not torch.allclose(b.head(x), v.head(x), atol=1e-3)   # another circuit than the VQC ...
        w.copy_(a.head.q_layer.weights)
        assert torch.equal(a.head(x), b.head(x))                     # ... and its own circuit, angles aside


@pytest.mark.parametrize("arm", [ab.NOCNOT_U, ab.UNMIXED_U])
def test_the_random_stream_and_the_groups(arm):
    torch.manual_seed(5)
    build_arm("quantum_vqc", d=4, num_classes=2, seed=5, build_backbone=False)
    u = torch.rand(4)
    torch.manual_seed(5)
    m = build_arm(arm, d=4, num_classes=2, seed=5, build_backbone=False)
    assert torch.equal(u, torch.rand(4))
    m.forward_from_features(torch.randn(8, 256)).pow(2).mean().backward()
    assert m.head.q_layer.weights.grad.abs().sum() > 0
    assert [sum(p.numel() for p in v["params"]) for v in m.param_groups(0, 1e-3, 1e-1, 1e-4) if v["lr"] == 1e-1] == [24]


def test_without_cnots_output_i_reads_input_i_only():
    m, x = _build(ab.NOCNOT_U), torch.zeros(1, 4)
    with torch.no_grad():
        base = m.head(x)
        for i in range(4):
            y = x.clone()
            y[0, i] = .7
            assert [j for j in range(4) if abs(float(m.head(y)[0, j] - base[0, j])) > 1e-6] in ([i], [])


def test_registered_everywhere():
    rp, bu = importlib.import_module("replay"), importlib.import_module("build_unclipped_view")
    a54, rp50 = importlib.import_module("analyse_amendment54"), importlib.import_module("analyse_rate_probe")
    for arm in (ab.NOCNOT_U, ab.UNMIXED_U):
        assert arm in QUANTUM_ARMS and arm in rp.QUANTUM and arm in config.ARM_DISPLAY_NAMES
    for ns in config.A59_TUNE_NS:
        assert rp.SOURCES[ns] == "09_lr_selection.py" and ns in rp.CROSS_DEVICE and ns in bu.SOURCES
        assert ns in bu.NO_PREDICTIONS and ns in a54.BATCH_TUNE and ns in rp50.TUNING
    for ns in config.A59_RUN_NS:
        assert rp.SOURCES[ns] == rp.SCRIPT_01 and ns in rp.CROSS_DEVICE and ns in bu.SOURCES and ns not in bu.NO_PREDICTIONS
    assert set(config.A59_TUNE_NS) | set(config.A59_RUN_NS) <= set(ab.NS.values())
    assert len(set(ab.NS.values())) == len(ab.NS) and {"a59a", "a59r", "a59f"} <= set(ab.FAMILIES)


# ------------------------------------------------------------------ part A
MAIN = dict(seed=42, lrh="1e-02", lrq="1e-02", aug=0, dim=4, regime=5, dataset="bloodmnist")


@pytest.mark.parametrize("u", [False, True])
def test_part_a_sides(u):
    v = "X_" if u else ""
    g = ab.a59a_groups("main", _Rates(), u)
    assert len(g) == 7
    s = g["a59a_main_nocnot_vs_vqc"][2]
    assert {t: s[t][0] for t in s} == {"a1": v + "85_like_start", "b1": v + "79_start", "a0": v + "43_new_arms",
                                       "b0": v + "31_entangling_range"}
    for t, arm in (("a1", ab.NOCNOT_U), ("b1", ab.START), ("a0", ab.NOCNOT), ("b0", ab.VQC)):
        assert s[t][1](dict(MAIN, arm=arm)) and not s[t][1](dict(MAIN, arm=ab.UNMIXED_U))
    s = g["a59a_main_unmixed_vs_vqc"][2]
    assert {t: s[t][0] for t in s} == {"a1": v + "85_like_start", "b1": v + "79_start", "a0": v + "75_unmixed",
                                       "b0": v + "31_entangling_range"}
    s = g["a59a_main_nohead_vs_nocnot"][2]
    assert s["a1"] is s["a0"] and s["a1"][0] == v + "73_nohead" and s["b1"][0] == v + "85_like_start"
    S = config.STAGE3_SETTINGS["E2"]
    g = ab.a59a_groups("E2", _Rates(), u)
    assert list(g) == [k.replace("main", "e2") for k in ab.a59a_groups("main", _Rates(), u)]
    s = g["a59a_e2_nocnot_vs_vqc"][2]
    assert (s["a1"][0], s["b1"][0]) == (v + "87_like_start_ext", v + "83_start_ext")
    assert s["a1"][1](dict(MAIN, arm=ab.NOCNOT_U, bb=S["backbone"], img=S["imgsize"])) and not s["a1"][1](dict(MAIN, arm=ab.NOCNOT_U))
    ns, f = ab.a59_side("E2", ab.UNMIXED_U, _Rates(), u)                         # Amendment 60
    assert ns == v + "87_like_start_ext" and f(dict(MAIN, arm=ab.UNMIXED_U, bb=S["backbone"], img=S["imgsize"]))


def test_no_rule_for_the_other_settings():
    """Amendment 60: both circuits run in every setting, so nothing is decided by the main setting's result."""
    rows = [_row("a59a_main_nocnot_start", n, -.02, -.03, -.01) for n in ab.REGIMES]
    ev = ab.a59a_evaluate("main", rows)
    assert "extension" not in ev and ev["main no-CNOT, random - near-zero start"]["moves_more_than_0.01_at_n"] == list(ab.REGIMES)
    assert ab.a59a_evaluate("main", rows[:-1]) == {}


def test_predictions():
    rows = [_row("a59a_main_nocnot_start", n, -.02, -.03, -.01) for n in ab.REGIMES]
    rows += [_row("a59a_main_nocnot_vs_vqc", 5, *x, out=o) for o, x in
             (("delta_1", (.01, .002, .02)), ("delta_0", (.03, .02, .04)), ("D", (-.02, -.03, -.01)))]
    rows += [_row("a59a_main_unmixed_vs_vqc", 5, *x, out=o) for o, x in
             (("delta_1", (.001, -.01, .01)), ("delta_0", (.03, .02, .04)), ("D", (-.02, -.03, .001)))]
    ev = ab.a59a_evaluate("main", rows)
    flat = {k: v for e in ev.values() for k, v in e.items() if k.startswith("P59")}
    assert flat == {"P59-A1": "HOLDS", "P59-A2": "HOLDS", "P59-A3": "FAILS"}
    assert ev["a59a_main nocnot_vs_vqc n=5"]["reading"] == "same verdict; its size changes with the starting angles"
    ev = ab.a59a_evaluate("E6", [dict(r, analysis=r["analysis"].replace("main", "e6")) for r in rows])
    assert {k for e in ev.values() for k in e if k.startswith("P59")} == {"P59-A5"}
    assert {k for e in ev.values() for k in e if k.startswith("P60")} == {"P60-B"}


def test_share_from_either_start():
    """Known answers: from random starts the readout is worth 0.01 of a 0.04 deficit, near zero 0.038 of 0.04."""
    A = {"um|random": .71, "vq|random": .70, "nc|random": .74, "um|near zero": .698, "vq|near zero": .66, "nc|near zero": .70}
    obs = ab.comb_share2({k: np.full(3, v) for k, v in A.items()})
    names = ab.STATS["share2"][1]
    got = dict(zip(names, obs))
    assert len(names) == 6 and abs(got["readout|random"] - .01) < 1e-9 and abs(got["deficit|near zero"] - .04) < 1e-9
    assert abs(got["half|random"] + .01) < 1e-9 and abs(got["half|near zero"] - .018) < 1e-9
    rng = np.random.default_rng(0)
    reps = [np.stack([ab.comb_share2({k: np.full(3, v + rng.normal(0, .001)) for k, v in A.items()}) for _ in range(400)])
            for _ in range(4)]
    ev = ab.a59s_evaluate([obs] * 4, reps, 400)
    assert ev["random"]["P59-A4"] == "HOLDS" and ev["random"]["reading"].endswith("and less than half of it")
    assert ev["near zero"]["reading"].startswith("more than half") and "P59-A4" not in ev["near zero"]
    assert ev["random"]["share explained"].startswith("0.25") and ev["near zero"]["share explained"].startswith("0.95")
    assert ev["random against near zero"]["readout: random - near zero"]["ci_hi"] < 0
    s = ab.a59s_sides(_Rates(), True)
    assert set(s) == set(A) and s["vq|random"][0] == "X_79_start" and s["um|near zero"][0] == "X_75_unmixed"
    assert ab.views_of("a59s", None, _Rates()) == sorted({x[0][2:] for x in s.values()})


# ------------------------------------------------------------------ part B: the fresh seeds
def test_fresh_sides_and_family():
    g = ab.a59f_groups("main", _Rates(), False)
    fresh = tuple(config.FRESH_SEEDS)
    for _, stat, s, _ in g.values():
        assert stat == "diff" and all(tuple(p.seeds) == fresh for _, p in s.values())
    assert (g["a59f_main_start"][2]["a"][0], g["a59f_main_start"][2]["b"][0]) == ("89_start_fresh", "44_fresh_seeds")
    assert g["a59f_main_nohead_vs_start"][2]["a"][0] == "76_nohead_fresh"
    with pytest.raises(SystemExit):
        ab.a59f_groups("E1", _Rates(), False)
    assert ab.A59_FRESH == (("S-F1", "nohead_vs_start", 5), ("S-F2", "nohead_vs_start", 100), ("S-F3", "start", 20),
                            ("S-F4", "start_vs_matched", 20))
    rows = [_row("a59f_main_nohead_vs_start", 5, .02, .01, .03, .001), _row("a59f_main_nohead_vs_start", 100, .01, .001, .02, .04),
            _row("a59f_main_start", 20, .01, .001, .02, .03), _row("a59f_main_start_vs_matched", 20, -.01, -.02, -.001, .01)]
    ev = ab.a59f_evaluate(rows)
    assert [ev[k]["verdict"] for k in ("S-F1", "S-F2", "S-F3", "S-F4")] == ["SUPPORTED"] * 3 + ["NOT SUPPORTED"]
    assert ab.a59f_evaluate(rows[:-1]) == {} and "a59f" in ab.CONFIRMATORY and "a59a" not in ab.CONFIRMATORY


# ------------------------------------------------------------------ part C: E5 at one rate
def test_e5_splits_the_start_from_the_rate():
    g = ab.a59r_groups("E5", _Rates(), False)
    S = config.STAGE3_SETTINGS["E5"]
    k = dict(MAIN, bb=S["backbone"], img=S["imgsize"], lrh="3e-03", lrq="3e-03")
    s, r = g["a59r_e5_start"][2], g["a59r_e5_rate"][2]
    assert s["a"][0] == "83_start_ext" and s["a"][1](dict(k, arm=ab.START))
    assert s["b"] is r["a"] and s["b"][0] == "88_e5_same_rate" and s["b"][1](dict(k, arm=ab.VQC))
    assert r["b"][0] == S["runs"] and r["b"][1](dict(k, arm=ab.VQC, lrh="1e-03", lrq="1e-03")) and not r["b"][1](dict(k, arm=ab.VQC))
    for bad in ("main", "E1"):
        with pytest.raises(SystemExit):
            ab.a59r_groups(bad, _Rates(), False)
    rows = [_row("a59r_e5_start", 100, -.002, -.008, .004), _row("a59r_e5_rate", 100, -.009, -.013, -.005)]
    e = ab.a59r_evaluate("E5", rows)["E5 n=100"]
    assert e["P59-C"] == "HOLDS" and "no effect of the starting angles" in e["reading"] and "an effect of the rate" in e["reading"]
    rows[0] = _row("a59r_e5_start", 100, -.01, -.02, -.001)
    assert ab.a59r_evaluate("E5", rows)["E5 n=100"]["P59-C"] == "FAILS"


@pytest.mark.parametrize("diff,want", [(None, (0, 0)), (0, (160, 0)), (3, (160, 3))])
def test_e5_repeats_amendment_43(monkeypatch, diff, want):
    S = config.STAGE3_SETTINGS["E5"]

    def recs(ns):
        if ns == "55_rate_n5" and diff is None:
            return []
        i, out = 0, []
        for d in config.DATASETS:
            for s in config.CONFIRMATORY_SEEDS:
                x = .7 + (1e-12 if ns == "55_rate_n5" and i < (diff or 0) else 0)
                out.append({"keys": dict(MAIN, arm=ab.VQC, dataset=d, seed=s, bb=S["backbone"], img=S["imgsize"],
                                         lrh="3e-03", lrq="3e-03"), "metrics": {"auc": x, "macro_f1": .5}})
                i += 1
        return out
    monkeypatch.setattr(ab, "_SHARDS", {})
    ctx = types.SimpleNamespace(shards=types.SimpleNamespace(load_all=recs), config=types.SimpleNamespace(SHARD_DIR="x"))
    assert ab.a59r_check(ctx, _Rates()) == want


# ------------------------------------------------------------------ the epoch cap
@pytest.mark.parametrize("late_arm,late,listed,alone", [(ab.START, "E1", [], ["E1"]), (ab.START, "main", ["main"], []),
                                                        (ab.NOHEAD, "E1", ["E1"], [])])
def test_the_random_start_is_lengthened_but_lists_only_main(monkeypatch, late_arm, late, listed, alone):
    def fake_pick(ctx, ns, pred, n):
        arm, end = pred
        return {d: {s: {"keys": {"dataset": d, "seed": s, "arm": arm}, "git_sha": "abcdef1234", "epochs_run": 100,
                        "best_epoch": 95 if (end and s % 4 == 0) else 40} for s in range(40)} for d in config.DATASETS}
    monkeypatch.setattr(ab, "a59_side", lambda name, arm, r, u: (f"ns_{name}", (arm, name == late and arm == late_arm)))
    monkeypatch.setattr(ab, "pick", fake_pick)
    ctx = types.SimpleNamespace(shards=types.SimpleNamespace(shard_name=lambda ns, **k: f"{ns}{k}"))
    r = a57.build(ctx, None)
    assert r["listed"] == listed and r["random_start_only"] == alone and len(r["table"]) == 35
    if listed:
        assert ab.START in {u["arm"] for u in r["units"]} and sum(len(u["names"]) for u in r["units"]) == 7 * 160


# ------------------------------------------------------------------ the notebook
def test_notebook_roles():
    nb = json.load(open(os.path.join(HERE, "..", "scripts", "b43_colab.ipynb")))
    g = {}
    exec("".join(nb["cells"][1]["source"]), g)
    for j in ("9A", "9E"):
        for r in (f"T{j}Q", f"S{j}", f"R{j}Q", f"L{j}T", f"U{j}T", f"L{j}", f"U{j}", f"V{j}", f"Z{j}"):
            assert r in g["ROLES"], r
    for r in ("R9RQ", "L9R", "U9R", "Z9R", "R9FQ", "L9F", "U9F", "Z9F", "R9GQ", "R9GC", "L9G", "U9G", "Z9G"):
        assert r in g["ROLES"] and (r in g["ANY_CPU"]) == (r[0] == "Z"), r
    assert {"R9FQ", "L9F", "U9F"} <= g["FRESH_ROLES"] and "R9RQ" not in g["FRESH_ROLES"]
    assert len(g["ROLES"]) == len(set(g["ROLES"]))
    assert tuple(g["TUNE"][j]["ns"] for j in ("9A", "9E")) == config.A59_TUNE_NS
    assert tuple(g["RUNS"][j] for j in ("9A", "9E", "9R", "9F")) == config.A59_RUN_NS
    c8 = "".join(nb["cells"][8]["source"])
    assert 'if ROLE[1:3] == "9E"' not in c8                                       # Amendment 60: no rule left to meet
    h = {}
    i = c8.index("def short(arm):")
    exec(c8[i:c8.index("\ndef ", i + 1)], h)
    names = [h["short"](a) for a in sorted(QUANTUM_ARMS)]
    assert h["short"](ab.NOCNOT) == "nocnot" and len({h["short"](a) for a in (ab.START, ab.NOCNOT_U, ab.UNMIXED_U)}) == 3
    assert len(names) == len(set(names))
