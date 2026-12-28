"""Amendment 57 (24 December 2026): random starting angles, the epoch cap outside the main setting, and two
no-head contrasts Amendment 55 left out."""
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
from models.classical_fourier import exact_basis                                       # noqa: E402
from models.registry import QUANTUM_ARMS, build_arm                                    # noqa: E402

ab = importlib.import_module("analyse_batch")
a57 = importlib.import_module("analyse_amendment57")


def _build(arm, seed=42, **kw):
    torch.manual_seed(seed)
    return build_arm(arm, d=4, num_classes=2, seed=seed, build_backbone=False, **kw)


class _Rates:
    seldir = "/nonexistent"

    def lr42(self):
        return {ab.SINE: 1e-2, ab.NOCNOT: 1e-2}

    def learned(self, name, arm):
        return 1e-2

    def batch(self, ns, name, label):
        return 1e-2


def _row(an, n, est, lo, hi, p=0.001, out="delta"):
    return {"analysis": an, "output": out, "row": f"n={n}", "subset": "all", "estimate": est, "ci_lo": lo, "ci_hi": hi, "p": p}


# ------------------------------------------------------------------ part A: the arm
@pytest.mark.parametrize("seed", [42, 90001, 10007])
def test_only_the_24_angles_start_differently(seed):
    a, b = _build("quantum_vqc", seed), _build(ab.START, seed)
    sa, sb = a.state_dict(), b.state_dict()
    assert sorted(sa) == sorted(sb)
    assert [k for k in sa if not torch.equal(sa[k], sb[k])] == ["head.q_layer.weights"]
    assert sum(p.numel() for p in b.head.parameters()) == 24 and b.head.effective_ranges == a.head.effective_ranges
    w = b.head.q_layer.weights
    assert w.requires_grad and 0 <= float(w.detach().min()) and float(w.detach().max()) <= 2 * math.pi
    with torch.no_grad():                                     # the same circuit: equal angles, equal outputs
        w.copy_(a.head.q_layer.weights)
        x = (torch.rand(32, 4) - .5) * np.pi
        assert torch.equal(a.head(x), b.head(x))


def test_the_random_stream_is_used_as_before():
    torch.manual_seed(5)
    build_arm("quantum_vqc", d=4, num_classes=2, seed=5, build_backbone=False)
    u = torch.rand(4)
    torch.manual_seed(5)
    build_arm(ab.START, d=4, num_classes=2, seed=5, build_backbone=False)
    assert torch.equal(u, torch.rand(4))


def test_the_start_is_uniform_on_0_to_2pi():
    w = np.sort(np.concatenate([_build(ab.START, s).head.q_layer.weights.detach().numpy().ravel() for s in range(120)]))
    ks = np.abs(w / (2 * np.pi) - (np.arange(len(w)) + .5) / len(w)).max() + .5 / len(w)
    assert len(w) == 2880 and ks < 1.95 / np.sqrt(len(w))      # Kolmogorov-Smirnov, 0.1% level


def test_it_stays_in_the_circuits_81_function_span_and_trains():
    m = _build(ab.START)
    x = (torch.rand(400, 4, generator=torch.Generator().manual_seed(1)) - .5) * np.pi
    with torch.no_grad():
        Y, P = m.head(x).double().numpy(), exact_basis(x.double()).numpy()
    assert np.abs(P @ np.linalg.lstsq(P, Y, rcond=None)[0] - Y).max() < 1e-5
    m.forward_from_features(torch.randn(8, 256)).pow(2).mean().backward()
    assert m.head.q_layer.weights.grad.abs().sum() > 0
    g = m.param_groups(0, 1e-3, 1e-1, 1e-4)
    assert [sum(p.numel() for p in v["params"]) for v in g if v["lr"] == 1e-1] == [24]


def test_registered_everywhere():
    rp, bu = importlib.import_module("replay"), importlib.import_module("build_unclipped_view")
    a54, rp50 = importlib.import_module("analyse_amendment54"), importlib.import_module("analyse_rate_probe")
    assert ab.START in QUANTUM_ARMS and ab.START in rp.QUANTUM and ab.START in config.ARM_DISPLAY_NAMES
    for ns in config.A57_TUNE_NS:
        assert rp.SOURCES[ns] == "09_lr_selection.py" and ns in rp.CROSS_DEVICE and ns in bu.SOURCES
        assert ns in bu.NO_PREDICTIONS and ns in a54.BATCH_TUNE and ns in rp50.TUNING
    for ns in config.A57_RUN_NS:
        assert rp.SOURCES[ns] == rp.SCRIPT_01 and ns in rp.CROSS_DEVICE and ns in bu.SOURCES and ns not in bu.NO_PREDICTIONS
    assert set(config.A57_TUNE_NS) | set(config.A57_RUN_NS) <= set(ab.NS.values())
    assert {"a57a", "a57b", "a57c", "a57p"} <= set(ab.FAMILIES)


# ------------------------------------------------------------------ part A: sides, sizes and readings
MAIN = dict(seed=42, lrh="1e-02", lrq="1e-02", aug=0, dim=4, regime=5, dataset="bloodmnist")
BANK = dict(MAIN, bb="resnet18_l3", img=28)


@pytest.mark.parametrize("u", [False, True])
def test_part_a_sides_main(u):
    v = "X_" if u else ""
    g = ab.a57a_groups("main", _Rates(), u)
    assert list(g) == ["a57a_main_start"] + [f"a57a_main_{t}" for t, _, _, _ in ab.A57A_CLAIMS]
    s = g["a57a_main_start"][2]
    assert (s["a"][0], s["b"][0]) == (v + "79_start", v + "31_entangling_range")
    assert s["a"][1](dict(MAIN, arm=ab.START)) and s["b"][1](dict(MAIN, arm=ab.VQC))
    assert not s["a"][1](dict(MAIN, arm=ab.VQC)) and not s["a"][1](dict(BANK, arm=ab.START))
    ns = {"nocnot_vs_vqc": "43_new_arms", "sine_vs_vqc": "43_new_arms", "sinecosine_vs_vqc": "39_fourier_cpu"}
    for tag, other in ns.items():                                              # X - VQC: only the VQC side changes
        _, stat, s, reg = g[f"a57a_main_{tag}"]
        assert stat == "dd" and reg == ab.REGIMES and s["a1"][0] == s["a0"][0] == v + other
        assert s["b1"][0] == v + "79_start" and s["b0"][0] == v + "31_entangling_range"
    s = g["a57a_main_vqc_vs_matched"][2]                                       # VQC - matched
    assert s["a1"][0] == v + "79_start" and s["a0"][0] == v + "31_entangling_range" and s["b1"][0] == s["b0"][0] == v + "32_squash"
    f = g["a57a_main_sinecosine_vs_vqc"][2]["a1"][1]
    assert f(dict(MAIN, arm=ab.FOURIER)) and not f(dict(MAIN, arm=ab.FOURIER, notanh=1)) and not f(dict(BANK, arm=ab.FOURIER))


def test_part_a_sides_other_settings_and_frozen():
    S = config.STAGE3_SETTINGS["E2"]
    g = ab.a57a_groups("E2", _Rates(), False)
    k = dict(MAIN, bb=S["backbone"], img=S["imgsize"])
    s = g["a57a_e2_start"][2]
    assert s["a"][0] == "83_start_ext" and s["a"][1](dict(k, arm=ab.START)) and s["b"][0] == S["runs"]
    g = ab.a57p_groups("main", _Rates(), False)
    s = g["a57p_main_start"][2]
    assert (s["a"][0], s["b"][0]) == ("81_start_pca", "58_pca_retuned")
    assert s["a"][1](dict(BANK, arm=ab.START, bn="pca")) and not s["a"][1](dict(BANK, arm=ab.START, bn="pca_scaled"))
    assert not s["a"][1](dict(BANK, arm=ab.START))
    s = g["a57p_main_vqc_vs_matched"][2]
    assert s["b1"] == s["b0"] and s["b1"][1](dict(BANK, arm=ab.MATCHED, bn="pca"))
    s = g["a57p_main_nohead_vs_vqc"][2]
    assert s["a1"][0] == s["a0"][0] == "74_nohead_pca" and s["b1"][0] == "81_start_pca"
    with pytest.raises(SystemExit):
        ab.a57p_groups("E2", _Rates(), False)


@pytest.mark.parametrize("moves,extend", [({5: .0101}, True), ({100: -.012}, True), ({5: .0099, 20: -.0099}, False)])
def test_the_rule_for_the_other_settings(moves, extend):
    rows = [_row("a57a_main_start", n, moves.get(n, .001), -.02, .02) for n in ab.REGIMES]
    ev = ab.a57a_evaluate("main", rows)
    assert ev["extension"]["extend"] is extend
    assert ev["main random - near-zero start"]["moves_more_than_0.01_at_n"] == [n for n, v in moves.items() if abs(v) > .01]
    assert "extension" not in ab.a57a_evaluate("E1", [dict(r, analysis="a57a_e1_start") for r in rows])
    assert ab.a57a_evaluate("main", rows[:-1]) == {}                            # never decided on part of the sizes


def test_predictions_and_readings():
    rows = [_row("a57a_main_start", n, .02, .01, .03) for n in ab.REGIMES]
    t = "a57a_main_vqc_vs_matched"
    rows += [_row(t, 5, .03, .01, .05, out="delta_1"), _row(t, 5, .01, .001, .02, out="delta_0"),
             _row(t, 5, .02, .01, .03, out="D"), _row(t, 100, .018, .01, .026, out="D"),
             _row(t, 100, .01, .002, .02, out="delta_1"), _row(t, 100, -.008, -.01, -.002, out="delta_0")]
    ev = ab.a57a_evaluate("main", rows)
    assert ev["main random - near-zero start"]["P57-A1"] == "HOLDS"
    assert ev["main random-start VQC - matched, n=100"]["P57-A2"] == "FAILS"
    assert ev["a57a_main vqc_vs_matched n=5"]["reading"] == "same verdict; its size changes with the starting angles"
    assert ev["a57a_main vqc_vs_matched n=5"]["reading_first_rule"] == "same with either start"
    assert ev["a57a_main vqc_vs_matched n=100"]["reading_first_rule"] == "depends on the starting angles"
    assert ev["a57a_main vqc_vs_matched n=100"]["reading"].startswith("the result depends")       # opposite signs, D excludes 0
    rows[0] = _row("a57a_main_start", 5, -.02, -.03, -.01)
    assert ab.a57a_evaluate("main", rows)["main random - near-zero start"]["P57-A1"] == "FAILS"


# ------------------------------------------------------------------ part C: saved runs
def test_part_c(tmp_path):
    g = ab.a57c_groups("main", _Rates(), False)
    assert list(g) == ["a57c_main_vs_sinecosine", "a57c_main_vs_reupload", "a57c_main_nohead_vs_vqc"]
    s = g["a57c_main_vs_reupload"][2]
    assert (s["a"][0], s["b"][0]) == ("73_nohead", "31_entangling_range") and s["b"][1](dict(MAIN, arm=ab.REUPLOAD))
    r = _Rates()
    r.seldir = str(tmp_path)
    assert list(ab.a57c_groups("E1", r, False)) == ["a57c_e1_vs_sinecosine"]
    (tmp_path / f"lr_selection_{ab.NS['a57et']}_E1.json").write_text("{}")
    assert list(ab.a57c_groups("E1", r, False)) == ["a57c_e1_vs_sinecosine", "a57c_e1_nohead_vs_vqc"]
    ev = ab.a57c_evaluate("main", [_row("a57c_main_vs_sinecosine", 5, -.02, -.03, -.01)])
    assert ev["main vs_sinecosine n=5"]["reading"] == "the sine-cosine head improves on no head"


# ------------------------------------------------------------------ part B
def test_part_b_sides_and_readings():
    for name in ab.SETTINGS:
        g = ab.a57b_groups(name, _Rates(), False)
        assert len(g) == 6                                       # Amendment 59: the random start in every setting
        for _, stat, s, reg in g.values():
            assert stat == "dd" and reg == (5,)
            assert s["a1"] == ("B_" + s["a0"][0], s["a0"][1]) and s["b1"] == ("B_" + s["b0"][0], s["b0"][1])
    with pytest.raises(SystemExit):
        ab.a57b_groups("E1", _Rates(), True)

    def rows(d1, d0):
        return [_row("a57b_e1_nocnot_vs_vqc", 5, *d1, out="delta_1"), _row("a57b_e1_nocnot_vs_vqc", 5, *d0, out="delta_0"),
                _row("a57b_e1_nocnot_vs_vqc", 5, 0, -1, 1, out="D")]
    ev = ab.a57b_evaluate("E1", rows((.03, .01, .05), (.02, .01, .03)))["E1 nocnot_vs_vqc"]
    assert ev["P57-B"] == "HOLDS" and ev["reading_first_rule"].startswith("robust")
    ev = ab.a57b_evaluate("E1", rows((.01, -.01, .03), (.02, .01, .03)))["E1 nocnot_vs_vqc"]
    assert ev["P57-B"] == "FAILS" and ev["reading"].startswith("not resolved")


@pytest.mark.parametrize("late,arms", [("E5", 7), ("main", 7)])
def test_list_takes_every_arm_of_a_listed_setting(monkeypatch, late, arms):
    def fake_pick(ctx, ns, pred, n):
        arm, end = pred
        return {d: {s: {"keys": {"dataset": d, "seed": s, "arm": arm}, "git_sha": "abcdef1234", "epochs_run": 100,
                        "best_epoch": 95 if (end and s % 4 == 0) else 40} for s in range(40)} for d in config.DATASETS}
    monkeypatch.setattr(ab, "a59_side", lambda name, arm, r, u: (f"ns_{name}", (arm, name == late and arm == ab.VQC)))
    monkeypatch.setattr(ab, "pick", fake_pick)
    ctx = types.SimpleNamespace(shards=types.SimpleNamespace(shard_name=lambda ns, **k: f"{ns}{k}"))
    r = a57.build(ctx, None)
    assert r["listed"] == [late] and {u["setting"] for u in r["units"]} == {late}
    assert {u["arm"] for u in r["units"]} == set(a57.ARMS) and sum(len(u["names"]) for u in r["units"]) == arms * 160


# ------------------------------------------------------------------ the probe and the notebook
def test_probe_skips_the_extension_only_when_it_was_never_run(tmp_path):
    rp50 = importlib.import_module("analyse_rate_probe")

    def write(ns, sts):
        for st in sts:
            (tmp_path / f"lr_selection_{ns}_{st}.json").write_text(json.dumps({"selected": {}, "full_sweep": {}, "end_of_grid": []}))
    for ns, T in rp50.TUNING.items():
        if not T.get("optional"):
            write(ns, T["settings"])
    assert rp50.probe_labels(str(tmp_path)) == []
    write("82_start_ext_tune", ["E6"])
    with pytest.raises(SystemExit):
        rp50.probe_labels(str(tmp_path))
    write("82_start_ext_tune", rp50.E_SETTINGS)
    assert rp50.probe_labels(str(tmp_path)) == []
    (tmp_path / "lr_selection_78_start_tune_main.json").unlink()
    with pytest.raises(SystemExit):
        rp50.probe_labels(str(tmp_path))


def test_notebook_roles():
    nb = json.load(open(os.path.join(HERE, "..", "scripts", "b43_colab.ipynb")))
    g = {}
    exec("".join(nb["cells"][1]["source"]), g)
    for j in ("7A", "7P", "7E"):
        for r in (f"T{j}Q", f"S{j}", f"R{j}Q", f"L{j}T", f"U{j}T", f"L{j}", f"U{j}", f"V{j}", f"Z{j}"):
            assert r in g["ROLES"], r
        assert (f"V{j}" in g["ANY_CPU"]) and f"T{j}Q" not in g["ANY_CPU"] and f"L{j}" not in g["ANY_CPU"]
    assert {"Z7C", "Z7T", "Z7B", "C7BQ", "C7BC"} <= set(g["ROLES"]) and "C7BQ" not in g["ANY_CPU"]
    assert len(g["ROLES"]) == len(set(g["ROLES"]))
    assert tuple(g["TUNE"][j]["ns"] for j in ("7A", "7P", "7E")) == config.A57_TUNE_NS
    assert tuple(g["RUNS"][j] for j in ("7A", "7P", "7E")) == config.A57_RUN_NS
    c8 = "".join(nb["cells"][8]["source"])
    assert c8.index('ROLE[:3] in ("C7B", "C9B")') < c8.index('elif ROLE[0] == "C"')
    assert c8.index("    extension_met()") < c8.index('if ROLE[0] == "T":')      # checked before anything can train
