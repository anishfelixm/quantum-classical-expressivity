"""Amendment 60 (29 December 2026): the changed readout from a random start in every setting, E1 on the fresh seeds, and the
epoch check of the random-start circuits."""
import importlib
import json
import os
import sys
import types

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import config                                                                          # noqa: E402

ab = importlib.import_module("analyse_batch")
a57 = importlib.import_module("analyse_amendment57")
a60 = importlib.import_module("analyse_amendment60")
E1 = config.STAGE3_SETTINGS["E1"]


class _Rates:
    seldir = "/nonexistent"

    def lr42(self):
        return {ab.SINE: 1e-2, ab.NOCNOT: 1e-2}

    def learned(self, name, arm):
        return {ab.VQC: 1e-2, ab.MATCHED: 1e-3}.get(arm, 1e-2)

    def batch(self, ns, name, label):
        return {ab.LOWRANK: 3e-3}.get(label, 1e-2)


def _row(an, n, est, lo, hi, p=0.001, out="delta", subset="all"):
    return {"analysis": an, "output": out, "row": f"n={n}", "subset": subset, "estimate": est, "ci_lo": lo, "ci_hi": hi, "p": p}


def test_registered_everywhere():
    rp, bu, rp50 = (importlib.import_module(m) for m in ("replay", "build_unclipped_view", "analyse_rate_probe"))
    ns = config.A60_RUN_NS[0]
    assert ns == ab.NS["a60f"] and rp.SOURCES[ns] == rp.SCRIPT_01 and ns in rp.CROSS_DEVICE and ns in bu.SOURCES
    assert ns not in bu.NO_PREDICTIONS and not rp50.TUNING["86_like_start_ext_tune"].get("optional")
    assert {"a60f", "a60b"} <= set(ab.FAMILIES) and "a60f" in ab.CONFIRMATORY and "a60b" not in ab.CONFIRMATORY


# ------------------------------------------------------------------ part A: five settings
def test_share_over_the_settings():
    """Known answers. Random start: readout 0.01 of a 0.04 deficit in four settings, all of it in E5; near zero: 0.95."""
    A = {}
    for s in ab.SETTINGS:
        A.update({f"vq|random|{s}": .70, f"nc|random|{s}": .74, f"um|random|{s}": .74 if s == "E5" else .71,
                  f"vq|near zero|{s}": .66, f"nc|near zero|{s}": .70, f"um|near zero|{s}": .698})
    f = lambda e: ab.comb_share_all({k: np.full(3, v + e()) for k, v in A.items()})                       # noqa: E731
    obs, rng = f(lambda: 0), np.random.default_rng(0)
    assert len(obs) == len(ab.STATS["share_all"][1]) == 36
    reps = [np.stack([f(lambda: rng.normal(0, .0005)) for _ in range(300)]) for _ in range(4)]
    ev = ab.a60s_evaluate([obs] * 4, reps, 300)
    e = ev["all five, random start"]
    assert abs(e["readout (changed readout - VQC)"]["estimate"] - .016) < 1e-9 and e["P60-A"] == "HOLDS"
    assert e["share explained"].startswith("0.40") and ev["E5, random start"]["share explained"].startswith("1.00")
    assert ev["E5, random start"]["reading"].startswith("more than half")
    assert ev["main, random start"]["share explained"].startswith("0.25")
    assert ev["all five, near zero start"]["share explained"].startswith("0.95")
    assert sum("P60-A" in x for x in ev.values()) == 1
    s = ab.a60s_sides(_Rates(), False)
    assert set(s) == set(A) and s["um|random|E1"][0] == "87_like_start_ext" and s["nc|random|main"][0] == "85_like_start"
    assert s["vq|near zero|E1"][0] == E1["runs"] and s["um|near zero|E2"][0] == "75_unmixed"
    assert ab.views_of("a60s", None, _Rates()) == sorted({x[0] for x in s.values()})


# ------------------------------------------------------------------ part B: E1 on the fresh seeds
@pytest.mark.parametrize("u", [False, True])
def test_e1_fresh_sides(u):
    g = ab.a60f_groups("E1", _Rates(), u)
    k = dict(seed=70001, aug=0, dim=4, regime=5, dataset="bloodmnist", img=224)
    ok = {ab.START: dict(k, arm=ab.START, lrh="1e-02", lrq="1e-02"), ab.VQC: dict(k, arm=ab.VQC, lrh="1e-02", lrq="1e-02"),
          ab.MATCHED: dict(k, arm=ab.MATCHED, lrh="1e-03"), ab.NOHEAD: dict(k, arm=ab.NOHEAD, lrh="1e-02"),
          ab.LOWRANK: dict(k, arm=ab.LOWRANK, lrh="3e-03")}
    want = {"start_vs_matched": (ab.START, ab.MATCHED), "start": (ab.START, ab.VQC), "nohead_vs_start": (ab.NOHEAD, ab.START),
            "start_vs_lowrank": (ab.START, ab.LOWRANK), "vqc_vs_matched": (ab.VQC, ab.MATCHED)}
    assert set(g) == {f"a60f_e1_{t}" for t in want}
    for t, arms in want.items():
        s = g[f"a60f_e1_{t}"][2]
        for side, arm in zip("ab", arms):
            ns, f = s[side]
            assert ns == ("X_" if u else "") + "90_e1_fresh" and tuple(f.seeds) == tuple(config.FRESH_SEEDS)
            assert [a for a in ok if f(ok[a])] == [arm]
            assert not f(dict(ok[arm], seed=42)) and not f({x: v for x, v in ok[arm].items() if x != "img"})
    with pytest.raises(SystemExit):
        ab.a60f_groups("main", _Rates(), u)


def test_e1_fresh_family():
    rows = [_row("a60f_e1_start_vs_matched", 5, .02, .01, .03), _row("a60f_e1_start_vs_matched", 20, .01, .001, .02, .03),
            _row("a60f_e1_start", 20, .01, -.001, .02, .06), _row("a60f_e1_nohead_vs_start", 100, .008, .004, .012),
            _row("a60f_e1_start_vs_matched", 5, .001, -.01, .01, subset="without_bloodmnist")]
    ev = ab.a60f_evaluate(rows)
    assert [ev[f"E-F{i}"]["verdict"] for i in (1, 2, 3, 4)] == ["SUPPORTED", "SUPPORTED", "NOT SUPPORTED", "SUPPORTED"]
    assert ev["E-F1"]["without BloodMNIST (description)"]["estimate"] == .001
    assert ev["E-F1"]["p_adj_over_8_with_Amendment_59"] == "Z9F has not run"
    main = [_row(f"a59f_main_{t}", n, .1, .05, .2, .5) for _, t, n in ab.A59_FRESH]
    e8 = ab.a60f_evaluate(rows, main)
    assert abs(e8["E-F2"]["p_adj_over_8_with_Amendment_59"] - .08) < 1e-9                     # 0.03 x 8 / 3
    assert abs(e8["E-F2"]["p_adj_family_of_4"] - .04) < 1e-9 and e8["E-F2"]["verdict"] == "SUPPORTED"
    assert ab.a60f_evaluate(rows[1:4]) == {}


def test_the_bank_serves_the_fresh_seeds():
    """gather() picks a run's images by split_indices from banks of whole splits, so no seed needs a file of its own."""
    fb = importlib.import_module("feature_bank")
    y = np.repeat([0, 1], 400)
    a, b = (fb.split_indices({"train": y, "val": y}, "breastmnist", 5, s, config.BATCH_SIZE, False) for s in (70001, 70002))
    assert len(a["train"]) == 10 and sorted(a["train"]) != sorted(b["train"])


# ------------------------------------------------------------------ part C: the epoch check
def _ctx():
    return types.SimpleNamespace(shards=types.SimpleNamespace(shard_name=lambda ns, **k: f"{ns}{k}"))


@pytest.mark.parametrize("late,listed57,listed,newly,arms", [
    (None, [], [], [], {}), (None, ["main"], ["main"], [], {"main": 2}), (("E1", ab.START), [], ["E1"], ["E1"], {"E1": 9}),
    (("E5", ab.UNMIXED_U), ["main"], ["main", "E5"], ["E5"], {"main": 2, "E5": 9}),
    (("main", ab.NOCNOT_U), ["main"], ["main"], [], {"main": 2})])
def test_which_settings_and_arms_are_lengthened(monkeypatch, late, listed57, listed, newly, arms):
    def fake_pick(ctx, ns, pred, n):
        return {d: {s: {"keys": {"dataset": d, "seed": s, "arm": pred[1]}, "git_sha": "abcdef1234", "epochs_run": 100,
                        "best_epoch": 95 if (pred == late and s % 4 == 0) else 40} for s in range(40)} for d in config.DATASETS}
    monkeypatch.setattr(ab, "a59_side", lambda name, arm, r, u: (f"ns_{name}", (name, arm)))
    monkeypatch.setattr(ab, "pick", fake_pick)
    r = a60.build(_ctx(), None, listed57)
    assert (r["listed"], r["newly_listed"]) == (listed, newly) and len(r["table"]) == 15
    got = {s: {u["arm"] for u in r["units"] if u["setting"] == s} for s in listed}
    assert {s: len(a) for s, a in got.items()} == arms and all(set(a60.NEW) <= a for a in got.values())
    assert sum(len(u["names"]) for u in r["units"]) == 160 * sum(arms.values())


def test_long_contrasts():
    for name in ab.SETTINGS:
        g = ab.a60b_groups(name, _Rates(), False)
        assert len(g) == 4
        for _, stat, s, reg in g.values():
            assert stat == "dd" and reg == (5,) and s["a1"] == ("B_" + s["a0"][0], s["a0"][1])
            assert s["b1"] == ("B_" + s["b0"][0], s["b0"][1])
    with pytest.raises(SystemExit):
        ab.a60b_groups("E1", _Rates(), True)
    t = "a60b_e1_nocnot_vs_vqc"
    rows = [_row(t, 5, .03, .01, .05, out="delta_1"), _row(t, 5, .02, .01, .03, out="delta_0"), _row(t, 5, .01, -.01, .02, out="D")]
    e = ab.a60b_evaluate("E1", rows)["E1 nocnot_vs_vqc, random starts"]
    assert e["P60-C"] == "HOLDS" and e["reading"].startswith("same verdict")
    rows[0] = _row(t, 5, .01, -.01, .03, out="delta_1")
    assert ab.a60b_evaluate("E1", rows)["E1 nocnot_vs_vqc, random starts"]["P60-C"] == "FAILS"


# ------------------------------------------------------------------ the notebook
def test_notebook_roles():
    nb = json.load(open(os.path.join(HERE, "..", "scripts", "b43_colab.ipynb")))
    g = {}
    exec("".join(nb["cells"][1]["source"]), g)
    for r in ("R9GQ", "R9GC", "L9G", "U9G", "Z9G", "Z9T", "C9BQ", "C9BC", "Z9B"):
        assert r in g["ROLES"] and (r in g["ANY_CPU"]) == (r[0] == "Z"), r
    assert g["FRESH_BANK"] == {"R9GQ", "R9GC"} and not g["FRESH_BANK"] & g["FRESH_ROLES"]
    assert [a for a, _, _ in g["TUNE"]["9E"]["arms"]] == [ab.NOCNOT_U, ab.UNMIXED_U] and g["RUNS"]["9G"] == config.A60_RUN_NS[0]
    c8 = "".join(nb["cells"][8]["source"])
    assert c8.index('ROLE[:3] in ("C7B", "C9B")') < c8.index('elif ROLE[0] == "C"')
