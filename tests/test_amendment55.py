"""Amendment 55 (24 December 2026): the unmixed readout, the no-head control, the head map and the reference."""
import importlib
import itertools
import json
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import config                                                                          # noqa: E402
from models.classical_fourier import exact_basis                                       # noqa: E402
from models.quantum_vqc import unmixed_x_strings, zero_angle_supports                  # noqa: E402
from models.registry import QUANTUM_ARMS, build_arm                                    # noqa: E402

ab = importlib.import_module("analyse_batch")
br = importlib.import_module("batch_rebuild")


def _build(arm, seed=42, **kw):
    torch.manual_seed(seed)
    return build_arm(arm, d=4, num_classes=2, seed=seed, build_backbone=False, **kw)


def _x(n=64, seed=0):
    return (torch.rand(n, 4, generator=torch.Generator().manual_seed(seed)) - 0.5) * np.pi


# ------------------------------------------------------------------ part B: the arm
def test_supports_are_what_the_circuit_computes_at_zero_angles():
    sup = zero_angle_supports(4, (1, 2))
    assert sup == [{0, 1, 2, 3}, {0, 2, 3}, {0, 1}, {1, 2}]
    m = _build("quantum_vqc")
    with torch.no_grad():
        m.head.q_layer.weights.zero_()
        x = _x()
        want = torch.stack([torch.prod(torch.sin(x[:, sorted(s)]), 1) for s in sup], 1)
        assert (m.head(x) - want).abs().max() < 1e-5


def test_unmixed_starts_as_the_plain_sines_and_changes_only_the_readout():
    a, b = _build("quantum_vqc"), _build("quantum_vqc_unmixed")
    sa, sb = a.state_dict(), b.state_dict()
    assert sorted(sa) == sorted(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)
    assert a.head.effective_ranges == b.head.effective_ranges == (1, 2) and b.head.entangle
    assert sum(p.numel() for p in b.head.parameters()) == 24 and b.head.out_dim == 4
    with torch.no_grad():
        b.head.q_layer.weights.zero_()
        assert (b.head(_x()) - torch.sin(_x())).abs().max() < 1e-5


@pytest.mark.parametrize("d,L", [(2, 2), (3, 2), (4, 1), (4, 2), (4, 4), (5, 3), (8, 2)])
def test_x_strings_invert_the_supports(d, L):
    r = tuple((l % (d - 1)) + 1 if d > 1 else 0 for l in range(L))
    sup, xs = zero_angle_supports(d, r), unmixed_x_strings(d, r)
    for i, ws in enumerate(xs):
        s = set()
        for w in ws:
            s ^= set(sup[w])
        assert s == {i}


def test_unmixed_stays_in_the_circuits_81_function_span():
    m = _build("quantum_vqc_unmixed")
    with torch.no_grad():
        m.head.q_layer.weights.normal_(0, 1.0)
        x = _x(400)
        Y = m.head(x).double().numpy()
        P = exact_basis(x.double()).numpy()
    assert np.abs(P @ np.linalg.lstsq(P, Y, rcond=None)[0] - Y).max() < 1e-5


def test_unmixed_trains_and_uses_the_circuits_rate():
    m = _build("quantum_vqc_unmixed")
    loss = m.forward_from_features(torch.randn(8, 256)).pow(2).mean()
    loss.backward()
    assert m.head.q_layer.weights.grad.abs().sum() > 0 and m.head.grad_variance() is not None
    g = m.param_groups(0, 1e-3, 1e-1, 1e-4)
    assert [sum(p.numel() for p in x["params"]) for x in g if x["lr"] == 1e-1] == [24]


def test_no_head_has_no_head_parameters():
    m = _build("linear")
    assert sum(p.numel() for p in m.head.parameters()) == 0
    assert sum(p.numel() for p in m.parameters() if p.requires_grad) == 1038


# ------------------------------------------------------------------ registration
def test_new_names_are_registered_everywhere():
    rp, bu = importlib.import_module("replay"), importlib.import_module("build_unclipped_view")
    a54 = importlib.import_module("analyse_amendment54")
    assert "quantum_vqc_unmixed" in QUANTUM_ARMS and "quantum_vqc_unmixed" in rp.QUANTUM
    for ns in config.A55_TUNE_NS:
        assert rp.SOURCES[ns] == "09_lr_selection.py" and ns in rp.CROSS_DEVICE
        assert ns in bu.SOURCES and ns in bu.NO_PREDICTIONS and ns in a54.BATCH_TUNE
    for ns in config.A55_RUN_NS:
        assert rp.SOURCES[ns] == rp.SCRIPT_01 and ns in rp.CROSS_DEVICE
        assert ns in bu.SOURCES and ns not in bu.NO_PREDICTIONS
    assert set(config.A55_TUNE_NS) | set(config.A55_RUN_NS) | {config.A55_LOGREG_NS} <= set(ab.NS.values())
    assert {"a55a", "a55b", "a55c", "a55f"} <= set(ab.FAMILIES)


# ------------------------------------------------------------------ the families
class _Rates:
    def lr42(self):
        return {ab.SINE: 1e-2, ab.NOCNOT: 1e-2, ab.BOUNDED: 1e-2}

    def learned(self, name, arm):
        return 1e-2

    def batch(self, ns, name, label):
        return {"linear": 3e-2, "low_rank": 3e-3, "quantum_vqc_unmixed": 1e-2, "sine_elementwise": 1e-2,
                "quantum_vqc": 1.0, "matched_param_fullrank": 1e-1}[label.split("@")[0]]


@pytest.mark.parametrize("name", ab.SETTINGS)
@pytest.mark.parametrize("u", [False, True])
def test_every_contrast_has_the_new_arm_first(name, u):
    pre = "X_" if u else ""
    for fam, ns, n in (("a55a", "73_nohead", 8), ("a55b", "74_nohead_pca", 6), ("a55c", "75_unmixed", 3)):
        g = ab.FAMILIES[fam](name, _Rates(), u)
        assert len(g) == n
        for key, (label, stat, sides, regimes) in g.items():
            assert stat == "diff" and regimes == ab.REGIMES, key
            assert sides["b" if key.endswith("vqc_vs_lowrank") else "a"][0] == pre + ns, key
            assert len({tuple(sides[t][1].seeds) if hasattr(sides[t][1], "seeds")
                        else tuple(sorted(config.CONFIRMATORY_SEEDS)) for t in sides}) == 1
    g = ab.a55a_groups(name, _Rates(), u)
    assert g[f"a55a_{name.lower()}_vs_logreg"][2]["b"][0] == "77_logreg"      # no clipping, so no view
    assert g[f"a55a_{name.lower()}_vs_logreg"][2]["b"][1].dim == {"main": 256, "E1": 256, "E2": 768}.get(name, 1024)


def test_fresh_family_reads_only_fresh_seeds_and_only_main():
    g = ab.a55f_groups("main", _Rates(), False)
    assert len(g) == 5
    for key, (_, _, sides, _) in g.items():
        want = {"a55f_main_vqc_vs_lowrank": ("44_fresh_seeds", "76_nohead_fresh"),
                "a55f_main_vs_lowrank": ("76_nohead_fresh",) * 2}.get(key, ("76_nohead_fresh", "44_fresh_seeds"))
        assert (sides["a"][0], sides["b"][0]) == want, key
        assert sides["a"][1].seeds == sides["b"][1].seeds == tuple(range(70001, 70041))
    k = dict(arm="linear", seed=70001, lrh="3e-02", lrq="1e-03", aug=0, dim=4, regime=5)
    assert g["a55f_main_vs_vqc"][2]["a"][1](k) and not g["a55f_main_vs_vqc"][2]["a"][1](dict(k, seed=42))
    with pytest.raises(SystemExit):
        ab.a55f_groups("E1", _Rates(), False)


def _row(an, n, est, lo, hi, p=0.001):
    return {"analysis": an, "output": "delta", "row": f"n={n}", "subset": "all", "estimate": est, "ci_lo": lo,
            "ci_hi": hi, "p": p}


def test_verdicts_follow_the_plan():
    r = [_row("a55f_main_vs_vqc", 5, .02, .01, .03), _row("a55f_main_vs_vqc", 100, -.02, -.03, -.01),
         _row("a55f_main_vs_matched", 5, .01, .001, .02, p=.2), _row("a55f_main_vs_matched", 100, .01, .005, .02)]
    ev = ab.a55f_evaluate(r)
    assert [ev[k]["verdict"] for k in ("A-F1", "A-F2", "A-F3", "A-F4")] == [
        "SUPPORTED", "NOT SUPPORTED", "NOT SUPPORTED", "SUPPORTED"]
    assert ab.a55f_evaluate(r[:3]) == {}
    ev = ab.a55a_evaluate("E1", [_row("a55a_e1_vs_vqc", 5, .02, .01, .03), _row("a55a_e1_vs_sine", 5, -.02, -.03, -.01),
                                 _row("a55a_e1_vs_matched", 5, 0, -.01, .01)])
    assert ev["E1 vs_vqc"]["A-P1"] == "HOLDS" and "does worse than no head" in ev["E1 vs_vqc"]["reading"]
    assert "improves on no head" in ev["E1 vs_sine"]["reading"] and "no benefit" in ev["E1 vs_matched"]["reading"]
    for v, c, p1, p2, text in ((.01, .001, "HOLDS", "HOLDS", "not from entanglement"),
                               (.01, -.03, "HOLDS", "FAILS", "part of the deficit"),
                               (-.01, .001, "FAILS", "HOLDS", "does not explain")):
        e = ab.a55c_evaluate("E1", [_row("a55c_e1_vs_vqc", 5, v, v - .005, v + .005),
                                    _row("a55c_e1_vs_nocnot", 5, c, c - .005, c + .005)])["E1"]
        assert (e["B-P1"], e["B-P2"]) == (p1, p2) and text in e["reading_first_rule"]


# ------------------------------------------------------------------ Amendment 56
def test_second_control_has_24_parameters_and_its_own_verdicts():
    m = _build("low_rank")
    assert m.head.rank == 2 and sum(p.numel() for p in m.head.parameters()) == 24
    four = [_row("a55f_main_vs_vqc", 5, .02, .01, .03), _row("a55f_main_vs_vqc", 100, .02, .01, .03),
            _row("a55f_main_vs_matched", 5, .02, .01, .03), _row("a55f_main_vs_matched", 100, .02, .01, .03)]
    for lo, hi, v, text in ((-.02, .005, "HOLDS", "specific to one"), (.002, .02, "FAILS", "two parameter-matched"),
                            (-.005, .02, "FAILS", "not resolved")):
        e = ab.a55f_evaluate(four + [_row("a55f_main_vqc_vs_lowrank", 5, (lo + hi) / 2, lo, hi, p=.9)])
        assert e["A-F5"]["verdict"] == v and text in e["A-F5"]["reading"]
        assert [e[k]["p_adj_family_of_4"] for k in ("A-F1", "A-F4")] == [ab.a55f_evaluate(four)[k]["p_adj_family_of_4"]
                                                                        for k in ("A-F1", "A-F4")]
    assert ab.a55a_evaluate("E1", [_row("a55a_e1_vqc_vs_lowrank", 5, .01, .002, .02)])["E1 vqc_vs_lowrank"]["D-P1"] == "FAILS"


# ------------------------------------------------------------------ part C
def test_good_pairs_are_the_pairs_that_leave_two_plain_inputs():
    sup = [{j + 1 for j in s} for s in zero_angle_supports(4, (1, 2))]
    good = {p for p in itertools.combinations(range(1, 5), 2)
            if {next(iter(s - set(p))) for s in sup if len(s - set(p)) == 1} == set(range(1, 5)) - set(p)}
    assert good == br.GOOD_PAIRS


def test_head_map_counts_stuck_inputs_and_reads_the_rest():
    rng, b = np.random.default_rng(0), np.pi / 2
    z = rng.uniform(-1, 1, (300, 4))
    assert br.head_map(z, np.sin(z), b)["readable"] > 0.98
    prod = np.c_[z[:, 0] * z[:, 1], z[:, 1] * z[:, 2], z[:, 2] * z[:, 3], z[:, 0] * z[:, 3]]
    assert br.head_map(z, prod, b)["readable"] < 0.1
    z[:, 1] = b * np.sign(z[:, 1])
    out = br.head_map(z, z, b)
    assert out["stuck"] == [2] and sorted(out["r2"]) == [1, 3, 4] and out["readable"] == pytest.approx(1)
    assert br.head_map(np.full((10, 4), b), np.zeros((10, 4)), b)["readable"] is None


def test_headmap_summary():
    E = []
    for a, d, n, s in itertools.product(br.HEADMAP_ARMS, config.DATASETS, (5, 100), range(40)):
        stuck = [1, 4] if a == br.VQC else ([1, 2] if s % 3 == 0 else [])
        E.append(dict(arm=a, tag=a, dataset=d, regime=str(n), seed=s, status="ok", stuck=stuck,
                      readable=.2 + s / 1000 if a == br.VQC else .9,
                      **({"mean_abs_angle": .1} if a.startswith("quantum") else {})))
    assert len(E) == br.EXPECTED["headmap"]
    r = br.headmap_stats({"main": E}, np.random.default_rng(0))
    assert r["C-P1"]["main"]["verdict"] == r["C-P2"]["main"]["verdict"] == r["C-P3"][br.VQC]["verdict"] == "HOLDS"
    assert r["C-P3"][br.NOCNOT]["estimate"] == 0


# ------------------------------------------------------------------ the reference
def test_logreg_uses_validation_for_C_and_train_for_scaling():
    lr = importlib.import_module("logreg_reference")
    rng = np.random.default_rng(0)

    def mk(n):
        y = np.repeat([0, 1, 2], n)
        return rng.normal(size=(len(y), 30)) + y[:, None] * .5, y
    tr, va, te = mk(5), mk(10), mk(50)
    tr[0][:, 0] = 7.0                                       # a constant feature
    P, c, v = lr.fit(tr, va, te, 3)
    assert P.shape == (150, 3) and np.allclose(P.sum(1), 1) and len(v) == 7
    assert v[f"{c:.0e}"] == max(v.values()) and c == min(float(k) for k, a in v.items() if a == max(v.values()))
    Q, c2, _ = lr.fit(tr, va, (te[0][::-1], te[1][::-1]), 3)            # test images change nothing but themselves
    assert c2 == c and np.allclose(Q[::-1], P)
    assert np.array_equal(P, lr.fit(tr, va, te, 3)[0])


# ------------------------------------------------------------------ the notebook
def test_notebook_carries_the_roles():
    nb = json.load(open(os.path.join(HERE, "..", "scripts", "b43_colab.ipynb")))
    g = {}
    exec("".join(nb["cells"][1]["source"]), g)
    for r in ("T5AC", "T5BC", "T5CQ", "S5A", "S5B", "S5C", "R5AC", "R5BC", "R5CQ", "R5FC", "K5L", "L5AT", "U5CT", "L5F",
              "U5F", "V5A", "V5B", "V5C", "Z5A", "Z5B", "Z5C", "Z5F", "Z5H"):
        assert r in g["ROLES"], r
    assert "Y5A" not in g["ROLES"] and "Z5H" not in g["ANY_CPU"] and "K5L" not in g["ANY_CPU"]
    assert tuple(g["TUNE"][j]["ns"] for j in ("5A", "5B", "5C")) == config.A55_TUNE_NS
    assert tuple(g["RUNS"][j] for j in ("5A", "5B", "5C", "5F")) == config.A55_RUN_NS
