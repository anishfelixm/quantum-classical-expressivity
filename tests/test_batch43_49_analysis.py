"""
Analysis gates for Amendments 43-49 (scripts/analyse_batch.py, scripts/batch_rebuild.py). Written with the code,
on 20 December 2026, before any run of the batch. Synthetic numbers only; no shard is read.

The record of 18 December 2026 (Amendment 41) found a trigger written with the wrong sign. So every prediction
here is driven once by data that should make it HOLD and once by data that should make it FAIL, and each reading
by the case it names.

Run:  python -m pytest tests/test_batch43_49_analysis.py -v
"""
import importlib
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
ab = importlib.import_module("analyse_batch")
br = importlib.import_module("batch_rebuild")


def row(analysis, output, est, lo, hi, n=5, subset="all"):
    return {"analysis": analysis, "output": output, "row": f"n={n}", "subset": subset,
            "estimate": est, "ci_lo": lo, "ci_hi": hi, "p": 0.01}


# ------------------------------------------------------------------ the engine
def test_stat_dd_is_the_difference_of_the_two_contrasts():
    rng = np.random.default_rng(0)
    N, S = 60, 5
    y = rng.integers(0, 2, N)
    arms = {t: rng.random((S, N, 2)).astype(np.float32) for t in ("a1", "b1", "a0", "b0")}
    for t in arms:
        arms[t][..., 1] = 1 - arms[t][..., 0]
    cell = {"y": y, "arms": arms, "n_seeds": S}
    o = ab.stat_dd(cell, np.arange(N), np.arange(S))
    assert abs(o[2] - (o[0] - o[1])) < 1e-6          # float32 AUCs
    d = ab.stat_diff({"y": y, "arms": {"a": arms["a1"], "b": arms["b1"]}, "n_seeds": S}, np.arange(N), np.arange(S))
    assert abs(d[0] - o[0]) < 1e-6


def test_cell_cache_key_changes_with_the_data():
    y = np.array([0, 1, 0, 1])
    P = np.zeros((2, 4, 2), np.float32)
    c1 = {"dataset": "x", "regime": "5", "seeds": [1, 2], "y": y, "arms": {"a": P, "b": P}}
    c2 = dict(c1, arms={"a": P + 0.1, "b": P})
    assert ab.cell_hash(c1, "diff", 2000, 7) == ab.cell_hash(dict(c1), "diff", 2000, 7)
    assert ab.cell_hash(c1, "diff", 2000, 7) != ab.cell_hash(c2, "diff", 2000, 7)
    assert ab.cell_hash(c1, "diff", 2000, 7) != ab.cell_hash(c1, "diff", 2000, 8)


# ------------------------------------------------------------------ Amendment 43
def _a43_rows(R_est, R_lo, R_hi, d1=(0.02, 0.005, 0.035), d0=(0.01, 0.0, 0.02), setting="main"):
    g = f"a43_{setting.lower()}_vqc_vs_matched"
    return [row(g, "delta_1", *d1), row(g, "delta_0", *d0), row(g, "D", R_est, R_lo, R_hi)]


@pytest.mark.parametrize("setting,sign", sorted(ab.RT_P1.items()))
def test_rt_p1_follows_the_predicted_sign(setting, sign):
    good = ab.a43_evaluate(setting, _a43_rows(0.01 * sign, -0.02, 0.02, setting=setting))
    bad = ab.a43_evaluate(setting, _a43_rows(-0.01 * sign, -0.02, 0.02, setting=setting))
    g = f"a43_{setting.lower()}_vqc_vs_matched"
    assert good[g]["RT-P1"]["holds"] and not bad[g]["RT-P1"]["holds"]


def test_a43_reading_robust_vs_depends():
    g = "a43_main_vqc_vs_matched"
    same = ab.a43_evaluate("main", _a43_rows(0.0, -0.01, 0.01, d1=(0.02, 0.005, 0.035), d0=(0.015, 0.004, 0.03)))
    assert "robust" in same[g]["reading_first_rule"] and "no effect of the rate rule is shown" in same[g]["reading"]
    flip = ab.a43_evaluate("main", _a43_rows(0.0, -0.01, 0.01, d1=(-0.02, -0.03, -0.01), d0=(0.015, 0.004, 0.03)))
    assert "depends" in flip[g]["reading_first_rule"]
    lost = ab.a43_evaluate("main", _a43_rows(0.0, -0.01, 0.01, d1=(0.01, -0.005, 0.02), d0=(0.015, 0.004, 0.03)))
    assert "depends" in lost[g]["reading_first_rule"] and lost[g]["reading"].startswith("not resolved")


def test_a43_table_is_the_plans():
    assert ab.A43_PERN == {("main", ab.VQC): 3e-2, ("E1", ab.VQC): 3e-2, ("E2", ab.VQC): 1e-2,
                           ("E5", ab.VQC): 3e-3, ("E5", ab.MATCHED): 3e-3, ("E6", ab.MATCHED): 3e-3}


# ------------------------------------------------------------------ Amendment 44
class FakeRates(ab.Rates):
    def __init__(self, sel):
        self.sel = sel

    def batch(self, tune_ns, name, label):
        return self.sel[(name, label)]

    def pca(self, name, arm):
        return 1e-2 if name == "main" else 3e-3


def test_b_p1_holds_when_equal_and_fails_otherwise():
    sel = {(n, l): (1e-2 if n == "main" else 3e-3) for n in ab.SETTINGS for l in ab.A44B_LABELS}
    v, reruns = ab.a44b_verdicts(FakeRates(sel))
    assert all(e["B-P1"] == "HOLDS" for e in v.values()) and reruns == []
    sel[("E2", "quantum_vqc@pca_common")] = 1e-2
    v, reruns = ab.a44b_verdicts(FakeRates(sel))
    assert v["E2 quantum_vqc@pca_common"]["B-P1"] == "FAILS"
    assert reruns == [{"setting": "E2", "arm": ab.VQC, "bn": "pca_common", "rate": 1e-2}]


def test_c_p1_level(tmp_path):
    for name, m in (("main", 3.9), ("E6", 3.2)):
        json.dump({"summary": {"quantum_vqc (frozen PCA, scaled) n=5": {"mean_n_active": m, "runs": 160},
                               "quantum_vqc (frozen PCA) n=5": {"mean_n_active": 0.0, "runs": 160}}},
                  open(tmp_path / f"stage3_saturation_53_pca_scaled_{name}.json", "w"))
    v = ab.a44c_verdicts(str(tmp_path))
    assert v["main"]["C-P1"] == "HOLDS" and v["E6"]["C-P1"] == "FAILS" and v["E1"]["C-P1"] == "not computed"
    assert abs(v["main"]["mean_n_active"] - 3.9) < 1e-12           # the unscaled entry is not mixed in


# ------------------------------------------------------------------ Amendment 45
@pytest.mark.parametrize("eq,size,key", [((0.03, 0.01, 0.05), (0.0, -0.01, 0.01), (True, False)),
                                          ((0.0, -0.01, 0.01), (-0.03, -0.05, -0.01), (False, True)),
                                          ((0.03, 0.01, 0.05), (-0.03, -0.05, -0.01), (True, True)),
                                          ((0.0, -0.01, 0.01), (0.0, -0.01, 0.01), (False, False))])
def test_a45_readings(eq, size, key):
    rows = [row("a45_e6_vqc_equalisation", "delta", *eq), row("a45_e6_vqc_size", "delta", *size)]
    e = ab.a45_evaluate("E6", rows)["E6 vqc"]
    assert e["reading_first_rule"] == ab.A45_READINGS[key] and e["reading"] == ab.A45_READINGS_58[key]


# ------------------------------------------------------------------ Amendment 46
def test_a46_part1_needs_the_vqc_sign():
    g = "a46p1_main_I"
    yes = ab.a46p1_evaluate("main", [row(g, "D", -0.06, -0.08, -0.04), row(g, "delta_1", -0.12, -0.14, -0.10)])
    assert yes["main"]["established"]
    wrong_sign = ab.a46p1_evaluate("main", [row(g, "D", +0.06, 0.04, 0.08), row(g, "delta_1", -0.12, -0.14, -0.1)])
    assert not wrong_sign["main"]["established"]
    zero = ab.a46p1_evaluate("main", [row(g, "D", -0.01, -0.03, 0.01), row(g, "delta_1", -0.12, -0.14, -0.10)])
    assert not zero["main"]["established"]


def test_a46_h_p2_opposite_sign():
    g = "a46p3_main_J"
    p1 = {"main": {"established": True}}
    holds = ab.a46p3_evaluate("main", [row(g, "D", +0.05, 0.03, 0.07), row(g, "delta_0", -0.12, -0.14, -0.1)], p1)
    fails = ab.a46p3_evaluate("main", [row(g, "D", -0.05, -0.07, -0.03), row(g, "delta_0", -0.12, -0.14, -0.1)], p1)
    assert holds["main"]["H-P2"] == "HOLDS" and fails["main"]["H-P2"] == "FAILS"
    desc = ab.a46p3_evaluate("main", [row(g, "D", +0.05, 0.03, 0.07), row(g, "delta_0", -0.12, -0.14, -0.1)],
                             {"main": {"established": False}})
    assert desc["main"]["H-P2"].startswith("descriptive")


@pytest.mark.parametrize("name", ab.SETTINGS)
def test_h_p1_direction(name):
    rng = np.random.default_rng(1)

    def entries(ratio):
        out = []
        for d in ("bloodmnist", "breastmnist", "pathmnist", "pneumoniamnist"):
            for s in range(40):
                g0 = 1.0 + 0.01 * rng.standard_normal()
                out += [{"tag": "unscaled", "arm": ab.MATCHED, "dataset": d, "regime": "5", "seed": s,
                         "gain": g0, "status": "ok"},
                        {"tag": "scaled", "arm": ab.MATCHED, "dataset": d, "regime": "5", "seed": s,
                         "gain": g0 * ratio, "status": "ok"}]
        return out
    against = 0.5 if ab.SCALING_ENLARGES[name] else 2.0
    assert br.summary_gain(name, entries(against), rng)["H-P1"] == "HOLDS"
    assert br.summary_gain(name, entries(1 / against), rng)["H-P1"] == "FAILS"


# ------------------------------------------------------------------ Amendment 47
@pytest.mark.parametrize("r,verdict,word", [((0.0, -0.005, 0.006), "HOLDS", "reproduces"),
                                            ((0.03, 0.015, 0.045), "FAILS", "does better than the circuit"),
                                            ((-0.03, -0.045, -0.015), "FAILS", "circuit's parametrisation"),
                                            ((0.005, -0.004, 0.02), "FAILS", "not resolved")])
def test_p47_2(r, verdict, word):
    e = ab.a47_evaluate("E1", [row("a47_e1_vs_nocnot", "delta", *r)])["E1"]
    assert e["P47-2"] == verdict and word in e["reading"]


def test_p47_1_threshold():
    ok = [{"status": "ok", "closed_form_max_abs_diff": 3e-7}]
    bad = [{"status": "ok", "closed_form_max_abs_diff": 3e-6}]
    assert br.summary_closed_form(ok)["P47-1"] == "HOLDS"
    assert br.summary_closed_form(bad)["P47-1"].startswith("FAILS")
    with pytest.raises(SystemExit):
        br.summary_closed_form([{"status": "no weights file"}])


# ------------------------------------------------------------------ Amendment 48 and 49 A
DS = ("bloodmnist", "breastmnist", "pathmnist", "pneumoniamnist")


def fit_entries(blood_matched_gap, vqc_gap, bounded_gap, auc_gain, rng):
    out = []
    for d in DS:
        for s in range(40):
            for arm, gap in ((ab.MATCHED, blood_matched_gap if d == "bloodmnist" else 0.2),
                             (ab.VQC, vqc_gap if d == "bloodmnist" else 0.2),
                             (ab.SINE, vqc_gap if d == "bloodmnist" else 0.2),
                             (ab.BOUNDED, bounded_gap if d == "bloodmnist" else 0.2)):
                g = gap + 0.01 * rng.standard_normal()
                auc = 0.7 + (auc_gain if (arm == ab.VQC and d == "bloodmnist") else 0.0) + 0.01 * rng.standard_normal()
                out.append({"arm": arm, "dataset": d, "regime": "5", "seed": s, "status": "ok",
                            "loss_gap": g, "test_auc": auc - (0.05 if (arm == ab.MATCHED and d == "bloodmnist") else 0),
                            "train_auc": 1.0})
    return out


def test_p48_holds_and_fails():
    rng = np.random.default_rng(2)
    holds = {n: fit_entries(0.8, 0.3, 0.3, 0.05, rng) for n in ab.SETTINGS}
    r = br.gap_stats(holds, rng)
    assert r["P48-1"]["1a"] and r["P48-1"]["1b"] and "consistent with regularisation" in r["reading"]
    assert r["P48-2"]["main"]["blood_lowest"]
    assert "need not mean less overfitting" in r["A49A"]["E6"]["reading"]           # bounded ~ VQC, below matched
    assert r["auc_gap_interpretable"]["main " + ab.MATCHED + " bloodmnist n=5"]["interpreted"] is False
    fails = {n: fit_entries(0.2, 0.3, 0.8, 0.05, rng) for n in ab.SETTINGS}
    r = br.gap_stats(fails, rng)
    assert not r["P48-1"]["1a"] and "not explained by overfitting" in r["reading_first_rule"]
    assert "contradicted by" in r["reading"] and "1b main matched_minus_vqc" in r["against"]


def test_a49a_second_reading():
    rng = np.random.default_rng(3)
    r = br.gap_stats({n: fit_entries(0.8, 0.3, 0.8, 0.05, rng) for n in ab.SETTINGS}, rng)
    assert r["A49A"]["main"]["reading"] == "the smaller gap is not explained by bounded outputs alone"


# ------------------------------------------------------------------ Amendment 49 B
def test_halves_is_c2s_split():
    c33 = importlib.import_module("checks_amendment33")
    y = np.random.default_rng(4).integers(0, 3, 101)
    A, B = ab.halves(y)
    A2, B2 = c33.halves(y, 20261209)
    assert np.array_equal(A, A2) and np.array_equal(B, B2)


def test_rechosen_rule_never_lowers_balanced_accuracy_on_half_a():
    rng = np.random.default_rng(5)
    for C in (2, 4):
        y = rng.integers(0, C, 200)
        P = rng.dirichlet(np.ones(C), 200)
        P[np.arange(200), y] += 0.3
        P = P / P.sum(1, keepdims=True)
        rule = ab.rechosen_rule(P, y, C)
        base = ab.balanced_accuracy(y, np.argmax(P, 1), C)
        assert ab.balanced_accuracy(y, ab.apply_rule(rule, P), C) >= base - 1e-12


def test_threshold_tie_goes_to_closest_to_half():
    y = np.array([0, 0, 1, 1])
    P = np.array([[0.9, 0.1], [0.8, 0.2], [0.3, 0.7], [0.2, 0.8]])
    kind, t = ab.rechosen_rule(P, y, 2)
    assert kind == "threshold" and t == pytest.approx(0.7)


# ------------------------------------------------------------------ registration of the batch namespaces
def test_batch_namespaces_are_registered():
    import config
    rp = importlib.import_module("replay")
    bu = importlib.import_module("build_unclipped_view")
    runs = ["55_rate_n5", "56_pca_common", "58_pca_retuned", "60_vqc_gain", "62_sine_elem", "64_bounded"]
    tune = ["57_pca_tune", "59_vqc_gain_tune", "61_sine_elem_tune", "63_bounded_tune"]
    for ns in runs:
        assert rp.SOURCES[ns] == rp.SCRIPT_01 and ns in rp.CROSS_DEVICE and ns in bu.SOURCES
    for ns in tune:
        assert rp.SOURCES[ns] == "09_lr_selection.py" and ns in rp.CROSS_DEVICE
        assert ns in bu.SOURCES and ns in bu.NO_PREDICTIONS
    assert "quantum_vqc_gain" in rp.QUANTUM
    assert (config.A43_NS, config.A45_NS, config.A44_TUNE_NS, config.A44_RERUN_NS) == (
        "55_rate_n5", "56_pca_common", "57_pca_tune", "58_pca_retuned")
    assert ab.NS["a46"] == config.A46_NS and ab.NS["a47"] == config.A47_NS and ab.NS["a49"] == config.A49_NS


def test_notebook_roles_and_gate():
    nb = json.load(open(os.path.join(HERE, "..", "scripts", "b43_colab.ipynb")))
    src = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    for role in ("T44Q", "T44C", "T46Q", "T47C", "T49C", "S44", "R43Q", "R45C", "R46Q", "R47C", "R49C",
                 "Z43", "Z44C", "Z47A", "Z48", "Z49B"):
        assert f'"{role}"' in src or role[:1] in ("T", "S", "R", "L", "U")
    assert "test_batch43_49_models.py" in src and "test_batch43_49_analysis.py" in src
    assert 'A43_PERN = [("main", VQC, 3e-2), ("E1", VQC, 3e-2), ("E2", VQC, 1e-2), ("E5", VQC, 3e-3),' in src


# ------------------------------------------------------------------ record of 20 December 2026: the four additions
def test_saturation_file_names_keep_settings_apart():
    sat = importlib.import_module("stage3_saturation")
    for ns in ("53_pca_scaled", "55_rate_n5", "56_pca_common", "58_pca_retuned", "60_vqc_gain", "62_sine_elem",
               "64_bounded"):
        assert sat.file_key({"runs": ns, "name": "E6"}) == f"{ns}_E6"
    assert sat.file_key({"runs": "46_e1", "name": "E1"}) == "46_e1"          # stage 3, unchanged
    assert sat.file_key({"runs": "31_entangling_range", "name": "main_orig"}) == "31_entangling_range"


def test_saturation_gain_is_read_after_the_squash():
    """The latent the saturation measures is the squash's output; the gain head's gains are reported beside."""
    import torch
    from models.registry import build_arm
    sat = importlib.import_module("stage3_saturation")
    m = build_arm("quantum_vqc_gain", d=4, num_classes=2, seed=1, build_backbone=False, feature_dim=512)
    with torch.no_grad():
        m.head.input_gain.copy_(torch.tensor([2.0, -0.5, 1.0, 3.0]))
    assert sat.head_gain(m) == [2.0, -0.5, 1.0, 3.0]
    assert sat.head_gain(build_arm("quantum_vqc", d=4, num_classes=2, seed=1, build_backbone=False,
                                   feature_dim=512)) is None
    h = torch.randn(7, 512)
    _, z = m.forward_from_features(h, return_latent=True)
    assert float(z.detach().abs().max()) <= float(m.angle_scale) + 1e-6           # bounded: before the gain


def test_clinical_family_on_known_cells(monkeypatch, tmp_path):
    """Descriptive clinical rows on the same cells as the AUC rows; a four-side group gives its two inner
    contrasts; the cache returns the same numbers."""
    rng = np.random.default_rng(3)
    seeds = list(range(40))

    def cell(ds, n, C, N, bonus):
        y = np.arange(N) % C
        arms = {}
        for t, b in bonus.items():
            P = rng.dirichlet(np.ones(C), (40, N))
            P[:, np.arange(N), y] += b
            arms[t] = P / P.sum(-1, keepdims=True)
        return ab.ft._cell(ds, n, seeds, y, arms)

    def fake_load(ctx, sides, regimes, label):
        rng.bit_generator.state = np.random.default_rng(3).bit_generator.state      # the same cells each call
        return [cell(ds, n, C, N, {t: (0.5 if t == "a" else 0.0) for t in sides})
                for n in regimes for ds, C, N in (("bloodmnist", 8, 64), ("breastmnist", 2, 40),
                                                 ("pathmnist", 9, 72), ("pneumoniamnist", 2, 40))]
    monkeypatch.setattr(ab, "load_cells", fake_load)
    groups = {"g": ("a - b", "diff", {"a": None, "b": None}, (5,)),
              "h": ("dd", "dd", {"a1": None, "b1": None, "a0": None, "b0": None}, (5,))}
    rows = ab.clinical_family(None, groups, 60, 1, str(tmp_path))
    ba = [r for r in rows if r["analysis"] == "g" and r["metric"] == "balanced_accuracy"][0]
    assert ba["estimate"] > 0.1 and ba["ci_lo"] > 0
    assert {r["analysis"] for r in rows} == {"g", "h[1]", "h[0]"}
    assert all("p" not in r for r in rows)                               # descriptive: no p-values
    again = ab.clinical_family(None, groups, 60, 1, str(tmp_path))
    assert [r["estimate"] for r in again] == [r["estimate"] for r in rows]


def test_notebook_has_the_four_additions():
    nb = json.load(open(os.path.join(HERE, "..", "scripts", "b43_colab.ipynb")))
    cells = ["".join(c["source"]) for c in nb["cells"]]
    g = {}
    exec(cells[1].split("\ndef ")[0].split("import os, subprocess")[0], g)
    assert {"V44", "V46", "V47", "V49", "Y43", "Y44", "Y45", "Y46", "Y47", "Y49"} <= set(g["ROLES"])
    assert not any(r.startswith("S") for r in g["ANY_CPU"])            # an edge extension trains
    c8 = cells[8]
    assert 'NEXT = {"lo": {3e-4: 1e-4, 1e-4: 3e-5}, "hi": {1e-1: 3e-1, 3e-1: 1.0}}' in c8   # stage 3's rule
    assert "assert rec == {EXPECTED_SHA}" in c8                          # one commit per tuning namespace
    assert "--experiment X_{ns} --summary-only" in c8                    # the selection without clipping
    assert c8.count("--clinical") == 2 and "--setting main_orig --ns {ns} --cache-dir {CACHE10}" in c8


# ------------------------------------------------------------------ record of 23 December 2026: a44r and the cache check
class _FakeRates:
    """B-P1 fails for the VQC under pca and pca_scaled in main only; every other selection equals its used rate."""
    def batch(self, ns, name, label):
        if name == "main" and label in ("quantum_vqc@pca", "quantum_vqc@pca_scaled"):
            return 1.0
        return self.pca(name, label.split("@")[0])

    def pca(self, name, arm):
        return 1e-2 if name == "main" else 3e-3

    def learned(self, name, arm):
        return self.pca(name, arm)


def test_a44r_swaps_only_the_rerun_sides():
    g = ab.a44r_groups("main", _FakeRates(), False)
    names = sorted(k.split("a44r_main_")[1] for k in g)
    # the VQC under pca or pca_scaled appears in these; matched-only and pca_common-only contrasts are left out
    assert names == ["vqc_equalisation", "vqc_scaling", "vqc_size", "vqc_vs_matched_scaled", "vqc_vs_matched_unscaled"]
    sides = g["a44r_main_vqc_vs_matched_scaled"][2]
    assert sides["a"][0] == "58_pca_retuned" and sides["b"][0] == "53_pca_scaled"
    k_new = {"arm": "quantum_vqc", "seed": 42, "lrh": "1e+00", "lrq": "1e+00", "bn": "pca_scaled",
             "bb": "resnet18_l3", "img": 28, "dataset": "x", "regime": 5}
    assert sides["a"][1](k_new) and not sides["a"][1](dict(k_new, lrh="1e-02", lrq="1e-02"))
    sc = g["a44r_main_vqc_scaling"][2]
    assert sc["a"][0] == sc["b"][0] == "58_pca_retuned"            # both VQC sides were re-run
    eq = g["a44r_main_vqc_equalisation"][2]
    assert eq["a"][0] == "58_pca_retuned" and eq["b"][0] == "56_pca_common"
    assert ab.a44r_groups("E6", _FakeRates(), False) == {}         # nothing re-run there


def test_notebook_checks_the_cache_before_training_on_it():
    nb = json.load(open(os.path.join(HERE, "..", "scripts", "b43_colab.ipynb")))
    c8 = "".join(nb["cells"][8]["source"])
    assert c8.count("check_cache(") == 5                # the definition, tuning, runs, probe, Amendment 55 reference
    assert '"Z44R"' in "".join(nb["cells"][1]["source"]) and 'fam("a44r", SETTINGS)' in c8



# ------------------------------------------------------------------ Amendment 50: one rate beyond the end of the grid
rp50 = importlib.import_module("analyse_rate_probe")


def _write_selections(d, eog=None, drop=None, no_field=None):
    """Selection files for every tuning namespace and setting; eog = {(ns, setting): [(label, rate)]}."""
    eog = eog or {}
    for ns, T in rp50.TUNING.items():
        for st in T["settings"]:
            if (ns, st) == drop:
                continue
            lab = [x for x in eog.get((ns, st), [])]
            sel = {"selected": {l: r for l, r in lab}, "full_sweep": {l: {f"{r:.0e}": 0.8} for l, r in lab}}
            if (ns, st) != no_field:
                sel["end_of_grid"] = [l for l, _ in lab]
            json.dump(sel, open(os.path.join(d, f"lr_selection_{ns}_{st}.json"), "w"))


def test_probe_labels_come_from_end_of_grid_only(tmp_path):
    _write_selections(tmp_path, {("57_pca_tune", "E5"): [("quantum_vqc@pca", 1.0)],
                                 ("61_sine_elem_tune", "main"): [("sine_elementwise", 3e-5)]})
    items = rp50.probe_labels(str(tmp_path))
    assert [(i["setting"], i["label"], i["probe"], i["kind"], i["bn"]) for i in items] == [
        ("E5", "quantum_vqc@pca", 3.0, "bank", "pca"), ("main", "sine_elementwise", 1e-5, "cache", None)]


@pytest.mark.parametrize("case", ["missing", "no_field", "not_an_end"])
def test_probe_labels_refuse_incomplete_selections(tmp_path, case):
    if case == "missing":
        _write_selections(tmp_path, drop=("63_bounded_tune", "E2"))
    elif case == "no_field":
        _write_selections(tmp_path, no_field=("59_vqc_gain_tune", "main"))
    else:
        _write_selections(tmp_path, {("57_pca_tune", "main"): [("quantum_vqc@pca", 1e-1)]})
    with pytest.raises(SystemExit):
        rp50.probe_labels(str(tmp_path))


def _rows(lr, arm="quantum_vqc", bn="pca", bb="densenet121", img=224, val=lambda c: 0.8, extra=None, test=None):
    out = []
    for d in rp50.DATASETS:
        for n in rp50.TUNE_REGIMES:
            for sd in rp50.TUNE_SEEDS:
                k = {"dataset": d, "regime": n, "dim": 4, "seed": sd, "arm": arm, "lr": f"{lr:.0e}"}
                if bn:
                    k["bn"] = bn
                if bb:
                    k["bb"] = bb
                if img:
                    k["img"] = img
                k.update(extra or {})
                v = val((d, n, sd))
                out.append({"keys": k, "val_auc": v, "test_metrics": {"auc": (test or val)((d, n, sd))}})
    return out


ITEM = {"setting": "E5", "label": "quantum_vqc@pca", "tune_ns": "57_pca_tune", "arm": "quantum_vqc", "bn": "pca",
        "kind": "bank", "selected": 1.0, "probe": 3.0, "selected_mean_in_file": 0.8}


def test_probe_cells_pick_one_label_and_pair_only_the_rate():
    # The label's rows, plus rows that differ in one key each: none may enter.
    rows = (_rows(1.0) + _rows(1.0, bn="pca_scaled") + _rows(1.0, bn=None) + _rows(1.0, img=None)
            + _rows(1.0, arm="matched_param_fullrank") + _rows(3e-1) + _rows(1.0, extra={"notanh": 1}))
    c = rp50.cells(rows, ITEM, 1.0)
    assert len(c) == 60 and set(c.values()) == {(0.8, 0.8)}
    hi = rp50.cells(_rows(3.0, val=lambda c: 0.9 if c[0] == "bloodmnist" else 0.8), ITEM, 3.0)
    e = rp50.describe(ITEM, c, hi)
    assert e["cells_higher"] == 15 and e["cells_equal"] == 45 and abs(e["mean_difference"] - 0.025) < 1e-12
    assert abs(e["by_dataset"]["bloodmnist"] - 0.1) < 1e-12 and e["reading"].startswith("still rising")
    lo = rp50.cells(_rows(3.0, val=lambda c: 0.7), ITEM, 3.0)
    assert rp50.describe(ITEM, c, lo)["reading"].startswith("turns down")
    eq = rp50.describe(ITEM, c, rp50.cells(_rows(3.0), ITEM, 3.0))
    assert eq["reading_first_rule"].startswith("still rising")      # not lower: at or beyond the probe
    assert eq["reading"].startswith("not resolved")                 # Amendment 58: level is not "rising"


def test_probe_cells_stop_on_missing_or_duplicate_runs():
    with pytest.raises(SystemExit):
        rp50.cells(_rows(1.0)[:-1], ITEM, 1.0)
    with pytest.raises(RuntimeError):
        rp50.cells(_rows(1.0) + _rows(1.0)[:1], ITEM, 1.0)


def test_probe_checks_the_selection_files_own_mean():
    c = rp50.cells(_rows(1.0), ITEM, 1.0)
    with pytest.raises(SystemExit):
        rp50.describe(dict(ITEM, selected_mean_in_file=0.81), c, c)
    rp50.describe(dict(ITEM, selected_mean_in_file=0.81), c, c, check_file=False)    # the X_ view: no file value


def test_probe_main_setting_reads_its_feature_source():
    item = dict(ITEM, setting="main", kind="cache", arm="sine_elementwise", bn=None, label="sine_elementwise")
    assert len(rp50.cells(_rows(1.0, arm="sine_elementwise", bn=None, bb=None, img=None), item, 1.0)) == 60
    with pytest.raises(SystemExit):                                  # the bank's rows are not the cache's
        rp50.cells(_rows(1.0, arm="sine_elementwise", bn=None, bb="resnet18_l3", img=28), item, 1.0)
    bank = dict(item, kind="bank")
    assert len(rp50.cells(_rows(1.0, arm="sine_elementwise", bn=None, bb="resnet18_l3", img=28), bank, 1.0)) == 60


def test_probe_tuning_table_is_the_notebooks():
    nb = json.load(open(os.path.join(HERE, "..", "scripts", "b43_colab.ipynb")))
    c1 = "".join(nb["cells"][1]["source"])
    g = {}
    exec(c1[c1.index("TUNE_SEEDS ="):c1.index("# Run jobs")], g)
    assert {J["ns"]: (tuple(J["settings"]), J["main"]) for J in g["TUNE"].values()} == {
        ns: (tuple(T["settings"]), T["main"]) for ns, T in rp50.TUNING.items()}
    assert tuple(g["TUNE_SEEDS"]) == rp50.TUNE_SEEDS
    import importlib as il
    assert list(il.import_module("09_lr_selection").TUNING_REGIMES) == list(rp50.TUNE_REGIMES)
    assert list(il.import_module("09_lr_selection").TUNING_SEEDS) == list(rp50.TUNE_SEEDS)


def test_probe_namespace_is_registered_and_the_notebook_runs_it():
    rp = importlib.import_module("replay")
    bu = importlib.import_module("build_unclipped_view")
    ns = rp50.PROBE_NS
    assert ns == "65_rate_probe"
    assert rp.SOURCES[ns] == "09_lr_selection.py" and ns in rp.CROSS_DEVICE
    assert ns in bu.SOURCES and ns in bu.NO_PREDICTIONS
    nb = json.load(open(os.path.join(HERE, "..", "scripts", "b43_colab.ipynb")))
    c1, c3, c8 = ("".join(nb["cells"][i]["source"]) for i in (1, 3, 8))
    assert 'PROBE_NS = "65_rate_probe"' in c1 and '"50T": PROBE_NS' in c1
    assert '"P50Q", "P50C"' in c1 and '"Z50"' in c1.split("ANY_CPU")[1].splitlines()[0]
    assert 'if ROLE in ("P50Q", "P50C", "Z50", "L50T", "U50T"):' in c3 and '"## Amendment 50" in plan' in c3
    assert "--experiment {PROBE_NS}" in c8 and "--lrs {it['probe']}" in c8 and "analyse_rate_probe.py --list" in c8
    assert "run_units(PROBE_NS" in c8


def test_plan_has_amendment_50_and_its_reading():
    plan = open(os.path.join(HERE, "..", "docs", "analysis_plan.md")).read()
    a = plan[plan.index("## Amendment 50"):]
    assert "never used for a confirmatory run" in a and "**Prediction:** none" in a
    assert "turns down" in a and "still rising" in a


# ------------------------------------------------------------------ Amendment 51: rate or steps?
a51 = importlib.import_module("analyse_amendment51")


def test_09_keys_unchanged_without_the_circuit_rate():
    t = importlib.import_module("09_lr_selection")
    base = t.tune_keys("pathmnist", 5, 90001, "quantum_vqc", 1e-2, backbone="densenet121", bottleneck="pca")
    assert "lrq" not in base and base == dict(dataset="pathmnist", regime=5, dim=4, seed=90001, arm="quantum_vqc",
                                              lr="1e-02", bb="densenet121", bn="pca")
    k = t.tune_keys("pathmnist", 5, 90001, "quantum_vqc", 1.0, bottleneck="pca", lr_quantum=1e-3)
    assert k["lr"] == "1e+00" and k["lrq"] == "1e-03"
    with pytest.raises(ValueError):
        t.run_cell("pathmnist", 5, 90001, "matched_param_fullrank", 1e-2, lr_quantum=1e-3)


def test_replay_passes_the_circuit_rate_only_when_keyed(monkeypatch, tmp_path):
    rp = importlib.import_module("replay")
    got = []

    class Mod:
        EXPERIMENT = None

        @staticmethod
        def run_cell(*a, **kw):
            got.append(kw)
    f = tmp_path / "x.json"
    f.write_text("{}")
    monkeypatch.setattr(rp.shards, "shard_path", lambda target, **k: str(f))
    k = dict(dataset="pathmnist", regime=5, dim=4, seed=90001, arm="quantum_vqc", lr="1e+00", bn="pca")
    rp.run_one(Mod, "57_pca_tune", "C_57_pca_tune", {"keys": k})
    rp.run_one(Mod, "67_group_rates", "C_67_group_rates", {"keys": dict(k, lrq="1e-03")})
    assert "lr_quantum" not in got[0] and got[1]["lr_quantum"] == 1e-3 and got[1]["bottleneck"] == "pca"


def _norms(tmp_path, name, arr):
    d = tmp_path / "step_norms"
    d.mkdir(exist_ok=True)
    np.savez(d / f"{name}.npz", norms=np.asarray(arr, dtype=np.float64))
    return f"step_norms/{name}.npz"


@pytest.mark.parametrize("case", ["same", "differs", "ref_not_identical"])
def test_long_run_prefix_is_checked_against_the_c_step_norms(monkeypatch, tmp_path, case):
    rp = importlib.import_module("replay")
    monkeypatch.setattr(rp.config, "ARTIFACT_ROOT", str(tmp_path))
    monkeypatch.setattr(rp, "on_cpu_original", lambda s: True)
    ref_steps = [0.1 * i for i in range(1, 101)]                       # 100 epochs x 1 step
    long_steps = ref_steps + [0.5] * 400
    if case == "differs":
        long_steps[37] += 1e-12
    cref = {"replay_check": {"verdict": "IDENTICAL" if case != "ref_not_identical" else "DIFFERENT"},
            "recorded": {"step_norms_file": _norms(tmp_path, "c", ref_steps)}, "epochs_run": 100}
    cp = tmp_path / "c.json"
    cp.write_text(json.dumps(cref))
    monkeypatch.setattr(rp.shards, "shard_path", lambda ns, **k: str(cp))
    rec = {"keys": {"arm": "quantum_vqc"}, "epochs_run": 100}
    new = {"recorded": {"step_norms_file": _norms(tmp_path, "b", long_steps)}, "epochs_run": 500}
    v = rp.check_budget("57_pca_tune", rec, new)["verdict"]
    assert v.startswith({"same": "PREFIX IDENTICAL", "differs": "PREFIX DIFFERENT",
                         "ref_not_identical": "not compared"}[case])


def test_a51_at_the_end_and_epochs_of_both_record_kinds():
    assert a51.at_end(90, 100) and a51.at_end(99, 100) and not a51.at_end(89, 100) and not a51.at_end(95, 96)
    assert a51.epochs({"best_epoch": 91, "epochs_run": 100}) == (91, 100)
    assert a51.epochs({"metrics": {"best_epoch": 3, "epochs_run": 50}}) == (3, 50)


def _rec(arm, bn, lr, n, seed, ds, b, e, bb="densenet121", img=224, val=0.8, test=0.8, lrq=None, verdict=None):
    k = dict(dataset=ds, regime=n, dim=4, seed=seed, arm=arm, lr=f"{lr:.0e}", bn=bn)
    if bb:
        k["bb"] = bb
    if img:
        k["img"] = img
    if lrq is not None:
        k["lrq"] = f"{lrq:.0e}"
    r = {"keys": k, "best_epoch": b, "epochs_run": e, "val_auc": val, "test_metrics": {"auc": test}}
    if verdict:
        r["replay_check"] = {"verdict": verdict}
    return r


def _twenty(**kw):
    return [_rec(seed=s, ds=d, **kw) for d in a51.DATASETS for s in a51.TUNE_SEEDS]


IT51 = {"setting": "E5", "arm": "quantum_vqc", "bn": "pca", "label": "quantum_vqc@pca", "old": 1e-3, "selected": 1.0}


@pytest.mark.parametrize("ends,listed", [(5, True), (4, False)])
def test_a51_c_list_threshold(ends, listed):
    rows = [_rec("quantum_vqc", "pca", 1e-3, 5, s, d, 95 if i < ends else 40, 100 if i < ends else 71)
            for i, (d, s) in enumerate((d, s) for d in a51.DATASETS for s in a51.TUNE_SEEDS)]
    t = a51.summarise_epochs(rows)
    assert t[("E5", "quantum_vqc@pca", "1e-03", 5)]["share_at_end"] == ends / 20
    assert bool(a51.c_list(t, [IT51])) == listed                      # 5 of 20 = 25%: listed; 4: not


def test_a51_c_list_needs_all_twenty_runs():
    t = a51.summarise_epochs(_twenty(arm="quantum_vqc", bn="pca", lr=1e-3, n=5, b=95, e=100)[:19])
    with pytest.raises(SystemExit):
        a51.c_list(t, [IT51])


@pytest.mark.parametrize("t1000_old,reading", [(0.89, "steps"), (0.71, "rate"), (0.80, "both")])
def test_a51_part_c_readings(t1000_old, reading):
    rec = (_twenty(arm="quantum_vqc", bn="pca", lr=1e-3, n=5, b=99, e=100, test=0.70)
           + _twenty(arm="quantum_vqc", bn="pca", lr=1.0, n=5, b=60, e=91, test=0.90))
    long_ = (_twenty(arm="quantum_vqc", bn="pca", lr=1e-3, n=5, b=400, e=601, test=t1000_old,
                     verdict="PREFIX IDENTICAL (100 epochs, 100 step norms)")
             + _twenty(arm="quantum_vqc", bn="pca", lr=1.0, n=5, b=60, e=261, test=0.90,
                       verdict="PREFIX IDENTICAL (91 epochs, 91 step norms)"))
    e = a51.part_c_label(IT51, rec, long_)
    assert e["reading"].startswith(reading) and abs(e["g_rate"] - 0.2) < 1e-12
    assert abs(e["ample"] - (0.90 - t1000_old)) < 1e-12


def test_a51_part_c_stops_on_a_long_run_that_does_not_repeat():
    rec = (_twenty(arm="quantum_vqc", bn="pca", lr=1e-3, n=5, b=99, e=100)
           + _twenty(arm="quantum_vqc", bn="pca", lr=1.0, n=5, b=60, e=91))
    long_ = (_twenty(arm="quantum_vqc", bn="pca", lr=1e-3, n=5, b=99, e=600, verdict="PREFIX DIFFERENT")
             + _twenty(arm="quantum_vqc", bn="pca", lr=1.0, n=5, b=60, e=261, verdict="PREFIX IDENTICAL (x)"))
    with pytest.raises(SystemExit):
        a51.part_c_label(IT51, rec, long_)


def _sixty(**kw):
    return [r for n in (5, 20, 100) for r in _twenty(n=n, b=50, e=81, **kw)]


@pytest.mark.parametrize("circ,cls,reading", [(0.89, 0.71, "the circuit"), (0.71, 0.89, "the classifier"),
                                              (0.89, 0.89, "either part alone"), (0.71, 0.71, "neither alone"),
                                              (0.80, 0.80, "both parts")])
def test_a51_part_b_readings(circ, cls, reading):
    rec = (_sixty(arm="quantum_vqc", bn="pca", lr=1e-3, val=0.70) + _sixty(arm="quantum_vqc", bn="pca", lr=1.0, val=0.90))
    # 09's --lrs is the classifier's rate, --lr-quantum the circuit's
    grp = (_sixty(arm="quantum_vqc", bn="pca", lr=1e-3, lrq=1.0, val=circ)
           + _sixty(arm="quantum_vqc", bn="pca", lr=1.0, lrq=1e-3, val=cls))
    e = a51.part_b_label(IT51, rec, grp)
    assert e["reading"].startswith(reading)
    assert abs(e["interaction"] - (0.90 - circ - cls + 0.70)) < 1e-12


def test_a51_part_b_keeps_the_two_crossed_cells_apart():
    rec = _sixty(arm="quantum_vqc", bn="pca", lr=1e-3) + _sixty(arm="quantum_vqc", bn="pca", lr=1.0)
    grp = _sixty(arm="quantum_vqc", bn="pca", lr=1e-3, lrq=1.0)        # the reverse cell is missing
    with pytest.raises(SystemExit):
        a51.part_b_label(IT51, rec, grp)
    # a crossed run never counts as a both-rates run, and the reverse
    assert not a51.in_cell(dict(rec[0]["keys"], lrq="1e+00"), IT51, 1e-3)
    assert not a51.in_cell(rec[0]["keys"], IT51, 1e-3, lrq=1.0)


def test_a51_registered_and_in_the_notebook():
    rp = importlib.import_module("replay")
    bu = importlib.import_module("build_unclipped_view")
    assert rp.SOURCES["67_group_rates"] == "09_lr_selection.py" and "67_group_rates" in rp.CROSS_DEVICE
    assert "67_group_rates" in bu.SOURCES and "67_group_rates" in bu.NO_PREDICTIONS
    nb = json.load(open(os.path.join(HERE, "..", "scripts", "b43_colab.ipynb")))
    c1, c3, c8 = ("".join(nb["cells"][i]["source"]) for i in (1, 3, 8))
    assert 'GROUP_NS = "67_group_rates"' in c1 and '"51G": GROUP_NS' in c1
    for r in ("G51Q", "C51Q", "C51C", "Z51A", "Z51"):
        assert f'"{r}"' in c1
    assert '"Z51A", "Z51",' in c1.split("ANY_CPU")[1].splitlines()[0]
    assert '"## Amendment 51" in plan' in c3
    assert "--lrs {cls} --lr-quantum {circ}" in c8 and "--budget 1000:200 --code-at {sha}" in c8
    assert "run L44T first" in c8 and 'set(v) <= {"PREFIX IDENTICAL"}' in c8


def test_plan_has_amendment_51():
    plan = open(os.path.join(HERE, "..", "docs", "analysis_plan.md")).read()
    a = plan[plan.index("## Amendment 51"):]
    assert "at least 25%" in a and "PATIENCE 200" in a and "test AUC of the validation-selected checkpoint" in a
    assert a51.BINDS == 0.25 and a51.LAST == 10 and a51.CAP == 100 and a51.MIN_GAIN == 0.005


# ------------------------------------------------------------------ Amendment 52: per-n rates, frozen projection
class _Rates52:
    def __init__(self, root, pooled):
        self.root, self._p = root, pooled

    def batch(self, ns, name, label):
        return self._p[(name, label)]


def _tune_rows(name, label, curves):
    """curves: n -> {rate: val}; 20 cells per rate and n."""
    arm, bn = label.split("@")
    S = ab.setting(name)
    rows = []
    for n, c in curves.items():
        for lr, v in c.items():
            for d in ("breastmnist", "pneumoniamnist", "bloodmnist", "pathmnist"):
                for sd in (90001, 90002, 90003, 90004, 90005):
                    k = dict(dataset=d, regime=n, dim=4, seed=sd, arm=arm, lr=f"{lr:.0e}", bn=bn)
                    if S["backbone"]:
                        k["bb"] = S["backbone"]
                    if S["imgsize"]:
                        k["img"] = S["imgsize"]
                    rows.append({"keys": k, "val_auc": v})
    return rows


def _a52_ctx(monkeypatch, rows):
    monkeypatch.setitem(ab._SHARDS, ab.NS["a44t"], rows)


def test_a52_table_picks_the_per_n_best_and_marks_changes(monkeypatch, tmp_path):
    rows, pooled = [], {}
    flat = {lr: 0.7 for lr in (1e-2, 1e-1)}
    for name in ab.SETTINGS:
        for label in ab.A44B_LABELS:
            pooled[(name, label)] = 1e-1
            curves = {n: dict(flat) for n in (5, 20, 100)}
            if (name, label) == ("E1", "quantum_vqc@pca"):
                curves[100] = {1e-2: 0.9, 1e-1: 0.8}                  # the n = 100 optimum is lower
                curves[5] = {1e-2: 0.80, 1e-1: 0.80}                  # a tie: the first in sorted order
            rows += _tune_rows(name, label, curves)
    _a52_ctx(monkeypatch, rows)
    t = ab.a52_table(None, _Rates52(str(tmp_path), pooled))
    e = {(x["setting"], x["arm"], x["bn"], x["n"]): x for x in t}
    hit = e[("E1", ab.VQC, "pca", 100)]
    assert hit["differs"] and hit["pern"] == 1e-2 and abs(hit["val_gain"] - 0.1) < 1e-12
    assert e[("E1", ab.VQC, "pca", 5)]["pern"] == 1e-1 and not e[("E1", ab.VQC, "pca", 5)]["differs"]
    assert sum(x["differs"] for x in t) == 1
    p = ab.a52_predictions(t)
    assert p == {"E1 pca n=100": {"vqc_gain": hit["val_gain"], "matched_gain": 0.0, "predicted_sign": 1}}


def test_a52_table_stops_on_missing_cells(monkeypatch, tmp_path):
    rows = _tune_rows("main", "quantum_vqc@pca", {5: {1e-1: 0.7}})[:-1]
    _a52_ctx(monkeypatch, rows)
    with pytest.raises(SystemExit):
        ab.a52_table(None, _Rates52(str(tmp_path), {(n, l): 1e-1 for n in ab.SETTINGS for l in ab.A44B_LABELS}))


def test_a52_groups_swap_only_changed_arms(tmp_path):
    table = []
    for name in ab.SETTINGS:
        for arm in (ab.VQC, ab.MATCHED):
            for bn in ("pca", "pca_scaled", "pca_common"):
                for n in ab.A52_N:
                    ch = (name, arm, bn, n) == ("E5", ab.MATCHED, "pca_common", 5)
                    table.append({"setting": name, "arm": arm, "bn": bn, "n": n, "pooled": 1e-1,
                                  "pern": 3e-1 if ch else 1e-1, "differs": ch, "val_gain": 0.02 if ch else 0.0})
    json.dump({"table": table}, open(tmp_path / "batch_a52t.json", "w"))
    r = _Rates52(str(tmp_path), {})
    g = ab.a52_groups("E5", r, False)
    assert list(g) == ["a52_e5_pca_common_n5"]
    sides, regimes = g["a52_e5_pca_common_n5"][2], g["a52_e5_pca_common_n5"][3]
    assert regimes == (5,) and sides["b1"][0] == "68_pca_pern" and sides["a1"][0] == "58_pca_retuned"
    assert sides["a0"][0] == sides["b0"][0] == "58_pca_retuned"
    assert ab.a52_groups("E2", r, False) == {}
    assert ab.a52_predictions(table)["E5 pca_common n=5"]["predicted_sign"] == -1   # the matched head gains


def test_a52_registered_and_in_the_notebook():
    rp = importlib.import_module("replay")
    bu = importlib.import_module("build_unclipped_view")
    assert rp.SOURCES["68_pca_pern"] == rp.SCRIPT_01 and "68_pca_pern" in rp.CROSS_DEVICE and "68_pca_pern" in bu.SOURCES
    assert ab.NS["a52"] == "68_pca_pern" and "a52" in ab.FAMILIES
    nb = json.load(open(os.path.join(HERE, "..", "scripts", "b43_colab.ipynb")))
    c1, c3, c8 = ("".join(nb["cells"][i]["source"]) for i in (1, 3, 8))
    assert 'PERN_NS = "68_pca_pern"' in c1 and '"52": PERN_NS' in c1 and '"R52Q", "R52C"' in c1
    assert '"Z52T", "Z52",' in c1.split("ANY_CPU")[1].splitlines()[0]
    assert '"## Amendment 52" in plan' in c3
    assert 'add(r["arm"], r["setting"], float(r["pern"]), [str(r["n"])], bn=r["bn"])' in c8
    assert 'fam("a52", SETTINGS)' in c8 and "--family a52t" in c8
    plan = open(os.path.join(HERE, "..", "docs", "analysis_plan.md")).read()
    assert "## Amendment 52" in plan and "**P52**" in plan


# ------------------------------------------------------------------ record of 23 December: Amendment 46 at tuned rates
class _Rates46:
    root = "/nonexistent"

    def batch(self, ns, name, label):
        return {"quantum_vqc": 1.0, "matched_param_fullrank": 1e-1, "quantum_vqc_gain": 3e-1}[label.split("@")[0]]

    def pca(self, name, arm):
        return 1e-2 if name == "main" else 1e-3

    def stage3(self, S):
        return {"quantum_vqc": 1e-3, "matched_param_fullrank": 1e-3}


def test_a46_primary_sides_are_the_retuned_runs_and_the_old_ones_beside():
    r = _Rates46()
    g1 = ab.a46p1_groups("E5", r, False)
    prim, old = g1["a46p1_e5_I"][2], g1["a46p1_e5_I_oldrates"][2]
    assert {v[0] for v in prim.values()} == {"58_pca_retuned"}
    assert prim["a1"][0] == "58_pca_retuned" and old["a1"][0] == "53_pca_scaled"
    k = dict(arm="quantum_vqc", seed=42, lrh="1e+00", lrq="1e+00", bn="pca_scaled", bb="densenet121", img=224)
    assert prim["a1"][1](k) and not prim["a1"][1](dict(k, lrh="1e-03", lrq="1e-03"))
    g3 = ab.a46p3_groups("E5", r, False)
    j = g3["a46p3_e5_J"][2]
    assert j["a1"][0] == "60_vqc_gain" and j["a0"][0] == "58_pca_retuned" and j["b0"][0] == "58_pca_retuned"
    assert g3["a46p3_e5_J_oldrates"][2]["a0"][0] == "53_pca_scaled"


def test_a46_gain_rebuild_reads_the_retuned_matched_runs_first():
    src = br.sources("gain", "E5", _Rates46())
    tags = [(t, ns) for t, ns, _, _ in src]
    assert tags[:2] == [("scaled", "58_pca_retuned"), ("unscaled", "58_pca_retuned")]
    assert [t for t, _ in tags[2:]] == ["scaled_old", "unscaled_old"] and br.EXPECTED["gain"] == 640


def test_a46_h_p1_primary_and_beside(monkeypatch):
    rng = np.random.default_rng(1)
    e = []
    for tag, ratio in (("scaled", 0.5), ("unscaled", 1.0), ("scaled_old", 1.0), ("unscaled_old", 1.0)):
        for d in ("breastmnist", "pneumoniamnist", "bloodmnist", "pathmnist"):
            for s in range(40):
                e.append({"tag": tag, "arm": ab.MATCHED, "dataset": d, "regime": "5", "seed": s,
                          "gain": ratio * (1 + 0.01 * rng.standard_normal()), "status": "ok"})
    out = br.summary_gain("main", e, np.random.default_rng(2))
    assert out["H-P1"] == "HOLDS" and out["at_amendment_39_rates (beside)"]["H-P1"] == "FAILS"


# ------------------------------------------------------------------ Amendment 53: learned projection, n = 20, 100
def test_a53_table_and_groups(monkeypatch, tmp_path):
    def rows_for(name, curves):
        S = ab.setting(name, cache=(name == "main"))
        out = []
        for arm, cv in curves.items():
            for n, c in cv.items():
                for lr, v in c.items():
                    for d in ("breastmnist", "pneumoniamnist", "bloodmnist", "pathmnist"):
                        for sd in (90001, 90002, 90003, 90004, 90005):
                            k = dict(dataset=d, regime=n, dim=4, seed=sd, arm=arm, lr=f"{lr:.0e}")
                            if S["backbone"]:
                                k["bb"] = S["backbone"]
                            if S["imgsize"]:
                                k["img"] = S["imgsize"]
                            out.append({"keys": k, "val_auc": v})
        return out
    import config
    flat = {n: {1e-3: 0.7, 1e-2: 0.7} for n in (5, 20, 100)}
    for name in ab.SETTINGS:
        ns = ab.A53_TUNE_MAIN if name == "main" else config.STAGE3_SETTINGS[name]["tune"]
        cv = {ab.VQC: dict(flat), ab.MATCHED: dict(flat)}
        if name == "main":
            cv[ab.MATCHED] = {**flat, 100: {1e-3: 0.8, 1e-2: 0.7}}
        monkeypatch.setitem(ab._SHARDS, ns, rows_for(name, cv))

    class R:
        root = str(tmp_path)

        def learned(self, name, arm):
            return 1e-2
    t = ab.a53_table(None, R())
    hit = [e for e in t if e["differs"]]
    assert [(e["setting"], e["arm"], e["n"], e["pern"]) for e in hit] == [("main", ab.MATCHED, 100, 1e-3)]
    assert ab.a53_predictions(t) == {"main n=100": {"vqc_gain": 0.0, "matched_gain": hit[0]["val_gain"],
                                                    "predicted_sign": -1}}
    json.dump({"table": t}, open(tmp_path / "batch_a53t.json", "w"))
    g = ab.a53_groups("main", R(), False)
    assert list(g) == ["a53_main_n100"]
    sides = g["a53_main_n100"][2]
    assert sides["b1"][0] == "69_learned_pern" and sides["a1"][0] == "31_entangling_range"
    assert sides["b0"][0] == "32_squash"
    k = dict(arm=ab.MATCHED, seed=42, lrh="1e-03", notanh="0", regime=100)
    assert sides["b1"][1](k) and not sides["b1"][1](dict(k, notanh="1")) and not sides["b1"][1](dict(k, bb="x"))
    assert ab.a53_groups("E1", R(), False) == {}


def test_a53_and_a46_in_the_notebook():
    rp = importlib.import_module("replay")
    bu = importlib.import_module("build_unclipped_view")
    assert rp.SOURCES["69_learned_pern"] == rp.SCRIPT_01 and "69_learned_pern" in rp.CROSS_DEVICE
    assert "69_learned_pern" in bu.SOURCES and ab.NS["a53"] == "69_learned_pern" and "a53" in ab.FAMILIES
    nb = json.load(open(os.path.join(HERE, "..", "scripts", "b43_colab.ipynb")))
    c1, c3, c8 = ("".join(nb["cells"][i]["source"]) for i in (1, 3, 8))
    assert 'LPERN_NS = "69_learned_pern"' in c1 and '"53": LPERN_NS' in c1 and '"R53Q", "R53C"' in c1
    assert '"Z53T", "Z53",' in c1
    assert '"## Amendment 53" in plan' in c3 and '"Z46A", "Z46B"' in c3
    assert 'extra=" --with-tanh" if (m and r["arm"] == MATCHED) else ""' in c8
    assert 'complete(RUNS["44"]); views(RUNS["44"])\n        fam("a46p1", SETTINGS)' in c8
    assert "_n{'-'.join(regimes) if len(regimes) < 5 else 'all'}" in c8


def test_plan_has_the_a46_record_and_amendment_53():
    plan = open(os.path.join(HERE, "..", "docs", "analysis_plan.md")).read()
    assert "Amendment 46 on the re-tuned runs" in plan and "## Amendment 53" in plan and "**P53:**" in plan


def test_a50_reads_test_auc_with_validation_beside():
    """Amendment 54: a noisier rate can win on the validation maximum and lose on test; the reading follows test."""
    at1 = rp50.cells(_rows(1.0, val=lambda c: 0.80, test=lambda c: 0.78), ITEM, 1.0)
    at3 = rp50.cells(_rows(3.0, val=lambda c: 0.83, test=lambda c: 0.76), ITEM, 3.0)
    e = rp50.describe(ITEM, at1, at3)
    assert e["reading"].startswith("turns down") and abs(e["val_difference"] - 0.03) < 1e-12
    assert abs(e["mean_difference"] + 0.02) < 1e-12


def test_a54_peaks_and_reading():
    a54 = importlib.import_module("analyse_amendment54")
    rows = []
    for lr, v, t in ((1e-1, 0.80, 0.80), (3e-1, 0.82, 0.81), (1.0, 0.85, 0.79)):
        rows += _rows(lr, val=lambda c, v=v: v, test=lambda c, t=t: t)
    c = a54.curves(rows)[("E5", "quantum_vqc@pca")]
    e = a54.describe("E5", "quantum_vqc@pca", c, 1.0)
    assert (e["val_peak"], e["test_peak"], e["selected"]) == ("1e+00", "3e-01", "1e+00")
    assert e["reading"].startswith("test peaks lower") and e["cells_per_rate"] == 60
    with pytest.raises(SystemExit):
        a54.describe("E5", "x", {"1e-01": {5: [(0.8, 0.8)] * 20}, "1e+00": {5: [(0.8, 0.8)] * 19}}, None)


def test_a54_in_the_plan_and_the_notebook():
    plan = open(os.path.join(HERE, "..", "docs", "analysis_plan.md")).read()
    assert "## Amendment 54" in plan and "Amendment 50's reading" in plan
    nb = json.load(open(os.path.join(HERE, "..", "scripts", "b43_colab.ipynb")))
    c1, c3, c8 = ("".join(nb["cells"][i]["source"]) for i in (1, 3, 8))
    assert '"Z54"' in c1 and '"Z54",' in c1.split("ANY_CPU")[1] and '"## Amendment 54" in plan' in c3
    assert "scripts/analyse_amendment54.py --selection-dir" in c8
