"""Amendment 58 (24 December 2026): an unclear result is never read as a finding. Each corrected rule is driven by
data that should give yes, no, and "not resolved"."""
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


def ci(e, h):
    return {"estimate": e, "ci_lo": e - h, "ci_hi": e + h, "p": .5}


@pytest.mark.parametrize("d1,d0,D,want", [
    (ci(.02, .01), ci(-.02, .01), ci(.04, .01), "depends"),                          # verdict flips, change shown
    (ci(.012, .011), ci(.009, .011), ci(.003, .008), "not resolved"),                # one just crosses 0, nothing changed
    (ci(.03, .01), ci(.015, .01), ci(.015, .01), "same verdict, different size"),
    (ci(.02, .01), ci(.018, .01), ci(.002, .01), "no change shown")])
def test_a_change_needs_its_own_interval(d1, d0, D, want):
    assert ab.change_reading(d1, d0, D) == want


def test_noise_alone_rarely_reads_as_depends():
    rng = np.random.default_rng(0)
    se, n = .0059, 4000
    z = rng.multivariate_normal([.0142, .0142], se ** 2 * np.array([[1, .7], [.7, 1]]), n)
    sD = se * np.sqrt(.6)
    new = np.mean([ab.change_reading(ci(a, 1.96 * se), ci(b, 1.96 * se), ci(a - b, 1.96 * sD)) == "depends" for a, b in z])
    old = np.mean([not ab.same_reading(ci(a, 1.96 * se), ci(b, 1.96 * se)) for a, b in z])
    assert new < .05 < .2 < old


def _share(readout, deficit, noise=.003, B=400, seed=0):
    """obs and reps of four datasets for given true effects per setting."""
    rng = np.random.default_rng(seed)
    ro, de = np.append(readout, np.mean(readout)), np.append(deficit, np.mean(deficit))

    def vec(r, d):
        return np.concatenate([r, d, r - d / 2])
    obs = [vec(ro, de)] * 4
    reps = []
    for _ in range(4):
        r, d = ro[:5] + rng.normal(0, noise, (B, 5)), de[:5] + rng.normal(0, noise, (B, 5))
        r, d = np.c_[r, r.mean(1)], np.c_[d, d.mean(1)]
        reps.append(np.concatenate([r, d, r - d / 2], 1))
    return obs, reps, B


@pytest.mark.parametrize("share,verdict,text", [(1.0, "HOLDS", "more than half"), (.2, "FAILS", "less than half"),
                                                (.5, "FAILS", "more than half is not resolved"), (0, "FAILS", "no effect of the readout")])
def test_share_of_the_deficit(share, verdict, text):
    de = np.array([.03, .055, .03, .098, .086])
    ev = ab.a55s_evaluate(*_share(share * de, de))
    assert list(ev) == list(ab.SETTINGS) + ["all five"]
    for x in ("all five", "E2"):
        assert ev[x]["B-P3"] == verdict and text in ev[x]["reading"], (x, ev[x])
    assert abs(float(ev["all five"]["share explained"].split()[0]) - share) < .011


def test_no_deficit_means_nothing_to_explain():
    ev = ab.a55s_evaluate(*_share(np.full(5, .02), np.zeros(5)))
    assert "nothing to explain" in ev["main"]["reading"] and ev["main"]["B-P3"] == "FAILS" and "share explained" not in ev["main"]


def test_share_statistic_on_a_cell():
    rng = np.random.default_rng(1)
    y = np.tile([0, 1], 150)
    q = {"um": 1.0, "vq": .2, "nc": 1.0}
    arms = {}
    for t, v in q.items():
        for x in ab.SETTINGS:
            e = 1 / (1 + np.exp(-(rng.normal(size=(6, 300)) + v * y)))
            arms[f"{t}|{x}"] = np.stack([1 - e, e], 2)
    cell = ab.ft._cell("bloodmnist", 5, list(range(6)), y, arms)
    v = ab.stat_share(cell, np.arange(300), np.arange(6))
    assert v.size == 18 == len(ab.STATS["share"][1])
    for i, x in enumerate(ab.SETTINGS):
        auc = {t: np.mean(ab.ft.auc_batch(y, arms[f"{t}|{x}"])) for t in q}
        assert v[i] == pytest.approx(auc["um"] - auc["vq"]) and v[6 + i] == pytest.approx(auc["nc"] - auc["vq"])
        assert v[12 + i] == pytest.approx(v[i] - v[6 + i] / 2)
    assert v[5] == pytest.approx(v[:5].mean()) and v[17] == pytest.approx(v[12:17].mean())


@pytest.mark.parametrize("r,c,word", [(ci(.03, .01), ci(0, .01), "persists"), (ci(.01, .015), ci(.02, .01), "removes at least part"),
                                      (ci(.01, .015), ci(.005, .01), "not resolved"), (ci(-.03, .01), ci(.04, .01), "behind"),
                                      (ci(0, .005), ci(.02, .01), "where its default threshold falls")])
def test_threshold_readings(r, c, word):
    assert word in ab.a49b_reading(r, c)


@pytest.mark.parametrize("J,word", [(ci(.005, .008), "less than half"), (ci(.02, .03), "not resolved"), (ci(-.03, .01), "less than half")])
def test_input_gain_is_ruled_out_only_by_its_interval(J, word):
    g = "a46p3_main_J"
    rows = [dict(J, analysis=g, output="D", row="n=5", subset="all"),
            dict(ci(-.12, .02), analysis=g, output="delta_0", row="n=5", subset="all")]
    e = ab.a46p3_evaluate("main", rows, {"main": {"established": True, "I": ci(-.06, .02)}})["main"]
    assert e["H-P2"] == "FAILS" and word in e["reading_if_H-P1_also_holds"] and "does not explain" in e["reading_first_rule"]


def test_unclear_overfitting_is_not_a_no():
    entries = importlib.import_module("test_batch43_49_analysis").fit_entries
    rng = np.random.default_rng(5)
    r = br.gap_stats({n: entries(0.2, 0.2, 0.2, 0.0, rng) for n in ab.SETTINGS}, rng)      # no difference anywhere
    if not r["against"]:
        assert r["reading"].startswith("not resolved")
    assert "not explained by overfitting" in r["reading_first_rule"]


def test_notebook_runs_the_share_and_asks_for_this_amendment():
    nb = json.load(open(os.path.join(HERE, "..", "scripts", "b43_colab.ipynb")))
    c3, c8 = ("".join(nb["cells"][i]["source"]) for i in (3, 8))
    assert "--family a55s" in c8 and '"## Amendment 58" in plan' in c3
    plan = open(os.path.join(HERE, "..", "docs", "analysis_plan.md"), encoding="utf-8").read()
    assert "## Amendment 58" in plan and "B-P3" in plan


# ------------------------------------------------------------------ Amendments 50, 51, 54: five tuning seeds
a51 = importlib.import_module("analyse_amendment51")
a54 = importlib.import_module("analyse_amendment54")
rp50 = importlib.import_module("analyse_rate_probe")


def test_seed_interval_is_the_t_interval_and_covers():
    rng = np.random.default_rng(0)
    hit = [lo <= 0.3 <= hi for lo, hi in (a51.seed_ci(rng.normal(0.3, 1, 5)) for _ in range(4000))]
    assert 0.94 < np.mean(hit) < 0.96


@pytest.mark.parametrize("true, want", [(1.0, "hi"), (0.0, "lo"), (0.5, "mid")])
def test_share_class_finds_a_clear_share_and_refuses_a_noisy_one(true, want):
    rng = np.random.default_rng(1)
    def got(sd):
        out = []
        for _ in range(400):
            w = dict(enumerate(rng.normal(0.05, sd, 5)))
            out.append(a51.share_class({s: true * w[s] + rng.normal(0, sd) for s in w}, w))
        return out
    clear, noisy = got(0.004), got(0.05)
    assert np.mean([x == want for x in clear]) > 0.9
    wrong = {"hi": "lo", "lo": "hi"}.get(want)
    if wrong:
        assert np.mean([x == wrong for x in noisy]) < 0.05
    assert np.mean([x is None for x in noisy]) > 0.5


def _curve(shift, sd, rng):
    seeds, base = range(90001, 90006), {}
    return {r: {n: [(0.8 + (r == "1e+00") * 0.01, 0.8 + (shift if r == "3e-01" else 0) + rng.normal(0, sd), s)
                    for s in seeds for _ in range(4)] for n in (5, 20, 100)} for r in ("3e-01", "1e+00")}


def test_a54_needs_more_than_seed_noise():
    rng = np.random.default_rng(2)
    e = a54.describe("main", "x", _curve(0.02, 0.002, rng), 1.0)
    assert e["test_peak"] == "3e-01" and e["reading"].startswith("test peaks lower")
    r = [a54.describe("main", "x", _curve(0.0, 0.02, rng), 1.0) for _ in range(300)]
    assert np.mean([x["reading"].startswith("test peaks") for x in r]) < 0.06
    assert np.mean([x["reading_first_rule"].startswith("test peaks") for x in r]) > 0.3


def test_a50_needs_more_than_seed_noise():
    rng = np.random.default_rng(3)
    item = {"setting": "main", "label": "x", "tune_ns": "t", "selected": 1.0, "probe": 3.0, "selected_mean_in_file": 0.8}
    cells = [(d, n, s) for d in "abcd" for n in (5, 20, 100) for s in range(90001, 90006)]
    def run(shift, sd):
        return rp50.describe(item, {c: (0.8, 0.8) for c in cells}, {c: (0.8, 0.8 + shift + rng.normal(0, sd)) for c in cells})
    assert run(-0.02, 0.002)["reading"].startswith("turns down") and run(0.02, 0.002)["reading"].startswith("still rising")
    assert np.mean([run(0, 0.02)["reading"].startswith("not resolved") for _ in range(300)]) > 0.92


# ------------------------------------------------------------------ rebuilt weights: known answers
def _fit_entries(name, gap, auc, rng, sd=0.03):
    return [{"tag": a, "arm": a, "dataset": d, "regime": n, "seed": s, "status": "ok", "test_auc": auc[a][d] + rng.normal(0, .01),
             "train_auc": 0.99, "loss_gap": gap[a][d] + rng.normal(0, sd)}
            for a in br.FIT_ARMS for d in ("bloodmnist", "breastmnist", "pathmnist", "pneumoniamnist")
            for n in ("5", "100") for s in range(40)]


@pytest.mark.parametrize("more_on_blood, holds", [(0.5, True), (-0.5, False)])
def test_overfitting_rules_find_the_planted_answer(more_on_blood, holds):
    rng = np.random.default_rng(4)
    ds = ("bloodmnist", "breastmnist", "pathmnist", "pneumoniamnist")
    allx = {}
    for i, name in enumerate(ab.SETTINGS):
        step = {d: 0.02 * j + 0.005 * i for j, d in enumerate(ds)}
        gap = {br.MATCHED: {d: 1 + (d == ds[0]) * more_on_blood + step[d] for d in ds}}
        for a, cut in ((br.VQC, 0.2), (br.SINE, 0.3), (br.BOUNDED, 0.2)):
            gap[a] = {d: 1 + step[d] - (cut if holds else -cut) * (d == ds[0]) for d in ds}
        auc = {a: {d: 0.8 for d in ds} for a in br.FIT_ARMS}
        auc[br.VQC] = {d: 0.8 + 0.2 * (gap[br.MATCHED][d] - gap[br.VQC][d]) for d in ds}
        allx[name] = _fit_entries(name, gap, auc, rng)
    r = br.gap_stats(allx, rng)
    want = more_on_blood + (0.2 if holds else -0.2)
    assert r["P48-1b"]["main"]["matched_minus_vqc"]["estimate"] == pytest.approx(want, abs=0.03)
    assert r["P48-1a"]["E6"]["rows"]["pathmnist"]["estimate"] == pytest.approx(more_on_blood - 0.04, abs=0.03)
    assert r["P48-1b"]["main"]["holds"] is holds and r["P48-1a"]["E1"]["holds"] is holds
    assert ("goes with a smaller" in r["reading"]) is False or holds
    assert holds or "contradicted by" in r["reading"]


def test_input_gain_ratio_is_recovered():
    rng = np.random.default_rng(5)
    e = [{"tag": t, "arm": "m", "dataset": d, "regime": "5", "seed": s, "status": "ok",
          "gain": np.exp((np.log(0.7) if t == "scaled" else 0) + rng.normal(0, .05))}
         for t in ("scaled", "unscaled") for d in ("a", "b", "c", "d") for s in range(40)]
    r = br.summary_gain("main", e, rng)
    assert np.exp(r["estimate"]) == pytest.approx(0.7, rel=0.02)
    assert r["H-P1"] == ("HOLDS" if ab.SCALING_ENLARGES["main"] else "FAILS")
