"""
STAGE 3: the code, checked before any stage-3 run (12 December 2026).

What must hold, and why:

1. THE SUBSETS ARE THE STUDY'S SUBSETS. split_indices (moved out of
   get_loaders) draws exactly what the previous code drew: compared with a
   verbatim copy of the previous lines, for every dataset, n, the full-data
   pool and several seeds.
2. A BANK GIVES THE PER-SEED CACHE. On synthetic images, with a stand-in
   backbone, the per-seed cache built by 01.get_cached_features (the study's
   own code, untouched) and feature_bank.gather() from a bank built by
   feature_bank.build_split() hold the same meta, labels, order and features.
   (On real data the notebook's --bank-gate checks the same on the caches of
   Amendment 35.)
3. THE KEYS. A stage-3 run is keyed bb/img only when set; a run of the
   study's setting has exactly the keys it had before. 09's tuning keys follow
   the same rule. replay.py inverts them.
4. THE NAMESPACES. Every stage-3 namespace is a CPU-recorded source of
   replay.py and build_unclipped_view.py; tuning namespaces store no
   predictions; none clashes with an earlier namespace.
5. THE SAME-IMAGE GATE. An image upsampled by 8 x 8 blocks and
   area-downsampled again correlates at r = 1; images paired with the wrong
   partner fail the gate.

Run:  python -m pytest tests/test_stage3.py -v
"""
import importlib
import importlib.util
import os
import sys

import numpy as np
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


def _torch_or_skip():
    try:
        import torch
        torch.zeros(1) + 1
        return torch
    except Exception:
        pytest.skip("needs torch (runs on Colab)")


# ------------------------------------------------------------------ 1. subsets
def _previous_get_loaders_indices(y, dataset_name, n_per_class, seed, batch_size, full_data):
    """The lines of get_loaders before 12 December 2026, verbatim apart from names."""
    import medmnist
    L = importlib.import_module("data.medmnist_loader")
    num_classes = len(medmnist.INFO[dataset_name]["label"])
    rng = np.random.default_rng(seed)
    if full_data:
        cap = config.FULL_DATA_CAP.get(dataset_name)
        tr_idx, tr_counts = L._proportional(y["train"], cap, num_classes, rng)
        va_idx = np.arange(len(y["val"]))
        va_counts = np.bincount(y["val"], minlength=num_classes).tolist()
        regime = f"full(cap={cap})" if cap else "full"
    else:
        tr_idx, tr_counts = L._stratified(y["train"], n_per_class, num_classes, rng)
        va_idx, va_counts = L._stratified(
            y["val"], config.VAL_MULTIPLIER * n_per_class, num_classes, rng)
        regime = f"{n_per_class}/class"
    tr_idx = L._drop_singleton(tr_idx, batch_size)
    return tr_idx, tr_counts, va_idx, va_counts, regime


def test_split_indices_equal_the_previous_code():
    try:
        import medmnist  # noqa: F401
        L = importlib.import_module("data.medmnist_loader")
    except Exception:
        pytest.skip("needs medmnist and torch (runs on Colab)")
    rng = np.random.default_rng(0)
    for ds in config.DATASETS:
        C = len(config.TRAIN_CLASS_COUNTS[ds])
        y = {"train": rng.integers(0, C, size=4000), "val": rng.integers(0, C, size=900)}
        for k in range(C):                                       # every class present
            y["train"][k] = k
            y["val"][k] = k
        for seed in (42, 90001, 70001, 0):
            for n, full in [(5, False), (10, False), (20, False), (50, False), (100, False), (None, True)]:
                old = _previous_get_loaders_indices(y, ds, n, seed, config.BATCH_SIZE, full)
                new = L.split_indices(y, ds, n, seed, config.BATCH_SIZE, full)
                assert np.array_equal(old[0], new["train"]) and old[1] == new["train_counts"]
                assert np.array_equal(old[2], new["val"]) and old[3] == new["val_counts"]
                assert old[4] == new["regime"]


# ------------------------------------------------------------------ 2. bank == per-seed cache
def test_bank_gather_equals_the_per_seed_cache(tmp_path, monkeypatch):
    torch = _torch_or_skip()
    try:
        import medmnist
    except Exception:
        pytest.skip("needs medmnist (runs on Colab)")
    import torch.nn.functional as F
    monkeypatch.setattr(config, "FEATURE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(config, "FEATURE_BANK", str(tmp_path / "bank"))
    monkeypatch.setattr(config, "DEVICE", torch.device("cpu"))
    os.makedirs(config.FEATURE_CACHE)
    os.makedirs(config.FEATURE_BANK)
    rng = np.random.default_rng(1)
    data = {}
    for ds, nch in (("bloodmnist", 3), ("pneumoniamnist", 1)):
        C = len(medmnist.INFO[ds]["label"])
        data[ds] = {}
        for split, n in (("train", 700), ("val", 210), ("test", 150)):
            shape = (n, 28, 28) if nch == 1 else (n, 28, 28, 3)
            data[ds][split] = (rng.integers(0, 256, size=shape, dtype=np.uint8),
                               rng.integers(0, C, size=(n, 1)))

    class FakeSplit:
        def __init__(self, ds):
            self.ds = ds

        def __call__(self, split, download=True, root=None, **kw):
            o = type("D", (), {})()
            o.imgs, o.labels = data[self.ds][split]
            return o

    for ds in data:
        monkeypatch.setattr(medmnist, medmnist.INFO[ds]["python_class"], FakeSplit(ds))

    class FakeBackbone(torch.nn.Module):
        """Stands in for the frozen ResNet: 256 deterministic features of the input."""
        def __init__(self, *a, **k):
            super().__init__()
            self.w = torch.nn.Parameter(torch.linspace(-1, 1, 256).view(1, 256), requires_grad=False)

        def forward(self, x):
            h = F.adaptive_avg_pool2d(x.mean(1, keepdim=True), (16, 16)).flatten(1)
            return torch.tanh(h * self.w)

    m01 = importlib.import_module("01_frozen_backbone_ablation")
    monkeypatch.setattr(m01, "TruncatedResNet18", FakeBackbone)
    fb = importlib.import_module("feature_bank")
    fb._LOADED.clear()
    ext = FakeBackbone()
    for ds in data:
        npz = tmp_path / f"{ds}.npz"
        np.savez(npz, **{f"{s}_images": data[ds][s][0] for s in data[ds]},
                 **{f"{s}_labels": data[ds][s][1] for s in data[ds]})
        for split in fb.SPLITS:
            imgs, lab = data[ds][split]
            fb.build_split(ds, split, "resnet18_l3", 28, ext, imgs, lab.ravel().astype(np.int64),
                           str(npz), tmp_dir=str(tmp_path / "tmp"), log=lambda *a: None)
        for regime, seed in (("5", 42), ("20", 70001), ("100", 90002), ("full", 0)):
            loaders, meta = m01.get_cached_features(ds, regime, seed)
            got = fb.gather(ds, regime, seed, "resnet18_l3", 28)
            assert {k: got["meta"][k] for k in meta} == meta and set(got["meta"]) - set(meta) == {"features"}
            for sp in ("train", "val", "test"):
                assert torch.equal(loaders[sp].labels.cpu(), got[f"{sp}_y"])
                assert torch.allclose(loaders[sp].feats.cpu(), got[f"{sp}_x"], atol=1e-6, rtol=0)
    # A stage-3 run reads the bank through 01.get_features, as FeatureBatches.
    L, meta = m01.get_features("bloodmnist", "5", 42, "resnet18_l3", 28)
    assert L["train"].feats.shape[1] == 256 and meta["features"] == {"backbone": "resnet18_l3", "imgsize": 28}


# ------------------------------------------------------------------ 3. keys
def test_stage3_keys_only_when_set():
    _torch_or_skip()
    m01 = importlib.import_module("01_frozen_backbone_ablation")
    base = dict(dataset="pathmnist", regime="5", dim=4, seed=42, arm="quantum_vqc",
                freeze_policy="all", augment=False, n_layers=None, use_tanh=True,
                angle_scale=None, lr_head=1e-2, lr_quantum=1e-2, bottleneck=None, head_rank=None)
    k0 = m01._shard_keys(**base)
    assert "bb" not in k0 and "img" not in k0
    assert m01._shard_keys(**base, backbone=None, imgsize=None) == k0
    k = m01._shard_keys(**base, backbone="vit_b16", imgsize=224)
    assert k["bb"] == "vit_b16" and k["img"] == 224 and {a: v for a, v in k.items() if a not in ("bb", "img")} == k0
    assert m01._shard_keys(**base, imgsize=224) == dict(k0, img=224)
    m09 = importlib.import_module("09_lr_selection")
    t0 = m09.tune_keys("pathmnist", 5, 90001, "matched_sine", 1e-2)
    assert t0 == dict(dataset="pathmnist", regime=5, dim=4, seed=90001, arm="matched_sine", lr="1e-02")
    assert m09.tune_keys("pathmnist", 5, 90001, "matched_sine", 1e-2, backbone="densenet121") == dict(t0, bb="densenet121")


def test_replay_inverts_stage3_keys():
    _torch_or_skip()
    rp = _load(os.path.join(SCRIPTS, "replay.py"), "replay_s3")
    rec = {"keys": {"dataset": "bloodmnist", "regime": "5", "dim": 4, "seed": 42, "arm": "quantum_vqc",
                    "fp": "all", "aug": 0, "lrh": "1e-02", "lrq": "1e-02", "bb": "densenet121", "img": 224},
           "metrics": {}, "config": {}, "history": {"train_loss": [1.0]}, "predictions_file": "x"}
    a = rp.call_args_01(rec)
    assert a["backbone"] == "densenet121" and a["imgsize"] == 224 and a["train_history"] and a["save_predictions"]
    rec["keys"].pop("bb")
    rec["keys"].pop("img")
    a = rp.call_args_01(rec)
    assert a["backbone"] is None and a["imgsize"] is None


# ------------------------------------------------------------------ 4. namespaces
def test_namespaces_known_everywhere():
    _torch_or_skip()
    rp = _load(os.path.join(SCRIPTS, "replay.py"), "replay_s3n")
    view = _load(os.path.join(SCRIPTS, "build_unclipped_view.py"), "view_s3n")
    seen = set()
    for name, s in config.STAGE3_SETTINGS.items():
        assert s["tune"] not in seen and s["runs"] not in seen
        seen |= {s["tune"], s["runs"]}
        assert rp.SOURCES[s["runs"]] == rp.SCRIPT_01 and rp.SOURCES[s["tune"]] == "09_lr_selection.py"
        assert {s["tune"], s["runs"]} <= rp.CROSS_DEVICE
        assert s["tune"] in view.SOURCES and s["runs"] in view.SOURCES
        assert s["tune"] in view.NO_PREDICTIONS and s["runs"] not in view.NO_PREDICTIONS
        assert s["backbone"] is None or s["backbone"] in config.BACKBONES
        assert s["imgsize"] in (None, 224)
    earlier = {ns for ns in rp.SOURCES if ns not in seen}
    assert not {n.split("_")[0] for n in seen} & {n.split("_")[0] for n in earlier if n[:2].isdigit()}
    assert tuple(config.STAGE3_ORDER) == ("E6", "E1", "E2", "E5")
    assert set(config.STAGE3_TUNED_ARMS) == {"quantum_vqc", "matched_param_fullrank", "fourier_rff",
                                             "matched_sine", "quantum_vqc_nocnot"}


def test_feature_widths_match_the_models():
    _torch_or_skip()
    from models.registry import build_arm
    for bb, F in config.FEATURE_DIMS.items():
        for arm in config.STAGE3_TUNED_ARMS:
            m = build_arm(arm, d=4, num_classes=2, seed=42, build_backbone=False,
                          **({"feature_dim": F} if bb != config.DEFAULT_BACKBONE else {}))
            assert m.bottleneck.in_features == F
            assert m.capacity_report()["head"] == 24 or arm == "fourier_rff"


# ------------------------------------------------------------------ 5. the same-image gate
def test_same_image_gate():
    s3 = _load(os.path.join(SCRIPTS, "stage3_checks.py"), "s3c")
    rng = np.random.default_rng(3)
    for shape in ((40, 28, 28), (40, 28, 28, 3)):
        i28 = rng.integers(0, 256, size=shape).astype(np.uint8)
        big = np.repeat(np.repeat(i28, 8, axis=1), 8, axis=2)
        y = rng.integers(0, 3, size=40)
        g = s3.gate_split("x", "test", i28, y, big, y)
        assert g["passes"] and abs(g["median_r"] - 1) < 1e-12 and abs(g["min_r"] - 1) < 1e-12
        g = s3.gate_split("x", "test", i28, y, big[::-1].copy(), y)
        assert not g["passes"]
        g = s3.gate_split("x", "test", i28, y, big, (y + 1) % 3)
        assert not g["passes"] and not g["same_labels"]


# ------------------------------------------------------------------ 6. the analysis (package 2)
def _a3():
    return _load(os.path.join(SCRIPTS, "analyse_stage3.py"), "analyse_stage3_t")


def test_side_predicates_pick_only_their_own_runs():
    a3 = _a3()
    seed = config.CONFIRMATORY_SEEDS[0]
    E6, E1 = a3.setting("E6"), a3.setting("E1")
    base = {"dataset": "pathmnist", "regime": "5", "dim": 4, "seed": seed, "fp": "all", "aug": 0}
    vqc = dict(base, arm="quantum_vqc", lrh="1e-02", lrq="1e-02", bb="densenet121")
    w = a3.want("quantum_vqc", False, 1e-2, E6)
    assert w(vqc)
    assert not w(dict(vqc, lrq="3e-02")) and not w(dict(vqc, lrh="3e-02"))
    assert not w({k: v for k, v in vqc.items() if k != "bb"})            # the study's setting
    assert not w(dict(vqc, img=224)) and not w(dict(vqc, bb="vit_b16"))
    assert not w(dict(vqc, bn="pca")) and a3.want("quantum_vqc", True, 1e-2, E6)(dict(vqc, bn="pca"))
    assert not w(dict(vqc, wd="1e-03")) and not w(dict(vqc, seed=70001)) and not w(dict(vqc, aug=1))
    e1 = dict(base, arm="matched_sine", lrh="1e-02", img=224)
    assert a3.want("matched_sine", False, 1e-2, E1)(e1)
    assert not a3.want("matched_sine", False, 1e-2, E1)(dict(e1, bb="resnet18_l3"))
    assert not a3.want("matched_sine", False, 1e-2, E1)({k: v for k, v in e1.items() if k != "img"})


def test_stage3_predictions_follow_the_amendments():
    a3 = _a3()

    def rows(S, values):
        out = []
        for short, by_n in values.items():
            for n, (est, lo, hi) in by_n.items():
                out.append({"analysis": a3.group_name(S, short), "row": f"n={n}",
                            "estimate": est, "ci_lo": lo, "ci_hi": hi, "p": 0.01})
        out.append({"analysis": a3.group_name(S, "learned"), "row": "n=5", "subset": "x",
                    "estimate": -9, "ci_lo": -9, "ci_hi": -9, "p": 1})       # a subset row is ignored
        return out

    good = {"pca": {5: (0.01, 0.0, 0.02)},                   # lower bound exactly 0: "not positive" holds
            "vqc_vs_fourier": {50: (-0.02, -0.03, -0.001), 100: (-0.02, -0.03, -0.01)},
            "learned": {5: (0.001, -0.01, 0.01)},
            "sine_vs_matched": {5: (0.02, 0.001, 0.04)},
            "nocnot_vs_vqc": {n: (0.0, -0.01, 0.0 if n == 5 else 0.01) for n in (5, 10, 20, 50, 100)},
            "vqc_vs_sine": {5: (0.0, -0.01, 0.01)}}
    E6, E2, E5 = a3.setting("E6"), a3.setting("E2"), a3.setting("E5")
    ev = a3.evaluate(rows(E6, good), E6)
    assert sorted(ev) == ["D-P1", "D-P2", "D-P3", "D-P4", "D-P5"] and all(e["holds"] for e in ev.values())
    ev = a3.evaluate(rows(E2, good), E2)
    assert sorted(ev) == ["G-P1", "G-P2", "G-P3", "G-P4", "G-P5", "G-P6"] and all(e["holds"] for e in ev.values())
    assert "G-P6" not in a3.evaluate(rows(E5, good), E5)
    bad = dict(good, pca={5: (0.03, 0.001, 0.05)},
               vqc_vs_fourier={50: (-0.02, -0.03, -0.01), 100: (-0.01, -0.03, 0.0)},
               learned={5: (0.0, -0.01, 0.01)}, sine_vs_matched={5: (0.02, 0.0, 0.04)},
               nocnot_vs_vqc={n: (-0.02, -0.03, -0.001 if n == 50 else 0.01) for n in (5, 10, 20, 50, 100)},
               vqc_vs_sine={5: (0.001, -0.01, 0.01)})
    ev = a3.evaluate(rows(E2, bad), E2)
    assert not any(e["holds"] for e in ev.values())
    assert any("FAILS" in w for w in a3.wording(E2, ev))
    ev6 = a3.evaluate(rows(E6, bad), E6)
    assert "the VQC's gain at 28 px is specific to the ResNet-18 features" in a3.wording(E6, ev6)


def test_saturation_definition_is_17s():
    _torch_or_skip()
    s17 = _load(os.path.join(SRC, "17_latent_saturation.py"), "sat17")
    sat = _load(os.path.join(SCRIPTS, "stage3_saturation.py"), "sat_s3")
    z = np.random.default_rng(4).uniform(-1.6, 1.6, size=(500, 4))
    assert sat.saturation(z, np.pi / 2) == s17.saturation(z, np.pi / 2)
    assert sat.BOUNDARY == s17.BOUNDARY


# ------------------------------------------------------------------ 7. clinical metrics (Amendment 38)
def test_clinical_metrics_by_hand():
    cm = _load(os.path.join(SCRIPTS, "clinical_metrics.py"), "clin_t")
    rng = np.random.default_rng(8)
    for C, ds in ((2, "pneumoniamnist"), (2, "breastmnist"), (8, "bloodmnist")):
        y = rng.integers(0, C, 300)
        y[:C] = np.arange(C)
        P = rng.dirichlet(np.ones(C), size=(3, 300)).astype(np.float32)
        pos = {"breastmnist": 0, "pneumoniamnist": 1}
        got = cm.metrics(y, P, ds, pos)
        for s in range(3):
            p, pred = P[s].astype(np.float64), P[s].argmax(1)
            rec = [np.mean(pred[y == c] == c) for c in range(C)]
            f1 = []
            for c in range(C):
                tp = np.sum((pred == c) & (y == c)); fp = np.sum((pred == c) & (y != c)); fn = np.sum((pred != c) & (y == c))
                f1.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan)
            conf, ok = p.max(1), pred == y
            ece = 0.0
            for b in range(15):
                m = (conf >= b / 15) & ((conf < (b + 1) / 15) if b < 14 else (conf <= 1))
                if m.any():
                    ece += m.mean() * abs(ok[m].mean() - conf[m].mean())
            brier = np.mean(((p - np.eye(C)[y]) ** 2).sum(1))
            want = [rec[pos[ds]] if ds in pos else np.nan, rec[1 - pos[ds]] if ds in pos else np.nan,
                    np.mean(rec), np.nanmean(f1), ece, brier]
            assert np.allclose(got[s], want, equal_nan=True, atol=1e-9), (ds, got[s], want)
    try:
        from sklearn.metrics import balanced_accuracy_score, f1_score
        y = rng.integers(0, 4, 200); y[:4] = np.arange(4)
        P = rng.dirichlet(np.ones(4), size=(1, 200))
        g = cm.metrics(y, P, "x", {})[0]
        assert abs(g[2] - balanced_accuracy_score(y, P[0].argmax(1))) < 1e-12
        assert abs(g[3] - f1_score(y, P[0].argmax(1), average="macro")) < 1e-12
    except ImportError:
        pass


# ------------------------------------------------------------------ 8. Amendment 39 (scaled PCA)
def test_pca_scaled_has_unit_spread_and_the_same_directions():
    torch = _torch_or_skip()
    from models.registry import build_arm
    g = torch.Generator().manual_seed(3)
    X = torch.randn(500, 256, generator=g) * torch.linspace(0.05, 2.0, 256)
    a = build_arm("quantum_vqc", d=4, num_classes=2, seed=42, build_backbone=False, bottleneck_policy="pca")
    b = build_arm("quantum_vqc", d=4, num_classes=2, seed=42, build_backbone=False, bottleneck_policy="pca_scaled")
    a.fit_bottleneck(X)
    b.fit_bottleneck(X)
    za, zb = a.bottleneck(X), b.bottleneck(X)
    assert torch.allclose(zb.std(0, unbiased=False), torch.ones(4), atol=1e-4)
    assert torch.allclose(zb * torch.tensor(b.pca_scale), za, atol=1e-4)          # same directions, rescaled
    assert not any(p.requires_grad for p in b.bottleneck.parameters())
    assert "bottleneck.weight" in b.state_dict()


def test_head_parameters_still_24_after_the_registry_change():
    _torch_or_skip()
    from models.registry import build_arm
    for bn in (None, "pca", "pca_scaled"):
        kw = {} if bn is None else {"bottleneck_policy": bn}
        for arm, extra in (("quantum_vqc", {}), ("matched_param_fullrank", {}), ("low_rank", {"head_rank": 2})):
            m = build_arm(arm, d=4, num_classes=2, seed=42, build_backbone=False, **kw, **extra)
            assert m.capacity_report()["head"] == 24, (arm, bn)


def test_a39_namespace_and_keys():
    _torch_or_skip()
    rp = _load(os.path.join(SCRIPTS, "replay.py"), "replay_a39")
    view = _load(os.path.join(SCRIPTS, "build_unclipped_view.py"), "view_a39")
    assert rp.SOURCES[config.A39_NS] == rp.SCRIPT_01 and config.A39_NS in rp.CROSS_DEVICE
    assert config.A39_NS in view.SOURCES and config.A39_NS not in view.NO_PREDICTIONS
    m01 = importlib.import_module("01_frozen_backbone_ablation")
    k = m01._shard_keys("pathmnist", "5", 4, 42, "quantum_vqc", "all", False, None, True, None, 1e-2, 1e-2,
                        "pca_scaled", None, backbone="resnet18_l3", imgsize=28)
    assert k["bn"] == "pca_scaled" and k["bb"] == "resnet18_l3" and k["img"] == 28


def test_a39_sides():
    a39 = _load(os.path.join(SCRIPTS, "analyse_amendment39.py"), "a39_t")
    seed = config.CONFIRMATORY_SEEDS[0]
    main, e1 = a39.setting("main"), a39.setting("E1")
    k = {"dataset": "pathmnist", "regime": "5", "dim": 4, "seed": seed, "arm": "quantum_vqc", "fp": "all",
         "aug": 0, "lrh": "1e-02", "lrq": "1e-02", "bn": "pca_scaled", "bb": "resnet18_l3", "img": 28}
    w = a39.want("quantum_vqc", "pca_scaled", 1e-2, main)
    assert w(k) and not w(dict(k, bn="pca")) and not w({x: v for x, v in k.items() if x != "bn"})
    assert not w({x: v for x, v in k.items() if x not in ("bb", "img")})        # the original 28-px runs
    assert a39.want("quantum_vqc", "pca", 1e-2, main)(dict(k, bn="pca"))
    e = {x: v for x, v in k.items() if x != "bb"}
    e["img"] = 224
    assert a39.want("quantum_vqc", "pca_scaled", 1e-2, e1)(e) and not w(e)
