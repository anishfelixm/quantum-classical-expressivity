"""
Model gates for Amendments 44-47 and 49 (plan text committed 20 December 2026,
before this code). Every test here must pass before any run of the batch.

  1. Parity (the project's hard rule): quantum_vqc, matched_param_fullrank and
     low_rank(rank=2) report 24 head parameters at d = 4, with every bottleneck
     policy, the new pca_common included.
  2. The new arms report their own counts: quantum_vqc_gain 28, sine_elementwise 8.
  3. One change at a time: at initialisation, for the same seed,
       quantum_vqc_gain computes exactly quantum_vqc's function, and
       sine_elementwise computes the no-CNOT circuit's function (to 1e-6), and the
       bottleneck and classifier start from the same weights.
  4. The closed form of the no-CNOT circuit (Amendment 47) agrees with PennyLane's
     Rot on random angles and inputs (record of 18 December 2026, F5).
  5. pca_common keeps pca's relative sizes and pca_scaled's total variance
     (Amendment 45); pca_scaled is unchanged.
  6. The input gains train with the quantum rate (record of 18 December 2026, F6).
  7. 09_lr_selection: keys and labels of earlier namespaces are unchanged; a
     frozen projection is keyed and selected on its own (Amendment 44 B).

Run:  python -m pytest tests/test_batch43_49_models.py -v
"""
import importlib.util
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
sys.path.insert(0, SRC)

import config                                                            # noqa: E402
from models.registry import (build_arm, count_head_params,               # noqa: E402
                             count_head_params_total, BOTTLENECK_POLICIES)
from models.heads import nocnot_coefficients                             # noqa: E402

FROZEN = ["pca", "pca_scaled", "pca_common"]


def _build(arm, seed=42, **kw):
    config.set_determinism(seed)
    return build_arm(arm, d=4, num_classes=3, seed=seed, build_backbone=False, **kw)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pool(n=400, f=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    # unequal spreads along the leading directions, as real features have
    X = torch.randn(n, f, generator=g)
    X[:, :4] *= torch.tensor([5.0, 2.0, 0.7, 0.3])
    return X


# ------------------------------------------------------------------ 1. parity
@pytest.mark.parametrize("bn", [None] + FROZEN)
@pytest.mark.parametrize("arm", ["quantum_vqc", "matched_param_fullrank", "low_rank"])
def test_parity_24_at_d4(arm, bn):
    kw = {"head_rank": 2} if arm == "low_rank" else {}
    if bn:
        kw["bottleneck_policy"] = bn
    m = _build(arm, **kw)
    assert count_head_params_total(m) == 24, (arm, bn)
    assert count_head_params(m)["head"] == 24, (arm, bn)


def test_pca_common_is_a_known_policy():
    assert "pca_common" in BOTTLENECK_POLICIES
    assert "pca_common" in config.BOTTLENECK_POLICIES


# ------------------------------------------------------------------ 2. new counts
def test_new_arm_counts():
    assert count_head_params(_build("quantum_vqc_gain"))["head"] == 28
    assert count_head_params(_build("sine_elementwise"))["head"] == 8


# ------------------------------------------------------------------ 3. one change at a time
def _same_except_head(a, b, head_keys_b):
    sa, sb = a.state_dict(), b.state_dict()
    for k in ("bottleneck.weight", "bottleneck.bias", "classifier.weight", "classifier.bias"):
        assert torch.equal(sa[k], sb[k]), k
    return sa, sb


@pytest.mark.parametrize("seed", [42, 7, 90001])
def test_gain_head_starts_as_the_vqc(seed):
    a, b = _build("quantum_vqc", seed=seed), _build("quantum_vqc_gain", seed=seed)
    _same_except_head(a, b, ["head.input_gain"])
    assert torch.equal(a.head.q_layer.weights, b.head.q_layer.weights)
    assert torch.equal(b.head.input_gain.detach(), torch.ones(4))
    h = torch.randn(16, 256)
    with torch.no_grad():
        assert torch.allclose(a.forward_from_features(h), b.forward_from_features(h), atol=0, rtol=0)


@pytest.mark.parametrize("seed", [42, 7, 90001])
def test_sine_elementwise_starts_as_the_nocnot_circuit(seed):
    a, b = _build("quantum_vqc_nocnot", seed=seed), _build("sine_elementwise", seed=seed)
    _same_except_head(a, b, ["head.a", "head.b"])
    h = torch.randn(32, 256)
    with torch.no_grad():
        za, zb = a.latent(h), b.latent(h)
        assert torch.equal(za, zb)
        diff = (a.head(za).double() - b.head(zb).double()).abs().max().item()
    assert diff <= 1e-6, diff


# ------------------------------------------------------------------ 4. closed form (F5)
def test_closed_form_matches_pennylane_rot():
    import pennylane as qml
    rng = np.random.default_rng(20261220)
    dev = qml.device("default.qubit", wires=1)

    @qml.qnode(dev)
    def one_qubit(x, w):
        qml.RY(x, wires=0)
        for l in range(w.shape[0]):
            qml.Rot(w[l, 0], w[l, 1], w[l, 2], wires=0)
        return qml.expval(qml.PauliX(0))

    worst = 0.0
    for _ in range(100):
        w = rng.normal(0, 2, (2, 4, 3))
        x = rng.uniform(-3, 3, 4)
        a, b = nocnot_coefficients(torch.tensor(w))
        for i in range(4):
            pred = float(a[i]) * np.sin(x[i]) + float(b[i]) * np.cos(x[i])
            worst = max(worst, abs(pred - float(one_qubit(x[i], w[:, i, :]))))
    assert worst <= 1e-9, worst


def test_closed_form_matches_the_nocnot_head():
    m = _build("quantum_vqc_nocnot", seed=3)
    with torch.no_grad():
        m.head.q_layer.weights.copy_(torch.randn_like(m.head.q_layer.weights) * 1.5)
        z = torch.rand(20, 4) * 3.0 - 1.5
        a, b = nocnot_coefficients(m.head.q_layer.weights)
        pred = a * torch.sin(z.double()) + b * torch.cos(z.double())
        diff = (m.head(z).double() - pred).abs().max().item()
    assert diff <= 1e-6, diff


# ------------------------------------------------------------------ 5. pca_common
def test_pca_common_keeps_relative_sizes_and_total_variance():
    X = _pool()
    ms = {bn: _build("matched_param_fullrank", bottleneck_policy=bn) for bn in FROZEN}
    for m in ms.values():
        m.fit_bottleneck(X)
    with torch.no_grad():
        Z = {bn: m.bottleneck(X) for bn, m in ms.items()}
    s = {bn: Z[bn].std(dim=0, unbiased=False) for bn in FROZEN}
    # pca_scaled: every spread 1 (Amendment 39, unchanged)
    assert torch.allclose(s["pca_scaled"], torch.ones(4), atol=1e-4)
    # pca_common: relative sizes of pca, total variance 4
    assert torch.allclose(s["pca_common"] / s["pca_common"][0], s["pca"] / s["pca"][0], atol=1e-4)
    assert abs(float((s["pca_common"] ** 2).sum()) - 4.0) < 1e-3
    assert len(set(ms["pca_common"].pca_scale)) == 1
    # frozen: no trainable projection
    assert count_head_params(ms["pca_common"])["bottleneck"] == 0


# ------------------------------------------------------------------ 6. gains in the quantum group (F6)
def test_input_gain_trains_with_the_quantum_rate():
    m = _build("quantum_vqc_gain")
    groups = m.param_groups(lr_backbone=0.0, lr_head=1e-3, lr_quantum=7e-3, weight_decay=1e-4)
    q = [g for g in groups if g["lr"] == 7e-3]
    assert len(q) == 1
    assert any(p is m.head.input_gain for p in q[0]["params"])
    head = [g for g in groups if g["lr"] == 1e-3][0]["params"]
    assert not any(p is m.head.input_gain for p in head)
    # no other arm is affected: the VQC's groups hold the same parameters as before
    v = _build("quantum_vqc")
    vg = v.param_groups(0.0, 1e-3, 7e-3, 1e-4)
    assert sum(p.numel() for g in vg if g["lr"] == 7e-3 for p in g["params"]) == 24


# ------------------------------------------------------------------ 7. 09_lr_selection
def test_lr_selection_keys_and_labels():
    m09 = _load(os.path.join(SRC, "09_lr_selection.py"), "lr09")
    k_old = m09.tune_keys("bloodmnist", 5, 90001, "quantum_vqc", 1e-2,
                          backbone="resnet18_l3", imgsize=28)
    assert "bn" not in k_old and m09.arm_label(k_old) == "quantum_vqc"
    k_new = m09.tune_keys("bloodmnist", 5, 90001, "quantum_vqc", 1e-2,
                          backbone="resnet18_l3", imgsize=28, bottleneck="pca_common")
    assert k_new["bn"] == "pca_common" and m09.arm_label(k_new) == "quantum_vqc@pca_common"
    assert "bn" not in m09.tune_keys("bloodmnist", 5, 90001, "quantum_vqc", 1e-2, bottleneck="learned")


# ------------------------------------------------------------------ 8. two epochs through the training loop
class _Batches:
    def __init__(self, x, y):
        self.x, self.y = x, y

    def __len__(self):
        return 1

    def __iter__(self):
        yield self.x, self.y


@pytest.mark.parametrize("arm,bn", [("quantum_vqc_gain", None), ("quantum_vqc_gain", "pca_scaled"),
                                    ("sine_elementwise", None), ("matched_param_fullrank", "pca_common"),
                                    ("quantum_vqc", "pca_common"), ("matched_bounded", None)])
def test_two_epochs_through_the_training_loop(arm, bn):
    from train.loop import train_model
    m = _build(arm, seed=1, **({"bottleneck_policy": bn} if bn else {}))
    if bn:
        m.fit_bottleneck(_pool())
    g = torch.Generator().manual_seed(0)

    def split(n):
        return _Batches(torch.randn(n, 256, generator=g), torch.tensor([0, 1, 2] * (n // 3)))
    before = {k: v.clone() for k, v in m.head.state_dict().items()}
    metrics, history, _ = train_model(m, split(18), split(9), split(9), num_classes=3, device=torch.device("cpu"),
                                      use_features=True, max_epochs=2, patience=5,
                                      is_quantum=arm.startswith("quantum"), verbose=False,
                                      lr_head=1e-2, lr_quantum=1e-2, weight_decay=1e-4)
    assert len(history["train_loss"]) == 2 and np.isfinite(history["train_loss"]).all()
    assert metrics["best_val_auc"] is not None
    if arm == "quantum_vqc_gain":            # the gains train
        assert not torch.equal(before["input_gain"], m.head.input_gain.detach())
