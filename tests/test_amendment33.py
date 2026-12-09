"""
AMENDMENT 33 (9 December 2026): the new arms and options, checked before any run.

What must hold, and why each matters:

1. PARITY. Every head compared with the VQC has exactly 24 parameters at d = 4:
   the two new classical heads (bounded, sine), the circuit without CNOTs and
   the frozen circuit (24 angles, none of them trained). Plus the three the
   project rule names: quantum_vqc, matched_param_fullrank, low_rank(rank=2).
2. ONE CHANGE AT A TIME. The bounded and sine heads start from the matched
   head's weights for the same seed, the no-CNOT and frozen circuits from the
   VQC's angles, and switching on dropout or the penalty does not move a single
   initial weight. Otherwise a difference between two arms could come from the
   starting point, not from the thing under test.
3. DEFAULTS UNCHANGED. A model built without the new options carries no new
   module, parameter or buffer, and adds nothing to the loss. Every earlier run
   must rebuild exactly.
4. THE NEW PIECES DO WHAT THE AMENDMENT SAYS:
   - the bounded head's outputs lie in (-1, 1); the sine head is sin(Wz+b)*s;
   - without CNOTs, output i depends on input i only, and equals
     a cos z_i + b sin z_i;
   - the frozen circuit's angles do not move in training, and are saved;
   - the frequency penalty equals its formula, and only the sine-cosine head
     accepts it;
   - dropout masks come from their own generator: reproducible, independent of
     the global random stream, and off in evaluation.
5. KEYS. The new axes enter a shard key only when set, in the format the
   re-execution script reads back.
6. SMOKE. Each new arm trains for two epochs through the real training loop.

Run:  python -m pytest tests/test_amendment33.py -v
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
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))

import config                                                            # noqa: E402
from models.registry import (build_arm, count_head_params,               # noqa: E402
                             count_head_params_total, SeededDropout)
from train.loop import train_model                                       # noqa: E402

NEW_ARMS = ["matched_bounded", "matched_sine", "quantum_vqc_frozen", "quantum_vqc_nocnot"]


def _build(arm, seed=42, **kw):
    config.set_determinism(seed)
    return build_arm(arm, d=4, num_classes=2, seed=seed, build_backbone=False, **kw)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ 1. parity
@pytest.mark.parametrize("arm", ["quantum_vqc", "matched_param_fullrank", "low_rank"] + NEW_ARMS)
def test_parity_24_at_d4(arm):
    kw = {"head_rank": 2} if arm == "low_rank" else {}
    m = _build(arm, **kw)
    assert count_head_params_total(m) == 24, arm
    trainable = count_head_params(m)["head"]
    assert trainable == (0 if arm == "quantum_vqc_frozen" else 24), arm


# ------------------------------------------------------------------ 2. one change at a time
@pytest.mark.parametrize("arm", ["matched_bounded", "matched_sine"])
def test_classical_variants_start_from_matched_weights(arm):
    a, b = _build("matched_param_fullrank", seed=7), _build(arm, seed=7)
    sa, sb = a.state_dict(), b.state_dict()
    assert sa.keys() == sb.keys()
    for k in sa:
        assert torch.equal(sa[k], sb[k]), k


@pytest.mark.parametrize("arm", ["quantum_vqc_frozen", "quantum_vqc_nocnot"])
def test_circuit_variants_start_from_vqc_weights(arm):
    a, b = _build("quantum_vqc", seed=7), _build(arm, seed=7)
    sa, sb = a.state_dict(), b.state_dict()
    assert sa.keys() == sb.keys()
    for k in sa:
        assert torch.equal(sa[k], sb[k]), k


@pytest.mark.parametrize("arm,kw", [
    ("quantum_vqc", {"input_dropout": 0.25}),
    ("matched_param_fullrank", {"input_dropout": 0.5}),
    ("fourier_rff", {"input_dropout": 0.1}),
    ("fourier_rff", {"freq_penalty": 1e-2}),
])
def test_options_do_not_move_initial_weights(arm, kw):
    a, b = _build(arm, seed=11), _build(arm, seed=11, **kw)
    sa, sb = a.state_dict(), b.state_dict()
    assert sa.keys() == sb.keys()
    for k in sa:
        assert torch.equal(sa[k], sb[k]), k


# ------------------------------------------------------------------ 3. defaults unchanged
@pytest.mark.parametrize("arm", ["quantum_vqc", "matched_param_fullrank", "fourier_rff",
                                 "linear", "low_rank"])
def test_default_model_has_nothing_new(arm):
    m = _build(arm)
    assert m.input_dropout is None
    assert m.extra_loss() is None
    assert m.feature_dim == 256
    assert m.bottleneck.in_features == 256
    names = [n for n, _ in m.named_modules()]
    assert not any("input_dropout" in n for n in names)


def test_default_circuit_is_entangled():
    m = _build("quantum_vqc")
    assert m.head.entangle is True
    assert "entangling" not in m.head.describe()


# ------------------------------------------------------------------ 4. what each piece does
def test_bounded_head_output_in_open_unit_interval():
    m = _build("matched_bounded")
    with torch.no_grad():
        # At the initial scale the outputs lie strictly inside (-1, 1).
        r = m.head(torch.randn(256, 4))
        assert r.abs().max() < 1.0
        # Pushed hard, they never leave [-1, 1]. (tanh is bounded by 1; in float32
        # it rounds to exactly 1.0 for arguments above about 9, so the strict
        # bound is checked at the initial scale only. Found on Colab, 9 Dec 2026.)
        m.head.scale.fill_(50.0)
        r = m.head(torch.randn(256, 4) * 3)
        assert r.abs().max() <= 1.0


def test_sine_head_formula():
    m = _build("matched_sine")
    z = torch.randn(8, 4)
    with torch.no_grad():
        want = torch.sin(m.head.fc(z)) * m.head.scale
        assert torch.allclose(m.head(z), want)


def test_nocnot_output_depends_on_own_input_only():
    m = _build("quantum_vqc_nocnot")
    zs = torch.linspace(-1.5, 1.5, 9)
    base = torch.tensor([0.3, -0.7, 0.9, -0.2])
    with torch.no_grad():
        for j in range(4):
            Z = base.repeat(len(zs), 1)
            Z[:, j] = zs
            out = m.head(Z)
            for i in range(4):
                spread = (out[:, i].max() - out[:, i].min()).item()
                if i != j:
                    assert spread < 1e-5, (i, j, spread)
                else:
                    # <X_i> = a cos z_i + b sin z_i: fit and check the residual
                    A = torch.stack([torch.cos(zs), torch.sin(zs)], dim=1).double()
                    y = out[:, i].double()
                    coef = torch.linalg.lstsq(A, y.unsqueeze(1)).solution
                    res = (A @ coef).squeeze(1) - y
                    assert res.abs().max().item() < 1e-5, res


def test_entangled_circuit_differs_from_nocnot():
    a, b = _build("quantum_vqc", seed=3), _build("quantum_vqc_nocnot", seed=3)
    z = torch.randn(6, 4)
    with torch.no_grad():
        assert not torch.allclose(a.head(z), b.head(z), atol=1e-4)


def test_frozen_circuit_angles_do_not_train_and_are_saved():
    m = _build("quantum_vqc_frozen", seed=5)
    w0 = m.head.q_layer.weights.detach().clone()
    p0 = m.bottleneck.weight.detach().clone()
    groups = m.param_groups(1e-4, 1e-2, 1e-2, 1e-4)
    opt = torch.optim.Adam(groups)
    x, y = torch.randn(16, 256), torch.tensor([0, 1] * 8)
    for _ in range(3):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(m.forward_from_features(x), y)
        loss.backward()
        opt.step()
    assert torch.equal(m.head.q_layer.weights.detach(), w0)
    assert not torch.equal(m.bottleneck.weight.detach(), p0)
    assert any("q_layer" in k for k in m.trainable_state_dict())


def test_frequency_penalty_formula_and_scope():
    m = _build("fourier_rff", freq_penalty=1e-2)
    h = m.head
    w = h.proj.weight.detach()
    om2 = (h.omega ** 2).sum(1)
    want = sum(float(om2[k]) * float((w[:, k] ** 2).sum() + (w[:, h.m + k] ** 2).sum())
               for k in range(h.m))
    assert abs(h.frequency_penalty().item() - want) < 1e-4 * max(1.0, want)
    assert abs(m.extra_loss().item() - 1e-2 * want) < 1e-6 * max(1.0, want)
    assert set(om2.tolist()) <= {1.0, 2.0, 3.0, 4.0}
    with pytest.raises(ValueError, match="sine-cosine"):
        _build("matched_param_fullrank", freq_penalty=1e-2)


def test_seeded_dropout():
    d1, d2 = SeededDropout(0.25, seed=9), SeededDropout(0.25, seed=9)
    h = torch.ones(32, 256)
    torch.manual_seed(0)
    state = torch.get_rng_state()
    a, b = d1(h), d2(h)
    assert torch.equal(a, b)                                  # reproducible
    assert torch.equal(torch.get_rng_state(), state)          # global stream untouched
    assert 0.6 < (a > 0).float().mean().item() < 0.9          # about 75% kept
    assert torch.allclose(a[a > 0], torch.full_like(a[a > 0], 1 / 0.75))
    d1.eval()
    assert torch.equal(d1(h), h)                              # off in evaluation
    with pytest.raises(ValueError):
        SeededDropout(0.0, seed=1)


def test_dropout_active_only_in_training_mode():
    m = _build("matched_param_fullrank", input_dropout=0.5)
    x = torch.randn(4, 256)
    m.eval()
    with torch.no_grad():
        e1, e2 = m.forward_from_features(x), m.forward_from_features(x)
    assert torch.equal(e1, e2)
    m.train()
    with torch.no_grad():
        t1 = m.forward_from_features(x)
    assert not torch.equal(t1, e1)


# ------------------------------------------------------------------ 5. keys
def test_shard_keys_and_replay_inversion():
    exp01 = _load(os.path.join(SRC, "01_frozen_backbone_ablation.py"), "exp01_t")
    base = dict(dataset="bloodmnist", regime="5", dim=4, seed=42, arm="matched_param_fullrank",
                freeze_policy="all", augment=False, n_layers=None, use_tanh=True,
                angle_scale=None, lr_head=1e-2, lr_quantum=1e-2, bottleneck=None,
                head_rank=None)
    k0 = exp01._shard_keys(**base)
    assert not {"wd", "dropout", "fpen"} & set(k0)
    k1 = exp01._shard_keys(**base, weight_decay=0.0, input_dropout=0.25, freq_penalty=1e-3)
    assert (k1["wd"], k1["dropout"], k1["fpen"]) == ("0e+00", "0.25", "1e-03")
    k2 = exp01._shard_keys(**base, weight_decay=1e-1)
    assert k2["wd"] == "1e-01"

    replay = _load(os.path.join(HERE, "..", "scripts", "replay.py"), "replay_t")
    rec = {"keys": dict(k1), "metrics": {}, "config": {},
           "history": {"train_loss": [0.5], "val_auc": [0.6]}}
    args = replay.call_args_01(rec)
    assert args["weight_decay"] == 0.0
    assert args["input_dropout"] == 0.25
    assert args["freq_penalty"] == 1e-3
    assert args["train_history"] is True
    assert args["save_predictions"] is False          # a tuning run: no predictions stored
    rec_main = dict(rec, predictions_file="x.npz")
    assert replay.call_args_01(rec_main)["save_predictions"] is True
    args0 = replay.call_args_01({"keys": dict(k0), "metrics": {}, "config": {}, "history": {}})
    assert args0["weight_decay"] is None and args0["input_dropout"] is None
    assert args0["freq_penalty"] is None and args0["train_history"] is False
    assert args0["save_predictions"] is True          # every earlier 01 run stored them


# ------------------------------------------------------------------ 6. smoke
class _Batches:
    def __init__(self, x, y):
        self.x, self.y = x, y

    def __len__(self):
        return 1

    def __iter__(self):
        yield self.x, self.y


@pytest.mark.parametrize("arm,kw", [(a, {}) for a in NEW_ARMS] + [
    ("quantum_vqc", {"input_dropout": 0.25}),
    ("fourier_rff", {"freq_penalty": 1e-2}),
])
def test_two_epochs_through_the_training_loop(arm, kw):
    m = _build(arm, seed=1, **kw)
    g = torch.Generator().manual_seed(0)
    def split(n):
        return _Batches(torch.randn(n, 256, generator=g), torch.tensor([0, 1] * (n // 2)))
    out = train_model(m, split(16), split(8), split(8), num_classes=2, device=torch.device("cpu"),
                      use_features=True, max_epochs=2, patience=5,
                      is_quantum=arm.startswith("quantum"), verbose=False,
                      lr_head=1e-2, lr_quantum=1e-2, weight_decay=1e-3)
    metrics, history, state = out
    assert len(history["train_loss"]) == 2 and np.isfinite(history["train_loss"]).all()
    assert metrics["best_val_auc"] is not None
