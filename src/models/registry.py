"""
Model factory. Every arm is constructed HERE and nowhere else.

The previous codebase produced checkpoints named Classical_Deep_AE,
Classical_Deep_Bottleneck and Classical_Deep_Funnel for what was meant to be
the same arm - three names, three eras, no guarantee they were the same module.
A single factory makes that class of drift impossible.
"""
import math

import torch
import torch.nn as nn

from .backbone import TruncatedResNet18, FEATURE_DIM
from .heads import (IdentityHead, GELUHead, MatchedParamHead,
                    MatchedParamFullRankHead, LowRankHead,
                    DeepFunnelEncoder, init_weights,
                    MatchedBoundedHead, MatchedSineHead,
                    SineElementwiseHead, nocnot_coefficients)
from .classical_fourier import FourierExactHead, FourierRFFHead
from .quantum_vqc import VQCHead, VQCGainHead, VQCUnmixedHead

# The angle scale was previously hardcoded to pi/2. It is a free hyperparameter
# that has never been tuned and it bounds absolute VQC performance, so it now
# lives in config and is swept. Fallback keeps this module importable standalone.
try:
    import config as _cfg
    DEFAULT_ANGLE_SCALE = float(getattr(_cfg, "ANGLE_SCALE", torch.pi / 2.0))
    DEFAULT_UPLOADS = int(getattr(_cfg, "VQC_UPLOADS_REUPLOAD", 2))
    DEFAULT_USE_TANH = bool(getattr(_cfg, "USE_TANH", True))
    DEFAULT_HEAD_RANK = int(getattr(_cfg, "LOW_RANK_DEFAULT", 2))
    DEFAULT_BOTTLENECK = str(getattr(_cfg, "BOTTLENECK_POLICY", "learned"))
except Exception:
    DEFAULT_ANGLE_SCALE = torch.pi / 2.0
    DEFAULT_UPLOADS = 2
    DEFAULT_USE_TANH = True
    DEFAULT_HEAD_RANK = 2
    DEFAULT_BOTTLENECK = "learned"

ARM_NAMES = ["linear", "mlp", "deep_funnel", "matched_param",
             "matched_param_fullrank", "low_rank",
             "fourier_rff", "fourier_exact",
             "quantum_vqc", "quantum_reupload",
             "quantum_rich", "quantum_rich_padded",
             "quantum_basic", "fourier_rff_r2", "quantum_vqc_range1",
             # Amendment 33 (9 December 2026). New names, so no existing shard
             # key changes.
             "matched_bounded", "matched_sine",
             "quantum_vqc_frozen", "quantum_vqc_nocnot",
             # Amendments 46 and 47 (20 December 2026). New names, so no
             # existing shard key changes.
             "quantum_vqc_gain", "sine_elementwise",
             # Amendment 55 (24 December 2026). A new name: no existing key changes.
             "quantum_vqc_unmixed",
             # Amendment 57 A (24 December 2026). A new name: no existing key changes.
             "quantum_vqc_uniform",
             # Amendment 59 (28 December 2026). New names: no existing key changes.
             "quantum_vqc_nocnot_uniform", "quantum_vqc_unmixed_uniform"]

QUANTUM_ARMS = ("quantum_vqc", "quantum_reupload",
                "quantum_rich", "quantum_rich_padded",
                "quantum_basic", "quantum_vqc_range1",
                "quantum_vqc_frozen", "quantum_vqc_nocnot", "quantum_vqc_gain",
                "quantum_vqc_unmixed", "quantum_vqc_uniform",
                "quantum_vqc_nocnot_uniform", "quantum_vqc_unmixed_uniform")
# "pca_scaled": Amendment 39 (13 December 2026); "pca_common": Amendment 45 (17 December
# 2026). New names, so no existing key changes.
BOTTLENECK_POLICIES = ("learned", "pca", "random", "pca_scaled", "pca_common")


class SeededDropout(nn.Module):
    """
    Dropout on the backbone features, with masks drawn from ITS OWN generator.

    Amendment 33, R2 (9 December 2026). Dropout is one of the two regularisers
    every arm may choose. It sits on the 256 features BEFORE the projection, not
    on the d = 4 latent coordinates, where dropping one of four inputs would be
    destructive rather than regularising - and where it would act on the head's
    input differently for different heads. Here it is head-agnostic.

    WHY ITS OWN GENERATOR. The masks must not consume the global random stream.
    If they did, a run with dropout would differ from its default twin in more
    than the masks - any later draw from the global stream would shift. The
    generator is seeded from the run seed, so the masks are reproducible bit for
    bit by re-execution, and the batch order (FeatureBatches, own generator) and
    the initial weights (drawn at construction, before any mask) are identical
    to the default run of the same seed.

    Inactive in evaluation mode, so validation, checkpoint selection and test
    see the full features, as in standard dropout.
    """

    def __init__(self, p: float, seed: int):
        super().__init__()
        if not 0.0 < float(p) < 1.0:
            raise ValueError(f"dropout must lie in (0, 1), got {p}")
        self.p = float(p)
        self.seed = int(seed)
        # Offset so the stream is not the one torch.manual_seed(seed) starts.
        self._g = torch.Generator().manual_seed(self.seed * 1_000_003 + 33)

    def forward(self, h):
        if not self.training:
            return h
        keep = (torch.rand(h.shape, generator=self._g) >= self.p).to(h.device, h.dtype)
        return h * keep / (1.0 - self.p)


class BottleneckModel(nn.Module):
    """
    Shared pipeline:

        x -> backbone -> h (256) -> bottleneck -> z (d)
          -> z_tilde = tanh(z) * angle_scale        [if use_tanh]
          -> head -> r (d)
          -> classifier -> logits (C)

    The tanh rescaling is applied to EVERY arm, not just the quantum one. It
    exists to keep rotation angles inside the injective region of RY, but
    applying it to only one arm would confound the head with the input
    transform - so all arms receive identical inputs.

    NOTE FOR THE MANUSCRIPT: because of this, the arm named "linear" is really
    tanh-then-linear. Describe it as an "identity head" and state the shared
    rescaling once, rather than calling it a linear model.

    ON angle_scale
    --------------
    RY(theta)|0> = cos(theta/2)|0> + sin(theta/2)|1> is injective for
    theta in [-pi, pi], since theta/2 in [-pi/2, pi/2] keeps cos(theta/2) >= 0
    while sin(theta/2) sweeps [-1, 1] monotonically.

    pi/2 (the original choice) is therefore CONSERVATIVE: it uses only half the
    injective range, compressing angular separation between inputs and bounding
    what the quantum arm can resolve. pi is equally injective and doubles that
    separation. Leaving an untuned free parameter at a value that plausibly
    handicaps one arm is exactly what a reviewer calls an unfair comparison, so
    it is swept as a hyperparameter and the sweep is reported.

    ON use_tanh
    -----------
    Setting use_tanh=False feeds raw z to the head. This is an ABLATION FOR
    CLASSICAL ARMS ONLY, to check whether they were handicapped by a bounded
    squashing they do not need. It is mathematically invalid for quantum arms:
    RY is 2*pi-periodic, so an unbounded z maps distinct latents onto identical
    quantum states, destroying injectivity. build_arm() refuses the combination.

    ON bottleneck_policy - THE HEAD-ISOLATION CONTROL
    --------------------------------------------------
    At d=4 with 2 classes the trainable budget of the "frozen backbone"
    experiment is:

        bottleneck Linear(256, 4)   1,028      97%
        head                           24       2%
        classifier Linear(4, 2)        10       1%

    So the experiment meant to isolate the HEAD's function class is dominated by
    a learned projection forty times its size, which can reshape the latent
    space to suit whichever head follows. That is the same absorption effect
    measured at the encoder in Q3, one layer down, and it was never controlled.

        "learned"  trainable Linear(256, d). Default; all prior results.
        "pca"      top-d principal directions of the TRAINING features, frozen.
                   Optimal linear compression in the mean-squared sense, so no
                   "the projection was badly initialised" objection survives.
        "random"   fixed Gaussian projection, frozen. Johnson-Lindenstrauss:
                   approximately distance-preserving, and arm-agnostic by
                   construction.

    Under either frozen policy the head holds 24 of 34 trainable parameters
    (~70%) and is the dominant learner. If the head ordering is the same under
    an optimal projection and a random one, the result is about the heads.

    "pca" requires fit_bottleneck(features) to be called before training; the
    projection cannot be known at construction time.

    "pca_scaled" (Amendment 39, 13 December 2026): the same frozen principal
    directions, each coordinate divided by its standard deviation on the same
    pool, so every input of the squash has spread 1. WHY: the unscaled PCA
    coordinates of ResNet-18 features have standard deviations of 0.1-0.4, so
    (pi/2) tanh(z) uses a small part of the circuit's range, while those of
    DenseNet-121 and ViT-B/16 are 2-6, so most inputs sit at the ends of the
    squash (stage3_checks.py --pca-saturation, 13 December 2026). A learned
    projection can set its own scale; a frozen one cannot. Scaling to spread 1
    separates "the projection is not trained with the head" from "the inputs
    are at an unusable scale". Spread 1 is fixed in advance, not tuned: it puts
    about 7% of Gaussian inputs beyond the saturation level (|z| > 1.83).

    "pca_common" (Amendment 45, 17 December 2026): the same frozen directions,
    all d coordinates divided by ONE number, the root-mean-square of their d
    spreads on the pool. WHY: pca_scaled changes two things against pca - the
    inputs' overall size, and their relative size (the weak 3rd and 4th
    coordinates are enlarged far more than the 1st). pca_common keeps the
    relative sizes of pca and the total input variance (d) of pca_scaled, so
    pca_scaled - pca_common isolates the equalisation and pca_common - pca the
    overall size. Fixed in advance, not tuned.

    AMENDMENT 33 OPTIONS (9 December 2026), all off by default
    ----------------------------------------------------------
    feature_dim     width of the backbone features. Default FEATURE_DIM (256,
                    ResNet-18 after layer3), so every earlier model is built
                    exactly as before. E2 (ViT-B/16) uses 768.
    input_dropout   dropout on the features before the projection, with its own
                    seeded generator (SeededDropout). R2.
    freq_penalty    strength of the frequency-weighted penalty of the sine-cosine
                    head (FourierRFFHead.frequency_penalty). R3. extra_loss()
                    returns it; the training loop adds it to the loss.

    With all three at their defaults no module, parameter, buffer or random draw
    is added, so a default model is the same object, with the same initial
    weights, as before the amendment.
    """

    def __init__(self, head, d, num_classes, freeze_policy="layer3_only",
                 deep_encoder=None, build_backbone=True, angle_scale=None,
                 use_tanh=None, bottleneck_policy=None, bottleneck_seed=42,
                 feature_dim=None, input_dropout=0.0, dropout_seed=42,
                 freq_penalty=0.0):
        super().__init__()
        self.d = d
        self.feature_dim = FEATURE_DIM if feature_dim is None else int(feature_dim)
        self.angle_scale = DEFAULT_ANGLE_SCALE if angle_scale is None else float(angle_scale)
        self.use_tanh = DEFAULT_USE_TANH if use_tanh is None else bool(use_tanh)
        self.bottleneck_policy = (DEFAULT_BOTTLENECK if bottleneck_policy is None
                                  else str(bottleneck_policy))
        if self.bottleneck_policy not in BOTTLENECK_POLICIES:
            raise ValueError(f"unknown bottleneck_policy "
                             f"'{self.bottleneck_policy}'; expected one of "
                             f"{BOTTLENECK_POLICIES}")

        self.backbone = TruncatedResNet18(freeze_policy) if build_backbone else None

        if deep_encoder is not None:
            if self.bottleneck_policy != "learned":
                raise ValueError(
                    "deep_funnel replaces the bottleneck, so it is incompatible "
                    f"with bottleneck_policy='{self.bottleneck_policy}'.")
            self.bottleneck = deep_encoder          # 256 -> 64 -> 16 -> d
        else:
            self.bottleneck = nn.Linear(self.feature_dim, d)
            self.bottleneck.apply(init_weights)

        self.pca_variance_retained = None
        self.pca_scale = None
        self._configure_bottleneck(bottleneck_seed)

        self.head = head
        self.classifier = nn.Linear(head.out_dim, num_classes)
        self.classifier.apply(init_weights)

        # Amendment 33. Created only when set, AFTER every weight is drawn, and
        # with no global random draw, so a default model is unchanged.
        self.input_dropout = (SeededDropout(input_dropout, dropout_seed)
                              if input_dropout else None)
        self.freq_penalty = float(freq_penalty or 0.0)
        if self.freq_penalty and not hasattr(head, "frequency_penalty"):
            raise ValueError("freq_penalty applies to the sine-cosine head only "
                             f"(got {type(head).__name__})")

    # ---------------------------------------------------------------- bottleneck
    def _configure_bottleneck(self, seed):
        if self.bottleneck_policy == "learned":
            return

        if self.bottleneck_policy == "random":
            # Johnson-Lindenstrauss: entries ~ N(0, 1/FEATURE_DIM) keeps the
            # output scale comparable to the input scale, and pairwise distances
            # are preserved in expectation.
            g = torch.Generator().manual_seed(int(seed))
            with torch.no_grad():
                W = (torch.randn(self.d, self.feature_dim, generator=g)
                     / math.sqrt(self.feature_dim))
                self.bottleneck.weight.copy_(W)
                self.bottleneck.bias.zero_()

        # "pca" leaves the init in place until fit_bottleneck() is called;
        # either way the parameters are frozen now so no optimizer group forms.
        for p in self.bottleneck.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def fit_bottleneck(self, features):
        """
        Fill the frozen bottleneck with the top-d principal directions of
        `features` [N, feature_dim]. Call BEFORE training, with TRAINING features only -
        fitting on validation or test would leak.

        z = W (h - mu) with W the top-d right singular vectors, so the map is the
        mean-squared-optimal linear compression to d dimensions. Implemented as a
        Linear with bias = -W mu, which is exactly the centred projection.
        """
        if self.bottleneck_policy not in ("pca", "pca_scaled", "pca_common"):
            raise RuntimeError(
                f"fit_bottleneck() is only valid for bottleneck_policy='pca', "
                f"'pca_scaled' or 'pca_common', not '{self.bottleneck_policy}'")

        dev = self.bottleneck.weight.device
        X = features.detach().to(dev, torch.float32)
        if X.shape[0] < self.d:
            raise ValueError(
                f"PCA needs at least d={self.d} samples, got {X.shape[0]}")

        mu = X.mean(dim=0)
        _, S, Vh = torch.linalg.svd(X - mu, full_matrices=False)
        W = Vh[:self.d]                              # [d, 256], orthonormal rows

        if self.bottleneck_policy == "pca_scaled":
            # Amendment 39: unit spread per coordinate on the same pool.
            s = ((X - mu) @ W.T).std(dim=0, unbiased=False)
            if not bool((s > 0).all()):
                raise ValueError("a principal coordinate has zero spread on the pool")
            W = W / s[:, None]
            self.pca_scale = [float(v) for v in s]
        elif self.bottleneck_policy == "pca_common":
            # Amendment 45: one common divisor, the root-mean-square spread.
            s = ((X - mu) @ W.T).std(dim=0, unbiased=False)
            c = torch.sqrt((s ** 2).mean())
            if not bool(c > 0):
                raise ValueError("the principal coordinates have zero spread on the pool")
            W = W / c
            self.pca_scale = [float(c)] * self.d
        self.bottleneck.weight.copy_(W)
        self.bottleneck.bias.copy_(-(W @ mu))

        total = float((S ** 2).sum())
        self.pca_variance_retained = (float((S[:self.d] ** 2).sum() / total)
                                      if total > 0 else None)
        return self.pca_variance_retained

    # ---------------------------------------------------------------- forward
    def latent(self, h):
        """h (256) -> z_tilde (d). Used by the latent-probe experiment."""
        z = self.bottleneck(h)
        return torch.tanh(z) * self.angle_scale if self.use_tanh else z

    def forward_from_features(self, h, return_latent=False):
        """Entry point for Experiment 1, which trains on cached frozen features."""
        if self.input_dropout is not None:
            h = self.input_dropout(h)          # identity in evaluation mode
        z_t = self.latent(h)
        logits = self.classifier(self.head(z_t))
        return (logits, z_t) if return_latent else logits

    def forward(self, x, return_latent=False):
        if self.backbone is None:
            raise RuntimeError("model built without a backbone; use forward_from_features")
        return self.forward_from_features(self.backbone(x), return_latent)

    def extra_loss(self):
        """
        Amendment 33, R3: the regulariser added to the training loss, or None.
        None for every model without a frequency penalty, so the loss of every
        earlier run is the cross-entropy alone, exactly as before.
        """
        if not self.freq_penalty:
            return None
        return self.freq_penalty * self.head.frequency_penalty()

    def set_bn_eval(self):
        if self.backbone is not None:
            self.backbone.set_bn_eval()

    # ---------------------------------------------------------------- optimiser
    def param_groups(self, lr_backbone, lr_head, lr_quantum, weight_decay):
        """
        Differential learning rates.

        weight_decay is passed identically to every group, including the quantum
        parameters. The previous codebase gave classical heads 1e-4 and quantum
        0.0, then concluded the quantum arm generalises better - that asymmetry
        is exactly the confound this signature removes. (Weight decay on rotation
        angles is not neutral: it biases them toward zero. The pilot therefore
        runs both wd=0 and wd=1e-4 across ALL arms as a sensitivity check.)

        A frozen bottleneck simply contributes no parameters here, because
        requires_grad is False.
        """
        quantum, backbone, head = [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if "q_layer" in name or name.endswith("input_gain"):
                # input_gain: Amendment 46's gains train with the circuit's rate
                # (record of 18 December 2026, F6). No other arm has the name.
                quantum.append(p)
            elif name.startswith("backbone"):
                backbone.append(p)
            else:
                head.append(p)

        groups = []
        if backbone:
            groups.append({"params": backbone, "lr": lr_backbone, "weight_decay": weight_decay})
        if head:
            groups.append({"params": head, "lr": lr_head, "weight_decay": weight_decay})
        if quantum:
            groups.append({"params": quantum, "lr": lr_quantum, "weight_decay": weight_decay})
        return groups

    def trainable_state_dict(self):
        """
        Checkpoint only what actually changed. Saving full state dicts across
        thousands of runs would be tens of GB of identical frozen ImageNet
        weights.

        A frozen bottleneck is included anyway when it is not "learned": the
        projection is part of the experimental condition and a checkpoint that
        omitted it could not be reloaded faithfully.
        """
        trainable = {n for n, p in self.named_parameters() if p.requires_grad}
        keep_bottleneck = self.bottleneck_policy != "learned"
        # Amendment 33, E4: a frozen circuit's angles are part of the condition,
        # like a frozen projection, so they are kept too.
        keep_circuit = bool(getattr(self.head, "frozen", False))
        return {k: v for k, v in self.state_dict().items()
                if k in trainable
                or "omega" in k                      # RFF frequencies are buffers
                or (keep_bottleneck and k.startswith("bottleneck"))
                or (keep_circuit and "q_layer" in k)}

    def capacity_report(self):
        """Trainable parameters by component. Goes in the manuscript's table."""
        out = {}
        for part in ("backbone", "bottleneck", "head", "classifier"):
            mod = getattr(self, part, None)
            out[part] = (0 if mod is None else
                         sum(p.numel() for p in mod.parameters() if p.requires_grad))
        total = sum(out.values())
        out["total"] = total
        out["head_share"] = (out["head"] / total) if total else 0.0
        out["bottleneck_policy"] = self.bottleneck_policy
        return out


def build_arm(arm, d, num_classes, n_layers=2, seed=42,
              freeze_policy="layer3_only", build_backbone=True,
              device_name="default.qubit", diff_method="backprop",
              angle_scale=None, n_uploads=None, use_tanh=None,
              head_rank=None, bottleneck_policy=None, bottleneck_seed=None,
              allow_unbounded_angles=False, feature_dim=None,
              input_dropout=0.0, freq_penalty=0.0):
    """
    allow_unbounded_angles (Amendment 31, 9 November 2026): let a circuit arm
    take raw z as rotation angles, without the squash. Off by default, so every
    earlier run is built exactly as before.

    Why it exists. The squash was applied to every head so that all arms see
    the same input, and Amendment 28 found that it costs the matched head AUC.
    The fair question then runs both ways: does the circuit do better or worse
    without it? Freinberger and Moser found that omitting a scaled tanh
    IMPROVED angle-encoded circuits. Without the bound the encoding is periodic,
    so latents 2*pi apart give the same state; the learned projection can still
    place the data inside one period. Whether that helps or hurts the circuit
    is an empirical question, and refusing to run it would leave the squash
    check one-sided.

    Amendment 33 (9 December 2026) adds four arms and three options; see the
    arms below and BottleneckModel. feature_dim, input_dropout and freq_penalty
    default to the earlier behaviour exactly. The dropout masks are seeded from
    `seed`.
    """
    if arm not in ARM_NAMES:
        raise ValueError(f"unknown arm '{arm}'; expected one of {ARM_NAMES}")

    # Checked BEFORE constructing anything: building a VQC only to reject it
    # wastes a device allocation, and the error should name the real problem.
    if use_tanh is False and arm in QUANTUM_ARMS and not allow_unbounded_angles:
        raise ValueError(
            f"use_tanh=False is invalid for '{arm}': RY encoding is 2*pi-periodic, "
            "so unbounded z collapses distinct latents onto identical quantum "
            "states. The no-tanh ablation is for classical arms only, unless "
            "allow_unbounded_angles=True (Amendment 31).")

    deep_encoder = None

    if arm == "linear":
        head = IdentityHead(d)
    elif arm == "mlp":
        head = GELUHead(d)
    elif arm == "matched_param":
        head = MatchedParamHead(d, n_layers=n_layers)
    elif arm == "matched_param_fullrank":
        head = MatchedParamFullRankHead(d, n_layers=n_layers)
    elif arm == "low_rank":
        # rank=2 gives 2*d*2 + 2*d = 6d = 3*L*d parameters at L=2, for ANY d.
        # Other ranks form the capacity axis; see LowRankHead's docstring.
        r = DEFAULT_HEAD_RANK if head_rank is None else int(head_rank)
        head = LowRankHead(d, rank=r, n_layers=n_layers)
    elif arm == "deep_funnel":
        head = IdentityHead(d)
        deep_encoder = DeepFunnelEncoder(FEATURE_DIM if feature_dim is None
                                         else int(feature_dim), d)
    elif arm == "matched_bounded":
        # Amendment 33, R4: the matched head with tanh on its output, so its
        # outputs are bounded like the circuit's <X_i>. Same 24 parameters,
        # same construction and initial weights (a subclass).
        head = MatchedBoundedHead(d, n_layers=n_layers)
    elif arm == "matched_sine":
        # Amendment 33, R5: the matched head with a sine in place of GELU.
        # Same 24 parameters, same construction and initial weights.
        head = MatchedSineHead(d, n_layers=n_layers)
    elif arm == "fourier_rff":
        head = FourierRFFHead(d, seed=seed)
    elif arm == "fourier_rff_r2":
        # Direct fit over the RE-UPLOADING circuit's function class, {-2..2}^d.
        # The control for quantum_reupload that fourier_rff is for quantum_vqc.
        # New arm name, so no existing shard key changes.
        head = FourierRFFHead(d, seed=seed, max_freq=2)
    elif arm == "fourier_exact":
        head = FourierExactHead(d)
    elif arm == "quantum_vqc":
        # R=1: spectrum {-1,0,1}^d, 3^d basis functions
        head = VQCHead(d, n_layers=n_layers, n_uploads=1,
                       device_name=device_name, diff_method=diff_method)
    elif arm == "quantum_rich":
        # SAME circuit and SAME 24 parameters as quantum_vqc. The only change is
        # that all 2-local <X_i X_j> terms are measured as well, so 10 numbers
        # are read out of the state instead of 4. Does not escape dequantization
        # - those terms live in the same 3^d span - but it reaches more of it.
        head = VQCHead(d, n_layers=n_layers, n_uploads=1,
                       device_name=device_name, diff_method=diff_method,
                       readout="pairs")
    elif arm == "quantum_rich_padded":
        # The control for quantum_rich. Identical width, so an identical shared
        # classifier, but the extra columns are repeats of the SAME d
        # expectations and carry no new information. rich - padded isolates
        # measurement richness from classifier capacity.
        head = VQCHead(d, n_layers=n_layers, n_uploads=1,
                       device_name=device_name, diff_method=diff_method,
                       readout="padded")
    elif arm == "quantum_basic":
        # SAME encoding, SAME parameter budget, DIFFERENT variational structure.
        # BasicEntanglerLayers uses one rotation per wire per layer against
        # StronglyEntanglingLayers' three, so it runs 3*n_layers layers to hold
        # 3*n_layers*d parameters - exact parity at every d.
        #
        # This is a NEW arm name rather than a flag on quantum_vqc, so every
        # existing shard key is untouched and ~11,000 prior results stay
        # addressable.
        head = VQCHead(d, n_layers=n_layers, n_uploads=1,
                       device_name=device_name, diff_method=diff_method,
                       ansatz="basic")
    elif arm == "quantum_vqc_range1":
        # Amendment 26. The single-encoding circuit with CNOT range 1 in EVERY
        # entangling layer - the pattern quantum_reupload gets from PennyLane's
        # per-call defaults. vqc_range1 - vqc isolates the entangling range;
        # reupload - vqc_range1 isolates re-uploading. Same 24 parameters, same
        # 3^d spectrum. New arm name, so no existing shard key changes.
        head = VQCHead(d, n_layers=n_layers, n_uploads=1,
                       device_name=device_name, diff_method=diff_method,
                       ranges=(1,) * n_layers)
    elif arm == "quantum_vqc_frozen":
        # Amendment 33, E4. The single-encoding circuit, built exactly as
        # quantum_vqc (same draw of its 24 angles, theta ~ 0.1 N(0, I), from the
        # run seed), then frozen: only the projection and classifier train. This
        # is the freezing of Chen et al. (arXiv:2611.10801), who held the circuit
        # at the same initial draw. VQC - frozen asks whether training the
        # angles matters at all.
        head = VQCHead(d, n_layers=n_layers, n_uploads=1,
                       device_name=device_name, diff_method=diff_method)
        for p in head.q_layer.parameters():
            p.requires_grad = False
        head.frozen = True
    elif arm == "quantum_vqc_nocnot":
        # Amendment 33, E3. The single-encoding circuit with every CNOT
        # removed: same encoding, same Rot gates, same 24 parameters and
        # initialisation. Each output then depends on its own input only.
        head = VQCHead(d, n_layers=n_layers, n_uploads=1,
                       device_name=device_name, diff_method=diff_method,
                       entangle=False)
    elif arm == "quantum_vqc_gain":
        # Amendment 46, part 3. quantum_vqc with four trainable input gains,
        # created after the circuit's draw, starting at 1 (see VQCGainHead).
        head = VQCGainHead(d, n_layers=n_layers, n_uploads=1,
                           device_name=device_name, diff_method=diff_method)
    elif arm == "quantum_vqc_unmixed":
        # Amendment 55 B. quantum_vqc's gates, CNOTs, angles and draw; only the
        # measured X-strings differ, so output i starts as sin x_i.
        head = VQCUnmixedHead(d, n_layers=n_layers, n_uploads=1,
                              device_name=device_name, diff_method=diff_method)
    elif arm == "quantum_vqc_uniform":
        # Amendment 57 A. quantum_vqc in everything but where its 24 angles start: uniform on [0, 2 pi),
        # PennyLane's default, instead of N(0, 0.1^2). Same seed, same projection and classifier start.
        head = VQCHead(d, n_layers=n_layers, n_uploads=1,
                       device_name=device_name, diff_method=diff_method,
                       uniform_start=True)
    elif arm == "quantum_vqc_nocnot_uniform":
        # Amendment 59. quantum_vqc_nocnot in everything but its starting angles, uniform on [0, 2 pi) as in
        # quantum_vqc_uniform. WHY: Amendment 57 gave a random start to the VQC only, so its no-CNOT contrast
        # compared a random start with a near-zero one. The two circuits must be able to start alike: from the same
        # seed this arm gets the same 24 angles as quantum_vqc_uniform, and only the CNOTs differ.
        head = VQCHead(d, n_layers=n_layers, n_uploads=1,
                       device_name=device_name, diff_method=diff_method,
                       entangle=False, uniform_start=True)
    elif arm == "quantum_vqc_unmixed_uniform":
        # Amendment 59. quantum_vqc_unmixed from the same random angles. WHY: its X-strings were chosen to undo the
        # CNOTs at ZERO angles, so what it showed was shown for a start next to that point only.
        head = VQCUnmixedHead(d, n_layers=n_layers, n_uploads=1,
                              device_name=device_name, diff_method=diff_method,
                              uniform_start=True)
    elif arm == "sine_elementwise":
        # Amendment 47, part 2. The no-CNOT circuit is drawn exactly as
        # quantum_vqc_nocnot draws it (the same random draws, so the bottleneck
        # and classifier initialise identically), converted to its closed form,
        # and discarded: at initialisation this head computes the same function.
        _circuit = VQCHead(d, n_layers=n_layers, n_uploads=1,
                           device_name=device_name, diff_method=diff_method,
                           entangle=False)
        a0, b0 = nocnot_coefficients(_circuit.q_layer.weights)
        del _circuit
        head = SineElementwiseHead(d, a0, b0)
    elif arm == "quantum_reupload":
        # R=2 by default: spectrum {-2..2}^d, 5^d basis functions, SAME parameter
        # count as quantum_vqc. Isolates spectral richness from quantum-ness.
        R = DEFAULT_UPLOADS if n_uploads is None else int(n_uploads)
        head = VQCHead(d, n_layers=n_layers, n_uploads=R,
                       device_name=device_name, diff_method=diff_method)

    return BottleneckModel(head, d, num_classes,
                           freeze_policy=freeze_policy,
                           deep_encoder=deep_encoder,
                           build_backbone=build_backbone,
                           angle_scale=angle_scale,
                           use_tanh=use_tanh,
                           bottleneck_policy=bottleneck_policy,
                           bottleneck_seed=seed if bottleneck_seed is None
                           else bottleneck_seed,
                           feature_dim=feature_dim,
                           input_dropout=input_dropout,
                           dropout_seed=seed,
                           freq_penalty=freq_penalty)


def count_head_params(model):
    """Reported in the manuscript's parity table."""
    return {
        "head": sum(p.numel() for p in model.head.parameters() if p.requires_grad),
        "bottleneck": sum(p.numel() for p in model.bottleneck.parameters() if p.requires_grad),
        "classifier": sum(p.numel() for p in model.classifier.parameters() if p.requires_grad),
    }


def count_head_params_total(model):
    """
    Amendment 33: head parameters whether or not they train. Equals
    count_head_params(model)["head"] for every arm except the frozen circuit,
    whose 24 angles are fixed (24 here, 0 there). The parity gate uses this.
    """
    return sum(p.numel() for p in model.head.parameters())
