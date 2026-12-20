"""
EXPERIMENT 1 - HEAD COMPARISON, FROZEN AND ADAPTIVE ENCODER.

(The filename says "frozen ablation" for historical reasons; the script runs
both encoder regimes. --freeze-policies selects which.)

WHAT IT ISOLATES
----------------
With freeze_policy="all" the entire ResNet is immobilised, so every arm sees
identical, static ImageNet features. Whatever separates the arms is a property
of the head's function class alone - no confound from the backbone adapting
differently to different gradients.

With freeze_policy="layer3_only" the encoder can adapt, which is the end-to-end
setting. Running both from ONE script guarantees the two regimes cannot drift
apart, which is what happened when they lived in separate files.

THE BOTTLENECK IS ALSO A LEARNER - AND THAT NEEDED CONTROLLING
---------------------------------------------------------------
Freezing the backbone is not the same as isolating the head. At d=4 with 2
classes the trainable budget of the "frozen" experiment is:

    bottleneck Linear(256, 4)   1,028      97%
    head                           24       2%
    classifier Linear(4, 2)        10       1%

The head is the smallest thing in the model by a factor of forty, and a
1,028-parameter learned projection can reshape the latent space to suit whatever
head follows - the same absorption effect measured at the encoder in Q3, one
layer down.

--bottleneck {learned,pca,random} closes that gap:

    learned   trainable projection. Default; every result before this flag.
    pca       top-d principal directions of the TRAINING features, frozen.
              Optimal linear compression, so "the projection was badly
              initialised" is not available as an objection.
    random    fixed Gaussian projection, frozen (Johnson-Lindenstrauss).
              Approximately distance-preserving and arm-agnostic.

Under either frozen policy the head holds 24 of 34 trainable parameters (~70%)
and is the dominant learner. Agreement between pca and random is what makes the
head ordering a property of the heads rather than of one particular projection.

pca requires the training features, so it is supported only on the cached
(frozen-backbone) path.

GRADIENT FLOW IS RECORDED PER RUN
----------------------------------
train_model returns per-module gradient norms. Two claims that were previously
asserted are now measured:

    freeze_policy="all"          grad_norm_backbone must be null
    freeze_policy="layer3_only"  grad_norm_backbone must be non-zero FOR EVERY
                                 ARM, including the quantum ones

--summary-only prints both as a table.

PER-SAMPLE PREDICTIONS
----------------------
Every run writes its test-set probabilities through shards.save_predictions(),
which derives the filename from the SAME keys that name the shard. 04 reads them
back through shards.load_predictions() using the keys stored in the shard, so
writer and reader cannot disagree.

They previously did disagree: 01 wrote one naming convention, 03 another, and 04
expected 03's - so 04 never found 01's files, silently fell back to seed-level
resampling, and printed results that looked fine. That fallback is exactly the
analysis the pre-registration forbids.

OPTIONAL AXES
-------------
--n-layers    circuit depth L (depth sweep: manifold dimension 3*L*d)
--head-rank   rank of the low_rank head (capacity axis; rank=2 == VQC params)
--bottleneck  learned | pca | random
--no-tanh     feed raw z to the head; CLASSICAL ARMS ONLY (see registry.py)
--unbounded-angles  with --no-tanh, also run circuit arms on raw z (Amendment 31);
                    the key is the usual notanh=1, so nothing earlier changes
--angle-scale the tanh scale; swept because it was never tuned
--lr-head     LR for non-quantum trainable parameters
--lr-quantum  LR for the VQC rotation angles

Amendment 33 (9 December 2026), each keyed only when set:
--weight-decay    Adam's coupled L2, as in the study (default config 1e-4); key wd
--input-dropout   dropout on the backbone features, seeded masks; key dropout
--freq-penalty    frequency-weighted penalty of the sine-cosine head; key fpen
--train-history   also save the per-epoch train_loss and train_auc (a record
                  field, not a key: it changes nothing about training)

Stage 3 (Amendments 33, 35, 36, 37; 12 December 2026), each keyed only when set:
--backbone        resnet18_l3 | densenet121 | vit_b16; key bb
--imgsize         28 | 224 (224: the native MedMNIST+ images); key img
                  With either set, features come from a feature bank
                  (src/feature_bank.py): each image passed once through the
                  frozen backbone, each run taking the rows of its own subset in
                  the order the per-seed cache would hold them. Frozen backbone,
                  no augmentation, cached path only. The bank must exist; a run
                  never builds one. With neither set, nothing changes.

An axis enters the shard key when it is EXPLICITLY SET, not when it differs from
the current config value. Keying against a mutable constant was a latent bug: the
moment config.LR_HEAD changed to a tuned value, every old shard trained at the
old default (which carries no lr key) would have become a valid cache hit for the
new default and been silently reused as if it were tuned.

--experiment writes to a different shard namespace. 09_lr_selection.py uses it so
hyperparameter search never mixes with the results it informs; the confirmatory
sweep should use its own namespace too.

USAGE
    python src/01_frozen_backbone_ablation.py --summary-only
    python src/01_frozen_backbone_ablation.py --datasets breastmnist --dims 4 --seeds 42
    python src/01_frozen_backbone_ablation.py --n-layers 4 --arms quantum_vqc
    python src/01_frozen_backbone_ablation.py --bottleneck pca \
        --arms quantum_vqc matched_param_fullrank --experiment 01_bnpca
    python src/01_frozen_backbone_ablation.py --confirmatory --use-tuned-lr \
        --experiment 01_frozen_tuned
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config                                                    # noqa: E402
import shards                                                    # noqa: E402
from data.medmnist_loader import get_loaders, num_classes_of     # noqa: E402
from models.backbone import TruncatedResNet18                    # noqa: E402
from models.registry import build_arm, QUANTUM_ARMS              # noqa: E402
from train.loop import train_model                               # noqa: E402
from train.metrics import compute_metrics                        # noqa: E402

EXPERIMENT = "01_frozen"

# Verified values (there is no 'frozen'):
#   'all'         -> backbone fully frozen, 1,038 trainable params
#   'layer3_only' -> 2,100,750 trainable params
FROZEN = "all"
ADAPTIVE = "layer3_only"

# The diagnostic contrast: capacity floor, function-class control, treatment.
DIAGNOSTIC_ARMS = ["linear", "fourier_rff", "quantum_vqc"]

LR_SELECTION_FILE = os.path.join(config.ARTIFACT_ROOT, "lr_selection.json")


# ------------------------------------------------------------------ features
class FeatureBatches:
    """Mirrors the GPUBatches interface, but yields cached 256-d vectors."""

    def __init__(self, feats, labels, batch_size, shuffle, seed):
        self.feats, self.labels = feats, labels
        self.batch_size, self.shuffle, self._seed = batch_size, shuffle, seed
        self.epoch = 0

    def __len__(self):
        return (len(self.labels) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        g = torch.Generator().manual_seed(self._seed * 100_003 + self.epoch)
        n = len(self.labels)
        order = (torch.randperm(n, generator=g).to(self.feats.device)
                 if self.shuffle else torch.arange(n, device=self.feats.device))
        for i in range(0, n, self.batch_size):
            sel = order[i:i + self.batch_size]
            yield self.feats[sel], self.labels[sel]
        self.epoch += 1


@torch.no_grad()
def _extract(backbone, loader):
    feats, labels = [], []
    for x, y in loader:
        feats.append(backbone(x))
        labels.append(y)
    return torch.cat(feats), torch.cat(labels)


def get_cached_features(dataset, regime, seed, force=False):
    """Run the frozen backbone once; reuse for every arm and dimension."""
    tag = f"{dataset}__r{regime}__s{seed}.pt"
    path = os.path.join(config.FEATURE_CACHE, tag)

    if os.path.exists(path) and not force:
        blob = torch.load(path, map_location=config.DEVICE, weights_only=True)
    else:
        full = (regime == "full")
        train, val, test, meta = get_loaders(
            dataset,
            n_per_class=None if full else int(regime),
            seed=seed,
            augment=config.AUGMENT_FROZEN,      # must be False for caching
            full_data=full)
        backbone = TruncatedResNet18(freeze_policy=FROZEN).to(config.DEVICE)
        backbone.eval()
        blob = {"meta": meta}
        for name, ld in (("train", train), ("val", val), ("test", test)):
            f, y = _extract(backbone, ld)
            blob[f"{name}_x"], blob[f"{name}_y"] = f.cpu(), y.cpu()
        torch.save(blob, path)
        del backbone
        torch.cuda.empty_cache()

    dev = config.DEVICE
    loaders = {}
    for name, shuffle in (("train", True), ("val", False), ("test", False)):
        loaders[name] = FeatureBatches(
            blob[f"{name}_x"].to(dev), blob[f"{name}_y"].to(dev),
            config.BATCH_SIZE, shuffle, seed)
    return loaders, blob["meta"]


def stage3_setting(backbone, imgsize):
    """True when a run uses a stage-3 feature bank instead of the per-seed cache."""
    return backbone is not None or imgsize is not None


def get_features(dataset, regime, seed, backbone=None, imgsize=None):
    """
    get_cached_features for the study's setting (unchanged, the same call);
    for a stage-3 setting the same loaders built from the feature bank.
    """
    if not stage3_setting(backbone, imgsize):
        return get_cached_features(dataset, regime, seed)
    import feature_bank
    blob = feature_bank.gather(dataset, regime, seed, backbone, imgsize)
    dev = config.DEVICE
    loaders = {}
    for name, shuffle in (("train", True), ("val", False), ("test", False)):
        loaders[name] = FeatureBatches(
            blob[f"{name}_x"].to(dev), blob[f"{name}_y"].to(dev),
            config.BATCH_SIZE, shuffle, seed)
    return loaders, blob["meta"]


def feature_dim_of(backbone):
    """None for the study's backbone (build_arm's default, 256), else its width."""
    return None if backbone is None else config.FEATURE_DIMS[backbone]


# ------------------------------------------------------------------ pca pool
# Seed for the unlabelled feature pool. FIXED, so the projection is one
# preprocessing step estimated once per dataset rather than a per-run quantity.
POOL_SEED = 0


def get_pool_features(dataset, force=False, backbone=None, imgsize=None):
    """
    Features of the FULL training split, for fitting an unsupervised projection.

    WHY NOT THE n-SHOT SUBSET. Fitting PCA on the training subset means that at
    n=5 the projection is estimated from 10 images for 4 components. Measured
    variance retained on PneumoniaMNIST:

        n=5    10 samples   0.8281      <- inflated: 4 components, 10 points
        n=20   40 samples   0.6065
        n=100  200 samples  0.6020      <- the honest value

    The 0.83 is an artifact of fitting four directions to ten points, so the
    n=5 frozen-bottleneck condition would confound "frozen projection" with
    "projection estimated from almost nothing" - and n=5 is exactly where the
    effect under test lives.

    NO LABELS ARE USED. Only the feature matrix is read, so this is unsupervised
    preprocessing, not leakage. It also matches practice: unlabelled medical
    images are cheap and labels are expensive, so an institution deploying this
    would fit its projection on everything it has and spend its annotation
    budget elsewhere.

    Cached once per dataset at POOL_SEED, so every arm, seed and regime shares
    bit-identical projections.
    """
    if stage3_setting(backbone, imgsize):
        # Stage 3: the same pool (full training split, PathMNIST capped, POOL_SEED)
        # from the feature bank of this setting.
        loaders, _ = get_features(dataset, "full", POOL_SEED, backbone, imgsize)
        return loaders["train"].feats
    loaders, _ = get_cached_features(dataset, "full", POOL_SEED, force=force)
    return loaders["train"].feats


# ------------------------------------------------------------------ pca+svm
def run_pca_svm(blob_loaders, num_classes, dim, seed):
    """Non-neural reference. Same cached features, so essentially free."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    tr, te = blob_loaders["train"], blob_loaders["test"]
    Xtr, ytr = tr.feats.cpu().numpy(), tr.labels.cpu().numpy()
    Xte, yte = te.feats.cpu().numpy(), te.labels.cpu().numpy()
    if len(np.unique(ytr)) < 2:
        return None, None, None

    sc = StandardScaler().fit(Xtr)
    n_comp = min(dim, Xtr.shape[0], Xtr.shape[1])
    pca = PCA(n_components=n_comp, random_state=seed).fit(sc.transform(Xtr))
    svm = SVC(kernel="rbf", class_weight="balanced", probability=True,
              random_state=seed).fit(pca.transform(sc.transform(Xtr)), ytr)
    P = svm.predict_proba(pca.transform(sc.transform(Xte)))

    m = compute_metrics(yte, P.argmax(1), P, num_classes)
    m["variance_retained"] = float(pca.explained_variance_ratio_.sum())
    m["n_components"] = int(n_comp)
    return m, P, yte


# ------------------------------------------------------------------ keys
def _shard_keys(dataset, regime, dim, seed, arm, freeze_policy, augment,
                n_layers, use_tanh, angle_scale, lr_head, lr_quantum,
                bottleneck, head_rank, tanh_explicit=False,
                weight_decay=None, input_dropout=None, freq_penalty=None,
                backbone=None, imgsize=None):
    """
    Optional axes enter the key when EXPLICITLY SET (not None / not default
    behaviour), so shards produced before those axes existed remain addressable,
    and no later change to a config constant can turn an old shard into a false
    cache hit for a new setting.

    lr_quantum is keyed only for quantum arms - classical arms have no quantum
    parameter group, so keying it there would fabricate distinct names for runs
    that are byte-identical. head_rank likewise only for the low_rank arm.
    """
    keys = dict(dataset=dataset, regime=regime, dim=dim, seed=seed, arm=arm,
                fp=freeze_policy, aug=int(augment))
    # EXPLICITLY SET, not "different from the config default" - the same rule
    # the lr keys follow, and for the same reason. Keying against a mutable
    # constant means that if config.VQC_LAYERS ever changed, every old L=2 shard
    # (which carries no L key) would become a valid cache hit for the new
    # default and be silently reused as if it had been trained at it.
    #
    # It also makes the depth sweep analysable: with the old rule, --n-layers 2
    # wrote no key while --n-layers 1 and 4 did, so the baseline landed in a
    # different cell from the arms it was meant to anchor and
    # `--compare-key L` could never see all three.
    if n_layers is not None:
        keys["L"] = n_layers
    # Same "explicitly set" rule as L and the learning rates. --no-tanh alone
    # keys only the ablation side, so the with-tanh baseline carried no key,
    # landed in a different cell, and --compare-key notanh could never see both
    # sides of its own contrast. --with-tanh makes the baseline declare itself.
    #
    # Runs that passed neither flag are untouched, so ~9,000 existing shards
    # stay addressable.
    if tanh_explicit:
        keys["notanh"] = int(not use_tanh)
    elif not use_tanh:
        keys["notanh"] = 1
    if angle_scale is not None:
        keys["as"] = f"{float(angle_scale):.4f}"
    if lr_head is not None:
        keys["lrh"] = f"{float(lr_head):.0e}"
    if lr_quantum is not None and arm in QUANTUM_ARMS:
        keys["lrq"] = f"{float(lr_quantum):.0e}"
    if bottleneck is not None and bottleneck != "learned":
        keys["bn"] = bottleneck
    if head_rank is not None and arm == "low_rank":
        keys["rank"] = head_rank
    # Amendment 33: the regularisation axes, keyed when explicitly set, by the
    # same rule. wd uses the format 10_capacity_sweep already used for it.
    if weight_decay is not None:
        keys["wd"] = f"{float(weight_decay):.0e}"
    if input_dropout is not None:
        keys["dropout"] = f"{float(input_dropout):.2f}"
    if freq_penalty is not None:
        keys["fpen"] = f"{float(freq_penalty):.0e}"
    # Stage 3: the setting, keyed when set (bb = backbone, img = image size).
    if backbone is not None:
        keys["bb"] = str(backbone)
    if imgsize is not None:
        keys["img"] = int(imgsize)
    return keys


# ------------------------------------------------------------------ cell
def run_cell(dataset, regime, dim, seed, arm, freeze_policy=FROZEN,
             augment=False, force=False, n_layers=None, use_tanh=True,
             angle_scale=None, save_predictions=True,
             lr_head=None, lr_quantum=None, experiment=EXPERIMENT,
             bottleneck=None, head_rank=None, tanh_explicit=False,
             allow_unbounded_angles=False, weight_decay=None,
             input_dropout=None, freq_penalty=None, train_history=False,
             backbone=None, imgsize=None):
    """
    freeze_policy=FROZEN   -> cached features, no backbone constructed at all
    freeze_policy=ADAPTIVE -> full end-to-end training through layer3

    augment defaults to False on BOTH sides. Feature caching requires
    deterministic features, so the frozen arm cannot augment; if the adaptive arm
    did, freezing and augmentation would vary together and the encoder-adaptation
    result would be uninterpretable.
    """
    keys = _shard_keys(dataset, regime, dim, seed, arm, freeze_policy, augment,
                       n_layers, use_tanh, angle_scale, lr_head, lr_quantum,
                       bottleneck, head_rank, tanh_explicit,
                       weight_decay, input_dropout, freq_penalty,
                       backbone, imgsize)
    if not force and shards.exists(experiment, **keys):
        return None
    s3 = stage3_setting(backbone, imgsize)
    if s3:
        if backbone is not None and backbone not in config.BACKBONES:
            raise ValueError(f"unknown backbone {backbone!r}")
        if imgsize is not None and int(imgsize) not in config.IMAGE_SIZES:
            raise ValueError(f"unknown image size {imgsize}")
        if freeze_policy != FROZEN or augment:
            raise ValueError("stage-3 settings use the frozen backbone without augmentation "
                             "(features come from a feature bank)")
    # Passed to build_arm only for a stage-3 setting, so every earlier call is
    # the same call as before.
    fd = {"feature_dim": feature_dim_of(backbone)} if backbone is not None else {}

    effective_layers = config.VQC_LAYERS if n_layers is None else n_layers
    bn_policy = "learned" if bottleneck is None else bottleneck
    # Amendment 33. Passed to build_arm only when set, so a default call is the
    # same call as before.
    reg = {}
    if input_dropout:
        reg["input_dropout"] = float(input_dropout)
    if freq_penalty:
        reg["freq_penalty"] = float(freq_penalty)

    config.set_determinism(seed)
    C = num_classes_of(dataset)
    cached = (freeze_policy == FROZEN and not augment)

    if bn_policy in ("pca", "pca_scaled", "pca_common") and not cached:
        raise ValueError(
            f"bottleneck='{bn_policy}' needs the training features, so it is only "
            "supported on the cached frozen-backbone path.")

    if cached:
        if s3:
            loaders, meta = get_features(dataset, regime, seed, backbone, imgsize)
        else:
            loaders, meta = get_cached_features(dataset, regime, seed)
        train, val, test = loaders["train"], loaders["val"], loaders["test"]

        if arm == "pca_svm":
            metrics, probs, labels = run_pca_svm(loaders, C, dim, seed)
            if metrics is None:
                return None
            payload = {"metrics": metrics, "meta": meta}
            if save_predictions:
                payload["predictions_file"] = shards.save_predictions(
                    experiment, labels, probs, **keys)
            shards.write(experiment, payload, **keys)
            return metrics

        # build_backbone=False: the head trains on cached features, so no ResNet
        # is constructed at all.
        model = build_arm(arm, d=dim, num_classes=C, n_layers=effective_layers,
                          seed=seed, build_backbone=False,
                          use_tanh=use_tanh, angle_scale=angle_scale,
                          bottleneck_policy=bn_policy, head_rank=head_rank,
                          allow_unbounded_angles=allow_unbounded_angles, **reg, **fd)
        if bn_policy in ("pca", "pca_scaled", "pca_common"):     # Amendments 39, 45
            # Unlabelled training POOL, not the n-shot subset. See
            # get_pool_features() for why, and for the measured artifact this
            # avoids. No labels are read.
            if s3:
                model.fit_bottleneck(get_pool_features(dataset, backbone=backbone,
                                                       imgsize=imgsize))
            else:
                model.fit_bottleneck(get_pool_features(dataset))
    else:
        if arm == "pca_svm":
            return None          # only defined on static frozen features
        full = (regime == "full")
        train, val, test, meta = get_loaders(
            dataset, n_per_class=None if full else int(regime),
            seed=seed, augment=augment, full_data=full)
        model = build_arm(arm, d=dim, num_classes=C, n_layers=effective_layers,
                          seed=seed, freeze_policy=freeze_policy,
                          use_tanh=use_tanh, angle_scale=angle_scale,
                          bottleneck_policy=bn_policy, head_rank=head_rank,
                          allow_unbounded_angles=allow_unbounded_angles, **reg)

    capacity = model.capacity_report()

    out = train_model(
        model, train, val, test,
        num_classes=C, use_features=cached,
        is_quantum=(arm in QUANTUM_ARMS), verbose=False,
        return_probs=save_predictions,
        lr_head=lr_head, lr_quantum=lr_quantum,
        **({"weight_decay": float(weight_decay)} if weight_decay is not None else {}))

    if save_predictions:
        metrics, history, _, probs, labels = out
    else:
        metrics, history, _ = out
        probs = labels = None

    payload = {
        "metrics": metrics,
        "meta": meta,
        # The REALISED configuration, recorded regardless of whether it entered
        # the key. This is what the manuscript's settings table is built from.
        "config": {"n_layers": effective_layers,
                   "use_tanh": bool(use_tanh),
                   "angle_scale": float(model.angle_scale),
                   "bottleneck_policy": model.bottleneck_policy,
                   "pca_variance_retained": model.pca_variance_retained,
                   "head_rank": head_rank,
                   "lr_head": metrics.get("lr_head"),
                   "lr_quantum": metrics.get("lr_quantum")},
        # Trainable parameters per component and the head's share of them. The
        # number that shows whether the head or the bottleneck is doing the work.
        "capacity": capacity,
        # The flow proof: null backbone norm when frozen, non-null when adaptive.
        "grad_flow": metrics.get("grad_flow"),
        "history": {k: history[k] for k in
                    ("train_f1", "val_f1", "val_auc", "val_ece", "val_prob_std",
                     "pre_clip_grad_norm", "quantum_grad_var",
                     "grad_norm_backbone", "grad_norm_bottleneck",
                     "grad_norm_head", "grad_norm_classifier")
                    + (("train_loss", "train_auc") if train_history else ())},
    }
    # Amendment 33. Recorded only when set, so the record of every earlier
    # configuration is unchanged. train_loss is the running cross-entropy of the
    # epoch (no penalty); train_auc the running AUC. R1 recomputes both at the
    # selected checkpoint from the saved weights.
    if weight_decay is not None:
        payload["config"]["weight_decay"] = float(weight_decay)
    if input_dropout is not None:
        payload["config"]["input_dropout"] = float(input_dropout)
    if freq_penalty is not None:
        payload["config"]["freq_penalty"] = float(freq_penalty)
    # Amendment 39: the per-coordinate spreads of the scaled PCA, only when used.
    if getattr(model, "pca_scale", None) is not None:
        payload["config"]["pca_scale"] = model.pca_scale
    # Stage 3: recorded only when set, by the same rule.
    if backbone is not None:
        payload["config"]["backbone"] = str(backbone)
    if imgsize is not None:
        payload["config"]["imgsize"] = int(imgsize)
    if save_predictions and probs is not None:
        payload["predictions_file"] = shards.save_predictions(
            experiment, labels, probs, **keys)

    shards.write(experiment, payload, **keys)
    del model
    torch.cuda.empty_cache()
    return metrics


# ------------------------------------------------------------------ summary
def _paired_delta(a_by_seed, b_by_seed):
    """
    Mean paired difference over seeds present in BOTH arms, with a normal-
    approximation 95% interval.

    Pairing on seed matters: both arms saw identical splits and identical
    initialisation seeds, so seed-level variance largely cancels.

    DIAGNOSTIC ONLY. It ignores test-set sampling variance. Confirmatory
    intervals come from the nested bootstrap in 04_statistical_analysis.py.
    """
    common = sorted(set(a_by_seed) & set(b_by_seed))
    d = np.array([a_by_seed[s] - b_by_seed[s] for s in common
                  if a_by_seed[s] is not None and b_by_seed[s] is not None])
    if len(d) < 2:
        return float("nan"), float("nan"), float("nan"), len(d)
    mean = float(d.mean())
    half = 1.96 * float(d.std(ddof=1) / np.sqrt(len(d)))
    return mean, mean - half, mean + half, len(d)


def _contrast_table(tbl, arm_a, arm_b, title, note, metric):
    print(f"\n=== {title}: {arm_a} - {arm_b} ({metric}) ===")
    print(note)
    print(f"{'dataset':15s} {'reg':>5s} {'d':>3s} {'encoder':>9s} {'delta':>9s} "
          f"{'95% CI':>21s} {'n':>4s}  verdict")
    print("-" * 100)
    any_row = False
    for cell in sorted(tbl):
        a = tbl[cell].get(arm_a, {})
        b = tbl[cell].get(arm_b, {})
        if not a or not b:
            continue
        m, lo, hi, n = _paired_delta(a, b)
        if np.isnan(m):
            continue
        any_row = True
        verdict = (f"{arm_a} better" if lo > 0 else
                   f"{arm_b} better" if hi < 0 else "no difference")
        enc = "frozen" if cell[3] == FROZEN else "adaptive"
        print(f"{cell[0]:15s} {cell[1]:>5s} {cell[2]:>3d} {enc:>9s} {m:+9.4f} "
              f"[{lo:+.4f},{hi:+.4f}] {n:>4d}  {verdict}")
    if not any_row:
        print("  (no cells with both arms present)")


def _flow_table(rows):
    """
    The empirical freezing / gradient-flow evidence, per arm and encoder regime.

    frozen   -> backbone must show NO gradient at all
    adaptive -> backbone must show non-zero gradient, FOR EVERY ARM

    ONLY shards that actually recorded gradient norms are considered. Per-module
    norms were added to train/loop.py on 26 Aug 2026; every earlier shard has no
    `grad_flow` key at all.

    Without this filter the table cannot distinguish "no gradient was recorded"
    from "the gradient was zero", so it reported VIOLATION for ~1,800 older
    diagnostic shards whose gradients were never in question. A summary that
    cries wolf is worse than one that stays silent: the reader stops believing
    the ones that matter.

    Note that a NEW frozen run legitimately carries grad_flow["backbone"] = None -
    that is what a correctly frozen backbone looks like, and it is kept.
    """
    agg = {}
    n_instrumented, n_legacy = 0, 0
    for r in rows:
        if r.get("grad_flow") is None:      # written before instrumentation
            n_legacy += 1
            continue
        n_instrumented += 1
        k = r["keys"]
        gf = r["grad_flow"]
        key = (k["arm"], k.get("fp", FROZEN))
        slot = agg.setdefault(key, {"n": 0, "bb": [], "bn": [], "hd": []})
        slot["n"] += 1
        for src, dst in (("backbone", "bb"), ("bottleneck", "bn"), ("head", "hd")):
            v = gf.get(src)
            if v:
                slot[dst].append(v["mean"])

    print(f"\n=== Gradient flow (mean per-epoch L2 norm, pre-clip) ===")
    if n_legacy:
        print(f"{n_legacy} of {len(rows)} shards predate the per-module gradient")
        print("instrumentation and are excluded - their gradients were never")
        print("recorded, which is not the same as their being zero.")
    if not agg:
        print(f"\nNo instrumented runs yet. The authoritative check is")
        print("11_flow_verification.py, which measures this directly.")
        return

    print("frozen: backbone must be '-' (no gradient reaches it).")
    print("adaptive: backbone must be non-zero for EVERY arm, quantum included.")
    print(f"\n{'arm':24s} {'encoder':>9s} {'runs':>5s} {'backbone':>11s} "
          f"{'bottleneck':>11s} {'head':>11s}  verdict")
    print("-" * 92)
    for (arm, fp) in sorted(agg):
        s = agg[(arm, fp)]
        enc = "frozen" if fp == FROZEN else "adaptive"
        bb = f"{np.mean(s['bb']):11.4f}" if s["bb"] else "          -"
        bn = f"{np.mean(s['bn']):11.4f}" if s["bn"] else "          -"
        hd = f"{np.mean(s['hd']):11.4f}" if s["hd"] else "          -"
        if fp == FROZEN:
            ok = "OK" if not s["bb"] else "VIOLATION: backbone received gradient"
        else:
            ok = "OK" if s["bb"] else "VIOLATION: backbone got NO gradient"
        print(f"{arm:24s} {enc:>9s} {s['n']:>5d} {bb} {bn} {hd}  {ok}")


def _capacity_table(rows):
    """Where the trainable parameters actually live."""
    agg = {}
    for r in rows:
        cap = r.get("capacity")
        if not cap:
            continue
        key = (r["keys"]["arm"], r["keys"]["dim"],
               cap.get("bottleneck_policy", "learned"))
        agg[key] = cap
    if not agg:
        return
    print(f"\n=== Trainable capacity by component ===")
    print("If the head's share is small, the experiment is not isolating the head.")
    print(f"\n{'arm':24s} {'d':>3s} {'bottleneck':>10s} {'bneck':>7s} "
          f"{'head':>6s} {'clf':>5s} {'total':>7s} {'head %':>7s}")
    print("-" * 78)
    for (arm, dim, pol) in sorted(agg):
        c = agg[(arm, dim, pol)]
        print(f"{arm:24s} {dim:>3d} {pol:>10s} {c['bottleneck']:>7d} "
              f"{c['head']:>6d} {c['classifier']:>5d} {c['total']:>7d} "
              f"{100 * c['head_share']:>6.1f}%")


def summarise(metric="auc", experiment=EXPERIMENT):
    rows = shards.load_all(experiment)
    if not rows:
        print(f"No shards found for '{experiment}'.")
        return

    tbl, n_preds, n_found = {}, 0, 0
    for r in rows:
        k = r["keys"]
        cell = (k["dataset"], str(k["regime"]), k["dim"], k.get("fp", FROZEN))
        tbl.setdefault(cell, {}).setdefault(k["arm"], {})[k["seed"]] = \
            r["metrics"].get(metric)
        if r.get("predictions_file"):
            n_preds += 1
            # Verify the file is actually retrievable under the shard's own keys,
            # rather than trusting that a name was recorded.
            if shards.pred_exists(experiment, **k):
                n_found += 1

    present = [a for a in (["pca_svm"] + config.ARMS)
               if any(a in v for v in tbl.values())]

    print(f"\n=== {metric.upper()} by cell (mean +- sd over seeds) ===")
    print(f"{'dataset':15s} {'reg':>5s} {'d':>3s} {'encoder':>9s} " +
          " ".join(f"{a[:12]:>14s}" for a in present))
    print("-" * (36 + 15 * len(present)))
    for (ds, reg, d, fp) in sorted(tbl):
        cells = []
        for a in present:
            v = [x for x in tbl[(ds, reg, d, fp)].get(a, {}).values() if x is not None]
            cells.append(f"{np.mean(v):.4f}+-{np.std(v):.3f}" if v else "       -      ")
        enc = "frozen" if fp == FROZEN else "adaptive"
        print(f"{ds:15s} {reg:>5s} {d:>3d} {enc:>9s} " +
              " ".join(f"{c:>14s}" for c in cells))

    # Contrasts are read from config, not hardcoded, so the labels can never
    # drift from what the analysis plan declares.
    _contrast_table(tbl, *config.PRIMARY_COMPARISON,
                    "PRIMARY (Q1, efficiency at equal parameters)",
                    "Both arms have 24 head parameters and full rank at d=4.",
                    metric)
    _contrast_table(tbl, *config.SECONDARY_COMPARISON,
                    "SECONDARY (Q2, dequantization)",
                    "Basis-matched, NOT parameter-matched (324 vs 24). Asks whether\n"
                    "the VQC exploits its own function class as well as a direct fit.",
                    metric)
    if hasattr(config, "DIAGNOSTIC_COMPARISON"):
        _contrast_table(tbl, *config.DIAGNOSTIC_COMPARISON,
                        "DIAGNOSTIC (rank-limited control)",
                        "matched_param is rank-limited to width 3; superseded by\n"
                        "matched_param_fullrank. Retained for reproducibility only.",
                        metric)

    # ---- Q3: does the encoder absorb the bottleneck?
    print(f"\n=== Q3: frozen - adaptive, per arm ({metric}) ===")
    print("The premise check showed compression is nearly free WITH an adaptive")
    print("encoder. A large negative delta here means the encoder was absorbing")
    print("the constraint - the reframed 'Latent Reshaping' claim.")
    print(f"{'dataset':15s} {'reg':>5s} {'d':>3s} {'arm':>24s} {'delta':>9s} {'n':>4s}")
    print("-" * 72)
    for (ds, reg, d, fp) in sorted(tbl):
        if fp != FROZEN or (ds, reg, d, ADAPTIVE) not in tbl:
            continue
        for a in present:
            fz = tbl[(ds, reg, d, FROZEN)].get(a, {})
            ad = tbl[(ds, reg, d, ADAPTIVE)].get(a, {})
            if not fz or not ad:
                continue
            m, _, _, n = _paired_delta(fz, ad)
            if not np.isnan(m):
                print(f"{ds:15s} {reg:>5s} {d:>3d} {a:>24s} {m:+9.4f} {n:>4d}")

    _capacity_table(rows)
    _flow_table(rows)

    # A shard that never claimed to have predictions predates prediction saving;
    # a shard that claims one but cannot produce it is a real problem. Counting
    # them together made ~1,800 legacy diagnostic runs look like a broken
    # pipeline, which buries the case that actually matters.
    n_legacy = len(rows) - n_preds
    print(f"\nPredictions: {n_found}/{n_preds} claimed files are retrievable "
          f"on disk; {n_legacy} shards predate prediction saving.")
    if n_found < n_preds:
        print(f"WARNING: {n_preds - n_found} shards name a prediction file that "
              f"is MISSING. Those cells cannot enter the nested bootstrap.")
    if n_legacy:
        print("Legacy shards are diagnostic-only and were never intended to")
        print("support the pre-registered statistic. The confirmatory sweep")
        print("writes to its own namespace and must show 0 legacy.")
    print("\nDIAGNOSTIC OUTPUT - every interval above is a normal approximation")
    print("over seeds. Confirmatory statistics come from 04_statistical_analysis.py.")


# ------------------------------------------------------------------ driver
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--diagnostic", action="store_true",
                   help="4 datasets x n{5,10,20,50,100} x d=4 x "
                        "{frozen,adaptive} x 3 arms x 10 seeds")
    p.add_argument("--confirmatory", action="store_true",
                   help="primary comparison, frozen, d=4, CONFIRMATORY_SEEDS (40)")
    p.add_argument("--datasets", nargs="+", default=config.DATASETS)
    p.add_argument("--regimes", nargs="+",
                   default=[str(n) for n in config.N_PER_CLASS])
    p.add_argument("--dims", nargs="+", type=int, default=config.BOTTLENECKS)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--arms", nargs="+", default=None)
    p.add_argument("--freeze-policies", nargs="+", default=[FROZEN])
    p.add_argument("--augment", action="store_true",
                   help="off by default so freezing is the only difference (Q3)")
    p.add_argument("--n-layers", type=int, default=None,
                   help="VQC depth L; manifold dimension is 3*L*d (depth sweep)")
    p.add_argument("--head-rank", type=int, default=None,
                   help="rank of the low_rank head; rank=2 matches VQC params")
    p.add_argument("--bottleneck", default=None,
                   choices=["learned", "pca", "random", "pca_scaled", "pca_common"],
                   help="256->d projection: trainable, frozen PCA, frozen random, "
                        "frozen PCA scaled to spread 1 (Amendment 39), or frozen PCA "
                        "with one common divisor (Amendment 45)")
    p.add_argument("--no-tanh", action="store_true",
                   help="feed raw z to the head; CLASSICAL ARMS ONLY")
    p.add_argument("--with-tanh", action="store_true",
                   help="the tanh baseline, keyed explicitly so it shares a "
                        "namespace with --no-tanh and both sides of the "
                        "ablation land in comparable cells")
    p.add_argument("--unbounded-angles", action="store_true",
                   help="with --no-tanh, run circuit arms on raw z too (Amendment 31)")
    p.add_argument("--angle-scale", type=float, default=None,
                   help="tanh scale; default config.ANGLE_SCALE")
    p.add_argument("--lr-head", type=float, default=None,
                   help="LR for non-quantum trainable parameters")
    p.add_argument("--lr-quantum", type=float, default=None,
                   help="LR for the VQC rotation angles")
    p.add_argument("--use-tuned-lr", action="store_true",
                   help="load per-arm LRs written by 09_lr_selection.py")
    p.add_argument("--weight-decay", type=float, default=None,
                   help="Amendment 33: Adam weight decay (coupled L2); key wd")
    p.add_argument("--input-dropout", type=float, default=None,
                   help="Amendment 33: dropout on the backbone features; key dropout")
    p.add_argument("--freq-penalty", type=float, default=None,
                   help="Amendment 33: frequency penalty, fourier_rff only; key fpen")
    p.add_argument("--train-history", action="store_true",
                   help="Amendment 33: also save per-epoch train_loss and train_auc")
    p.add_argument("--backbone", default=None, choices=list(config.BACKBONES),
                   help="stage 3: frozen backbone of a feature bank; key bb")
    p.add_argument("--imgsize", type=int, default=None, choices=list(config.IMAGE_SIZES),
                   help="stage 3: 224 = native MedMNIST+ images (feature bank); key img")
    p.add_argument("--experiment", default=EXPERIMENT,
                   help="shard namespace; use a fresh one for tuned runs")
    p.add_argument("--no-predictions", action="store_true",
                   help="skip saving per-sample probabilities (not recommended)")
    p.add_argument("--force", action="store_true")
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--metric", default="auc")
    args = p.parse_args()

    if args.summary_only:
        summarise(args.metric, experiment=args.experiment)
        return

    if args.diagnostic:
        args.datasets = config.DATASETS
        args.regimes = [str(n) for n in config.N_PER_CLASS]
        args.dims = [4]
        args.arms = DIAGNOSTIC_ARMS
        args.freeze_policies = [FROZEN, ADAPTIVE]
        args.augment = False
        args.seeds = args.seeds or config.ALL_SEEDS

    if args.confirmatory:
        args.datasets = config.DATASETS
        args.regimes = [str(n) for n in config.N_PER_CLASS]
        args.dims = [4]
        args.arms = list(config.PRIMARY_COMPARISON)
        args.freeze_policies = [FROZEN]
        args.augment = False
        args.seeds = args.seeds or config.CONFIRMATORY_SEEDS

    if args.no_tanh and args.with_tanh:
        p.error("--no-tanh and --with-tanh are mutually exclusive")
    if args.unbounded_angles and not args.no_tanh:
        p.error("--unbounded-angles only applies with --no-tanh")
    use_tanh = not args.no_tanh
    tanh_explicit = args.no_tanh or args.with_tanh
    if args.input_dropout is not None and not 0.0 < args.input_dropout < 1.0:
        p.error("--input-dropout must lie strictly between 0 and 1")
    save_preds = not args.no_predictions
    arms = args.arms or (["pca_svm"] + config.arms_for(args.dims[0]))
    bn_policy = args.bottleneck or "learned"

    s3 = stage3_setting(args.backbone, args.imgsize)
    if s3 and (ADAPTIVE in args.freeze_policies or args.augment):
        p.error("--backbone/--imgsize: frozen backbone, no augmentation (feature banks)")
    fd_pre = ({"feature_dim": feature_dim_of(args.backbone)}
              if args.backbone is not None else {})

    if bn_policy in ("pca", "pca_scaled", "pca_common") and ADAPTIVE in args.freeze_policies:
        print("--bottleneck pca is only supported with the frozen backbone "
              "(it needs cached training features to fit the projection).")
        return

    # Per-arm tuned learning rates. Loaded from disk rather than hardcoded so the
    # selection stays auditable and reversible.
    tuned = {}
    if args.use_tuned_lr:
        if not os.path.exists(LR_SELECTION_FILE):
            print(f"--use-tuned-lr: {LR_SELECTION_FILE} not found. "
                  f"Run 09_lr_selection.py first (it writes this file).")
            return
        with open(LR_SELECTION_FILE) as f:
            blob = json.load(f)
        tuned = {a: float(v) for a, v in blob["selected"].items()}
        print(f"using tuned LRs from {blob.get('timestamp', '?')}: {tuned}")
        if args.experiment == EXPERIMENT:
            print("WARNING: writing tuned runs into the default namespace. Use "
                  "--experiment 01_frozen_tuned to keep them separate.")

        # EVERY arm in the run must have a tuned rate, or the comparison is
        # between arms trained at DIFFERENT learning rates.
        #
        # This silently invalidated a 600-run readout experiment. 09_lr_selection
        # tunes four arms; quantum_rich and quantum_rich_padded were added later
        # and are not in the file. tuned.get(arm, args.lr_head) fell back to None,
        # so quantum_vqc trained at 1e-2 while the two arms it was being compared
        # against trained at the config default of 1e-3 - a 10x difference on the
        # only axis the experiment was supposed to hold fixed. The arms also
        # ended up with different shard KEY SETS, which is how it surfaced: 04
        # placed them in different cells and reported "Nothing comparable found".
        #
        # Failing loudly here is the difference between losing ten minutes and
        # losing six GPU-hours plus the result.
        missing = [a for a in arms if a != "pca_svm" and a not in tuned]
        if missing and args.lr_head is None:
            print(f"\nERROR: --use-tuned-lr, but no tuned rate exists for: {missing}")
            print(f"Tuned arms are: {sorted(tuned)}")
            print("Comparing an arm at its tuned rate against one at the config")
            print("default is a learning-rate confound, not a head comparison.")
            print("\nEither tune them:")
            print(f"    python src/09_lr_selection.py --arms {' '.join(missing)}")
            print("or set one rate explicitly for every arm in this run:")
            print("    --lr-head 1e-2 --lr-quantum 1e-2   (drop --use-tuned-lr)")
            return
        if missing:
            # An explicit --lr-head covers them, so this is a deliberate choice.
            print(f"note: {missing} have no tuned rate and will use the explicit "
                  f"--lr-head {args.lr_head}")

    # The no-tanh ablation is mathematically invalid for quantum arms: RY is
    # 2*pi-periodic, so unbounded z destroys injectivity. Drop them loudly rather
    # than letting build_arm raise 900 runs in.
    if not use_tanh and not args.unbounded_angles:
        dropped = [a for a in arms if a in QUANTUM_ARMS]
        if dropped:
            print(f"--no-tanh: dropping quantum arms {dropped} "
                  f"(RY encoding is 2*pi-periodic; unbounded z is invalid)")
            arms = [a for a in arms if a not in QUANTUM_ARMS]
        if not arms:
            print("nothing left to run")
            return

    # deep_funnel replaces the bottleneck, so it cannot take a frozen projection.
    if bn_policy != "learned" and "deep_funnel" in arms:
        print(f"--bottleneck {bn_policy}: dropping deep_funnel "
              f"(it replaces the bottleneck it would have to freeze)")
        arms = [a for a in arms if a != "deep_funnel"]

    # Preflight: construct one model of every kind now rather than discovering a
    # broken combination 900 runs in. Also prints where capacity actually lives.
    preflight_layers = config.VQC_LAYERS if args.n_layers is None else args.n_layers
    print(f"\nTrainable capacity at d={args.dims[0]}, bottleneck={bn_policy}:")
    for arm in arms:
        if arm == "pca_svm":
            continue
        m = build_arm(arm, d=args.dims[0], num_classes=2, seed=42,
                      build_backbone=False, n_layers=preflight_layers,
                      use_tanh=use_tanh, angle_scale=args.angle_scale,
                      bottleneck_policy=bn_policy, head_rank=args.head_rank,
                      allow_unbounded_angles=args.unbounded_angles,
                      input_dropout=args.input_dropout or 0.0,
                      freq_penalty=args.freq_penalty or 0.0, **fd_pre)
        c = m.capacity_report()
        print(f"  {arm:24s} bottleneck={c['bottleneck']:>5d} head={c['head']:>4d} "
              f"clf={c['classifier']:>3d} total={c['total']:>5d} "
              f"head={100 * c['head_share']:.1f}%")
        if ADAPTIVE in args.freeze_policies:
            build_arm(arm, d=args.dims[0], num_classes=2, seed=42,
                      freeze_policy=ADAPTIVE, n_layers=preflight_layers,
                      use_tanh=use_tanh, angle_scale=args.angle_scale,
                      bottleneck_policy=bn_policy, head_rank=args.head_rank,
                      allow_unbounded_angles=args.unbounded_angles)

    total = sum(len(args.seeds or config.seeds_for(dim)) * len(arms)
                for _ in args.datasets for _ in args.regimes
                for dim in args.dims for _ in args.freeze_policies)
    print(f"\nExperiment 1 | {total} cells | ns={args.experiment} | "
          f"device={config.DEVICE} | sha={config.git_sha()[:8]}"
          + (f" | backbone={args.backbone or config.DEFAULT_BACKBONE} "
             f"imgsize={args.imgsize or config.DEFAULT_IMAGE_SIZE}" if s3 else ""))
    print(f"  augment={args.augment} L={preflight_layers} use_tanh={use_tanh} "
          f"bottleneck={bn_policy} "
          f"angle_scale={args.angle_scale or float(config.ANGLE_SCALE):.4f} "
          f"save_predictions={save_preds}")

    done, t0 = 0, time.time()
    for ds in args.datasets:
        for regime in args.regimes:
            for fp in args.freeze_policies:
                for dim in args.dims:
                    seeds = args.seeds or config.seeds_for(dim)
                    for seed in seeds:
                        for arm in arms:
                            done += 1
                            lrh = tuned.get(arm, args.lr_head)
                            lrq = tuned.get(arm, args.lr_quantum)
                            m = run_cell(ds, regime, dim, seed, arm,
                                         freeze_policy=fp, augment=args.augment,
                                         force=args.force, n_layers=args.n_layers,
                                         use_tanh=use_tanh,
                                         angle_scale=args.angle_scale,
                                         save_predictions=save_preds,
                                         lr_head=lrh, lr_quantum=lrq,
                                         experiment=args.experiment,
                                         bottleneck=args.bottleneck,
                                         head_rank=args.head_rank,
                                         tanh_explicit=tanh_explicit,
                                         allow_unbounded_angles=args.unbounded_angles,
                                         weight_decay=args.weight_decay,
                                         input_dropout=args.input_dropout,
                                         freq_penalty=args.freq_penalty,
                                         train_history=args.train_history,
                                         backbone=args.backbone,
                                         imgsize=args.imgsize)
                            if m is None:
                                continue
                            eta = (time.time() - t0) / done * (total - done) / 3600
                            print(f"[{done}/{total}] {ds} r={regime} d={dim} "
                                  f"{'froz' if fp == FROZEN else 'adap'} s={seed} "
                                  f"{arm:24s} auc={m['auc']:.4f} "
                                  f"f1={m['macro_f1']:.4f} ETA {eta:.1f}h",
                                  flush=True)

    summarise(args.metric, experiment=args.experiment)


if __name__ == "__main__":
    main()
