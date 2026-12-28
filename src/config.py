"""
Central configuration. Single source of truth for the whole project.

No experiment script defines its own constants. If a number appears in the
manuscript, it is traceable to a line in this file.
"""
import os
import subprocess

import torch

# ---------------------------------------------------------------- paths
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ARTIFACT_ROOT = os.environ.get("QML_ARTIFACT_ROOT",
                               os.path.join(REPO_ROOT, "artifacts"))

DATA_CACHE = os.path.join(ARTIFACT_ROOT, "data_cache")
CHECKPOINT_DIR = os.path.join(ARTIFACT_ROOT, "checkpoints")
SHARD_DIR = os.path.join(ARTIFACT_ROOT, "shards")
LATENT_DIR = os.path.join(ARTIFACT_ROOT, "latents")
FEATURE_CACHE = os.path.join(ARTIFACT_ROOT, "feature_cache")
PREDICTION_DIR = os.path.join(ARTIFACT_ROOT, "predictions")

for _d in (DATA_CACHE, CHECKPOINT_DIR, SHARD_DIR, LATENT_DIR,
           FEATURE_CACHE, PREDICTION_DIR):
    os.makedirs(_d, exist_ok=True)

# ---------------------------------------------------------------- datasets
DATASETS = ["breastmnist", "pneumoniamnist", "bloodmnist", "pathmnist"]
BINARY_DATASETS = ["breastmnist", "pneumoniamnist"]
# Mirroring a chest radiograph moves the heart to the right side - situs
# inversus, not a benign second view. Rotation stays on everywhere.
NO_HFLIP_DATASETS = ["pneumoniamnist"]

# Verified train-split per-class counts (2026-08-09). The minimum determines
# the largest feasible n_per_class.
TRAIN_CLASS_COUNTS = {
    "breastmnist":    [147, 399],
    "pneumoniamnist": [1214, 3494],
    "bloodmnist":     [852, 2181, 1085, 2026, 849, 993, 2330, 1643],
    "pathmnist":      [9366, 9509, 10360, 10401, 8006, 12182, 7886, 9401, 12885],
}
VAL_CLASS_COUNTS = {
    "breastmnist":    [21, 57],
    "pneumoniamnist": [135, 389],
    "bloodmnist":     [122, 312, 155, 290, 122, 143, 333, 235],
    "pathmnist":      [1041, 1057, 1152, 1156, 890, 1354, 877, 1045, 1432],
}

# ---------------------------------------------------------------- scarcity
# Absolute shots per class, NOT fractions. Every dataset supports all five
# (breastmnist minority class = 147 > 100).
N_PER_CLASS = [5, 10, 20, 50, 100]

# Validation is subsampled to keep the scarcity claim honest, but capped by
# availability (breastmnist has only 21 in its minority val class).
VAL_MULTIPLIER = 2

# The full-data reference row uses the natural, imbalanced training split.
# PathMNIST is capped: 90k images x 100 epochs x all arms is ~12 GPU-days alone.
FULL_DATA_CAP = {"pathmnist": 10000}
FULL_DATA_SEEDS = 5
FULL_DATA_DIMS = [4]

# ---------------------------------------------------------------- sweep axes
BOTTLENECKS = [4, 8, 16]
ALL_SEEDS = [42, 123, 2026, 777, 888, 31337, 8, 271828, 161803, 1414]

# 40 seeds for the pre-registered confirmatory comparison only. Verified: no
# overlap with ALL_SEEDS beyond the first ten, which are intentionally shared so
# diagnostic and confirmatory runs are paired where they overlap.
CONFIRMATORY_SEEDS = ALL_SEEDS + [
    99, 1729, 6174, 2718281, 40, 1000003, 65537, 4321, 987654, 13,
    2027, 555, 9001, 314159, 11235, 77777, 60221, 33, 8191, 121393,
    17, 496, 8128, 28657, 1597, 46341, 5040, 720720, 2520, 10007,
]

# d=16 is the trainability showcase, not the headline; d=4 and d=8 carry the
# statistical weight.
SEEDS_BY_DIM = {4: ALL_SEEDS, 8: ALL_SEEDS, 16: ALL_SEEDS[:5]}

# Amendment 35 (11 December 2026): 40 seeds never used before, for the
# fresh-seed replication at 28 px. Each draws a new n-shot training subset and
# a new initialisation; the test images are the study's. They must share no
# value with any earlier seed list (tests/test_amendment35.py checks this, and
# the notebook also checks every seed recorded in the shards on Drive). Nothing
# else reads this list, so no earlier run or default changes.
FRESH_SEEDS = list(range(70001, 70041))

# ---------------------------------------------------------------- stage 3
# Amendments 33 (section 9), 35 (Part B), 36 and 37: the generality settings.
# Nothing below is read by any earlier code path, so no earlier run, key or
# default changes.
#
# A setting is (backbone, imgsize). The study's own setting is (None, None):
# ResNet-18 cut after layer3, on 28 x 28 images upsampled to 224. A field enters
# a run's shard key only when it is set (keys "bb" and "img"), the rule every
# optional axis follows, so every earlier run keeps its name.
#
# Features for a stage-3 setting come from a FEATURE BANK: every image of every
# split passed once through the frozen backbone (src/feature_bank.py). Each run
# then takes the rows of its own subset, in the order the study's per-seed cache
# would hold them. Why: a frozen backbone in evaluation mode maps an image to
# the same features whichever subset it is in, and re-running ViT-B/16 on CPU
# for every seed would take weeks. The equivalence with the per-seed caches is
# checked on the study's own setting (scripts/stage3_checks.py --bank-gate).
FEATURE_BANK = os.path.join(ARTIFACT_ROOT, "feature_bank")
os.makedirs(FEATURE_BANK, exist_ok=True)

BACKBONES = ("resnet18_l3", "densenet121", "vit_b16")
DEFAULT_BACKBONE = "resnet18_l3"
FEATURE_DIMS = {"resnet18_l3": 256, "densenet121": 1024, "vit_b16": 768}
IMAGE_SIZES = (28, 224)
DEFAULT_IMAGE_SIZE = 28

# name -> backbone (None = default), imgsize (None = 28), tuning and run namespaces.
STAGE3_SETTINGS = {
    "E6": {"backbone": "densenet121", "imgsize": None,
           "tune": "51_e6_tune", "runs": "52_e6"},
    "E1": {"backbone": None, "imgsize": 224,
           "tune": "45_e1_tune", "runs": "46_e1"},
    "E2": {"backbone": "vit_b16", "imgsize": 224,
           "tune": "47_e2_tune", "runs": "48_e2"},
    "E5": {"backbone": "densenet121", "imgsize": 224,
           "tune": "49_e5_tune", "runs": "50_e5"},
}
STAGE3_ORDER = ("E6", "E1", "E2", "E5")            # Amendment 36, section 6
# Tuned per setting with the learned projection (09_lr_selection.py, its grid,
# its tuning seeds). The frozen-PCA arms take the rate of their learned arm.
STAGE3_TUNED_ARMS = ("quantum_vqc", "matched_param_fullrank", "fourier_rff",
                     "matched_sine", "quantum_vqc_nocnot")
STAGE3_PCA_ARMS = ("quantum_vqc", "matched_param_fullrank")

# Amendment 39 (13 December 2026): the frozen PCA projection with each coordinate
# scaled to spread 1, for VQC and matched, in the study's setting and in every
# stage-3 setting; one namespace, the setting in its keys. The study's setting
# reads the ResNet-18 28-px bank, so it is keyed bb=resnet18_l3, img=28. (The
# bank gate showed the bank bit-identical to Amendment 35's Colab-built caches;
# the 10 October caches of the original seeds differ from it by up to about 2e-3:
# record of 16 December 2026.) In the study's setting the unscaled PCA arms run
# here too, so every main-setting comparison is within one namespace and one
# feature source.
A39_NS = "53_pca_scaled"
A39_MAIN = {"backbone": "resnet18_l3", "imgsize": 28,
            # The study's tuned rates (01_frozen_tuned; Amendment 35 used them).
            "rates": {"quantum_vqc": 1e-2, "matched_param_fullrank": 1e-2}}
A39_ARMS = ("quantum_vqc", "matched_param_fullrank")

# Amendment 42 (16 December 2026): the original seeds' VQC (31_entangling_range's
# settings) and matched head (32_squash's) at n = 5, with features from the gate
# bank instead of the 10 October cache - the feature source, and nothing else,
# changed. Keyed bb=resnet18_l3, img=28 (A39_MAIN's setting).
A42_NS = "54_feature_source"

# Amendments 43-49 (plan text committed 20 December 2026, before any code).
A43_NS = "55_rate_n5"                  # per-n rates at n = 5 (confirmatory seeds)
A45_NS = "56_pca_common"               # one common divisor for the frozen PCA
A44_TUNE_NS = "57_pca_tune"            # rate tuning of the frozen-PCA arms (pca, pca_scaled, pca_common)
A44_RERUN_NS = "58_pca_retuned"        # conditional: arms whose tuned rate differs, re-run
A46_TUNE_NS, A46_NS = "59_vqc_gain_tune", "60_vqc_gain"       # the VQC with input gains
A47_TUNE_NS, A47_NS = "61_sine_elem_tune", "62_sine_elem"     # the elementwise sinusoid
A49_TUNE_NS, A49_NS = "63_bounded_tune", "64_bounded"         # bounded matched, E-settings
# Amendment 55 (24 December 2026).
A55_TUNE_NS = ("70_nohead_tune", "71_nohead_pca_tune", "72_unmixed_tune")
A55_RUN_NS = ("73_nohead", "74_nohead_pca", "75_unmixed", "76_nohead_fresh")
# Amendment 57 A (24 December 2026): the VQC started from uniform random angles. 78/79 main, learned projection;
# 80/81 main, frozen PCA; 82/83 the other settings, learned projection (run only if the plan's rule is met).
A57_TUNE_NS = ("78_start_tune", "80_start_pca_tune", "82_start_ext_tune")
A57_RUN_NS = ("79_start", "81_start_pca", "83_start_ext")
# Amendment 59 (28 December 2026): the circuit without CNOTs and the changed readout from random angles, main (84/85);
# the same in the other settings (86/87; Amendment 60); the near-zero VQC of E5 at
# the random start's rate (88); the random-start VQC on the fresh seeds (89).
A59_TUNE_NS = ("84_like_start_tune", "86_like_start_ext_tune")
A59_RUN_NS = ("85_like_start", "87_like_start_ext", "88_e5_same_rate", "89_start_fresh")
# Amendment 60 (29 December 2026): 86/87 hold the changed readout too and run in any case; E1 on the fresh seeds (90).
A60_RUN_NS = ("90_e1_fresh",)
A55_LOGREG_NS = "77_logreg"            # logistic regression on the full features (reference)

VQC_LAYERS = 2                 # default depth
VQC_LAYERS_PILOT = [1, 2, 4]   # depth sweep: manifold dim 3*L*d = 12/24/48
VQC_LAYERS_SWEEP = [1, 2, 4, 8]  # 8 gives 96 params > the 81-dim span at d=4

# ---------------------------------------------------------------- arms
ARMS = [
    "linear",            # minimum-capacity floor
    "mlp",               # non-linearity at zero extra parameters
    "deep_funnel",       # proves failure is not a depth problem
    "matched_param",     # rank-limited capacity control (diagnostic only)
    "matched_param_fullrank",   # full-rank capacity control; EXACT ONLY AT d=4
    "low_rank",          # full-rank capacity control at ANY d; capacity axis
    "fourier_rff",       # Q2 function-class control
    "fourier_exact",     # function-class ceiling (d <= 8 only)
    "quantum_vqc",       # treatment
    "quantum_reupload",  # Q4: same 24 params, spectrum {-2..2}^d instead of {-1,0,1}^d
    "quantum_rich",      # same circuit, 2-local readout: 10 observables not 4
    "quantum_rich_padded",  # control: same width, same information as 4
    "quantum_basic",     # H-S8: BasicEntanglerLayers, same params, different ansatz
    "fourier_rff_r2",    # E7: direct fit over the re-uploading spectrum {-2..2}^d
]
QUANTUM_ARMS = ["quantum_vqc", "quantum_reupload",
                "quantum_rich", "quantum_rich_padded",
                "quantum_basic", "quantum_vqc_range1",
                "quantum_vqc_frozen", "quantum_vqc_nocnot"]   # last two: Amendment 33
# quantum_vqc_range1 (Amendment 26) is deliberately NOT in ARMS above: ARMS is
# the default arm list when --arms is omitted, and adding to it would change
# what an old default command runs. It is used only with an explicit --arms.

# ANSATZ COMPARISON (H-S8). Published QCNN work reports that performance
# "varies significantly depending on the quantum circuit", so a study testing
# one variational structure is answerable with "you picked the wrong circuit".
#
# quantum_basic uses BasicEntanglerLayers at 3x the depth, which holds the
# parameter count at exactly 3*L*d - the same 24 at d=4, 48 at d=8, 96 at d=16.
# Depth differs as a necessary consequence of fixing parameters; the depth sweep
# already showed depth effects here are parameter-driven.
#
# It CANNOT escape dequantization: the 3^d span is set by AngleEmbedding(Y),
# not by what follows it. This tests whether the conclusion is an artifact of
# one coefficient manifold, not whether a different circuit is more expressive.
ANSATZ_COMPARISON = ("quantum_vqc", "quantum_basic")

# READOUT COMPARISON (H-S7). The founding hypothesis was that superposition
# gives access to a 2^d state; the default readout extracts only d numbers from
# it. quantum_rich measures every 2-local <X_i X_j> as well - 10 observables at
# d=4 instead of 4 - from an IDENTICAL circuit with IDENTICAL parameters.
#
# Widening the readout widens the shared classifier (Linear(4,C) -> Linear(10,C),
# 10 -> 22 parameters at C=2), so quantum_rich_padded repeats the same 4 values
# to the same width: same classifier, no new information.
#
#     rich - padded  ->  isolates information at matched parameter count
#     rich - vqc     ->  headline, with the classifier delta disclosed
READOUT_COMPARISON = ("quantum_rich", "quantum_rich_padded")

# Manuscript labels. The code names are frozen because ~2,000 shards are keyed
# on them, but several are inaccurate as prose: with USE_TANH the "linear" arm is
# tanh -> Linear(d,C), which is not a linear model. Tables and figures use these.
ARM_DISPLAY_NAMES = {
    "linear":                 "Identity head",
    "mlp":                    "GELU head",
    "deep_funnel":            "Deep funnel encoder",
    "matched_param":          "Matched-parameter (rank-limited)",
    "matched_param_fullrank": "Matched-parameter (full-rank)",
    "low_rank":               "Low-rank head",
    "fourier_rff":            "Random Fourier features",
    "fourier_exact":          "Exact Fourier basis",
    "quantum_vqc":            "VQC (single encoding)",
    "quantum_reupload":       "VQC (data re-uploading)",
    "quantum_rich":           "VQC (2-local readout)",
    "quantum_rich_padded":    "VQC (2-local readout, padded control)",
    "quantum_basic":          "VQC (basic entangler ansatz)",
    "fourier_rff_r2":         "Random Fourier features, re-upload spectrum",
    "quantum_vqc_range1":     "VQC (single encoding, CNOT range 1 in both layers)",
    # Amendment 33 (9 December 2026). Used only with an explicit --arms, like
    # quantum_vqc_range1, so no default command changes.
    "matched_bounded":        "Matched-parameter, bounded output (tanh)",
    "matched_sine":           "Matched-parameter, sine nonlinearity",
    "quantum_vqc_frozen":     "VQC (single encoding, angles frozen at initialisation)",
    "quantum_vqc_nocnot":     "VQC (single encoding, no CNOTs)",
    "quantum_vqc_unmixed":    "VQC (single encoding, unmixed readout)",      # Amendment 55
    "quantum_vqc_uniform":    "VQC (single encoding, random start)",         # Amendment 57
    "quantum_vqc_nocnot_uniform":  "VQC (single encoding, no CNOTs, random start)",         # Amendment 59
    "quantum_vqc_unmixed_uniform": "VQC (single encoding, unmixed readout, random start)",  # Amendment 59
    "pca_svm":                "PCA + SVM",
}

# LEARNING-RATE INHERITANCE for arms added after 09_lr_selection ran.
#
# 09 tuned four arms. Three more were added later, and 03 looked them up with
# tuned.get(arm) - which returned None, so they silently trained at the config
# default of 1e-3 while the tuned arms ran at 1e-2 or 3e-2. That is a 10x
# learning-rate difference between arms being compared, and it confounded every
# noise-sweep comparison involving them.
#
# Each untuned arm inherits from the tuned arm it is structurally identical to,
# the same rule the readout experiment (14_readout) was run under:
#     quantum_reupload, quantum_rich, quantum_rich_padded, quantum_basic
#         same parameter count and same circuit family as quantum_vqc
#     low_rank
#         same role and same 24 parameters as matched_param_fullrank
# Declared here rather than implied by a fallback, so it appears in the methods.
LR_INHERITANCE = {
    "quantum_reupload":    "quantum_vqc",
    "quantum_rich":        "quantum_vqc",
    "quantum_rich_padded": "quantum_vqc",
    "quantum_basic":       "quantum_vqc",
    "low_rank":            "matched_param_fullrank",
    "fourier_rff_r2":      "fourier_rff",
    "quantum_vqc_range1":  "quantum_vqc",    # Amendment 26: same circuit family
}

PRIMARY_COMPARISON = ("quantum_vqc", "matched_param_fullrank")  # Q1, H-P
DIAGNOSTIC_COMPARISON = ("quantum_vqc", "matched_param")        # rank-limited
SECONDARY_COMPARISON = ("quantum_vqc", "fourier_rff")           # Q2

PCA_SVM_REFERENCE = True       # reported, excluded from the test family
FOURIER_EXACT_MAX_DIM = 8      # 3^16 = 43M features is infeasible
FOURIER_RFF_MAX_FEATURES = 2048

# ---------------------------------------------------------------- low-rank head
# LowRankHead:  r = GELU( ((I + U V^T) z) * scale + bias ),  U,V in R^{d x rank}
#     params = 2*d*rank + 2*d
#
# Parity with the VQC's 3*L*d = 6d parameters (at L=2):
#     2*d*rank + 2*d = 6d   =>   rank = 2,   INDEPENDENT OF d
#
#     d=4  -> 24 params      d=8  -> 48 params      d=16 -> 96 params
#
# MatchedParamFullRankHead achieves parity only at d=4 (d^2 + 2d = 6d), and at
# d=8 a dense d x d matrix already costs 64 against a 48-parameter budget - so
# exact parity and full rank are not simultaneously reachable in dense form
# above d=4. rank=2 is what unblocks d=8 and d=16.
LOW_RANK_DEFAULT = 2
LOW_RANK_SWEEP = [0, 1, 2, 4, 8]   # 8, 16, 24, 40, 72 params at d=4

# ---------------------------------------------------------------- bottleneck
# HOW THE 256-d FEATURE VECTOR BECOMES d DIMENSIONS.
#
# "learned"  a trainable Linear(256, d). The default, and what every result so
#            far used.
# "pca"      the top-d principal directions of the TRAINING features, frozen.
#            Optimal linear compression in the mean-squared sense.
# "random"   a fixed Gaussian projection, frozen. Johnson-Lindenstrauss:
#            approximately distance-preserving and completely arm-agnostic.
#
# WHY THIS AXIS EXISTS. At d=4 with 2 classes the trainable parameter budget of
# the "frozen backbone" experiment is:
#
#     bottleneck Linear(256, 4)  1,028      97%
#     head                          24       2%
#     classifier Linear(4, 2)       10       1%
#
# So the experiment designed to isolate the HEAD's function class is dominated
# by a 1,028-parameter learned projection that can reshape the latent space to
# suit whichever head follows - the same absorption effect measured at the
# encoder level in Q3, one layer further down. Freezing the bottleneck is the
# only configuration in which the head is the dominant learner (24 of 34
# trainable parameters, ~70%).
#
# Both frozen variants are run: if the head ordering is the same under an
# optimal projection and a random one, the result is a property of the heads.
BOTTLENECK_POLICIES = ["learned", "pca", "random", "pca_scaled", "pca_common"]   # Amendments 39, 45
BOTTLENECK_POLICY = "learned"

# ---------------------------------------------------------------- training
BATCH_SIZE = 32
MAX_EPOCHS = 100
PATIENCE = 30

LR_BACKBONE = 1e-4
LR_HEAD = 1e-3
LR_QUANTUM = 1e-3

WEIGHT_DECAY = 1e-4            # applied to EVERY arm, or to none - never split
WEIGHT_DECAY_VARIANTS = [0.0, 1e-4]   # pilot runs both as a sensitivity check

GRAD_CLIP_NORM = 20.0   # Chosen on 10 August (commit 7be3dcf) as 2x the largest p95
                        # norm seen in early runs (9.62, deep_funnel/bloodmnist; max
                        # 15.87); those runs predate the run-record system, so the
                        # figures were never recorded. Intended as a safety net, never
                        # a per-arm learning-rate multiplier - but the run records show
                        # it DID bind on Fourier heads (epoch-mean norm above 20 in up
                        # to 14% of epochs at d=8) and never on a circuit. Amendment 21
                        # (docs/analysis_plan.md) re-executes every reported run with
                        # every step recorded, and without clipping where it acted,
                        # setting this from outside; the value here is unchanged so
                        # every reported run stays reproducible.
CLASS_WEIGHT_CLIP = (0.1, 10.0)

# Checkpoints are selected on validation AUC (the primary endpoint) and, as a
# stated sensitivity check, also on Macro-F1. Selecting on F1 alone while
# reporting AUC selected checkpoints on a different metric from the one
# reported - a confound, not a preference.
SELECTION_METRIC = "auc"


def min_epochs_for(n_batches: int) -> int:
    """
    Floor on epochs before early stopping may fire, clamped to stay reachable.

    The old code used max(20, 200 // len(train_loader)). At n_per_class=5 the
    loader has a single batch, giving min_epochs=200 against max_epochs=100 --
    so the early-stop branch was unreachable and every scarce run silently
    trained the full 100 epochs. The clamp to MAX_EPOCHS // 2 fixes that.
    """
    return min(max(20, 200 // max(n_batches, 1)), MAX_EPOCHS // 2)


AUGMENT_E2E = True             # identical across arms
AUGMENT_FROZEN = False         # must be off: caching requires deterministic features

# ---------------------------------------------------------------- noise
NOISE_LEVELS = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.08, 0.10, 0.15, 0.20]
SHOT_NOISE_SHOTS = 1024

# ---------------------------------------------------------------- statistics
BOOTSTRAP_RESAMPLES = 2000
ALPHA = 0.05
FDR_METHOD = "benjamini-hochberg"
# 17 originally; +2 each from Amendments 4, 5 and 6. Every reported analysis
# passed --family-size 23 explicitly, so no published number used 17 - but the
# constant drives 04's warning text and must agree with the plan.
DECLARED_FAMILY_SIZE = 23      # docs/analysis_plan.md; pass to 04 --family-size

# ---------------------------------------------------------------- quantum
QUANTUM_DEVICE = "default.qubit"
QUANTUM_DIFF_METHOD = "backprop"   # verified: propagates input gradients; 260x
                                   # faster than adjoint at d=16 on GPU

# z_tilde = tanh(z) * ANGLE_SCALE. RY is injective on [-pi, pi], so pi/2 uses only
# half the available range and bounds what the quantum arm can resolve. An untuned
# free parameter that handicaps one arm is a fairness objection, so it is swept.
ANGLE_SCALE = torch.pi / 2.0
ANGLE_SCALE_SWEEP = [torch.pi / 2.0, torch.pi]

# Ablation only. False feeds raw z to the head, removing the bounded squashing.
# CLASSICAL ARMS ONLY: RY encoding is 2*pi-periodic, so unbounded z makes the
# quantum encoding non-injective. build_arm raises if this is violated.
USE_TANH = True

# Q4 re-uploading. R=2 with n_layers=2 gives 1 layer per encoding block:
# identical 24 parameters to quantum_vqc, spectrum 5^d = 625 vs 3^d = 81 at d=4.
VQC_UPLOADS_REUPLOAD = 2

# ---------------------------------------------------------------- runtime
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = 224


def git_sha() -> str:
    """Commit that produced a result. Written into every shard."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def set_determinism(seed: int):
    """
    Seed every RNG the pipeline touches, and pin cuDNN to deterministic kernels.

    Called once at the top of every run cell. Without this the seeds are
    decorative: shuffling, augmentation, weight init, and the VQC's parameter
    init would all draw from an unseeded global stream, so 10 seeds would not be
    10 controlled repetitions.
    """
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seeds_for(bottleneck_dim: int):
    return SEEDS_BY_DIM[bottleneck_dim]


def arms_for(bottleneck_dim: int):
    return [a for a in ARMS
            if not (a == "fourier_exact" and bottleneck_dim > FOURIER_EXACT_MAX_DIM)]


def display_name(arm: str) -> str:
    """Manuscript label for an arm. Falls back to the code name."""
    return ARM_DISPLAY_NAMES.get(arm, arm)
