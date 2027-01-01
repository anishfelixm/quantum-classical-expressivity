# Pre-Registration / Analysis Plan

**Written:** 14 August 2026
**Amended:** 17, 19, 26, 27 August 2026 — see §9. Every amendment is dated, gives a
reason, and is disclosed in the manuscript.
**Status:** must be committed BEFORE the confirmatory sweep produces any result.
**Binding on:** every number that appears in the manuscript.

---

## 0. Why this document exists

The exploratory diagnostic (1,200 + 400 runs, 10 seeds) has already been
inspected. One of the findings below — the scarcity crossover — was noticed *by
looking at the data*, not predicted in advance. It therefore cannot be claimed
on that data.

This document fixes, before any confirmatory number exists: the hypotheses, the
arms, the statistics, the correction, the decision rule, and what would falsify
each claim. Everything not listed here is exploratory and will be labelled as
such in the manuscript.

---

## 1. What is already known (exploratory — none of this is claimable yet)

| Finding | Evidence |
|---|---|
| Compression 256→4 costs ≈0.002 AUC when the encoder adapts | 144 cells |
| Encoder adaptation is large and explains that null | 1,200 cells |
| At 24 vs 24 parameters the VQC ties overall (31/40 cells) | 400 runs |
| Against a 324-parameter Fourier head over the same basis, the VQC loses on multi-class | 1,200 cells |
| **Scarcity crossover**: frozen-encoder Δ(VQC − matched) is +0.039, +0.023, −0.025, −0.023, −0.020 at n = 5, 10, 20, 50, 100 | 400 runs, **post hoc** |
| VQC Macro-F1 degrades far more than its AUC | 1,200 cells |

The crossover has a mechanism: the VQC reaches a 24-dimensional manifold inside
an 81-dimensional trigonometric span (proved analytically, verified to 1e-16).
A restricted function class regularises when data is scarce and limits when it
is not. That mechanism predicts the observed direction — but it was formulated
after seeing the pattern, so it requires independent confirmation.

**All numbers in this table were produced under Macro-F1 checkpoint selection
and are not comparable with anything produced after Amendment 2 (§9).**

---

## 2. Primary hypothesis

> **H-P.** With a frozen encoder at d=4, the quantum head's advantage over a
> parameter-matched classical head decreases monotonically with the number of
> training shots per class, being positive at extreme scarcity and negative once
> data is sufficient.

Formally, with Δ(n) = AUC(quantum_vqc) − AUC(matched_param_fullrank):

- **H-P1:** Δ(5) > 0
- **H-P2:** the slope of Δ on log₂(n) is negative

Both must hold for H-P to be supported.

### Design

| Axis | Value |
|---|---|
| Arms | `quantum_vqc`, `matched_param_fullrank` |
| Parameters | 24 each, both full-rank at d=4 |
| Encoder | frozen (`freeze_policy="all"`) |
| Bottleneck | d = 4, learned projection (`bottleneck="learned"`) |
| Datasets | all four |
| Shots/class | 5, 10, 20, 50, 100 |
| Seeds | **40** (`config.CONFIRMATORY_SEEDS`, fixed before launch) |
| Learning rate | per-arm, selected under Amendment 3 (§9) |
| Checkpoint selection | validation AUC (Amendment 2, §9) |
| Augmentation | off (required for feature caching; identical for both arms) |
| Shard namespace | `01_frozen_tuned` — never mixed with diagnostic shards |
| Runs | 4 × 5 × 2 × 40 = 1,600 |

Seeds are fixed in advance. **No interim analysis. No stopping early. No adding
seeds after seeing results.**

### Primary statistic

Nested paired bootstrap, B = 2000, resampling **both** test indices and seeds:

```
for b in 1..B:
    I_b = resample test indices with replacement
    S_b = resample seeds with replacement
    Δ_b(n) = mean_{s in S_b} [ AUC_q(s, I_b) − AUC_c(s, I_b) ]
```

Pairing is on seed: both arms see identical splits and identical initialisation
seeds, so seed-level variance largely cancels.

- **H-P1** is supported if the 95% CI on Δ(5), pooled across datasets, excludes 0
  and is positive.
- **H-P2** is supported if the 95% CI on the bootstrap slope of Δ against log₂(n)
  excludes 0 and is negative.

A Welch t-test over seeds is **not** used: it captures training variance only,
and with n_test = 156 on BreastMNIST the AUC standard error (≈0.03–0.04) exceeds
the effects at stake.

This statistic requires per-sample predictions. If
`04_statistical_analysis.py` reports `SEED-LEVEL FALLBACK IN USE`, the
pre-registered analysis has **not** been computed and no number from that run may
be quoted.

### Decision rule, fixed in advance

| Outcome | Manuscript claim |
|---|---|
| H-P1 **and** H-P2 supported | Scarcity-dependent quantum advantage, attributed to function-class restriction acting as a regulariser |
| H-P2 only | Monotone trend reported; no claim of positive advantage at any n |
| Neither | Crossover reported as an **unreplicated exploratory observation**; headline reverts to "no parameter-efficiency advantage" |

### What would falsify H-P

Δ(5) ≤ 0, or a non-negative slope. Either outcome is reported with the same
prominence as a positive one.

---

## 3. Secondary hypotheses

Declared now; each tested once; all enter the same correction family.

**H-S1 (spectral richness, Q4).** Widening the spectrum from 3^d = 81 to 5^d = 625
at identical parameter count will *hurt* at n ∈ {5,10} and *help* at n ∈ {50,100}.
Test: paired bootstrap on AUC(`quantum_reupload`) − AUC(`quantum_vqc`), frozen, d=4.
This prediction was recorded on 12 August 2026, **before** the Q4 data existed.

**H-S2 (dequantization, Q2).** The VQC does not match a direct fit over its own
function class. Test: paired bootstrap against `fourier_rff`, on the corrected
canonical-frequency implementation. Prior results used a 68-effective-dimension
basis and are superseded.

**H-S3 (calibration, Q5).** Under AWGN the VQC's Macro-F1 degrades
disproportionately to its AUC — a calibration failure, not a ranking failure.
Test: at each σ, the ratio of relative F1 loss to relative AUC loss, plus ECE and
predicted-probability spread. Arms: `quantum_vqc`, `matched_param_fullrank`,
`fourier_rff`, `linear`.

**H-S4 (encoder adaptation, Q3).** Head choice matters less when the encoder can
adapt. Test: the interaction between encoder policy and |Δ| between arms.

**H-S5 (mechanism — restriction is sufficient).** *Added 26 Aug, Amendment 4.*
If restriction rather than quantumness produces the crossover, a purely classical
head with *fewer* parameters must reproduce it. With
Δ_r(n) = AUC(`low_rank`, rank r) − AUC(`low_rank`, rank 8), frozen, d=4:

- **H-S5a:** Δ₀(5) > 0 — the most restricted classical head helps at extreme scarcity
- **H-S5b:** the slope of Δ₀ on log₂(n) is negative

Prediction recorded before `10_capacity_sweep.py` was run. A classical head at
16 parameters reproducing the quantum crossover is a **stronger** result than any
quantum advantage: it would show the effect is classically reproducible by
restriction alone.

**H-S6 (the head, not the projection).** *Added 26 Aug, Amendment 5.*
The primary contrast is unchanged in sign when the 256→d bottleneck is frozen
rather than learned. Test: Δ(5) and the log₂(n) slope recomputed under
`bottleneck="pca"` and under `bottleneck="random"`.

Motivation: with a learned bottleneck the head holds 24 of 1,062 trainable
parameters (2%); under a frozen projection it holds 24 of 34 (~70%). If the sign
of Δ survives both an optimal projection and a random one, the result is a
property of the heads and not of a 1,028-parameter learned compressor adapting to
whichever head follows it.

**H-S7 (readout richness — was the state ever used?).** *Added 27 Aug, Amendment 6.*
The project's founding hypothesis was that superposition gives access to a
2^d-dimensional state. The default readout extracts only d numbers from it —
4 out of 16 at d=4. `quantum_rich` measures every 2-local ⟨X_i X_j⟩ as well,
giving 10 observables from an **identical circuit with identical 24 parameters**.

- **H-S7a:** AUC(`quantum_rich`) − AUC(`quantum_rich_padded`) > 0, pooled
- **H-S7b:** AUC(`quantum_rich`) − AUC(`quantum_vqc`) > 0, pooled

`quantum_rich_padded` is the control. Widening the readout also widens the
shared classifier (`Linear(4,C)` → `Linear(10,C)`, 10 → 22 parameters at C=2), so
a bare rich-versus-vqc gain could be classifier capacity rather than information.
`padded` repeats the same 4 expectations to the same width: identical classifier,
zero new information. **H-S7a is therefore the informative test** and H-S7b is
reported with the parameter delta disclosed.

This does **not** escape dequantization: ⟨X_i X_j⟩ is quadratic in the amplitudes
and lies in the same 3^d span. What changes is how much of that span the
measurement reaches. Prediction recorded before the run.

---

## 4. Correction

Benjamini–Hochberg FDR at α = 0.05 across the declared family:

| Hypothesis | Tests |
|---|---|
| H-P1, H-P2 | 2 |
| H-S1, 5 shot levels | 5 |
| H-S2, 5 shot levels | 5 |
| H-S3, 4 noise levels | 4 |
| H-S4 | 1 |
| H-S5a, H-S5b *(Amendment 4)* | 2 |
| H-S6, 2 bottleneck policies *(Amendment 5)* | 2 |
| H-S7a, H-S7b *(Amendment 6)* | 2 |

**Family size = 23** (17 originally; +2 each from Amendments 4, 5 and 6).

Enlarging the family costs power on the primary test, and that cost is accepted
deliberately: an under-declared family is anti-conservative, which is the worse
error. `04_statistical_analysis.py --family-size 23` is the invocation used for
every reported table.

Anything outside this list — per-dataset breakdowns, d=8/16, adaptive-encoder
cells, the diagnostic tables, the depth and angle-scale sweeps, the tanh ablation
— is exploratory, is labelled exploratory, and is excluded from the correction
family.

---

## 5. Effect sizes and practical significance

Cohen's d accompanies every p-value. Where a difference is statistically
significant but smaller than 0.01 AUC, the manuscript will say so explicitly:
below that threshold the difference is smaller than the test-set sampling error
on the smallest dataset and carries no clinical meaning.

---

## 6. Threats to validity, and how each is handled

| Threat | Status |
|---|---|
| Unmatched parameters | Both primary arms at exactly 24, asserted in `tests/test_parity.py` |
| Rank handicap in the classical control | **Found and fixed** — full-rank variant used for confirmation |
| Parity unreachable at d>4 | **Fixed** — `low_rank` at rank 2 gives 6d parameters at any d |
| Regularization asymmetry | Identical weight decay and clipping across arms |
| Learning rate favouring one arm | **Tuned per arm** on validation, disjoint seeds (Amendment 3) |
| Gradient clipping binding per-arm | Threshold raised to 2× largest observed p95; never binds |
| Validation leakage | Val subsampled to match training scarcity |
| Non-stratified sampling | Per-class stratified draws; all classes asserted present |
| Augmentation confounded with freezing | Augmentation off on both sides of every frozen comparison |
| Undertrained quantum arm | Convergence audited: best-epoch 52.9 vs 56.9/57.9 |
| Selection metric interacting with calibration | **Fixed** — selection on AUC, F1-selection reported as sensitivity (Amendment 2) |
| **Backbone not actually frozen** | **Now proven** — `11_flow_verification.py` compares every parameter and buffer bit-exactly, with a negative control |
| **Gradients may not reach the encoder from the quantum head** | **Now proven** — per-module gradient norms and layer3 weight displacement, per arm |
| **The bottleneck, not the head, doing the work** | **Now controlled** — H-S6, frozen PCA and random projections |
| **Optimization steps confounded with scarcity** | **Measured and benign** — at n=5 one epoch is one step, so n=100 gets ~4-7x more steps. Re-running n=5 with a 1000-epoch budget left AUC unchanged (best epochs 13-65, well inside the original cap). Reported with the data. |
| **Readout discards most of the state** | **Now tested** — H-S7, with a padded control at matched parameters |
| **Anatomically invalid augmentation** | **Fixed** — horizontal flip disabled for chest radiographs (Amendment 8) |
| **Frozen projection estimated from 10 images** | **Fixed** — PCA fitted on the unlabelled training pool (Amendment 7) |
| Noise injected in wrong coordinates | Injected in physical pixel space; round-trip tested |
| Test-set sampling variance ignored | Nested bootstrap resamples test indices |
| Prediction files unreadable by the analysis | **Fixed** — one naming function shared by writer and reader; fallback loudly labelled |
| Multiplicity | BH-FDR over a declared family of 21 |
| Post-hoc hypothesis | This document, committed before confirmatory data |
| Untuned angle scale favouring one arm | Swept {π/2, π}; sweep reported |
| Circuit depth untuned | L ∈ {1,2,4} swept; selection reported |
| Simulator ≠ hardware | Finite-shot and depolarizing ablations, reported as feasibility only |
| Irreproducible runs | Exact pins, seeded RNGs, cuDNN deterministic, git SHA in every shard |

### Accepted limitations, to be stated in the manuscript

1. **No quantum advantage can be demonstrated** at 4–16 qubits on a state-vector
   simulator; the model is classically simulable by construction.
2. **Single-encoding spectrum.** Without re-uploading the spectrum is the most
   restricted possible. H-S1 probes this; a full re-uploading study is out of scope.
3. **Ceiling effects.** BloodMNIST, PathMNIST and PneumoniaMNIST sit at 0.94–0.98
   AUC at d=4, compressing the range in which any head can differ.
4. **The crossover lives where both arms perform poorly** (AUC 0.60–0.68 at n=5).
   A reviewer may fairly observe that it compares two weak models. Disclosed.
5. **One backbone, one dataset family.** ResNet-18 and MedMNIST at 28×28
   upsampled to 224 — an artificial setting for medical imaging.
6. **The diagnostic used the rank-limited control and F1 selection.** Diagnostic
   and confirmatory numbers are reported separately and never pooled.

---

## 7. Execution order

1. ~~Q4 completes~~ *(done)*
2. ~~`matched_param_fullrank` added; parity verified~~ *(done)*
3. Validity gate — must pass before any confirmatory run:
   - `pytest tests/` green, including `test_parity.py` and `test_freezing.py`
   - `11_flow_verification.py` — frozen bit-identical, negative control detects
     drift, gradient reaches the encoder from every arm
   - prediction round-trip: two cells, then `04` with **no** fallback banner
4. **This document committed.** Commit SHA recorded here: `________`
5. LR selection (`09`), per Amendment 3. Results recorded in §9.
6. Confirmatory sweep, 40 seeds, 1,600 runs, namespace `01_frozen_tuned`.
7. Q5 robustness, all four arms, all five scarcity levels, AUC + F1 + ECE at every σ.
8. H-S5 capacity sweep, H-S6 bottleneck ablation.
9. Statistics per §3–5, `--family-size 21`.
10. Figures. Manuscript.

No confirmatory analysis begins before steps 3 and 4 are complete.

---

## 8. Authorship of this plan

Drafted by the analysis assistant, reviewed and approved by the PI. Any
deviation after step 4 must be recorded as an amendment in §9, with a date and a
reason, and disclosed in the manuscript.

---

## 9. Amendments

### Amendment 1 — 17 August 2026. Q4 restricted to the frozen encoder.

**Change.** H-S1 is tested with a frozen encoder only, not both encoder regimes.

**Reason.** Q3 established that an adaptive encoder compresses head-level
differences by 3–5×, so a spectral-richness effect is only observable with the
encoder frozen. The adaptive half would have cost four additional days of compute
to measure a difference the same experiment predicts will be absent.

**Effect on claims.** H-S1 is a statement about the frozen setting. Stated as such.

### Amendment 2 — 17 August 2026. Checkpoint selection changed from Macro-F1 to AUC.

**Change.** The best epoch is selected on validation **AUC**. The F1-selected
model is still evaluated and reported as a stated sensitivity analysis.

**Reason.** The manuscript's primary endpoint is AUC, and Macro-F1 depends on the
argmax threshold. The VQC has a documented calibration failure — probability mass
collapsing toward a point — which makes its validation F1 nearly flat across
epochs, so F1-based selection was close to arbitrary *for the quantum arm
specifically*. A selection criterion that behaves differently across arms is part
of the comparison, not a neutral choice.

**Effect on claims.** Every result produced under F1 selection is **not
comparable** with results produced after this date. The affected Q4 shards were
archived to `artifacts/shards/_superseded_f1selection/` and re-run. The
diagnostic tables in §1 predate the change and are reported only as diagnostics.

### Amendment 3 — 26 August 2026. Per-arm learning-rate selection.

**Change.** Each arm's learning rate is selected from a grid rather than shared.

**Protocol, fixed before any tuning run:**

| | |
|---|---|
| Grid | {3e-4, 1e-3, 3e-3, 1e-2}, identical for every arm |
| Criterion | mean **validation** AUC, aggregated over all tuning cells |
| Tuning seeds | 90001–90005, asserted disjoint from `CONFIRMATORY_SEEDS` at import |
| Scope | frozen encoder, d=4 |
| Selection | one global LR per arm, not per cell |
| Reporting | the full LR × AUC sweep appears in the appendix, not only the winners |

**Reason.** Measured mean gradient norms at d=4 differ several-fold across arms
(quantum_vqc 0.48–0.76; linear 0.97–1.39; fourier_rff 1.27–2.55; deep_funnel
2.88–4.79). At a shared learning rate the quantum arm takes systematically
smaller effective steps, so "the VQC underperforms" and "the VQC was
under-stepped" are indistinguishable — the cheapest available objection to a
negative result.

**One global LR per arm, not per cell:** at n=5/class the validation set is 10–20
images, so per-cell selection would mostly fit noise and would let each arm
cherry-pick favourable configurations. The per-regime breakdown is reported as a
sensitivity check and is not used for selection.

**Anticipated risk, recorded in advance.** Tuning may strengthen, weaken or
eliminate the crossover. That is precisely why it runs *before* the confirmatory
sweep; doing it afterwards would mean choosing hyperparameters with knowledge of
the outcome.

**Selected values** (filled in after `09_lr_selection.py`, before step 6):

| Arm | LR | Mean val AUC |
|---|---|---|
| linear | ______ | ______ |
| matched_param_fullrank | ______ | ______ |
| fourier_rff | ______ | ______ |
| quantum_vqc | ______ | ______ |

### Amendment 4 — 26 August 2026. H-S5 added: the mechanism test.

**Change.** A capacity sweep over a classical head (`low_rank`, ranks 0/1/2/4/8)
is added as H-S5. Family size 17 → 19.

**Reason.** The paper's central claim is that the advantage is a *regularization*
effect of restriction. Every existing arm controls something adjacent —
`matched_param_fullrank` controls capacity at one fixed value, `fourier_rff`
controls function class, `quantum_reupload` controls spectral richness — but
nothing varied restriction itself. The mechanism was inferred from the crossover
and then used to explain the crossover, which is circular. H-S5 varies
restriction directly, classically, and asks whether the same crossover appears.

**Why `low_rank`.** Capacity must vary without rank varying, or the two are
confounded — the flaw in `MatchedParamHead`. `I + UVᵀ` is generically invertible
at every rank including 0, and a width-w MLP cannot go below 2d² parameters while
remaining full rank, so it cannot reach the restricted end at all.

**Prediction, recorded before the run.** Low ranks help at n ∈ {5,10} and hurt at
n ∈ {50,100}, with a negative slope. A null result refutes the regularization
explanation and the mechanism claim is revised rather than retained.

### Amendment 5 — 26 August 2026. H-S6 added: frozen-bottleneck control.

**Change.** The primary contrast is repeated under `bottleneck="pca"` and
`bottleneck="random"`. Family size 19 → 21.

**Reason.** Freezing the backbone does not isolate the head. At d=4 with two
classes the trainable budget of the "frozen" experiment is: bottleneck 1,028
(97%), head 24 (2%), classifier 10 (1%). The experiment designed to isolate the
head's function class is dominated by a learned projection forty times its size,
which can reshape the latent space to suit whichever head follows — the same
absorption effect measured at the encoder in Q3, one layer down, and previously
uncontrolled.

Under a frozen projection the head holds ~70% of trainable capacity. Two
projections are used because one alone is attackable: **PCA** is optimal linear
compression, so "the projection was badly chosen" is unavailable; **random**
(Johnson–Lindenstrauss) is arm-agnostic by construction. Agreement between them
is what makes the head ordering a property of the heads.

**Effect on claims.** If the sign of Δ(5) reverses under either frozen policy,
the primary result is reported as contingent on a learned bottleneck — which
would itself be the paper's most interesting finding, and would be stated as
such rather than buried.

### Amendment 6 — 27 August 2026. H-S7 added: readout richness.

**Change.** Two arms added, `quantum_rich` (all 2-local ⟨X_i X_j⟩ measured
alongside the singles) and `quantum_rich_padded` (the same 4 values tiled to the
same width). Family size 21 → 23.

**Reason.** The project's founding hypothesis was that superposition gives access
to a larger state. The dequantization result explains why the *function class*
is classical, but it does not address a separate and more basic point: the
default readout extracts 4 numbers from a 16-dimensional state. Twelve
dimensions are never measured at all. "We measured four numbers out of sixteen"
is not an adequate answer to a reviewer asking whether the state was used, and
the alternative costs nothing in circuit parameters.

**Why the padded control is required.** Widening the readout widens the shared
classifier from `Linear(4,C)` to `Linear(10,C)` — 10 to 22 parameters at C=2, a
35% increase in total trainable parameters under a frozen bottleneck. Without a
control, a positive result is uninterpretable. `padded` holds classifier size and
information content fixed while varying nothing, so **H-S7a (rich − padded)** is
the test that isolates measurement richness.

**Scope.** This does not escape dequantization. ⟨X_i X_j⟩ is quadratic in the
amplitudes and lies in the same 3^d span. The claim under test is about
*measurement*, not about function class, and the manuscript states that
explicitly.

### Amendment 7 — 27 August 2026. PCA fitted on the unlabelled training pool.

**Change.** For `bottleneck="pca"`, the projection is fitted on the **full
training split** at a fixed pool seed, not on the n-shot subset.

**Reason.** Measured variance retained on PneumoniaMNIST at d=4:

| regime | samples | variance retained |
|---|---|---|
| n=5 | 10 | **0.8281** |
| n=20 | 40 | 0.6065 |
| n=100 | 200 | 0.6020 |

The 0.83 is an artifact of fitting four components to ten points, not a better
projection. Fitting on the subset would therefore confound "frozen projection"
with "projection estimated from almost nothing" — precisely at n=5, which is
where the effect under test lives.

**No leakage.** Only the feature matrix is read; labels are never touched. It
also matches practice, since unlabelled medical images are cheap and labels are
not: an institution deploying this would fit its projection on everything it has
and spend its annotation budget on the classifier.

**Effect on claims.** H-S6 is now a statement about a projection fitted on
unlabelled data. Stated as such.

### Amendment 8 — 27 August 2026. Horizontal flip disabled for chest radiographs.

**Change.** `config.NO_HFLIP_DATASETS = ["pneumoniamnist"]`. Random rotation
(±10°) is retained for every dataset.

**Reason.** Mirroring a chest radiograph moves the heart to the right side. That
is situs inversus — a rare congenital condition, not a benign second view of the
same patient. Training on mirrored chests teaches the model that laterality
carries no information, and it is a standard objection from medical-imaging
reviewers.

**Scope.** Augmentation is off in `01` and `03`; it is enabled only in
`06_premise_check.py`. The affected numbers are therefore the premise-check
compression curve, which is reported as a diagnostic. BreastMNIST (ultrasound),
BloodMNIST (cell microscopy) and PathMNIST (histology) have no comparable
laterality constraint and are unchanged.

### Validity finding — 27 August 2026. Step budget is not a confound.

Not an amendment; no hypothesis or family changes. Recorded because it closes a
threat that would otherwise be an unanswered reviewer question.

At n=5 with two classes the training set is 10 images, one batch, so **one epoch
is one gradient step**. At n=100 it is seven. Models across the scarcity axis
therefore receive 4–7× different amounts of optimization, and "performance
improves with n" could partly mean "performance improves with more steps."

Re-running PneumoniaMNIST n=5 with `MAX_EPOCHS=1000`, `PATIENCE=200`:

| arm | AUC (3 seeds) | best epoch |
|---|---|---|
| quantum_vqc | 0.8817, 0.9006, 0.9153 | 43, 49, 38 |
| matched_param_fullrank | 0.8878, 0.9141, 0.9183 | 13, 15, 65 |
| linear | 0.9025, 0.8813, 0.8998 | 8, 108, 34 |

Best epochs sit well inside the original 100-epoch cap and the AUCs match the
capped runs. The extra budget changes nothing, so the confound is benign — and
now evidenced rather than assumed. Reported in Limitations with this table.

---

## Amendments written 29 September 2026

Amendments 3a and 9–11 record changes made in late August and early September
that were implemented and used but never written into this plan. Each states
the date the change was made and the date it was written. Amendments 12–14
were written **before** any of the runs they describe.

### Amendment 3a — change made 28 August; written 29 September. Learning-rate grid extended.

**Change.** Grid extended from {3e-4, 1e-3, 3e-3, 1e-2} (Amendment 3) to
{3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1}.

**Reason.** On the registered grid the selected rate sat at the upper boundary,
so the optimum was not bracketed and "the arm was under-stepped" could not be
excluded — the objection Amendment 3 exists to close. The grid was extended in
the direction of the boundary only, with the same tuning seeds (90001–90005),
cells and criterion.

**What informed the change.** Validation AUC on the tuning seeds only. No
confirmatory run existed; no test-set data was consulted.

**Result.** On the registered grid, **all four arms** selected 1e-2 — the upper
boundary. On the extended grid every optimum is interior.

| Arm | Registered-grid pick | Extended-grid pick | Mean val AUC | Changed? |
|---|---|---|---|---|
| linear | 1e-2 | **3e-2** | 0.9048 (1e-2: 0.9010) | yes |
| matched_param_fullrank | 1e-2 | 1e-2 | 0.8845 | no |
| fourier_rff | 1e-2 | 1e-2 | 0.8979 | no |
| quantum_vqc | 1e-2 | 1e-2 | 0.8785 | no |

**Consequence for the confirmatory results.** The extension changed one arm's
rate, `linear`, by +0.004 validation AUC. The primary pair (`quantum_vqc`,
`matched_param_fullrank`) and the H-S2 control (`fourier_rff`) receive exactly
the rate the registered grid alone would have selected. H-P1, H-P2 and H-S2 are
therefore invariant to this amendment.

`linear`'s selected rate lies outside the registered grid. The full sweep is
reported in the appendix. The `grid` field in `lr_selection.json` still lists
the four registered values; its `full_sweep` field holds all six and is the
authoritative record.

### Amendment 9 — change made 28 August; written 29 September. Predictions stored as float32.

**Change.** Per-sample probabilities stored as float32 rather than float16.

**Reason.** Float16 rows summed to 0.9996–1.0004, outside scikit-learn's
tolerance, so every multi-class AUC raised and the analysis silently fell back to
seed-level resampling — the statistic §2 forbids. Recomputed-versus-recorded AUC
differed by up to 4.7e-3.

**Effect.** `12_bottleneck_ablation` and `10_capacity_sweep` were re-run in
float32. Every number reported in the manuscript post-dates this change, and the
integrity check reports `max |recomputed − recorded| = 0.00e+00` on every
namespace used.

### Amendment 10 — change made 29 August; written 29 September. Conditional renormalisation.

**Change.** Stored probability rows are renormalised on load only when they
deviate from 1 by more than `RENORM_TOLERANCE = 1e-6`.

**Reason.** Unconditional renormalisation perturbed float32 scores enough to
break ties differently and shift AUC. Rows that are already valid probabilities
are now read exactly as written.

### Amendment 11 — change made 9 September; written 29 September. Explicit keying of depth and tanh.

**Change.** Circuit depth `L` and the tanh setting enter the shard key whenever
they are explicitly set, not only when they differ from the configuration default.

**Reason.** Keying against a mutable default meant the baseline of each sweep
(L=2; tanh on) carried no key, landed in a different cell from the conditions it
anchors, and could not be compared. It also meant any change to the default
would have silently turned old shards into cache hits for the new setting — the
same latent fault already fixed for learning rates.

**Effect on data.** None. `18_depth` and `20_tanh` were run after the change.

### Amendment 12 — written 29 September. What the reported analyses are.

**(a) Exploratory status, as §4 already specified.** The following are
exploratory, excluded from the confirmatory family, and labelled as such:
d=8 (`15_dim8`), d=16 (`16_dim16`), the full-data row (`17_fulldata`), depth
(`18_depth`), angle scale (`19_angle`), tanh (`20_tanh`), hardware noise (`07`),
Lipschitz constants (`08`), and the leave-one-dataset-out analysis.

**(b) Per-dataset cells are exploratory.** §4 excludes per-dataset breakdowns from
the family. The per-cell tables printed by `04_statistical_analysis.py` are
per-dataset breakdowns. In particular, "BloodMNIST, n=5, Δ = +0.0446" is an
exploratory observation, not a confirmatory result.

**(c) A correction error, found and fixed.** `benjamini_hochberg` used the
declared family size as m even when more tests had been computed, which is
anti-conservative. It affected every table with more than 23 cells: `20_tanh`
(100 cells), `19_angle` (40), and `12_bottleneck` cross-condition tables. m is now
`max(declared, computed)`; the declared size is a floor, never a ceiling. The
affected tables are re-run, and only the corrected values are reported. No table
with 23 or fewer cells changes, including the primary per-cell table.

**(d) The confirmatory table did not exist.** §4 specifies one test per declared
hypothesis, pooled across datasets, with a single BH correction over 23.
`13_family_table.py` produces that table. It is the only source of confirmatory
p-values in the manuscript.

### Amendment 13 — written 29 September, before the runs. Completing the confirmatory family.

Audit of the 23 declared tests:

| Test | Status on 29 Sept | Action |
|---|---|---|
| H-P1, H-P2 | computed | — |
| H-S1 ×5 | **not run under the final protocol** | run now |
| H-S2 ×5 | **`fourier_rff` never run in the confirmatory namespace** | run now |
| H-S3 ×4 | **v1 noise sweep invalid** (below) | run now |
| H-S4 | **not run under the final protocol** | run now |
| H-S5a/b, H-S6 ×2, H-S7a/b | data exist | assembled by `13_family_table.py` |

**H-S1.** `quantum_reupload` added to `01_frozen_tuned`, the same 40 confirmatory
seeds, learning rate inherited from `quantum_vqc` (1e-2) under
`config.LR_INHERITANCE`. One test per shot level: pooled nested bootstrap on
AUC(`quantum_reupload`) − AUC(`quantum_vqc`). Prediction unchanged from
12 August: hurts at n ∈ {5, 10}, helps at n ∈ {50, 100}.

**H-S2.** `fourier_rff` added to `01_frozen_tuned`, 40 confirmatory seeds, tuned
learning rate 1e-2. One test per shot level: pooled nested bootstrap on
AUC(`quantum_vqc`) − AUC(`fourier_rff`). The hypothesis is that the VQC does not
match a direct fit over its own function class, i.e. the contrast is negative.

**H-S3.** The v1 sweep (`03_robustness`) added Gaussian noise to the network
input after 28→224 upsampling and after grayscale→RGB replication. That is a
valid perturbation, applied identically to every arm, so arm-versus-arm
comparisons in v1 are fair — but it is not a model of sensor noise: it gives 64
independent draws per native pixel, and three per pixel on single-channel data,
most of which the ResNet stem averages away. Separately, three arms that H-S3
does not use (`low_rank`, `quantum_rich`, `quantum_rich_padded`) had no tuned
learning rate and trained at the 1e-3 default; the four H-S3 arms were correctly
tuned. The v2 sweep (`03_robustness_v2`) injects noise at native resolution and
channel count and assigns every arm a declared rate. **v2 is the version reported
for H-S3.** v1 is retained, and disclosed as an earlier input-perturbation variant.

The statistic is pinned now, before the v2 data exist. The registered wording is
"the ratio of relative F1 loss to relative AUC loss"; a ratio is undefined as the
relative AUC loss approaches zero, which it does at small σ by construction. The
difference carries the same claim and is defined everywhere:

    G(σ) = [F1(0) − F1(σ)] / F1(0)  −  [AUC(0) − AUC(σ)] / AUC(0)

H-S3 at σ ∈ {0.05, 0.10, 0.15, 0.20}: G_vqc(σ) > 0, pooled nested bootstrap
across datasets. Four tests, as registered. G for `matched_param_fullrank`,
`fourier_rff` and `linear`, and the contrast G_vqc − G_mpfr, are reported
alongside as exploratory. ECE and probability spread are reported descriptively.

**H-S4.** Legacy adaptive-encoder runs predate Amendment 2 and learning-rate
tuning and are not used. New namespace `25_encoder`: `quantum_vqc` and
`matched_param_fullrank`, both freeze policies in one namespace so frozen and
adaptive are paired on seed, tuned rates, 10 seeds (`ALL_SEEDS`), d=4, no
augmentation on either side. Statistic pinned now:

    I = mean over (dataset, n) of |Δ_frozen| − |Δ_adaptive|,   Δ = AUC(vqc) − AUC(mpfr)

nested bootstrap resampling test indices and seeds within each cell. Supported if
the 95% CI on I is positive.

**Family size remains 23.** It is not reduced for any reason.

### Amendment 14 — written 29 September, before the run. Ansatz check; and follow-ups deliberately not run.

**E1 — Ansatz** (`21_ansatz`, 10 seeds, exploratory). `quantum_basic`
(BasicEntanglerLayers ×6, 24 parameters) against `quantum_vqc`
(StronglyEntanglingLayers ×2, 24 parameters). Motivated by the literature — a
published QCNN study reports that performance varies with the circuit — not by
any pattern in our data. Both ansätze sit behind the same single-upload
AngleEmbedding(Y), so both occupy the same 3^d span; this tests whether the
conclusion depends on which coefficient manifold inside it is reached.
*Prediction:* no pooled difference at any n. Corrected by BH within the analysis;
not a member of the confirmatory family.

**Considered and deliberately not run.** The exploratory depth sweep showed
L=2 is not the best depth for the quantum arm on BloodMNIST (both L=1 and L=4
did better at n ≥ 10), and the tanh ablation showed the control's largest tanh
cost at BloodMNIST n=5, the one cell with an exploratory quantum advantage.
Parameter-matched comparisons at L=1 and L=4, and a primary contrast without tanh
on the control, were designed and then **not run**: each would be a comparison
chosen after seeing the data and aimed at the pattern that prompted it. Held-out
seeds guard against seed noise, not against that selection. L=2 remains the
pre-registered depth because it is the only depth at which the VQC and the
classical control have identical parameter counts (24 = 24). The depth and tanh
sweeps are reported as exploratory, with these patterns stated plainly, and
matched comparisons at other depths are named as future work.

### Amendment 15 — written 1 October 2026, before any family-level analysis. How the confirmatory table is computed.

Every choice below is fixed before `13_family_table.py` is run for the first
time. Recorded honestly: per-cell and per-regime H-P, H-S5, H-S6 slope and H-S7
results have been seen; H-S1, H-S2, H-S3 (v2) and H-S4 results have not.

**One statistic per declared test, one correction.** `13_family_table.py`
computes exactly the 23 tests of §4 and applies Benjamini–Hochberg once across
them, m = 23. A test whose data are missing or incomplete is reported as
*not computed*; m is not reduced.

**Verdict.** A test is *supported* when its BH-adjusted p ≤ 0.05 **and** the
observed effect lies in the predicted direction. The unadjusted 95% CI is
reported alongside. This applies §4 to every member of the family, H-P1
included: H-P1's verdict depends on where its p-value ranks among the 23.

**p-values** use the +1 correction, p = 2·min((k≤0 + 1)/(B+1), (k≥0 + 1)/(B+1)),
so no p-value is exactly zero. Slightly conservative; it changes only effects
whose bootstrap distribution lies entirely on one side of zero.

**All statistics are nested bootstraps** (§2): every replicate resamples test
indices and seeds within each cell, with equal weight per cell, B = 2000.

- **H-P2** is the slope of pooled Δ(n) on log₂ n computed *inside* the nested
  bootstrap. `04_statistical_analysis.py` computed H-P2 by resampling the four
  per-dataset deltas at each n, which ignores test-set and seed variance — not
  the §2 statistic. Both are reported; the nested one is the confirmatory value.
- **H-S1, H-S2:** pooled Δ(n) across datasets at each n — five tests each.
- **H-S3:** G_vqc(σ) pooled across all 20 dataset × n cells, one test per
  σ ∈ {0.05, 0.10, 0.15, 0.20}; test indices and seeds resampled jointly across
  σ = 0 and σ, so each G is paired.
- **H-S4:** I pooled across all 20 cells; frozen and adaptive share resampled
  test indices and seeds.
- **H-S5a:** Δ₀(5) pooled across datasets. **H-S5b:** nested slope of Δ₀.
- **H-S6:** one test per frozen policy. §3 names both Δ(5) and the slope; the
  test statistic is **Δ(5)**, the sign-bearing quantity that H-P1 itself tests,
  and the slope is reported descriptively. Supported if Δ(5) > 0 under that
  policy.
- **H-S7a, H-S7b:** pooled across all 20 dataset × n cells — the only reading
  of "pooled" that yields one test each.

**Completeness.** Every test requires all 20 cells, or all 4 cells for
per-regime tests, with the full planned seed set. Partial data are reported as
incomplete, never analysed.

### Amendment 16 — written 3 October 2026, before the runs. A powered follow-up to H-S6, and the function-class control for re-uploading.

**Status of what follows.** Neither item is a member of the confirmatory
family, and neither changes any verdict in it. H-S6's confirmatory verdict —
*not supported* — is fixed. Both items are reported alongside the family table
with their own correction.

**(a) Why H-S6 needs a follow-up.** H-S6 was run in `12_bottleneck`: 5 seeds,
at the default learning rate 1e-3, because that experiment never received the
tuned rates. The exploratory companion analysis showed that the same
experiment could not detect the n=5 advantage even under its own *learned*
bottleneck (+0.030, 95% CI [−0.020, +0.088]). H-S6's null was therefore
uninformative: the test lacked the power to see the effect it was testing for.

**Design.** The primary's protocol exactly, with one thing changed:
`quantum_vqc` and `matched_param_fullrank`, d=4, frozen backbone, all 40
`CONFIRMATORY_SEEDS`, learning rate 1e-2 for both arms, bottleneck frozen as
PCA (fitted on the unlabelled full training split, Amendment 7) or as a random
Johnson–Lindenstrauss projection (seeded per run). Namespace
`26_bottleneck_tuned`. The learned-bottleneck reference is the primary itself
(`01_frozen_tuned`), identical in seeds, cells, rate and code path.

**Stated limitation.** The rate 1e-2 was selected with a learned bottleneck.
It is not re-tuned for the frozen policies; it is identical for both arms, so it
cannot favour either, but the absolute performance under a frozen bottleneck
may not be optimal.

**Statistic.** Δ(5) under each frozen policy, pooled across datasets, nested
bootstrap exactly as in Amendment 15; BH across the two policies (m = 2).
Per-n rows and the slope are descriptive.

**Prediction.** Under both frozen policies Δ(5) is **not** positive — the
interval includes zero or lies below it — that is, the n=5 advantage depends on
the learned bottleneck. Basis: the exploratory point estimates in
`12_bottleneck` (learned +0.030, PCA −0.028, random −0.055 at n=5).

**(b) E7 — the function-class control for the re-uploading VQC.** H-S1
showed re-uploading beats the single-encoding VQC at n ≥ 10, and an exploratory
contrast showed it beats the matched classical control at four of five n. The
single-encoding VQC has a function-class control (H-S2, `fourier_rff`): a direct
fit over its own trigonometric span, which beat it at n ≥ 10. The re-uploading
VQC has none. The test suite verifies its output lies in the {−2..2}^d span to a
residual below 1e-8, so the control is `fourier_rff_r2`: all 312 canonical
frequencies of {−2..2}^4, 624 features, 2,500 parameters — a direct fit, not
parameter-matched, exactly as `fourier_rff` is for H-S2. Added to
`01_frozen_tuned` with the same 40 seeds, rate inherited from `fourier_rff`
(1e-2). Exploratory, motivated by the data, and labelled so.

**Statistic.** Pooled Δ(n) = AUC(`quantum_reupload`) − AUC(`fourier_rff_r2`) at
each n; BH within the analysis (m = 5).

**Prediction.** Δ(n) < 0 at n ≥ 10, mirroring H-S2: the re-uploading VQC does
not match a direct fit over its own function class.

### Amendment 17 — written 6 October 2026, before the run. A powered follow-up to H-S5.

**Status.** Not a member of the confirmatory family; changes no verdict in it.
H-S5's confirmatory verdict — *not supported* — is fixed. Reported alongside it.

**Why.** H-S5 ran in `10_capacity` at the default rate 1e-3 with 10 seeds —
outside the primary's protocol, exactly as H-S6 did before Amendment 16. Its
interval for Δ₀(5), [−0.0380, +0.0114], excludes a restriction effect as large
as the primary advantage (+0.0142) but not a smaller one. Amendment 16 placed
one mechanism test on the primary's protocol; this places the other there too.

**Design.** `low_rank` at rank 0 (8 parameters) and rank 8 (72 parameters), d=4,
frozen backbone, learned bottleneck, all 40 `CONFIRMATORY_SEEDS`, rate 1e-2
(inherited from `matched_param_fullrank` under `config.LR_INHERITANCE`).
Namespace `27_capacity_tuned`. The feature cache for these seeds and cells
already exists from the primary, so no backbone pass is repeated.

**Statistics.** Mirroring H-S5a and H-S5b: Δ₀(5) = AUC(rank 0) − AUC(rank 8),
pooled across datasets, and the slope of Δ₀ on log₂ n, both by the nested
bootstrap of Amendment 15; BH across the two (m = 2).

**Prediction.** No restriction effect: Δ₀(5) is not positive and the slope is
not negative. Basis: the original H-S5 (Δ₀(5) = −0.0124, slope +0.0029).

---

## Results of the pre-specified follow-ups — recorded 11 October 2026

Recorded after the runs. Nothing above this line has been edited since it was
written; each prediction stands exactly as dated. Neither follow-up is a member
of the confirmatory family, and no confirmatory verdict changes.

### Amendment 16(a) — H-S6 follow-up (`26_bottleneck_tuned`, run ended 4 October)

| Bottleneck | Δ(5) | 95% CI | p_adj (m = 2) |
|---|---|---|---|
| frozen PCA | −0.0301 | [−0.0421, −0.0179] | 0.002 |
| frozen random | −0.0190 | [−0.0321, −0.0063] | 0.005 |

Δ is negative at every n under both policies. **Prediction confirmed** ("not
positive"): the n=5 advantage depends on the learned projection.

### Amendment 16(b) — E7 (`01_frozen_tuned`, `quantum_reupload` − `fourier_rff_r2`)

Δ(n) = +0.0150, +0.0148, +0.0029, −0.0002, −0.0038 for n = 5, 10, 20, 50, 100;
the intervals exclude zero at n = 5, 10 and 100. **Prediction (Δ < 0 at n ≥ 10)
not confirmed:** wrong in sign at n = 10, null at 20 and 50, held only at 100.

### Amendment 17 — H-S5 follow-up (`27_capacity_tuned`, run ended 6 October)

Δ₀(n) = AUC(`low_rank` rank 0) − AUC(`low_rank` rank 8):

| n | 5 | 10 | 20 | 50 | 100 |
|---|---|---|---|---|---|
| Δ₀ | +0.0097 | +0.0118 | +0.0041 | +0.0019 | +0.0059 |
| 95% CI | [+.0007, +.0187] | [+.0035, +.0205] | [−.0031, +.0111] | [−.0040, +.0076] | [+.0016, +.0102] |

| Test (BH m = 2) | Estimate | 95% CI | p | p_adj | Rule's label |
|---|---|---|---|---|---|
| H-S5a: Δ₀(5) > 0 | +0.00973 | [+0.00069, +0.01874] | 0.037 | 0.074 | no restriction effect |
| H-S5b: slope < 0 | −0.00160 | [−0.00369, +0.00051] | 0.143 | 0.143 | no restriction effect |

**Prediction ("Δ₀(5) not positive and slope not negative") — not cleanly
confirmed.** Neither test survives correction, so the decision rule returns "no
restriction effect". But the point estimate of Δ₀(5) moved from −0.0124 in the
original H-S5 to +0.0097, its unadjusted interval excludes zero, and the smaller
head is ahead at every n. The accurate summary:

1. A **scarcity-dependent** benefit of restriction is not supported in either
   run (slope +0.0029, then −0.0016, both intervals spanning zero).
2. A **scarcity-independent** benefit of a smaller head, of up to about
   0.019 AUC at n = 5, is not established after correction and is not excluded.
3. Restriction is therefore **neither established nor excluded** as a
   contributor to the H-P1 advantage (+0.0142), which lies inside that range.
   Earlier documents that called restriction "refuted" overstated the original
   H-S5, whose interval [−0.0380, +0.0114] never excluded an effect of this
   size. That wording is withdrawn.
4. The contrast is between two classical heads. It measures whether restriction
   helps a classical head under this protocol; it does not measure the VQC.


---

## Records of 13 October 2026

Recorded after the reporting analyses; nothing above is edited.

**§7 step 4 — the commit SHA left blank.** This plan was first committed as
`d6e37db` on 17 August 2026 (written 14 August; git verifies only the commit
date). Amendments 4–8 were committed in `ec5cae6` on 27 August, and the file did
not change again until `bd833ba` on 30 September. The confirmatory sweep's
first run was at 19:15 UTC on 31 August, on commit `9dcda12`, whose copy of this
plan contains §2–§4 and Amendments 1–8. Every later experiment ran on a commit
whose copy of this plan already contained its amendment; the table is in
`docs/RESULTS.md` §6.6.

**§6, accepted limitation 4, is inaccurate for the confirmatory data.** It
states that both primary arms sit at AUC 0.60–0.68 at n = 5; that range came
from the diagnostic runs. Confirmatory means at n = 5 are 0.66–0.67
(BreastMNIST), 0.74–0.79 (BloodMNIST), 0.83–0.84 (PathMNIST) and 0.89–0.90
(PneumoniaMNIST). The manuscript reports the confirmatory values.

**H-S3's wording.** The registered sentence calls the F1 collapse "a
calibration failure, not a ranking failure". The test statistic G is unchanged
and its verdict stands. The descriptive ECE promised by Amendment 13 shows the
VQC's calibration error is the lowest or within 0.005 of the lowest of seven
heads at every σ, so "calibration failure" is not supported; the manuscript
calls it decision-threshold degradation.

**Noise model in `07`.** The depolarizing channel is applied once per qubit
after the variational block. AUC invariance holds for that model and not for
noise after every layer (`tests/test_independent_theory.py`). The manuscript
names the model.

---

## Amendment 18 — written 15 October 2026, before the run. The compression check, repeated in the study's own setting.

**Status.** Exploratory. Not a member of the confirmatory family; changes no
verdict in it. Reported in full whatever it shows.

**Why.** The compression check in `docs/RESULTS.md` §3 (`06_premise_check.py`,
commit `538d8361`, 10–12 August) predates this plan and used the end-to-end
protocol of that date: the backbone's layer3 trainable (rate 1e-4),
augmentation on (random rotation of ±10° and horizontal flip on every dataset —
including chest radiographs, since it predates Amendment 8), head and projection
at the then-default rate 1e-3, 3 seeds, and only n = 100 and full data. Every
reported comparison in this study uses a frozen backbone and no augmentation.
With a trainable layer3 the backbone can compensate for a narrow projection, so
that check cannot show how much a 4-dimensional projection of FROZEN features
loses, and it says nothing about n ≤ 50, where the primary effect lives. The
mismatch was found during manuscript verification on 15 October. This design
and its predictions are written before any run of it.

**Design.** `src/01_frozen_backbone_ablation.py`, namespace
`29_compression_frozen`:

| Axis | Value |
|---|---|
| Arm | `linear` (identity head: projection → tanh·π/2 → shared classifier) |
| Backbone | frozen, cached features, no augmentation |
| Projection | learned, width d ∈ {4, 256} — the only thing that differs within a pair |
| Training size | n ∈ {5, 10, 20, 50, 100} per class, and full data (PathMNIST capped at 10,000, as in `17_fulldata`) |
| Datasets | all four |
| Seeds | 10, `config.ALL_SEEDS` (passed explicitly: `config.seeds_for` has no entry for d = 256) |
| Learning rate | the identity head's tuned rate, 3e-2, for both widths (`--use-tuned-lr`) |
| Runs | 4 × 6 × 2 × 10 = 480 |

Within a pair the seed, the split, the cached features and the code path are
identical; only the projection width differs.

**Statistic.** Per dataset × size cell, cost = AUC(d = 256) − AUC(d = 4), by the
nested bootstrap of `04_statistical_analysis.py --compare-key dim
--compare-values 256 4` (test images and seeds resampled), Benjamini–Hochberg
within the analysis (m = 24). Means over the four datasets at each size are
reported descriptively.

**Predictions.**

- **P1.** At n = 100 and with full data, the point estimate of the cost is below
  0.02 AUC on every dataset, as in the earlier check.
- **P2.** At n ≤ 20, the cost averaged over the four datasets is not positive:
  the 256-dimensional projection has 65,792 parameters against 1,028 to fit
  from the same labels.

**What each outcome means for the manuscript.** If P1 holds, the manuscript may
say that compressing frozen features to d = 4 costs little at those sizes. If it
fails on a dataset, the manuscript says that d = 4 is a material constraint on
that dataset with frozen features and does not call compression "nearly free".
P2 is reported as confirmed or not, with the per-dataset values. In every case
the earlier end-to-end check is reported only as context, with its protocol
stated.

**Stated limitation.** The rate 3e-2 was tuned at d = 4 and is not re-tuned for
d = 256. It is identical for both widths.

---

## Amendment 19 — written 15 October 2026, before the run. Does the 100-epoch budget bind at n = 5?

**Status.** Exploratory. Not a member of the confirmatory family; changes no
verdict in it. Reported in full whatever it shows.

**Why.** At n = 5 an epoch is one or two optimisation steps, so the 100-epoch
cap allows at most 200 steps. The only evidence that the cap does not bind is
the "Validity finding — 27 August" above: PneumoniaMNIST only, 3 seeds, three
arms, at the default rate of that date (1e-3), run by editing `config.py`. It
has no script and no log in the repository, and it predates the tuned rate the
primary comparison used. The manuscript cites it. This repeats it under the
final protocol, on every dataset, with records. Found during manuscript
verification on 15 October; written before any run of this design.

**Design.** `scripts/run_budget_check.py`, namespace `30_budget_check`. It runs
`src/01_frozen_backbone_ablation.py` unchanged, with `config.MAX_EPOCHS` raised
from 100 to 1,000 and `config.PATIENCE` from 30 to 200 in-process. Everything
else is the primary protocol: `quantum_vqc` and `matched_param_fullrank`,
frozen backbone, d = 4, learned projection, n = 5, tuned rate 1e-2
(`--use-tuned-lr`), the first ten confirmatory seeds (`config.ALL_SEEDS`), all
four datasets. 80 runs. Each run is paired with the `01_frozen_tuned` run of the
same dataset, seed and arm: same split, initialisation, features and rate.
Because `config.min_epochs_for` clamps at `MAX_EPOCHS // 2`, the minimum before
early stopping rises from 50 epochs to 200 (one training batch) or 100 (two).

**Statistics** (`scripts/analyse_budget_check.py`; descriptive). Per dataset and
arm: mean test AUC under each budget and the mean paired change. Per arm, pooled
over datasets with equal weight: the mean paired change (1,000-epoch minus
100-epoch) with a 95% percentile interval from a bootstrap over seeds within
datasets (B = 2000). Δ(5) = AUC(`quantum_vqc`) − AUC(`matched_param_fullrank`),
pooled, under each budget, with the same bootstrap. Seeds only, not test images:
this checks a protocol constant and enters no test family.

**Predictions.**

- **P1.** For each arm, the pooled change in AUC from the longer budget is
  smaller than 0.01 in absolute value.
- **P2.** Δ(5) is positive under the 1,000-epoch budget.

**What each outcome means for the manuscript.** If P1 fails for an arm, the
100-epoch cap was binding for that arm at n = 5; the manuscript says so in
Methods and Limitations, and the confirmatory verdicts, which were computed
under the declared protocol, stand as declared. If P2 fails, the manuscript
states prominently that the n = 5 advantage does not survive a longer training
budget. Incomplete cells, if compute ends first, are reported as incomplete with
their seed counts.

---

## Records of 15 October 2026 — Amendments 18 and 19 after their runs; corrections found in verification

Recorded after the runs. Nothing above this line is edited. Both amendments ran
on commit `75ad1667`. Logs: `logs_stats_compression_frozen.txt`,
`logs_stats_budget_check.txt`, `logs_paper_facts.txt`,
`logs_independent_theory.txt` (archive `v54_logs_2026-10-15.tgz`, SHA-256
`5d89ac773805c3e08faa22ad2d435a8f3d00be063102a0754594d33ca7b32b10`).

### Amendment 18 — compression with frozen features (`29_compression_frozen`, 480 runs)

Cost = AUC(d = 256) − AUC(d = 4), `linear` arm, 10 seeds, nested bootstrap
(`04 --compare-key dim --compare-values 256 4`), BH within the analysis
(m = 24). Integrity: 480 runs re-scored, maximum difference 0. Bold: 95%
interval excludes zero and BH-adjusted p ≤ 0.05.

| Dataset | n = 5 | 10 | 20 | 50 | 100 | full |
|---|---|---|---|---|---|---|
| BloodMNIST | **+0.0550** | **+0.0180** | **+0.0201** | **+0.0239** | **+0.0211** | **+0.0217** |
| PathMNIST | **+0.0232** | **+0.0180** | **+0.0126** | **+0.0046** | +0.0029 | +0.0012 |
| BreastMNIST | +0.0308 | −0.0083 | +0.0145 | −0.0017 | −0.0004 | +0.0161 |
| PneumoniaMNIST | +0.0036 | +0.0027 | −0.0047 | +0.0002 | −0.0000 | −0.0022 |

Mean over datasets: +0.0281, +0.0076, +0.0106, +0.0068, +0.0059 at
n = 5, 10, 20, 50, 100 (full data: +0.0092). Slope on log₂ n −0.00405
[−0.00797, −0.00032].

- **P1 fails on BloodMNIST** (+0.0211 at n = 100, +0.0217 with full data, both
  above 0.02). It holds on the other three datasets.
- **P2 fails.** The mean cost at n ≤ 20 is positive at every size (+0.0281,
  +0.0076, +0.0106), not ≤ 0.

As the amendment specified: the manuscript says that d = 4 is a material
constraint on BloodMNIST with frozen features, does not call compression
"nearly free", and reports the earlier end-to-end check only as context, with
its protocol. Exploratory observation, found by looking and not tested:
BloodMNIST, where compression costs most, is also the dataset that carries
the H-P1 advantage.

### Amendment 19 — the 100-epoch budget at n = 5 (`30_budget_check`, 80 runs)

All 80 runs trained at (1e-2, 1e-2). All 80 stopped early, at 201–455 epochs;
none reached 1,000.

- **P1 holds.** Pooled change (1,000 − 100 epochs): `quantum_vqc` +0.0012
  [−0.0000, +0.0027]; `matched_param_fullrank` +0.0021 [+0.0002, +0.0042].
- **P2 holds.** Δ(5) on the same ten seeds: +0.0314 [+0.0111, +0.0551] at
  100 epochs, +0.0305 [+0.0101, +0.0540] at 1,000.

On BreastMNIST and PneumoniaMNIST the mean selected epoch is the same under
both budgets (14.3 and 29.4; 15.3 and 17.8). A longer run can only select the
same or a later epoch, so the selected epoch is the same in every one of those
40 runs. Mean test AUC agrees to four decimals, consistent with the
1,000-epoch runs repeating the 100-epoch runs exactly over their shared
epochs.


### Corrections and open items found during manuscript verification

The manuscript was checked line by line against the code, the committed logs
and the run records. Each claim and its source is listed in
`docs/CLAIMS_LEDGER.md`. These items affect this plan or its records.

1. **Reordered pairs under per-layer noise: 7 of 1,770, not 24.**
   - `scripts/print_independent_theory.py` prints the quantity that
     `tests/test_independent_theory.py` asserts on, with the test's own
     circuit, inputs and readout vector (seed 1). The count is 7 of 1,770 at
     p = 0.05.
   - Over 1,000 random readout vectors the count has median 10, 5th–95th
     percentile 1–25 and maximum 39, and is zero for 22 of them.
   - "24" matches no recorded run.
2. **The stated basis of the clip threshold was never written to a file.**
   - `config.py` says the threshold of 20 is twice the largest
     95th-percentile norm seen in early runs (9.62, `deep_funnel` on
     BloodMNIST; maximum 15.87).
   - Git dates the threshold to 10 August, 19:30 (commit `7be3dcf`). The
     shard system that records runs was first committed at 23:55 that day
     (`3e67091`). So those early runs predate any run record.
   - `scripts/verify_claims.py` (section D) searches every shard folder,
     archive and log on the pod for them anyway.
   - The manuscript does not rest on these values. Amendment 21 records the
     norm of every optimisation step of every reported run.
3. **The pre-tuning gradient norms of Amendment 3** ("quantum_vqc 0.48–0.76;
   linear 0.97–1.39; fourier_rff 1.27–2.55").
   - The diagnostic runs (`01_frozen`, frozen backbone, rate 1e-3) carry
     per-epoch pre-clip norms for these arms.
   - `scripts/verify_claims.py` (section C) recomputes the per-dataset and
     per-n means. Until it confirms the source, the manuscript does not quote
     the ranges.
   - The tuning records (`09_lr_selection`, 1e-3) give overall means of 0.632
     (VQC), 0.739 (identity), 1.112 (matched) and 2.734 (Fourier).
4. **Run-record facts** (`scripts/check_paper_facts.py`, `logs_paper_facts.txt`):
   - The early-stopping rule as written matches every run in every
     namespace, except the nine shards of `13_stepbudget` (the 27 August
     check, run at a different budget).
   - Every learning rate in the manuscript's table is the rate recorded.
   - The 100-epoch cap was reached by 57–63% of the runs in `01_frozen_tuned`
     (median selected epoch 79–90), and by 71 of the 80 full-data runs.
   - The epoch-mean pre-clip norm exceeded 20 in:

     | Arm | Epochs above 20 | Maximum |
     |---|---|---|
     | `fourier_rff_r2` | 1,053 of 70,673 | 61.5 |
     | `fourier_rff`, d = 4 | 4 of 69,306 | 26.2 |
     | `fourier_rff`, d = 8 | 2,466 of 17,200 | 112.0 |
     | `fourier_rff`, d = 16 | 428 of 3,613 | 79.6 |
     | `fourier_rff` in `20_tanh` | 1 epoch | — |
     | `linear`, d = 256 (`29_compression_frozen`) | 4 of 20,708 | — |

   - Epoch means came close to 20 elsewhere:
     - `low_rank` rank 8 in `27_capacity_tuned`: 19.9;
     - the matched head with a trainable layer3 in `25_encoder`: 18.3;
     - the matched head in the primary namespace: 15.0.
   - Because only epoch means were recorded, no arm is cleared step by step.
5. **Statements in the manuscript draft that the audit found inaccurate.**
   Each is corrected in the manuscript; the ledger gives the source of each
   correct value.
   - The PennyLane span residuals were 4×10⁻¹⁶ to 4×10⁻¹⁵, not "6×10⁻¹⁶ to
     2×10⁻¹⁵".
   - The NumPy re-derivation residuals were 3.4×10⁻¹⁵ (single encoding),
     1.7×10⁻¹⁵ (two-qubit readout) and 3.4×10⁻¹⁵ (re-uploading), not
     2/2/4×10⁻¹⁵.
   - Adjoint and backpropagation gradients agree to a relative 4×10⁻⁷, not
     3×10⁻⁷.
   - The full-data PathMNIST subsample has 10,002 images, not 10,000:
     per-class rounding of 10,000 × class share.
   - The early-stopping floor takes the values 50, 40, 33, 28 and 20, not
     only 50 and 20.
   - Shot-noise "retention 0.989–1.005" is a ratio of cell means; single runs
     range more widely.
   - The 27 August budget check is replaced by Amendments 19 and 20.

---

## Amendment 20 — written 15 October 2026, before the run. Does the 100-epoch budget bind at any n, for any arm, or with full data?

**Status.** Exploratory sensitivity analysis. Not a member of the confirmatory
family; changes no verdict in it; reported in full whatever it shows. Written
after every primary result was known, which is why it is exploratory. Its
motivation is the training dynamics in the run records (item 4 above), not the
outcome of any contrast.

**Why.**
- Most primary runs, and 71 of 80 full-data runs, reached the 100-epoch cap,
  with validation AUC still improving late.
- Amendment 19 covered only n = 5 and only two arms.
- H-P2, H-S1, H-S2, E7 and the full-data result are all decided where the cap
  binds most.

**Design.** `scripts/replay.py --budget 1000:200`, target `B_<source>`.
- Each run repeats a recorded run with identical keys, re-executed by the code
  of the commit that recorded it (a git worktree).
- `config.MAX_EPOCHS` is set to 1,000 and `config.PATIENCE` to 200
  in-process. Nothing else changes, clipping included.
- The minimum-epoch floor follows `MAX_EPOCHS // 2`, as in Amendment 19.

| Block | Source | Arms | n | Seeds | Runs | Partner (100 epochs) |
|---|---|---|---|---|---|---|
| primary | `01_frozen_tuned` | all five | 5–100 | `config.ALL_SEEDS` (10) | 1,000 | the recorded run |
| full data | `17_fulldata` | `quantum_vqc`, `matched_param_fullrank` | full | its 5 seeds | 40 | `R_17_fulldata` (same GPU, Amendment 21) |

The recorded full-data runs ran on CPU. Their 100-epoch partner is therefore
their GPU re-execution, so that the two budgets differ in nothing else.

**Statistics** (`scripts/analyse_budget.py`):
- The confirmatory nested bootstrap of `13_family_table.py`, B = 2000, with
  the same draws under both budgets. Every change therefore has a paired
  interval.
- (1) Epochs run and selected, and runs reaching 1,000 epochs, per arm and n.
- (2) Pooled AUC change per arm and n.
- (3) Δ under each budget, and its change, for VQC − matched, re-upload − VQC,
  VQC − Fourier, re-upload − Fourier {−2..2}^d and re-upload − matched, per n;
  plus the slope of VQC − matched.
- (4) Full data: AUC per arm and dataset under each budget, and pooled
  VQC − matched under each (descriptive).

**Integrity checks before the analysis.** All 2,400 shards present, each with
its predictions file; one git SHA across all of them; the analysis log must not
contain `SEED-LEVEL FALLBACK IN USE`.

**Predictions.**
- **P1.** For every arm at every n, |pooled change| < 0.01.
- **P2.** Wherever a contrast's 100-epoch interval on these ten seeds excludes
  zero, its 1,000-epoch estimate has the same sign.
- **P3.** The VQC − matched slope is negative under the 1,000-epoch budget.
- **P4.** With full data, pooled VQC − matched is not positive under either
  budget.

**Conditional extension, fixed now.** If P1 fails for any arm at any n, the
same re-execution at 1,000 epochs is run for the follow-up namespaces whose
arms and sizes match the failure: `26_bottleneck_tuned`, `27_capacity_tuned`
and `14_readout`, ten seeds. They are analysed the same way.

**What each outcome means for the manuscript.**
- **P1 fails:** Methods and Limitations state the size of the change and where
  it occurs.
- **P2 fails:** the manuscript states, beside the confirmatory verdict and
  with the same prominence, which contrast does not survive the longer budget.
- **P3 fails:** the manuscript states that the shrinking of the advantage
  depends on the 100-epoch budget.
- **P4 fails:** "absent with full data" is withdrawn.

Confirmatory verdicts stand as computed under the declared protocol. Nothing
is replaced.

**Stated limitations.**
- Ten seeds (five at full data), not forty.
- d = 8 and 16, the ablations and the noise sweep stay at 100 epochs unless
  the conditional extension triggers.

---

## Amendment 21 — written 15 October 2026, before the run. Every reported training run re-executed, step by step; clipping removed where it acted.

**Status.** A reproducibility audit plus an exploratory sensitivity analysis.
It changes no confirmatory verdict, and is reported in full whatever it shows.

**Why.**
- Methods says clipping at 20 never acts as an arm-specific learning rate.
  The records show the epoch-mean norm above 20 in Fourier heads and never in
  a circuit (item 4 above).
- The records hold epoch means only, so no arm can be cleared step by step.
- The threshold's stated basis was never recorded (item 2).
- The trained weights of the reported models were never stored. Any question
  about the trained models themselves (Amendments 22 and 23) needs them back.

**Design.** `scripts/replay.py`.
- **Re-execution at the original protocol (`--clip 20`, target `R_<source>`).**
  - Each recorded run is executed again by the code of the commit that
    recorded it (`--code-at`, a git worktree), through the same `run_cell` of
    the same study script, with arguments reconstructed exactly from the
    run's keys.
  - In-process recorders (`scripts/recorders.py`) keep the pre-clip norm of
    every optimisation step and the AUC-selected trained weights. They change
    no computation.
  - Each re-execution is compared with its record: every number in the two
    records (timings excepted) and every stored test probability.
- **Sources.**
  - Through `01`: `01_frozen_tuned`, `14_readout`, `15_dim8`, `16_dim16`,
    `17_fulldata`, `18_depth`, `19_angle`, `20_tanh`, `21_ansatz`,
    `25_encoder`, `26_bottleneck_tuned`, `27_capacity_tuned`,
    `29_compression_frozen`.
  - Through their own scripts: `03_robustness_v2`, `09_lr_selection`,
    `10_capacity`, `12_bottleneck`.
  - This is every namespace from which the manuscript reports a number,
    except the pre-plan compression check (`06_premise`, reported only as
    context) and E8 (`28_latent_saturation`, itself a re-execution).
- **Unclipped re-execution (`--clip inf`, target `U_<source>`)** of every run
  whose `R_` record shows a step above 20 or a non-finite norm. Clipping at
  20 changes a step only when its norm is at least 20. A run with no such
  step is therefore identical with or without clipping, and needs no
  unclipped counterpart.
- **Gate.**
  - Before anything long is launched, one cheap run per configuration of
    every source and commit is re-executed (`replay.py --quick`).
  - Wave 1 starts only if every one is bit-identical to its record.
  - `17_fulldata` is exempt: it ran on CPU and is re-executed on GPU, so it
    is reported as a cross-device comparison, not an identity test.
- **Order** (`scripts/plan_v57_jobs.py`; jobs start in this order):
  1. `R_01_frozen_tuned`;
  2. Amendment 20 primary block;
  3. `R_` of 26, 27, 14, 03, 10, 12, 25;
  4. `R_` of 15, 16, 21, 18, 19, 20, 29, 09;
  5. Amendment 23;
  6. `R_17_fulldata` and Amendment 20's full-data block;
  7. then wave 2, the `U_` runs.

**Statistics** (`scripts/analyse_replay.py`):
1. **Identity.** Per source: re-executed, identical, different, with the
   first differing field.
2. **Steps.** Per source, arm, configuration, dataset and n: runs with a step
   above 20, steps above 20, and the largest step norm.
3. **Unclipped condition.** For each source, a read-only view `X_<source>` of
   hard links is built: the `U_` run where clipping acted, the recorded run
   otherwise.
4. **Recomputation.**
   - Every analysis of `13_family_table.py` (all 23 tests) and of
     `14_exploratory_table.py` is recomputed on the views, with the same
     bootstrap draws as on the recorded namespaces. Each change therefore has
     a paired interval.
   - The family's verdicts follow, BH m = 23.
   - Analyses whose namespaces contain no run in which clipping acted are
     unchanged by construction, and are reported as such.
5. **Learning-rate selection** recomputed on `X_09_lr_selection`.
6. **Everything else.** For every other source, the number of changed runs.
   Where any changed, its reported numbers are recomputed on the view by the
   script that produced them.

**Integrity checks before the analysis.** All 2,400 shards present, each with
its predictions file; one git SHA across all of them; the analysis log must not
contain `SEED-LEVEL FALLBACK IN USE`.

**Predictions.**
- **P1.** Every re-execution except `17_fulldata` is bit-identical to its
  record.
- **P2.** No step of any `quantum_vqc` or `quantum_reupload` run exceeds 20.
- **P3.** No confirmatory verdict changes when clipping is removed.
- **P4.** E7's pattern is unchanged: the sign at each n, and whether the
  interval excludes zero.
- **P5.** Amendment 18's P1 and P2 outcomes are unchanged.
- **P6.** The selected learning rate of every arm is unchanged.

**What each outcome means for the manuscript.**
- **P1 holds:** Methods states that every reported run was re-executed
  bit-for-bit, with the count.
- **P1 fails:** the runs that differ, and by how much, are reported. The
  identity argument for the unclipped condition is withdrawn for their
  sources, and those sources' `U_` and `R_` runs are compared directly.
- **Clipping acted in a contrast** (on one arm or both): the unclipped result
  is reported beside the recorded one with the same prominence.
  - A registered confirmatory verdict stands as registered. If the unclipped
    verdict differs, the abstract and conclusion use the weaker of the two.
  - For exploratory analyses (E7, d = 8 and 16 absolute AUCs, compression),
    the text describes the unclipped result, with the clipped one beside it.
- **Methods** reports the step-level clipping facts as measured, and drops
  the unverifiable basis.

**Stored for every re-executed run:**
`artifacts/step_norms/<namespace>/<shard>.npz` and
`artifacts/weights/<namespace>/<shard>.pt`, named in the shard's `recorded`
field.

---

## Amendment 22 — written 15 October 2026, before any trained weights exist. Sensitivity of the trained heads.

**Status.** Exploratory; descriptive.

**Why.** The manuscript's sensitivity result was measured at initialisation
only, because no trained weights had been kept. Amendment 21 regenerates them.

**Data.**
- The `R_03_robustness_v2` weights: seven heads at d = 4, four datasets,
  n = 5–100, ten seeds. These are the heads of the noise analysis.
- The `R_15_dim8` and `R_16_dim16` weights of `quantum_vqc` and `low_rank`.

**Measure.** The estimator of `src/08_lipschitz.py`, applied to each trained
head (projection and classifier excluded):
- 512 inputs, 32 random unit directions per input, ε = 1e-3, the largest
  finite-difference ratio;
- divided by the largest absolute head output over the same inputs.

It is computed on two input sets:
- (a) uniform on [−π/2, π/2]^d, as at initialisation;
- (b) the run's own test latents: the squashed projection of the test images,
  from its saved projection and the cached features, up to 512 of them.

**Reported.** The mean per head, per input set and per n, and the paired ratio
VQC / matched per run.

**Prediction.** The VQC's normalised sensitivity exceeds the matched head's on
both input sets (pooled paired ratio above 1), as at initialisation.

---

## Amendment 23 — written 15 October 2026, before the run. Hardware feasibility of the models as trained in the study.

**Status.** Exploratory feasibility; no classical counterpart; descriptive.

**Why.** The hardware analysis (`07_hardware_noise`) trained its circuits at
the default rate of 1e-3, not the tuned 1e-2 of every reported comparison. Its
noise model also acted only at the end of the circuit, where the AUC is
invariant by construction.

**Design.**
- **(a)** `scripts/replay.py --hardware-tuned`: every cell of
  `07_hardware_noise` is re-run by `07` with the rate set to 1e-2 in-process,
  in namespace `33_hardware_tuned`. Cells:
  - BreastMNIST and PneumoniaMNIST at n ∈ {5, 100}, five seeds;
  - the BloodMNIST cell.

  Shots {exact, 8192, 1024, 256, 64}; end-of-circuit depolarising
  p ∈ {0, 0.001, 0.005, 0.01, 0.05}; up to 500 test images. The weights are
  kept.
  - Consistency check: those weights are compared with the `R_01_frozen_tuned`
    weights of the same dataset, n and seed, which come from the same
    protocol.
- **(b)** Depolarising noise after every layer, on the trained weights from
  (a).
  - It is applied with the independent NumPy simulator of
    `tests/test_independent_theory.py`, at the same p values and on the same
    test images.
  - The simulator must first reproduce the PennyLane head outputs of those
    weights to within 1e-6, or (b) is not reported.

**Predictions.**
- (i) At 1,024 shots, the cell-mean AUC is between 0.98 and 1.02 of exact.
- (ii) End-of-circuit noise leaves binary AUC exactly unchanged.
- (iii) Per-layer noise at p ≤ 0.01 changes binary AUC by less than 0.005 in
  every cell.

---

## Records of 16 October 2026 — the gate, before wave 1

Written after the gate and before any wave-1 run. Nothing here changes a
reported number, a hypothesis, an arm or a statistic.

**Gate (J = 3; J = 8 had been killed by the pod's 16 GiB memory limit).**
20 of 22 checks passed. Two failed, for two different reasons:

1. **`03_robustness_v2` — an error in the replay script, not in the runs.**
   `03`'s `main()` passed the tuned rate as both `lr_head` and `lr_quantum`
   for every arm, and the record stores both under `"lr"`. The key carries
   `lrq` only for circuit arms, and the replay adapter took the rates from the
   key, so for classical arms it passed `lr_quantum=None`. Classical arms have
   no quantum parameter group, so the value does not enter training, but the
   stored field differs and the comparison correctly reported it. The adapter
   now passes exactly the recorded `"lr"` values. The re-run gate decides
   whether that was the only difference.

2. **`09_lr_selection` at `8c80cce` — the feature cache.** The differing run
   (`breastmnist`, n = 5, seed 90001, `linear`, 3e-4) is line `[1/960]` of
   `logs_lr.txt`: the first run of the sweep, preceded by three data-load
   lines. It built the feature cache for that dataset, n and seed.
   `01.get_cached_features` builds a missing cache by constructing the
   ResNet-18 (torchvision), whose random initialisation draws from the global
   PyTorch stream before the pretrained weights are loaded. The head is then
   initialised from the same stream (`build_arm` does not re-seed it). A run
   that finds the cache on disk skips that draw. So a cache-building run's
   head starts from a different, equally random, point of the seeded stream.
   The replay found the cache on disk; the original did not.

**Scope, from the original logs** (`scripts/predict_cold_runs.py`,
`docs/cold_cache_prediction.json`, written now from the committed logs).
Cache-building runs among the reported namespaces:

| log | source | commit | runs | built the cache |
|---|---|---|---|---|
| `logs_confirm.txt` | `01_frozen_tuned` | `9dcda129` | 1,600 | 600 — every `quantum_vqc` run of the 30 seeds outside `ALL_SEEDS` (the first arm run for each new dataset, n and seed) |
| `logs_lr.txt` | `09_lr_selection` | `8c80cce7` | 960 | 60 — `linear` at 3e-4, the first run of each dataset, n and seed |
| `logs_compression_frozen.txt` | `29_compression_frozen` | `75ad1667` | 479 logged | 19 |
| `logs_full.txt` | `17_fulldata` | `e07459a5` | 80 | 20 (cross-device; see below) |
| every other reported log (19 logs) | | | 17,640 | 0 |

**What this means for the results: nothing changes.** Each of these runs was
initialised from the seeded stream, by a draw that depends on neither the data
nor the arm; it is as valid a repetition as any other. Every reported number
was computed from the records, and Section F of `verify_claims.py` reproduced
the published family table exactly from them. What it changes is how a run is
reproduced: a cache-building run is reproduced only if its cache is absent
again.

**What it means for the gate.** The quick sets draw the first seed of
`ALL_SEEDS`, which never built a cache in the confirmatory sweep, so the gate
did not test this case except by accident in `09`. The gate is extended
before wave 1 (below).

**Procedure from now on** (`replay.py`, "FEATURE-CACHE STATE").
- Each run is first re-executed in the state its log line predicts: **cold**
  (the cache is rebuilt for that run in a private temporary folder, which is
  then deleted; the shared cache is never written) or **warm** (the cache on
  disk is read). Runs with no log line start warm.
- If that execution is not identical, the other state is tried once. The
  record keeps the state that reproduced the run, the logs' prediction and
  every attempt.
- On a cold execution, the rebuilt features are compared bit for bit with the
  cache file. If they differ (a different device or library), the file's
  features are used, since those are the ones the original run computed and
  saved, and the record says so.
- `U_` (unclipped) runs use the state their `R_` run established, so `U_`
  and `R_` differ only in the clip.
- `B_` (1,000-epoch) runs are now checked, not just executed. Up to the epoch
  at which the reference run stopped, a long run is the same computation (the
  scheduler's patience is a constant 15, independent of the budget), so every
  per-epoch series must agree bit for bit over those epochs. A long run that
  fails this is retried in the other cache state once.
- `17_fulldata` ran on CPU and is re-executed on GPU, always warm. Identity
  is not expected there (Amendment 21); its `B_` runs are checked against
  `R_17` on the same GPU.

**Prediction P0** (added to Amendment 21's P1–P6, before any of these runs):
every run the logs show building its cache is reproduced bit for bit in the
cold state, and every run they show reading it, in the warm state.
`analyse_replay.py identity` tabulates prediction × state used × verdict.

**Gate additions.**
- One cheapest predicted-cold run per source and commit (`gate_cold_*`): it
  must be bit-identical.
- The `B_` gate now applies the epoch-by-epoch check.

**Clipped side of the clipping contrast.** As Amendment 21 already specifies
for the case where P1 fails, the contrast is computed against `R_` wherever a
namespace has any run that did not reproduce its record. Where every run
reproduced its record, `R_` and the record are the same numbers.
`analyse_replay.py results` applies this rule namespace by namespace and says
which side it used.

**Parallelism.** Each job holds about 3.2 GB; the pod's limit is 16 GiB.
Wave 1 runs with J = 4. A job killed for memory is marked FAIL in
`logs_v57/status.txt`; launching the wave again re-runs only what is missing.

**Methods text that follows from this (one sentence, factual):** "Runs that
built the feature cache drew the head's initialisation after the backbone's
constructor had consumed random numbers; the replay script reproduces them by
rebuilding the cache (Section X: n of n runs re-executed bit for bit)."

---

## Records of 17 October 2026 — wave 1 under way; amendments written before their runs

**Wave 1, interim** (`analyse_replay.py identity`, 17 October 00:30 IST; 311 jobs
finished, 8 marked FAIL and under diagnosis):
- `01_frozen_tuned`: **4,000 of 4,000 re-executions bit-identical** to their
  records, every metric and every stored test probability. The 600 runs the
  logs show building their feature cache were reproduced in that state, every
  one; the 3,395 the logs show reading it, in that state; 5 with no log line,
  warm.
- Every other source re-executed so far (813 runs): identical. P0 and P1 hold
  so far.
- `17_fulldata` on GPU differs from its CPU records, as Amendment 21 expected.

### Amendment 25 — the full-data runs re-executed on the device that recorded them

**Why.** `17_fulldata` ran on CPU. Its GPU re-execution cannot be bit-identical,
so it cannot show the step norms of the reported full-data runs themselves.
Re-executed on CPU, it can.

**Design.** `replay.py` run with CUDA hidden (`CUDA_VISIBLE_DEVICES=`) trains on
CPU and writes `C_17_fulldata`. The planner adds these 80 runs as tier 7, plus a
gate check (`gate_cpu_*`). Cache state as predicted by the logs (20 runs built
their cache: the first arm, `quantum_vqc`, of each dataset and seed).

**Prediction.** Every `C_17_fulldata` run is bit-identical to its record.
- **If it holds:** the full-data runs join the identity count, and their step
  record is that of the reported runs.
- **If it fails:** `17_fulldata` stays as Amendment 21 treats it, a GPU
  comparison. Its clipping contrast is `U_17` against `R_17`, both on the GPU.

**Unchanged:** the budget check's partner for full data stays `R_17` (same GPU).

### Amendment 22 — analysis details fixed before any analysis
`scripts/analyse_trained_heads.py`.
- **Faithful rebuild.** Each model is rebuilt with the code of the commit that
  trained it, and its weights are loaded.
- **Integrity check.** A run is used only if the rebuilt model reproduces the
  test probabilities its re-execution stored:
  - within 1e-5 for `R_15` and `R_16`, which stored them from the same cached
    features;
  - within 1e-4 for `R_03`, which stored them from images, so only the
    floating-point order differs.
  Runs that fail are listed and excluded, never repaired.
- **Pairing.**
  - `R_03`: `quantum_vqc` with `matched_param_fullrank`.
  - `R_15` and `R_16`: `quantum_vqc` with `low_rank`, the parity control
    defined at every d.
- **Pooled ratio.** The geometric mean over runs of S(VQC)/S(partner), with the
  share of runs above 1, per input set and per n.

### Amendment 23 — analysis details fixed before any analysis
`scripts/analyse_hardware_tuned.py`.
- **Simulator convention check.** Before the trained weights exist,
  `scripts/check_simulator.py` checks the NumPy simulator against PennyLane on
  random weights, noise-free and with per-layer depolarising noise. It must
  agree within 1e-6 on both.
- **Per-run requirement, unchanged.** On each trained model, the simulator must
  agree with the PennyLane head within 1e-6.
- **Weight-consistency partner.** The `R_01_frozen_tuned` `quantum_vqc` run with
  the same dataset, n and seed, at `lrh = lrq = 1e-2`, frozen backbone, learned
  projection and default settings.
- **Prediction (iii) is evaluated on cell means**, as worded.
- **Two further outputs.**
  - The simulator's end-of-circuit AUC against 07's recorded AUC, as a sanity
    check.
  - The original 1e-3 cells beside the tuned ones, descriptively.

### Amendment 24 — gradient variance at initialisation (barren plateaus)
**Why.**
- The table in `MATH_VERIFICATION.md` §7 has no producing script. It is
  withdrawn there.
- The loop's logged `quantum_grad_var` is the variance across one circuit's
  parameters within a step, which is not the barren-plateau quantity.

**Design** (`scripts/barren_plateau.py`).
- The quantity: the variance over initialisations of the derivatives of a cost
  with respect to the circuit parameters.
- The head: the project's `VQCHead` at d ∈ {4, 8, 16} and L ∈ {1, 2, 4}.
- Initialisations, 200 draws each:
  - the project's N(0, 0.1²);
  - uniform on [0, 2π).
- Inputs: one fixed batch of 32 latents drawn uniformly from the head's
  operating range.
- Cost: the batch mean of ⟨X₀⟩.

**Integrity checks before the analysis.** All 2,400 shards present, each with
its predictions file; one git SHA across all of them; the analysis log must not
contain `SEED-LEVEL FALLBACK IN USE`.

**Predictions.**
- **P1.** Under uniform initialisation at L = 4, the variance is lower at
  d = 16 than at d = 4.
- **P2.** The project's initialisation gives a larger variance than uniform
  initialisation at every (d, L).

**Status.** Exploratory; reported only as context for the d = 16 results.

### Corrections
- **Fig. 2 fit residual.** It is 2.15×10⁻¹⁵ at the fit points and 2.33×10⁻¹⁵ on
  the plotted grid (`figure_data.json`). The text says "below 3×10⁻¹⁵", not
  "≤ 2×10⁻¹⁵".

### Literature check of 17 October

**Method.** Web search over 2025–2026 for hybrid quantum heads on medical
images, matched classical baselines, dequantization and inductive-bias
explanations. Each item was read from its abstract or record page, except one
the server refused (below).

**Newly found, to cite and position against.** None reports this paper's
result: an advantage attributed, under exact parameter parity and
function-class controls, to the learned projection rather than the circuit.

| Item | What it reports | How it relates to this paper |
|---|---|---|
| arXiv:2607.21186 (Rubiños Rodríguez et al., Jul 2026), "Do emulated quantum circuits change what CNNs look at?" | Parameter-matched hybrid vs CNN on retinal OCT and OASIS-1 MRI; the hybrid leads at about 800–2,000 images, the lead narrows and reverses with more data; removing entanglement changes little; "inductive bias" offered as an untested interpretation | The closest empirical pattern (an advantage that shrinks with data). This paper tests the attribution with function-class controls and frozen-projection controls instead of offering it as interpretation. |
| arXiv:2610.17722 (Yamaoka, Chan, Mitarai, 13 Oct 2026), "Representation Geometry and Inductive Biases in Quantum Classifiers across Classical Visual Benchmarks" | Quantum classifiers on strong classical feature extractors; effectiveness depends on input-representation geometry and data scale | The closest conceptual neighbour. It does not report parameter-parity or function-class controls in its abstract. |
| arXiv:2609.24666 (Anthony et al., Sep 2026) | QCNN in the small-data regime, digits and BreastMNIST; a parameter-matched CNN near chance on digits; on BreastMNIST every classical baseline beats the QCNN | Agrees that low parameter count alone does not explain generalisation, and that generalisation is not quantum advantage. |
| *Electronics* 15(20) 4723 (Oct 2026), "Two methodological pitfalls in matched-parameter quantum–classical benchmarking" | Class-imbalance collapse; readout offset at initialisation that no circuit parameter can recentre | Both are already controlled here: balanced n-shot training sets, class weights, AUC as the primary metric, and a shared classifier with a bias term after every head. To be stated in Methods. |
| *Quantum Mach. Intell.* 8:96 (2026), Barbato et al. | Knowledge distillation into a 233-parameter hybrid student, MNIST/Fashion-MNIST; gains attributed to Hilbert-space embedding without a function-class control | An example of the attribution this paper's controls test. |
| Zenodo 10.5281/zenodo.23207872 (Oct 2026) | Code for "dressed quantum heads on frozen biomedical transformers", text classification, pre-registered protocol | Convergent practice; different modality. No results on the record page. |

**Not read.** arXiv:2610.16153, "Architectural Robustness to Label Noise Using
Variational Quantum Circuits for Medical Image Classification" (Oct 2026). The
server refused the request (rate limit). It must be read before submission.

**Verdict.** Nothing found makes the paper unpublishable or pre-empts its
contribution.
- The field is converging on matched baselines, so "we matched parameters" is
  not a contribution.
- The distinct parts remain:
  - exact parity at three dimensions;
  - function-class controls for both encodings;
  - capacity accounting and the frozen-projection result;
  - one pre-registered confirmatory family;
  - every reported run re-executed bit for bit.
- The check is repeated in the week of submission (`WORK_REMAINING.md` item 12).

---

## Records of 20 October 2026 — wave 1 status; how the remaining runs are scheduled

**Wave 1 so far.**
- Every `R_` source except full data is complete: 20,120 of 20,120
  re-executions bit-identical to their records.
- P0 holds for every source. All 699 runs the logs predicted to have built
  their cache were reproduced in that state.
- The 8 FAIL lines in `logs_v57/status.txt` are from the first gate run of
  15 October, when 8 parallel jobs exceeded the memory limit. Every one of those
  checks passed when re-run; no wave job has failed.

**The hardware runs (Amendment 23) stalled.**
- One run took 1,039 minutes. The same cell took about 15 minutes in the
  original 07 run (`logs_hwnoise.txt`: 20 runs in about 5 hours).
- Four ran at once, each with 257 threads, and the pod's memory stood at 16.4
  of 17.2 GB.
- These jobs are stopped. Nothing they would have written exists yet, so
  nothing is lost.
- The full-data jobs queued behind them had not started.

**From now on, each kind of run has its own job list** (`launch_v57.sh` modes):
- `wave1`: the remaining `R_` and `B_` runs, on GPU.
- `cpu17`: Amendment 25, on CPU, one process at a time, as the original ran.
  Its thread count is left at the default, because the original's was.
- `hardware`: Amendment 23, with 8 threads per job (`OMP_NUM_THREADS=8`).
  - The thread count changes only the floating-point order of the CPU
    evaluation.
  - No identity is tested for these runs: they train at a different rate by
    design.
  - The setting is recorded here before the runs.
- `wave2`: the unclipped runs, after wave 1.

No design, prediction or analysis changes.

### Literature addendum — 20 October 2026: arXiv:2610.16153, read in full

Epa et al., "Architectural Robustness to Label Noise Using Variational Quantum
Circuits for Medical Image Classification", arXiv:2610.16153v1 (12 October
2026, AAAI format).

**What it does.**
- A frozen ViT-B/16 feeds a trainable 768 → 8 linear bottleneck, then an
  arctan squashing, then an 8-qubit VQC (single angle encoding, L = 4, ⟨X⟩ and
  ⟨Z⟩ readout), then a linear classifier.
- Six MedMNIST multi-class sets with symmetric and instance-dependent label
  noise; three seeds; no significance tests.
- The control shares everything and replaces only the 8 → 16 map with a ReLU
  layer, at about the same parameter count.

**What it finds.**
- On clean labels the two heads are indistinguishable.
- Under label noise the VQC head degrades less, by 10.8 points on PathMNIST at
  50% noise.
- The authors explain this by the single-encoding circuit's restricted
  frequency support, {−1, 0, 1} per coordinate. They state that they do not
  test whether it is quantum: "isolating that question against
  smoothness-matched classical heads is the direct extension of this work".
  Their future work names exactly two tests:
  - whether "other restricted-spectrum heads reproduce it classically";
  - whether data re-uploading erodes it.

**Relation to this paper.**
- It is the closest work found. It does not pre-empt this paper; it argues the
  same mechanism and leaves open the test this paper runs.
  - This paper's function-class controls (`fourier_rff`, `fourier_exact`,
    `fourier_rff_r2`) are the classical restricted-spectrum heads it calls for.
  - The re-uploading arm and E7 are its second test.
- The settings differ: data scarcity here, label noise there. Both point to
  the restricted function class rather than quantum computation.
- It should be cited in the introduction and Related Work as independent,
  concurrent support for the attribution, with the difference in what was
  tested stated plainly.
- **Sensitivity.** It reports the trained VQC head as two to four times *less*
  sensitive than its ReLU control, by a ratio of output change to input
  change. That ratio is not normalised by output range. This paper's
  initialisation result, normalised by output range, finds the VQC *more*
  sensitive, and `08_lipschitz.py` explains why the unnormalised ratio is not
  comparable across heads. Amendment 22 measures trained heads under both
  views (L_max and |out|max are both stored per run), so the paper can report
  both and say why they differ.
  - This is reported, not used to change Amendment 22: its prediction and
    statistic stay as written.

---

## Records of 22–23 October 2026 — analyses after the pod was withdrawn

The pod was taken away on 21 October. The analyses ran on Google Colab (CPU,
High-RAM) from the backups on Drive (`replay_backup_2026-10-21.tgz`, SHA-256
`16b3bf8b…2fdb2c68`; `repo_2026-10-21.bundle`). Nothing was trained except
where stated. Nothing above this line is edited.

**Count correction.** The Records of 20 October say "20,120 of 20,120
re-executions bit-identical". The complete identity table
(`logs_stats_replay_identity.txt`) gives **20,220 of 20,220** for every source
except full data, and **20,300** recorded runs in all, including the 80
full-data runs. The earlier figure was a summing error. The manuscript uses
20,220 and 20,300.

**Amendment 21 — outcomes.**
- P0 holds (all 699 predicted cache-building runs reproduced cold). P1 holds
  for every GPU-recorded source (20,220 of 20,220).
- `C_17_fulldata` (Amendment 25): 4 of 80 re-executed, 4 identical. The rest
  are to be run on Colab CPU; see the schedule below.
- P2 fails: 59 circuit runs had a step above 20 (largest norm 134.9, in a
  `quantum_vqc` run with the backbone's layer3 trainable).
- Clipping acted in 1,998 of 20,300 runs, mostly of Fourier heads; in the primary
  namespace in 677 of 800 `fourier_rff_r2` runs.
- P3 holds: 0 of 23 confirmatory verdicts change. H-S4 moves from −0.0048
  (p_adj 0.121) to −0.0089 (p_adj 0.055), still not supported; every other
  family estimate moves by at most 0.0002.
- P4 fails: E7 without clipping is +0.0278*, +0.0176*, +0.0083*, +0.0019,
  −0.0035* at n = 5…100 (recorded: +0.0150*, +0.0148*, +0.0029, −0.0002,
  −0.0038*). The change at n = 20 makes the interval exclude zero.
- P6 holds: no selected learning rate changes.
- P5 (Amendment 18 outcomes) and item 6 ("everything else"): computed by
  `scripts/part3_colab.py` (13, 14, 15 and the plot script on two mirrored
  artifact folders, clipped and unclipped) and `scripts/part2_colab.py` with
  `scripts/fast04.py` (the five 04 tables the manuscript uses: depth ×2, angle,
  tanh, compression). Results to be recorded when they arrive.

**Amendment 20 — outcomes.**
- P0: every `B_01` run (1,000) and every `B_17` run (40 of 40, checked on
  22 October against `R_17`) repeats its partner bit for bit over the
  partner's epochs.
- P1 fails for `fourier_rff_r2` (+0.0174 at n = 10, +0.0102 at n = 50); holds
  for every other arm and n.
- P2 holds. P3 holds (slope −0.00681 at 1,000 epochs).
- **P4 fails on its point estimates.** Pooled full-data VQC − matched is
  +0.0004 [−0.0081, +0.0131] at 100 epochs and +0.0074 [−0.0009, +0.0199] at
  1,000 (GPU, 5 seeds). As the amendment specified, "absent with full data"
  is withdrawn; the manuscript says "not detected".
- Recorded on CPU, the same 80 runs gave −0.0068 [−0.0175, +0.0053]. The
  device alone moved this five-seed estimate by 0.007.

**Amendment 22 — prediction holds** (pooled ratios: d = 4 (a) 2.743, (b) 1.820;
d = 8 2.523, 2.584; d = 16 2.223, 2.027).

**Amendment 23.** (i) holds (0.9877–0.9995). (ii) fails on strict equality:
binary AUC changed in 4 of 20 runs, by at most 1.11×10⁻¹⁶ (per-run values in
`analysis_part2.tgz`, part_c.txt). (iii) holds. Weights identical to `R_01` in
21 of 21.

**Amendment 24.** P1 holds; P2 fails (the project's initialisation gives the
smaller variance in 8 of 9 configurations).

**Errors in the Colab analysis of 22–23 October, and what was kept.**
- Part 2 recomputed 04's per-cell tables for 17 sources. Most of those tables
  are not where the manuscript's numbers come from; those come from 13, 14,
  15 and the plot script. Only five 04 tables are used (depth ×2, angle, tanh,
  compression). Part 3 and part 3b replace part 2's section A.
- 18 of part 2's 04 outputs were cut off by two Colab restarts, and the
  runner still marked them done. Those files are not used. The runner now
  counts a file as done only if 04 exited with code 0.
- Kept from part 2: B (above) and C (above), and three complete 04 outputs
  (d8, d16, full data), which are exploratory.
- **Exploratory observation (found by looking, not tested):** at d = 8,
  VQC − `fourier_rff` grows without clipping (BloodMNIST n = 5: +0.135 →
  +0.201). Clipping acted in all 200 `fourier_rff` runs at d = 8.

**fast04.** `scripts/fast04.py` runs 04 unchanged except for the AUC inside its
two bootstrap loops, which is computed from the resample's weights (exact
weighted Mann–Whitney; differs from scikit-learn only in the last rounding,
≤ 3.3×10⁻¹⁶ on test data). Same random draws. On a synthetic namespace its
output was identical line for line to 04's (B = 200). Every call checks its
first replicate against scikit-learn (tolerance 1e-12). It changes how fast
the statistic is computed, not the statistic.

**Schedule.**
- The `C_17_fulldata` re-execution (76 runs) starts 24 October on Colab CPU.
  It begins with a one-hour pilot: re-run one of the 4 runs already identical
  on the pod, in the recorded environment (Python 3.10, torch 2.4.1, numpy
  1.26.4). If the pilot is not bit-identical, Colab cannot test Amendment 25,
  and the manuscript states 4 of 80 with the reason.

### Part 3b — the five 04 tables, recorded and unclipped (23 October, 16:26 IST)

`analysis_part3b.tgz`; `scripts/part2_colab.py` with `PART2_ONLY=angle,tanh,
depth_4v2,depth_1v2,compression` and `scripts/fast04.py`. All 10 outputs exited
0; no seed-level fallback; fast04's per-call AUC check passed in every call and
its three function checks found no difference from 04.

**Reproduction of the reported logs (clipped side).** 209 rows compared with
`logs_stats_angle_v2`, `logs_stats_tanh_v2`, `logs_stats_depth` (both halves)
and `logs_stats_compression_frozen`. Estimate, interval and verdict are identical
in all 209. In 30 rows the p-value differs by 0.001 (one bootstrap replicate;
adjusted values by up to 0.004): a replicate whose delta is exactly zero under
the exact rank AUC is ±10⁻¹⁷ under scikit-learn's trapezoid. No verdict depends
on it.

**Unclipped vs clipped (exploratory).**
- Depth (L = 4 − L = 2, L = 1 − L = 2): identical verdicts; cell means change
  by less than 0.0001.
- Angle scale: π helps the VQC in 3 cells either way; it hurts the matched
  head in 6 cells unclipped (5 recorded): PathMNIST n = 50 becomes −0.0300
  [−0.0657, −0.0004]. Largest change in a cell mean 0.0046.
- tanh: one change, `fourier_rff` PneumoniaMNIST n = 20 becomes "no tanh
  better (negligible)", +0.0050. The manuscript's statements (MLP and
  low-rank heads helped on the multi-class sets, matched head mostly
  unaffected) are unchanged.
- Compression (Amendment 18), unclipped: BloodMNIST +0.0559, +0.0207, +0.0205,
  +0.0237, +0.0211, +0.0214 (all significant); PathMNIST +0.0232, +0.0179,
  +0.0126 (significant), +0.0042, +0.0030, +0.0019; BreastMNIST +0.0308,
  −0.0083, +0.0001, −0.0038, +0.0022, +0.0115; PneumoniaMNIST +0.0036,
  +0.0027, −0.0049, −0.0000, −0.0001, −0.0012 (n = 5, 10, 20, 50, 100, full).
  Means +0.0284, +0.0082, +0.0071, +0.0060, +0.0065. One verdict changes:
  PathMNIST n = 50 is no longer significant (+0.0046 → +0.0042).
- **Amendment 21 P5 holds:** Amendment 18's P1 still fails on BloodMNIST
  (0.0211 and 0.0214 > 0.02) and holds elsewhere; P2 still fails (mean cost
  positive at every n ≤ 20).

### Part 3 — the reporting scripts on the clipped and unclipped folders (24 October)

`analysis_part3.tgz` (clipped folder) and `analysis_part3u_1.tgz` (unclipped
folder); `scripts/part3_colab.py`. Steps 13, 14 and 15 exited 0 on both. The plot
script failed on both (exit 1): it reads 13's per-cell caches, which lived on the
Colab machine and were lost when it restarted overnight; only 13's log was on
Drive. That is a fault of the runner, not of any statistic. In its place, 13's
`primary` group was recomputed on both folders (`scope_clip.json`,
`scope_unclip.json`), and the per-dataset and leave-one-out values were taken
from those caches with the plot script's own `Group` class. (The "not supported"
H-P1 line in `*_13_primary.txt` is an artefact of computing one group alone:
BH there runs over 2 computed tests with m = 23. The family verdicts are those
of the full 13 runs.)

**Reproduction of the published numbers (clipped folder).** Identical, with
zero difference, wherever the published files exist: the per-dataset Δ(n) and
pooled rows of `paper/figures/figure_data.json` (fig. 5); every value of
`paper/tables/noise_metrics.csv` and `effect_sizes.csv`; `capacity.csv`; and
every row of `absolute_auc.csv` except the 16 full-data rows, whose clipped side
is the GPU re-execution R_17 by design. The leave-one-out values equal those in
`RESULTS.md` §3. The family table (13, clipped) equals `family_table.json`.

**Unclipped vs clipped (exploratory; the confirmatory family is in part 1).**
- Per dataset, Δ(n): one estimate moves, PathMNIST n = 50, −0.0203 → −0.0199;
  no interval changes side of zero. Leave-one-out at n = 5: identical.
- Absolute AUC: the primary arms at n = 5 are identical to four decimals. The
  largest changes are in Fourier heads (d = 8: up to −0.066 at BloodMNIST
  n = 5) and in the encoder sweep with layer3 trainable (VQC PathMNIST n = 100
  0.9064 → 0.8754).
- Noise table: every value within 0.0024. The VQC keeps the largest G at every
  σ; its ECE is the lowest or within 0.005 of the lowest at every σ.
- F1-selected sensitivity: Δ(5) +0.0168 in both; largest change 0.0004 (n = 100).
- Effect sizes d_z: unchanged to two decimals except H-S4 (−0.93 → −0.99, not
  shown in the manuscript's table).
- Nested d = 8, d = 16, full data (15's statistic): identical estimates and
  intervals except one bound (d = 8, n = 100: upper −0.0002 → −0.0001).
- Exploratory table (14): identical to part 1's recorded and unclipped values.
  The re-upload − matched contrast at n = 100 keeps its interval above zero
  ([+0.0001, +0.0059] either way), but its within-analysis BH p moves from
  0.049 to 0.052. E7 as recorded in Records of 22–23 October; its slope moves
  from −0.0048 to −0.0071.

**Correction to what was said on 24 October.** The note that "at d = 8, n = 100
the interval now excludes zero without clipping" was wrong: it excludes zero on
both folders under 15's statistic ([−0.0093, −0.0002] clipped). The manuscript's
d = 8 table came from 04's pooled bootstrap (`logs_stats_d8.txt`: n = 100,
[−0.0094, +0.0003]), a different implementation with different draws. The cell
is on the boundary under either; clipping does not change it. Which implementation
the manuscript cites for this table is to be stated, and the boundary noted.

**Device dependence (exploratory).** Full data, clipped GPU re-execution vs
recorded CPU runs: the VQC's AUC moves from 0.9362 to 0.9572 on BloodMNIST and
0.9612 to 0.9685 on PathMNIST; every classical head moves by at most 0.0007.

**Amendment 21 item 6 is now complete**, except `C_17_fulldata` (Amendment 25).

### Reporting decisions for the manuscript (24 October 2026)

Recorded before the co-authors' review; no statistic is recomputed.

- **The d = 8 table cites 15's nested statistic** (`15_reporting_tables.py
  --nested`), not 04's pooled bootstrap. Reason: it is the statistic of the
  confirmatory family (13), and the d = 16 and full-data rows of the same table
  already use it, so the table then uses one method throughout. The choice is
  made by method. Both results are known: under 15, n = 100 is
  −0.0050 [−0.0093, −0.0002] (excludes zero); under 04, [−0.0094, +0.0003]
  (does not). The manuscript bolds the cell, marks it as a boundary case and
  gives both intervals. The direction is against the VQC either way; d = 8
  stays exploratory (Amendment 12).
- **Full data:** "not detected", as Amendment 20 P4 requires.
- **Amendment 25 in the draft:** draft v5 stated the CPU re-execution of the
  80 full-data runs as complete and identical, in red, before it was measured.
  It was measured the same day (below), and v6 states the measured outcome.

### Amendment 25 — outcome (24 October 2026)

Colab CPU (High-RAM), `CUDA_VISIBLE_DEVICES=''`, code at `e07459a5`
(`git worktree`), output `C_17_fulldata` on Drive (`cpu17_out`). Pilot
(`--quick`, 4 runs): QUICK CHECK PASSED. Full run: "identical 80, different 0,
of 80" (the 4 pilot shards were found and kept). Cache state matched the logs'
prediction in all 80 (20 cold: the `quantum_vqc` runs; 60 warm).

- **The prediction holds.** All 20,300 reported runs are reproduced bit for bit
  on the device that recorded them (20,220 on GPU, 80 on CPU).
- **The step record of the reported full-data runs** (CPU): clipping acted in
  6 of 80 — `fourier_rff` BloodMNIST s2026 (1 step, max 21.9);
  `matched_param_fullrank` BloodMNIST s2026 (1 step, max 31.8) and s888
  (3 steps, max 25.5); `quantum_vqc` BloodMNIST s2026 (1 step, max 24.9),
  PathMNIST s123 (1 step, max 31.6) and s2026 (1 step, max 24.3). On GPU
  (`R_17`) it acted in 4 (`fourier_rff` 1, `quantum_vqc` 3).
- **Count of runs in which clipping acted, on the reported runs:** 1,998 − 4 +
  6 = 2,000 of 20,300. The unclipped re-executions remain 1,998 (the full-data
  ones on GPU).
- **Not done:** the 6 CPU runs were not re-executed without clipping on CPU.
  Amendment 25 did not specify it, and `replay.py` with `--clip inf` writes
  `U_` regardless of device, where the GPU unclipped runs already are. The
  full-data clipping contrast therefore stays the GPU one (`U_17` against
  `R_17`), where the nested full-data estimate is unchanged (part 3). The
  manuscript states this.

## Amendment 26 — written 31 October 2026, before any run. The entangling range of the re-uploading circuit.

**Why.** Found on 31 October 2026 by reading the code, not by looking at a
result. PennyLane's `StronglyEntanglingLayers` sets the CNOT range of layer l
to (l mod (d − 1)) + 1 when `ranges` is not given, and restarts the count at
every call. `quantum_vqc` calls it once with two layers (ranges 1, 2);
`quantum_reupload` calls it once per encoding block with one layer
(ranges 1, 1). At d = 4 the second layer's CNOTs are 0→2, 1→3, 2→0, 3→1 in
`quantum_vqc` and 0→1, 1→2, 2→3, 3→0 in `quantum_reupload`. The spectrum and
the parameter count are unaffected. So the five H-S1 tests compare re-uploading
together with a different entangling pattern; the module docstring's claim that
re-uploading was the only difference was wrong.

**What is already known.** The H-S1 results (recorded). Nothing about the new
arm below.

**Unchanged.** The five H-S1 verdicts are fixed: they compare the two circuits
as built. The manuscript discloses the difference whatever this experiment
finds. Every other confirmatory test uses `quantum_vqc` against a classical
head, `quantum_rich` against `quantum_rich_padded` (same circuit), or classical
heads only, and is unaffected.

**Design.** New arm `quantum_vqc_range1`: the single-encoding VQC with ranges
(1, 1), 24 parameters, the same 3^d spectrum. New arm name, so no existing shard
key changes; `ranges` is passed only by this arm, so every existing circuit is
built exactly as before.

| Axis | Value |
|---|---|
| Namespace | `31_entangling_range` |
| Arms | `quantum_vqc`, `quantum_vqc_range1`, `quantum_reupload` |
| Cells | 4 datasets × n ∈ {5, 10, 20, 50, 100}, d = 4 |
| Seeds | `config.CONFIRMATORY_SEEDS` (40) |
| Rate | `--lr-head 1e-2 --lr-quantum 1e-2` for every arm: the rate both circuit arms of `01_frozen_tuned` trained at, so the shard keys match the recorded runs |
| Everything else | the primary protocol: frozen backbone, learned projection, no augmentation |
| Runs | 3 × 20 × 40 = 2,400 |

- **All three arms of a seed on one machine.** The recorded runs are on another
  device, and circuit heads moved by up to 0.021 AUC between devices
  (Records of 24 October). If the work is split across Colab sessions, it is
  split by seed, never by arm: each session runs all three arms for its own
  seeds, so every paired difference is computed on one machine. Every session
  uses the same runtime type (CPU); the first session records its device and
  later sessions stop if theirs differs. Every contrast below is between arms
  run here.
- **Warm feature cache for every run.** A run that builds its own cache draws
  its initialisation after the backbone constructor has consumed random
  numbers (the 699-run issue). The caches are restored from the 10 October
  backup, or built in a separate step, before any training, so all three arms
  of a seed start from the same draws. The pre-run check stops if any of the
  800 cache files is missing.
- **Gates before the long run.** `tests/test_entangling_ranges.py`,
  `tests/test_parity.py`, `tests/test_fourier_equivalence.py`,
  `tests/test_reupload_spectrum.py` and `scripts/audit_arm_pairs.py` must pass,
  the three arms must report 24 head parameters at d = 4, and the
  circuit of each arm is drawn with `qml.draw` and kept with the logs. A pilot
  (one timed PathMNIST n = 100 run per arm, seed 42, in the scratch
  namespace `31_pilot`, never analysed) comes before the full run; the runtime estimate is revised from
  it, never from BreastMNIST.

**Analysis** (`scripts/analyse_entangling_range.py`; the engine of
`14_exploratory_table.py`, unchanged; B = 2000; BH within each analysis,
m = 5). Exploratory throughout.

| Analysis | Contrast | Changes only |
|---|---|---|
| `range_effect` | vqc_range1 − vqc | the second layer's range |
| `reupload_effect` | reupload − vqc_range1 | the second encoding |
| `hs1_same_device` | reupload − vqc | as H-S1, on one machine (descriptive) |

Device check (descriptive): new `quantum_vqc` minus recorded `quantum_vqc`,
seed by seed, per cell.

**Integrity checks before the analysis.** All 2,400 shards present, each with
its predictions file; one git SHA across all of them; the analysis log must not
contain `SEED-LEVEL FALLBACK IN USE`.

**Predictions.**
- **P1.** |pooled `range_effect`| < 0.005 AUC at every n.
- **P2.** `reupload_effect` > 0 with its 95% interval above zero at n = 50 and
  n = 100, the cells where H-S1 was supported.

**What each outcome means for the manuscript.**
- P1 and P2 hold: the H-S1 paragraph stands, with the range difference
  disclosed and this check reported.
- P1 fails: the entangling pattern matters by itself; the manuscript reports
  `range_effect`, and the re-uploading effect is `reupload_effect`.
- P2 fails: the manuscript no longer attributes the H-S1 differences to
  re-uploading; it reports them as differences between the two circuits as
  built.

**Also recorded here.** Above d = 4, `fourier_rff` is a random-feature
approximation, not the full span: 1,024 frequency pairs (2,048 features),
sampled without replacement from 3,280 at d = 8 and at random from about
21.5 million at d = 16 (16,392 and 32,784 parameters). Those runs enter only the
clipping counts, `absolute_auc.csv` and one exploratory note; no reported
contrast uses them. Any mention must say so.


---

## Records of 2 November 2026 — Amendment 26 outcome

Recorded after the analysis; nothing above is edited. Experiment
`31_entangling_range`: 2,400 runs (3 arms × 800), commit `58852d84`, Colab CPU
(High-RAM), two sessions split by seed (seeds `[0::2]` and `[1::2]` of
`CONFIRMATORY_SEEDS`; all three arms of a seed in one session). The 800 feature
caches were restored from the 10 October backup; none was rebuilt. Gates before
the run: 46 tests passed; all five circuit and matched arms at 24 head
parameters; arm-pair audit 17 pairs, 0 unexpected (H-S1's entangling pattern
shown as disclosed). Integrity: 800 shards per arm, a predictions file for every
run, one commit, no seed-level fallback. Exploratory throughout; BH within each
analysis, m = 5.

| n | `range_effect` (range1 − vqc) | `reupload_effect` (reupload − range1) | `hs1_same_device` (reupload − vqc) | recorded H-S1 (`01_frozen_tuned`) |
|---|---|---|---|---|
| 5 | +0.0027 [−0.0047, +0.0100] | −0.0001 [−0.0073, +0.0071] | +0.0026 [−0.0053, +0.0106] | +0.0039 [−0.0059, +0.0133] |
| 10 | +0.0024 [−0.0031, +0.0080] | +0.0067 [+0.0012, +0.0122] | +0.0091 [+0.0027, +0.0150] | +0.0090 [+0.0029, +0.0154] |
| 20 | +0.0020 [−0.0029, +0.0063] | +0.0092 [+0.0052, +0.0139] | +0.0112 [+0.0071, +0.0150] | +0.0125 [+0.0077, +0.0175] |
| 50 | +0.0012 [−0.0034, +0.0062] | +0.0087 [+0.0046, +0.0127] | +0.0099 [+0.0058, +0.0138] | +0.0102 [+0.0060, +0.0140] |
| 100 | +0.0022 [−0.0013, +0.0060] | +0.0086 [+0.0061, +0.0115] | +0.0109 [+0.0082, +0.0141] | +0.0103 [+0.0078, +0.0132] |
| slope | −0.00019 [−0.00183, +0.00138] | +0.00172 [+0.00014, +0.00321] | +0.00154 [−0.00008, +0.00314] | — |

`range_effect`: no interval excludes zero (p_adj 0.59 at every n).
`reupload_effect`: intervals exclude zero at n = 10, 20, 50 and 100
(p_adj 0.0175, 0.0025, 0.0033, 0.0025), not at n = 5 (p_adj 0.95).

**P1 holds** (largest |`range_effect`| 0.0027 < 0.005). **P2 holds**
(`reupload_effect` intervals above zero at n = 50 and 100).

**What this means, as pre-written in Amendment 26.** The H-S1 paragraph stands,
with the entangling-range difference disclosed and this check reported. The
second encoding, with the wiring held fixed, accounts for most of the recorded
H-S1 difference (+0.007 to +0.009 AUC at n ≥ 10); changing only the wiring
moved AUC by +0.001 to +0.003, with no interval excluding zero. The point
estimates of `range_effect` are all positive, and at n = 5 its interval reaches
±0.010, so a wiring effect of that size is not excluded there. The same-device
re-run reproduces the recorded H-S1 pattern: null at n = 5, positive from
n = 10, each estimate within 0.0014 of the recorded one.

**Device check.** Not printed by the first run: the check matched runs through
04's analysis cells, and no cell matched across the two namespaces (all arms
here carry `lrq`; the classical arms of `01_frozen_tuned` do not). Fixed to
match on the complete shard key and re-run with `--device-check-only`; the
result is descriptive and is recorded below when run.

**Device check, run 2 November 2026** (commit `5b8e47f9`,
`--device-check-only`; descriptive). Every one of the 800 new `quantum_vqc` runs
has a recorded twin with the same shard key in `01_frozen_tuned`. New minus
recorded test AUC, over all 800 pairs: mean +0.0004, mean |difference| 0.0155,
largest |difference| 0.2224 (BreastMNIST, n = 10); 100 of 800 identical. Per-cell
means lie between −0.0065 and +0.0066. Identical runs: 9–10 of 40 per cell on
BreastMNIST, 7–10 on PneumoniaMNIST, 0–2 on BloodMNIST and 0 on PathMNIST.

Reading: the same configuration on another machine gives a different individual
run, often by several hundredths of AUC, while the average over 40 seeds stays
put. A single run is not reproducible across machines; a 40-seed mean is. This is
why every contrast in experiment 31 pairs arms trained on one machine, and why
the recorded contrasts pair arms trained on the same machine type. It
agrees with the full-data device difference recorded on 24 October.


## Amendment 27 — written 7 November 2026, before any run. CPU re-execution of the Amendment 26 runs; the six full-data runs without clipping, on CPU.

**Status.** A reproducibility audit, like Amendments 21 and 25. It changes no
result and no verdict, and is reported whatever it shows.

**Why.**
- The manuscript states that every reported run was re-executed and reproduced
  bit for bit (20,300 runs). The 2,400 runs of Amendment 26
  (`31_entangling_range`, Colab CPU, commit `58852d84`) were run once.
- Amendment 25 left one gap ("Not done"): the six `17_fulldata` runs in which
  clipping acted on CPU were never re-executed without clipping on CPU, because
  `replay.py --clip inf` wrote `U_` regardless of device. The manuscript's
  full-data clipping contrast is therefore the GPU one.

**Code change, made before any run.** `scripts/replay.py` treats
`31_entangling_range` and `32_squash` (Amendment 28) as CPU-recorded sources,
like `17_fulldata`. On CPU, a clipped re-execution writes `C_<source>`, and an
unclipped one writes `CU_<source>` and is checked against `C_<source>` (not
the GPU `R_<source>`). Nothing else in the re-execution changes.

**Design.**

| Block | Source | Command | Target | Runs |
|---|---|---|---|---|
| A | `31_entangling_range` | `replay.py --clip 20 --code-at 58852d84` | `C_31_entangling_range` | 2,400 |
| B | `17_fulldata` | `replay.py --clip inf --code-at e07459a5`, runs whose `C_17_fulldata` step record has a step above 20 | `CU_17_fulldata` | 6 (predicted) |

- Colab CPU (High-RAM), as the originals.
- **Threads.** Block A repeats each original session: the same seeds
  (`CONFIRMATORY_SEEDS[k::2]` for session k), the three arms side by side, and
  the same number of threads per process, `max(1, cores // 3)` with the core
  count that `exp31/logs/sessions.txt` records for that session. Block B uses
  PyTorch's default thread count, as Amendment 25 did; that count was not
  recorded then, which is a stated limitation of B's prefix check.
- Feature caches: the 10 October backup, as in the originals. The cache state
  (warm first, cold once on a difference) follows `replay.py`'s rules and is
  recorded per run.
- The six runs B is predicted to select (Amendment 25): `fourier_rff`
  BloodMNIST seed 2026; `matched_param_fullrank` BloodMNIST seeds 2026 and 888;
  `quantum_vqc` BloodMNIST seed 2026, PathMNIST seeds 123 and 2026.

**Predictions.**
- **P1.** All 2,400 `C_31_entangling_range` runs are identical to their records
  (every number and every stored test probability).
- **P2.** Block B selects exactly the six runs listed above, and each
  `CU_17_fulldata` run repeats its `C_17_fulldata` run bit for bit up to the
  first epoch in which a step exceeded 20.
- **Descriptive (B).** Per run, the change in test AUC when clipping is
  removed; and the mean full-data VQC − matched difference over the 20
  (dataset, seed) pairs, with those runs clipped (as recorded) and unclipped.

**What each outcome means for the manuscript.**
- P1 holds: the reproducibility statement covers the 2,400 runs (22,700 runs
  in all: 20,220 on GPU, 2,480 on CPU), plus the Amendment 28 runs if they also
  reproduce.
- P1 fails: the manuscript states how many of the 2,400 reproduced and the
  largest difference, and keeps the 2,400 outside the bit-for-bit statement.
- P2 and the descriptive result replace the sentence that the six CPU runs
  "were not repeated without clipping on CPU". If P2 fails, the manuscript says
  so and the GPU clipping contrast remains the reported one.


## Amendment 28 — written 7 November 2026, before any run. Does the squash handicap the matched head?

**Status.** Exploratory. Not a member of the confirmatory family; changes no
verdict in it; reported in full whatever it shows. Its motivation is a pattern
in data already seen (the tanh ablation), which is why it is exploratory.

**Why.** Every head receives z̃ = (π/2)·tanh(z). The circuit needs the bound;
the classical heads receive it so that every arm sees the same input. In the
exploratory tanh ablation (`20_tanh`, d = 4, 10 seeds), removing the squash
raised the matched head's AUC at n = 5 on all four datasets (BloodMNIST +0.032,
BreastMNIST +0.018, PneumoniaMNIST +0.014, PathMNIST +0.012; none significant
after correction). Their simple mean, +0.019, is about the size of the primary
advantage, Δ(5) = +0.0142. Amendment 14 declined to run a primary comparison
without the squash because it would have been chosen after seeing that pattern;
`docs/RESULTS.md` and draft v6 then summarised the matched head as "mostly
unaffected", which understated the n = 5 pattern (found 7 November in
manuscript verification). This amendment runs the comparison, labelled
exploratory, with predictions written now.

**Design.** Namespace `32_squash`. `src/01_frozen_backbone_ablation.py`,
unchanged.

| Axis | Value |
|---|---|
| Arm | `matched_param_fullrank`, with the squash (`--with-tanh`, key `notanh=0`) and without it (`--no-tanh`, key `notanh=1`) |
| Cells | 4 datasets × n ∈ {5, 10, 20, 50, 100}, d = 4 |
| Seeds | `config.CONFIRMATORY_SEEDS` (40) |
| Rate | `--lr-head 1e-2` for both variants (the tuned rate, selected with the squash; not re-tuned without it) |
| Everything else | the primary protocol: frozen backbone, learned projection, no augmentation |
| Machine | Colab CPU (High-RAM); two processes side by side, one per variant, `OMP_NUM_THREADS = 2` each |
| Runs | 2 × 20 × 40 = 1,600 |

- The squash has no parameters, so the two variants of a seed start from the
  same weights and see the same batches.
- The VQC side is `quantum_vqc` from `31_entangling_range` (Amendment 26): the
  same 40 seeds, cells, rate, feature caches and machine type. Runs are matched
  on (dataset, n, seed); test labels are checked equal. If Amendment 27 P1 holds,
  those VQC runs reproduce exactly in another Colab CPU session, so this pairing
  is as good as one machine; if not, it adds noise to each pair but, by the
  device check of 2 November, no shift in the mean.
- The first two seeds are run first and timed; the estimate for the rest is
  scaled from them (they include PathMNIST). A smoke test then checks that all
  three contrasts can be computed, without printing any estimate.
- **Re-execution.** After the run, every `32_squash` run is re-executed on CPU
  (`replay.py --source 32_squash --clip 20`, target `C_32_squash`) with the same
  thread setting. Prediction: all 1,600 identical.

**Analysis** (`scripts/analyse_squash.py`; the engine of
`14_exploratory_table.py`, unchanged; B = 2000; BH within each analysis,
m = 5).

| Analysis | Contrast |
|---|---|
| `squash_cost` | matched without squash − matched with squash |
| `primary_cpu` | VQC − matched with squash (the primary contrast, on CPU; descriptive) |
| `primary_nosquash` | VQC − matched without squash |

**Integrity checks before the analysis.** 1,600 shards, each with its
predictions file; one git SHA; no `SEED-LEVEL FALLBACK IN USE`.

**Predictions.**
- **P1.** `squash_cost` at n = 5 is positive, with its 95% interval above zero.
- **P2.** `primary_nosquash` at n = 5 is not positive: its interval includes
  zero or lies below it.

**What each outcome means for the manuscript.**
- **P2 holds:** the manuscript states, in the Results, the Limitations, the
  Conclusion and the Abstract, that against a matched head without the squash
  the n = 5 advantage is not detected, so it cannot be separated from the
  squash's cost to the classical head. The confirmatory verdict H-P1 stands as
  computed under the declared protocol and is reported beside this result with
  the same prominence.
- **P2 fails** (interval above zero): the manuscript states that the n = 5
  advantage survives a matched head without the squash.
- **P1 fails:** the ablation's n = 5 pattern for the matched head did not
  replicate with 40 seeds; the Limitations sentence says so.
- Whatever the outcome, Methods states that the squash is applied to every
  head and reports this check.

**Stated limitations.** The rate is not re-tuned without the squash; d = 4
only; the other classical heads (low-rank, Fourier, identity) are not re-run.


## Amendment 29 — written 8 November 2026, before any run. Were the inherited learning rates the ones tuning would pick?

**Status.** Exploratory. Changes no result and no verdict; reported whatever it
shows. It checks a choice made before the confirmatory run, prompted by the
manuscript's Limitations, not by any result.

**Why.** Four arms were tuned (Amendments 3 and 3a). Every arm added later took
the rate of the arm it is built from (`config.LR_INHERITANCE`), and that choice
was never checked. In the tuning sweep a threefold change in rate moved the
VQC's validation AUC by up to 0.013, about the size of the re-uploading,
readout and restriction effects. The d = 8 comparisons also use rates tuned at
d = 4.

**Design.** `src/09_lr_selection.py`, unchanged in procedure; two optional
arguments added before any run (`--experiment`, which writes to another
namespace and never writes `lr_selection.json`; `--head-rank`, which builds
`low_rank` at a given rank and adds `rank` to the key). Existing keys and their
re-execution are unchanged. Namespace `34_lr_inherited`.

| Axis | Value |
|---|---|
| Arms, d = 4 | `quantum_reupload`, `quantum_vqc_range1`, `quantum_rich`, `quantum_rich_padded`, `quantum_basic`, `low_rank` at ranks 0, 2 and 8, `fourier_rff_r2` |
| Arms, d = 8 | `quantum_vqc`, `low_rank` rank 2 |
| Grid | {3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1}, as Amendment 3a |
| Seeds | tuning seeds 90001–90005 (disjoint from the confirmatory seeds) |
| Cells | 4 datasets × n ∈ {5, 20, 100} |
| Criterion | the grid point with the highest mean validation AUC over all tuning runs of the arm; test metrics never used |
| Machine | Colab CPU (High-RAM); arms split across sessions by arm (each arm's selection is self-contained); `OMP_NUM_THREADS = 2` per process |
| Runs | 11 × 360 = 3,960 |

- Feature caches for the tuning seeds come from the 10 October backup; any
  missing file is built in a separate process before training.
- The first tuning seed is run first and timed for every arm in a session; the
  estimate for the rest is scaled from it (it includes PathMNIST).
- **Re-execution.** If time allows, every run is re-executed on CPU
  (`replay.py --source 34_lr_inherited --clip 20`, target `C_34_lr_inherited`)
  with the same thread setting. If it is not run, the manuscript says the
  inherited-rate check was run once.

**Analysis.** `scripts/analyse_lr_inherited.py`: per arm, the full curve, the
selected rate, and the gap in mean validation AUC between the selected and the
inherited rate; per-n choices descriptive. No selection is made on an
incomplete grid.

**Predictions.**
- **P1.** For every checked arm, the procedure selects the inherited rate
  (10⁻²).
- **P2.** For every checked arm, the mean validation AUC at the inherited rate
  is within 0.005 of the best grid point.

**What each outcome means for the manuscript.**
- P1 holds: Limitations replaces "the inherited rates were not checked" with
  "a check with the tuning procedure selected the inherited rate for every
  arm".
- P1 fails but P2 holds: the manuscript names the arms whose selected rate
  differs and states that the inherited rate gives up less than 0.005
  validation AUC.
- P2 fails: the manuscript names each such arm, its selected rate and the gap,
  and says which reported comparisons involve it. No comparison is re-run at
  the new rate, because that rate was chosen after the data.


## Outcomes of Amendments 27, 28 and 29 — recorded 9 November 2026

All runs at commit `56a09feb`, Colab CPU (High-RAM). Logs in `cpu_reruns/logs/`
on Drive (`stats_squash.txt`, `stats_lr_inherited.txt`, `replay*_*.txt`).

**Amendment 27.** P1 holds: all 2,400 `C_31_entangling_range` runs IDENTICAL.
P2 holds: block B selected exactly the six predicted runs, and all six
`CU_17_fulldata` runs are PREFIX IDENTICAL to `C_17_fulldata`. Descriptive: the
mean full-data VQC − matched difference over the 20 (dataset, seed) pairs moved
from −0.0068 (clipped) to −0.0069 (unclipped).

**Amendment 28.** 1,600 runs, one commit, every run with predictions, no
seed-level fallback. P1 holds: `squash_cost` n = 5 +0.0153 [+0.0092, +0.0221].
P2 holds: `primary_nosquash` n = 5 +0.0002 [−0.0099, +0.0104]. `primary_cpu`
n = 5 +0.0155 [+0.0040, +0.0279] (GPU, recorded: +0.0142 [+0.0025, +0.0256]).
Full tables: `squash_check.json`. All 1,600 `C_32_squash` runs IDENTICAL.
Clipping acted in 100 runs (all `matched_param_fullrank`, 153 steps, largest
norm 48.5); in `C_31_entangling_range` it acted in 9 runs (`quantum_reupload`
6, `quantum_vqc_range1` 1, `quantum_vqc` 2; one step each, largest 26.8).

**Amendment 29.** 3,960 runs, one commit. P1 fails: `low_rank` rank 2 and rank 8
(d = 4) and `fourier_rff_r2` selected 3e-3. P2 fails: `low_rank` rank 8 gap
0.0092, `fourier_rff_r2` gap 0.0053 (`low_rank` rank 2: 0.0046). Every circuit
arm and both d = 8 arms selected the inherited 1e-2. Full curves:
`lr_inherited.json`. All 3,960 `C_34_lr_inherited` runs IDENTICAL. Clipping
acted in 349 runs (`fourier_rff_r2` 305 of 360, at every rate; `low_rank` 38;
circuits 6, one step each); 127 of them at 1e-2 or 3e-3.

**Re-execution total.** 28,260 reported runs re-executed and identical: 20,220
on GPU, 8,040 on CPU.


## Amendment 30 — written 9 November 2026, before any run. The three CPU checks without clipping.

**Status.** A sensitivity analysis, like Amendment 21. Exploratory, because the
three checks it covers are. It changes no confirmatory verdict and is reported
whatever it shows.

**Why.** Every reported analysis of the main study was recomputed with the runs
in which clipping acted replaced by unclipped re-executions (Amendments 21 and
25). The three checks run on CPU (Amendments 26, 28 and 29) were not: clipping
acted in 9 + 100 + 349 = 458 of their runs. In 305 of the 360 tuning runs of
`fourier_rff_r2` it acted, at every rate, so that arm's selection rests on
clipped training. This amendment closes the gap with the same procedure.

**Design.**

| Block | Source | Command | Target | Runs |
|---|---|---|---|---|
| A | `31_entangling_range` | `replay.py --clip inf --code-at 58852d84 --from-list` | `CU_31_entangling_range` | 9 |
| B | `32_squash` | `replay.py --clip inf --code-at 56a09feb --from-list` | `CU_32_squash` | 100 |
| C | `34_lr_inherited` | `replay.py --clip inf --code-at 56a09feb --from-list` | `CU_34_lr_inherited` | 349 |

- The runs are exactly those whose `C_<source>` record shows a step above 20
  or a non-finite step (`recorded.above_threshold` or `recorded.nonfinite`).
- Colab CPU (High-RAM), the threads of the clipped re-execution: block A
  `max(1, cores // 3)` with the cores of the original session (as Amendment 27
  block A), blocks B and C 2 per process.
- The unclipped condition of a source is the view `X_<source>`: every recorded
  run, with its `CU_` re-execution in place where clipping acted. A run in
  which no step exceeded 20 is the same computation with and without clipping,
  and its `C_` re-execution reproduced it. Built by
  `scripts/build_unclipped_view.py`, which refuses an incomplete view.
- The analyses are the unchanged scripts with `--unclipped`: the same groups,
  the same bootstrap seeds (B = 2000), so each recorded and unclipped estimate
  is computed on identical draws. Outputs: `*_unclipped.json`, own caches.

**Predictions.**
- **P1.** Every `CU_` run is PREFIX IDENTICAL to its `C_` run up to the first
  epoch with a step above 20 (458 runs).
- **P2 (Amendment 29 without clipping).** Every checked arm selects the same
  rate as with clipping. `fourier_rff_r2` is the arm at risk; the prediction is
  the same for it.
- **P3 (Amendment 28 without clipping).** `squash_cost` at n = 5 keeps its
  interval above zero; `primary_nosquash` at n = 5 keeps its interval including
  zero or below it.
- **P4 (Amendment 26 without clipping).** |`range_effect`| < 0.005 at every n;
  `reupload_effect` keeps its interval above zero at n = 50 and 100.
- Descriptive: every estimate and interval, recorded and unclipped, side by
  side.

**What each outcome means for the manuscript.**
- All hold: the statement "every result was recomputed with clipping removed
  wherever it acted" applies to the whole study, with no exception.
- P2 fails: the manuscript reports the unclipped selection and gap for each arm
  that changes, and says which comparisons involve it. No comparison is re-run
  at a new rate (Amendment 29's rule).
- P3 or P4 fails: the manuscript reports the unclipped estimates beside the
  clipped ones, as for the main study, and states which conclusion changes.
- P1 fails for a run: that run is named, and the analyses are reported with and
  without it.

**Note, 9 November 2026, after block C ran and before any analysis of its
runs.** All 349 block C runs completed. The tuning runs (`09_lr_selection.py`)
store no per-epoch history, so `replay.py`'s epoch-level prefix check returned
"not compared (no per-epoch history in the record)" for 148 of them; for the
other 201, clipping first acted in epoch 1, so that check covered zero epochs.
Blocks A and B passed the epoch-level check (9 and 100 PREFIX IDENTICAL).
P1 is therefore evaluated at step level, for all 458 runs of the three blocks:
the pre-clip gradient norm of every step, up to and including the first step
above 20, must be bit-identical between the `CU_` and the `C_` run
(`scripts/build_unclipped_view.py --check-steps`). Until that step both runs
perform the same updates, so this is finer than the epoch check, and the view
now requires it. Two defects found in the same session, both before any
unclipped analysis of block C: the view builder required a prediction file for
every run, which the tuning runs never store (it no longer does for
`34_lr_inherited`, whose selection reads the validation AUC from the shard);
and the notebook's run list dropped its last name when the script's two output
streams shared a line (fixed by reading standard output only). Neither changes
a run or a statistic.


## Amendment 31 — written 9 November 2026, before any run. Each arm at its own tuned rate; the circuit without the squash.

**Status.** Exploratory. Changes no confirmatory verdict. Every original result
it revisits stays reported; these runs are reported beside it.

**Why.** Three comparisons left one arm at a disadvantage the study can remove.
1. Amendment 28 removed the squash from the matched head only, at the rate
   tuned with the squash. The circuit was never run without the squash, and
   neither arm had a rate tuned for raw z. Freinberger and Moser found that
   omitting a scaled tanh improved angle-encoded circuits, so the check was
   one-sided.
2. The restriction follow-up ran `low_rank` k = 8 at 1e-2; Amendment 29 selected
   3e-3 for it (gap 0.0092) and 1e-2 for k = 0.
3. The re-upload function-class control ran `fourier_rff_r2` at 1e-2; Amendment
   29 selected 3e-3 for it (gap 0.0053) and 1e-2 for the re-upload circuit.

Amendment 29 said no comparison would be re-run at a new rate, because the rate
was chosen after the data. That rule is replaced here, for these two arms, for
this reason: the rates were chosen by the study's tuning procedure (tuning
seeds, validation AUC only; no test metric of any comparison was read), which
is how every main arm received its rate. The decision to re-run was made after
seeing Amendment 29's outcome, so the re-runs are exploratory and the original
runs stay in the paper. The rates are Amendment 29's selections (with clipping
at 20, as every tuning run), fixed now; Amendment 30's unclipped selection is
reported beside them whatever it shows.

**Code change, before any run.** `registry.build_arm(allow_unbounded_angles=…)`,
off by default: a circuit arm may take raw z only when it is set.
`01_frozen_backbone_ablation.py --unbounded-angles` (with `--no-tanh`) and
`09_lr_selection.py --no-tanh` set it. Keys are the usual `notanh=1`, so every
earlier run keeps its name and its re-execution. `tests/test_unbounded_angles.py`
checks that the default still refuses, and that parity is 24 at d = 4.

**Design.** Colab CPU (High-RAM); threads per process fixed and recorded.

| Stage | Namespace | Runs | What |
|---|---|---|---|
| 1 | `35_lr_nosquash` | 720 | `09_lr_selection.py --no-tanh`, arms `quantum_vqc` and `matched_param_fullrank`, grid and tuning seeds of Amendment 3a, d = 4, 2 threads |
| 2 | `36_nosquash` | 800 (+800) | `quantum_vqc` on raw z at its stage-1 rate, 40 confirmatory seeds, 20 cells; `matched_param_fullrank` on raw z at its stage-1 rate if that is not 1e-2 (otherwise the Amendment 28 runs are its runs); 2 threads |
| 3 | `37_rate_gaps` | 4,000 | `low_rank` k = 0 at 1e-2, k = 8 at 1e-2 and at 3e-3; `fourier_rff_r2` at 1e-2 and at 3e-3; with the squash, 40 confirmatory seeds, 20 cells; 1 thread |

- If a stage-1 selection lies on the edge of the grid, the grid is extended by
  one point in that direction with the same seeds before stage 2 (as Amendment
  3a).
- Stage 3 also runs the inherited 1e-2 on CPU, so the change of rate is
  separated from the change of device (the originals ran on GPU).
- The circuit side of the re-upload contrasts, and the squashed VQC of the
  descriptive contrast, are the CPU runs of `31_entangling_range`.
- **Re-execution.** Every run is re-executed on CPU with the same threads
  (`replay.py --clip 20`, targets `C_35_lr_nosquash`, `C_36_nosquash`,
  `C_37_rate_gaps`). Prediction: all identical.

**Analysis.** `scripts/analyse_amendment31.py` (`select` after stage 1;
`contrasts` after stages 2 and 3). The engine of `14_exploratory_table.py`,
unchanged; B = 2000; BH within each analysis (m = 5); runs paired on
(dataset, n, seed), test labels checked equal.

| Analysis | Contrast |
|---|---|
| `nosquash_fair` | VQC raw z (own rate) − matched raw z (own rate) |
| `vqc_squash_cost` | VQC raw z (own rate) − VQC squashed (1e-2); descriptive |
| `restriction_cpu_inherited` | k = 0 (1e-2) − k = 8 (1e-2) |
| `restriction_tuned` | k = 0 (1e-2) − k = 8 (3e-3) |
| `reupload_fc_cpu_inherited` | re-upload VQC (1e-2) − `fourier_rff_r2` (1e-2) |
| `reupload_fc_tuned` | re-upload VQC (1e-2) − `fourier_rff_r2` (3e-3) |

**Predictions.**
- **P1.** `nosquash_fair` at n = 5 is not positive: its interval includes zero
  or lies below it.
- **P2.** `restriction_tuned` at n = 5 has an interval including zero, and an
  estimate below `restriction_cpu_inherited` at n = 5.
- **P3.** `reupload_fc_tuned` at n = 5 has an estimate below
  `reupload_fc_cpu_inherited` at n = 5.
- **P4 (re-execution).** Every run identical.

**What each outcome means for the manuscript.**
- `nosquash_fair` becomes the squash comparison the Abstract, Results and
  Conclusion report, beside H-P1 and Amendment 28: each arm on raw z at its own
  tuned rate. If P1 fails (the VQC leads), that is stated with the same
  prominence.
- The restriction and re-upload paragraphs report the tuned-rate contrast
  beside the original, and the Limitations item on inherited rates is replaced
  by these results.
- If P4 fails for any run, that run is named and the bit-for-bit statement
  excludes it.

**Amendment 30, second note — 9 November 2026, before any analysis of block C.**
The step-level check (P1) passed for blocks A and B (9 and 100 runs, 129,217
steps identical) and failed for 277 of the 349 block C runs, from step 1, by
about one part in 10⁷. A difference before any update can only come from the
machine: `logs/sessions.txt` shows that block C ran on an Intel Xeon session,
while every original, every `C_` re-execution and blocks A and B ran on AMD EPYC
7B12. Block C is therefore repeated on AMD EPYC 7B12; the Intel runs are kept,
unanalysed, in `quarantine/CU_34_lr_inherited_intel_20261109`. From now on every
notebook stops at its device cell unless the session's processor is AMD EPYC
7B12. Amendment 31's runs follow the same rule.

**Amendment 31, addition — 9 November 2026, before any Amendment 31 result.
Without clipping.** Every result of the study is also reported with clipping
removed wherever it acted, and Amendment 31's design omitted that stage. It is
added now, while stage 1 is still running and before any result exists.
- After the re-execution (`C_35_lr_nosquash`, `C_36_nosquash`,
  `C_37_rate_gaps`), every run whose `C_` record shows a step above 20 or a
  non-finite step is re-executed with clipping removed (`replay.py --clip inf`,
  targets `CU_35_lr_nosquash`, `CU_36_nosquash`, `CU_37_rate_gaps`), on AMD EPYC
  7B12, with the threads of the clipped re-execution.
- Views `X_31`, `X_32`, `X_35`, `X_36`, `X_37` (`build_unclipped_view.py`, which
  requires every `CU_` run to pass the step-level prefix check).
- `analyse_amendment31.py select --unclipped` reports the selection without
  clipping beside the one made with it. `contrasts --unclipped` repeats the six
  analyses with the rates of the procedure as specified (with clipping), so each
  differs from its recorded twin only in clipping; the bootstrap draws are the
  same.
- **P5.** Every `CU_` run passes the step-level prefix check.
- **P6.** Without clipping, each stage-1 arm selects the same rate.
- **P7.** P1–P3 give the same verdicts without clipping.
- Outcome: the manuscript reports the unclipped values beside the recorded
  ones, as for the main study. A changed selection or verdict is stated with the
  same prominence as the recorded one.


## Outcome of Amendment 31, main stage — recorded 9 November 2026

Commit `10ce9593`, Colab CPU (AMD EPYC 7B12). Log `stats_amendment31.txt`; full
rows in `amendment31.json`. Stage 1 selected, on raw z, 3e-2 for `quantum_vqc`
(gap +0.0137 over 1e-2) and 1e-2 for `matched_param_fullrank`, so the Amendment
28 runs are the matched head's runs. `C_37_rate_gaps`: 4,000 of 4,000 IDENTICAL.

- **P1 fails.** `nosquash_fair` n = 5 +0.0198 [+0.0104, +0.0307], p_adj 0.005;
  n = 10 +0.0093 [+0.0027, +0.0164]; not detected from n = 20; slope −0.0040
  [−0.0061, −0.0021]. `vqc_squash_cost` is positive at every n (+0.0130 to
  +0.0197, every p_adj 0.001): the squash cost the circuit more than it cost the
  matched head. Amendment 28's reading (the lead is not detected without the
  squash) holds only when the squash is removed from the matched head alone.
- **P2 fails.** `restriction_tuned` n = 5 +0.0131 [+0.0039, +0.0217], p_adj
  0.040, above the inherited-rate +0.0097 [+0.0002, +0.0189]; slope −0.0039
  [−0.0057, −0.0020]; −0.0052 at n = 50.
- **P3 fails.** `reupload_fc_tuned` n = 5 +0.0159 [+0.0047, +0.0266], not below
  the inherited-rate +0.0150 [+0.0008, +0.0287]; at n = 100 −0.0026 (not
  detected) against −0.0037 (detected).
- The CPU runs at the inherited rates reproduce the GPU originals at n = 5
  (+0.0097 and +0.0150, as recorded).


## Amendment 32 — written 9 November 2026, after Amendment 31's results and before any run. The sine–cosine model on raw z.

**Status.** Exploratory. Prompted by Amendment 31: the circuit gained 0.013–0.020
AUC on raw z, and the function-class comparison (H-S2) was made only on
squashed z. Whether the circuit's own classical function class gains likewise is
open. Changes no confirmatory verdict.

**Why the comparison stays meaningful on raw z.** For any input, the circuit's
output is a combination of the same 81 sines and cosines of its input angles
(the decomposition does not use the bound), so `fourier_rff` on raw z is the
circuit's function class on raw z, exactly as on squashed z.

**Design.** Colab CPU, AMD EPYC 7B12 only.

| Stage | Namespace | Runs | What |
|---|---|---|---|
| 1 | `38_lr_fourier_nosquash` | 360 | `09_lr_selection.py --no-tanh --arms fourier_rff`, grid and tuning seeds of Amendment 3a, d = 4, 2 threads |
| 2 | `39_fourier_cpu` | 800 | `fourier_rff` on raw z at its stage-1 rate, 40 confirmatory seeds, 20 cells, 1 thread |
| 2 | `39_fourier_cpu` | 800 | `fourier_rff` WITH the squash at its tuned rate 1e-2, same seeds and cells, 1 thread (the CPU twin of the primary experiment's Fourier arm, so every contrast pairs CPU runs) |

The edge rule of Amendment 31 applies to stage 1. Every run is re-executed
(`C_38`, `C_39`; P4 below), and every run in which clipping acts is repeated
without clipping (`CU_38`, `CU_39`), with the step-level prefix check and the
`--unclipped` analyses, as in Amendment 31's addition.

**Analysis.** `scripts/analyse_amendment32.py`, the engine of
`14_exploratory_table.py` unchanged, B = 2000, BH within each analysis (m = 5).

| Analysis | Contrast |
|---|---|
| `fc_nosquash` | VQC raw z (3e-2, `36_nosquash`) − `fourier_rff` raw z (own rate) |
| `fc_squashed_cpu` | VQC squashed (1e-2, `31_entangling_range`) − `fourier_rff` squashed (1e-2): H-S2 on CPU |
| `fourier_squash_cost` | `fourier_rff` raw z (own rate) − `fourier_rff` squashed (1e-2); descriptive |

**Predictions.**
- **P1.** `fc_nosquash` is not positive at any n: no interval lies above zero.
- **P2.** `fc_squashed_cpu` reproduces H-S2's direction: estimate ≤ 0 at
  n = 10, 20, 50 and 100.
- **P3.** `fourier_squash_cost` at n = 5 is positive (estimate above zero): the
  circuit's function class also gains from raw z.
- **P4.** Every re-executed run identical; **P5** every unclipped run passes the
  step-level prefix check.

**What each outcome means for the manuscript.**
- P1 holds: the function-class result stands on raw z, and the paper says so
  where it states that the gain is not quantum.
- P1 fails (the circuit beats its own function class on raw z at some n): stated
  with the same prominence beside H-S2, in the Abstract if at n = 5, with the
  caveat that the 324-parameter model and the 24-parameter circuit differ in
  size, which the paper already discusses.


## Outcomes of Amendments 30, 31 (addition) and 32 — recorded 11 November 2026

Nothing above this line is edited. Every run was made on Colab CPU (High-RAM),
on AMD EPYC 7B12, apart from the quarantined Intel session named in the
second Amendment 30 note. Outputs (`*.json`, `stats_*.txt`, replay and step
logs) are in `cpu_reruns/` on Drive.

**Amendment 30 (final).** Block C was repeated on AMD EPYC 7B12. Analyses at
commit `88d14745`.
- **P1 holds** at step level for all 458 runs (`build_unclipped_view.py
  --check-steps`):
  - `31_entangling_range`: 9 of 9 (13,948 steps compared);
  - `32_squash`: 100 of 100 (115,269 steps);
  - `34_lr_inherited`: 349 of 349 (75,161 steps).

  In all, 204,378 steps were compared. At epoch level, block C gave 201 PREFIX
  IDENTICAL and 148 "not compared" (no per-epoch history).
- **P2 holds.** Without clipping, every arm selects the same rate. The gap of
  `fourier_rff_r2` grows from 0.0053 to 0.0125. Every other gap is unchanged.
  Output: `lr_inherited_unclipped.json`.
- **P3 holds.** `squash_cost` n = 5 is +0.0153 [+0.0092, +0.0221] and
  `primary_nosquash` n = 5 is +0.0002 [−0.0099, +0.0104], both unchanged.
  No estimate of the Amendment 28 analysis moves by more than 0.0001.
  Output: `squash_check_unclipped.json`.
- **P4 holds.** The largest |`range_effect`| is 0.0027. `reupload_effect` is
  +0.0087 [+0.0046, +0.0127] at n = 50 and +0.0086 [+0.0061, +0.0115] at
  n = 100. No estimate changes at four decimals. Output:
  `entangling_range_unclipped.json`.
- Meaning: the statement "every result was recomputed with clipping removed
  wherever it acted" now covers the checks of Amendments 26, 28 and 29.

**Amendment 31, P4 (re-execution).** P4 holds: every run identical.
- `C_35_lr_nosquash`: 720 of 720 IDENTICAL.
- `C_36_nosquash`: 800 of 800.
- `C_37_rate_gaps`: 4,000 of 4,000 (recorded 9 November).

**Amendment 31, addition (without clipping).** Analyses at commit `260d11f5`.
- Clipping acted in:
  - `35_lr_nosquash`: 15 of 720 runs;
  - `36_nosquash`: 0 of 800;
  - `37_rate_gaps`: 1,602 of 4,000 (`low_rank` 249, `fourier_rff_r2` 1,353).
- **P5 holds.**
  - `35`: 15 of 15 step-level identical (9,352 steps).
  - `37`: 1,602 of 1,602 (306,753 steps).
- **P6 holds.** On raw z, without clipping, the selections are again VQC 3e-2
  and matched 1e-2.
- **P7 fails for P3. P1 and P2 keep their verdicts.**
  - **P1** still fails: `nosquash_fair` n = 5 is +0.0198 [+0.0104, +0.0307],
    unchanged.
  - **P2** still fails: `restriction_tuned` n = 5 is +0.0131
    [+0.0039, +0.0217], against the unclipped inherited value of +0.0096
    [+0.0000, +0.0188].
  - **P3 changes verdict.** Without clipping, `reupload_fc_tuned` n = 5 is
    +0.0151 [+0.0041, +0.0259]. That is below the unclipped inherited value of
    +0.0278 [+0.0128, +0.0430], so P3 holds without clipping. It failed with
    clipping.
- Other contrasts without clipping:
  - `nosquash_fair`, `vqc_squash_cost`, `restriction_cpu_inherited` and
    `restriction_tuned` move by at most 0.0002.
  - `reupload_fc_cpu_inherited` becomes +0.0278, +0.0176, +0.0083, +0.0019,
    −0.0035 (n = 5…100), with slope −0.0071 [−0.0102, −0.0040]. These are the
    GPU values of Amendment 21 P4 to four decimals.
  - `reupload_fc_tuned` becomes +0.0151, +0.0109, +0.0061, −0.0050, −0.0029.
  - In all six versions of the re-upload function-class contrast (GPU and CPU;
    recorded and unclipped; inherited and selected rate), the circuit leads at
    n = 5 and 10 with intervals above zero, and the estimate at n = 100 is
    negative.
- Output: `amendment31_unclipped.json`, `nosquash_rates_unclipped.json`.

**Correction to "Outcome of Amendment 31, main stage".** The slope interval of
`nosquash_fair` is printed by the analysis as [−0.0061, −0.0020] (upper bound
−0.00205 before rounding). The record above says −0.0021; use −0.0020.

**Amendment 32.** Commit `260d11f5`.
- **Stage 1.** `fourier_rff` on raw z selected 1e-2: mean validation AUC
  0.9034, against 0.9016 at 3e-2. That is not on the edge of the grid.
  Without clipping it again selects 1e-2. Outputs:
  `fourier_nosquash_rate.json` and `fourier_nosquash_rate_unclipped.json`.
- **P4 holds.** `C_38_lr_fourier_nosquash` 360 of 360 IDENTICAL;
  `C_39_fourier_cpu` 1,600 of 1,600.
- **P1 holds.** `fc_nosquash`:

  | n | estimate | 95% CI |
  |---|---|---|
  | 5 | +0.0063 | [−0.0044, +0.0176] |
  | 10 | −0.0055 | [−0.0116, +0.0012] |
  | 20 | −0.0069 | [−0.0121, −0.0018] |
  | 50 | −0.0075 | [−0.0112, −0.0041] |
  | 100 | −0.0049 | [−0.0078, −0.0022] |

  Slope −0.0022 [−0.0043, −0.0002]. No interval lies above zero, so the
  function-class result stands on raw z.
- **P2 holds.** `fc_squashed_cpu`:
  - n = 5: −0.0082 [−0.0179, +0.0015], not detected;
  - n = 10, 20, 50, 100: −0.0188, −0.0199, −0.0200, −0.0167, every p_adj
    0.0012.

  The GPU values of H-S2 are −0.0095, −0.0187, −0.0212, −0.0203, −0.0161.
- **P3 holds, on the estimate only.** `fourier_squash_cost` n = 5 is +0.0052
  [−0.0019, +0.0127]; at n = 10, 20, 50 and 100 it is +0.0028, +0.0014,
  +0.0018 and +0.0013. Nothing is detected at any n. The squash did not
  detectably cost the circuit's function class, while it cost the circuit
  +0.0130 to +0.0197 (Amendment 31).
- **P5 holds.** Clipping acted in:
  - `38`: 49 of 360 runs, step-level identical 49 of 49 (32,939 steps);
  - `39`: 356 of 1,600 runs, step-level identical 356 of 356 (252,347 steps).
- Without clipping, P1–P3 keep their verdicts, and no estimate moves by more
  than 0.0002. Output: `amendment32.json`, `amendment32_unclipped.json`.

**Re-execution total (11 November 2026).**
- **35,740** reported runs are reproduced bit for bit on the device type that
  recorded them.
  - GPU: 20,220.
  - CPU: 15,520 = 80 (full data) + 2,400 (`31`) + 1,600 (`32`) + 3,960 (`34`)
    + 720 (`35`) + 800 (`36`) + 4,000 (`37`) + 360 (`38`) + 1,600 (`39`).
- Unclipped re-runs in Amendments 30–32: **2,480** runs (458 + 1,617 + 405).
  - Every one passed the step-level prefix check.
  - **805,769** steps were compared: 204,378 + 316,105 + 285,286.

**Experiments frozen.** No further runs are planned. Any later run needs a new
amendment, written before it runs.

---

## Record of 21 November 2026 — submission and repository clean-up (no runs; no analysis changed)

**Submission.** The manuscript was submitted to IEEE Access on 21 November
2026. The repository state at submission is the tag `submitted-2026-11-21`
(commit `ca5e12d`). The submitted LaTeX source is in `paper/`.

**Clean-up.** One commit, made after the tag, moves and removes files only. No
code path changed.
- **Logs:** the `logs_*.txt` files named in this plan moved unchanged from the
  repository root to `logs/`, under the same names.
- **Added from Google Drive:**
  - the Colab logs of Amendments 26–32, in `logs/colab_exp31/` and
    `logs/colab_cpu_reruns/`;
  - the October analysis logs of Amendments 20–24 (`logs_stats_budget.txt`,
    `logs_stats_trained_heads.txt`, `logs_stats_hardware_tuned.txt`,
    `logs_barren_plateau.txt`, `logs_stats_replay_identity.txt`,
    `logs_stats_replay_results.txt`), in `logs/`;
  - the analysis JSON files, in `results/analysis/`;
  - `scripts/cpu17_colab.ipynb`, the notebook of Amendment 25, with its outputs
    removed.
- **Removed** (they remain in git history):
  - the earlier, unsubmitted draft's files (`legacy/conference/`, the old
    `paper/main.tex` and `paper/references.bib`, figures `fig01`–`fig03`);
  - two figures the paper no longer uses (`fig4_restriction`,
    `fig6_function_class`);
  - three one-time text-edit scripts (`v50_text_fixes.py`,
    `v51_release_tidy.py`, `patch_lowrank_docstring.py`);
  - `docs/PAPER_OUTLINE.md` and `docs/WORK_REMAINING.md`. The reference to
    `WORK_REMAINING.md` item 12 above points to its last version in history.

**Correction to the Records of 22–23 October 2026.** The SHA-256 of
`replay_backup_2026-10-21.tgz` was recorded in shortened form as
`16b3bf8b…2fdb2c68`. The full value, computed from the archive on 20 November
2026, is:

`16b3bf8bc9731a8efbc4059bb1fec69be1b6ced65d70216a0338bf760fdb2c68`

The shortened form differs in one character (`2fdb2c68` against `0fdb2c68`).
This is read as a copying error, because a different archive would differ in
almost every character. The archive's contents match the records:
- 20,300 `R_` runs;
- the 1,998 runs in which clipping acted, each with its `U_` re-run.

The `U_` folders also hold 524 runs that the selection rule did not select:

| Source | Runs |
|---|---|
| 09 | 87 |
| 10 | 41 |
| 12 | 4 |
| 18 | 4 |
| 19 | 36 |
| 20 | 73 |
| 25 | 63 |
| 27 | 104 |
| 29 | 112 |

No analysis reads them. Their origin is recorded with the data deposit.

**Open.** The processor of the original full-data runs (`17_fulldata`,
recorded on the GPU server's CPU, 11–16 September 2026) is not in the run
records. The manuscript states AMD EPYC 7B12. That model is confirmed for
their Colab re-execution (`C_17_fulldata`, `lscpu` in the saved output of
`cpu17_colab.ipynb`), which reproduced all 80 runs bit for bit.

---

## Record of 24 November 2026 — data deposit published; one correction (no runs; no analysis changed)

**Deposit.** The run records and analysis data were published on Zenodo on
24 November 2026:
- DOI of this version: 10.5281/zenodo.24465986 (the one the manuscript cites);
- DOI of all versions: 10.5281/zenodo.24465985.

It was prepared against commit `e0aed52` (tag `zenodo-data-v1.0`) and holds
38 files (17.95 GB): 34 archives, `NAMESPACES.csv`, `MANIFEST.csv`,
`SHA256SUMS.txt` and its README. The manuscript as submitted reads
`[Zenodo DOI]`; the DOI goes into the revision.

**Correction to the Record of 21 November 2026.** That record says of the 524
`U_` runs that the selection rule did not select: "No analysis reads them."
This is wrong. The GPU views without clipping (`X_<source>`, built by
`scripts/analyse_replay.py`) take the `U_` run wherever one exists, so they
include these 524. Clipping never acted in them, and their weights and step norms are
identical to those of their clipped runs. Including them therefore changes no
reported number. Their origin: the job filter selected runs by arm, dataset,
training size and seed, so sibling configurations that differ in one more
setting were re-run too. This is also stated in the deposit's README.

**Unchanged.** The processor model of the original full-data runs
(`17_fulldata`, GPU server's CPU) is still not recorded anywhere. The revision
will say so, and that their re-execution on AMD EPYC 7B12 reproduced all 80
runs bit for bit.

---

## Record of 26 November 2026 — first submission declined; manuscript to be revised (no runs; no analysis changed)

**Decision.** On 25 November 2026, IEEE Access declined the manuscript
submitted on 21 November (Access-2026-61088) at prescreening, before peer
review. The letter gives no specific reason and does not allow resubmission to
that journal.

**Checks made after the decision.**
- All 60 references of the submitted manuscript were checked and exist, with
  the titles and authors cited. Two need small updates: Freinberger and Moser
  (arXiv:2601.04732, whose current version has a new subtitle) and Cassé et al.
  (version date).
- No result, number or analysis was found to be wrong.

**What follows.**
- The manuscript is being revised under the new title *Tracing the Small-Data
  Gain of a Variational Quantum Head in Medical Image Classification*. The
  revision changes presentation only: a shorter main text, the procedural
  record moved to an appendix or supplement, and the corrections listed in the
  revision brief.
- No analysis, result, test family, tier or decision rule changes.
- No new run is planned. Any new run needs a new amendment, written and
  committed before it runs.
- The revised manuscript goes to one journal at a time. A neutral preprint is
  planned for arXiv.

**Corrections to the submitted text, carried into the revision** (none
changes a number or a verdict):
- the test suite at submission had 77 tests, not 66;
- Amendment 21's prediction P2 failed (59 circuit runs exceeded the clipping
  norm), and this will be reported;
- the processor of the original full-data runs is not recorded; their
  re-execution on AMD EPYC 7B12 reproduced all 80 runs bit for bit;
- arXiv:2611.10544 (Bhalgami et al.) will be cited.

**Tags.** The tag `submitted-2026-11-21` (commit `ca5e12d`) marks the code on
21 November 2026. At that commit `paper/main.tex` is still an older draft. The
manuscript source as submitted was added at `e0aed52` (tag `zenodo-data-v1.0`)
and is unchanged since. No tag is moved.

---

## Amendment 33 — written 9 December 2026, before any code or run. What explains the gain, and how general it is.

**Approved by Anish on 9 December 2026, before any code for it was written. Committed alone, before the code.**

**Status.** Exploratory, every part.
- The 23 confirmatory tests, their verdicts and m = 23 are unchanged.
- Nothing already reported is re-run, replaced or re-ranked.
- Each new result is reported beside the original it bears on, with its own correction.
- The 28-pixel study stays the primary result.

**Why.** The manuscript (arXiv v1) leaves these questions open.
1. **The explanation is untested.** The paper calls the VQC head's gain at n = 5 "consistent with regularisation by a small head trained with its projection", and says this is not established (H-S5 inconclusive; follow-up p_adj = 0.074). No run has given the classical heads the regularisation the circuit might get for free.
2. **A second explanation fits the published numbers too.** The sine–cosine model computes the same 81 functions as the circuit and leads the matched head at n = 5 by about +0.024 on CPU (from Section 8.3 of `RESULTS.md`: +0.0155 and −0.0082; read off reported numbers, post hoc). So the gain may come from the **trigonometric feature map** on the four learned coordinates, which a GELU head lacks, and not from regularisation. The two explanations predict different things (§8).
3. **Whether training the circuit matters is untested.** Chen et al. (arXiv:2611.10801) found a circuit held at its initialisation, θ ∼ 0.1·N(0, I) (the same draw our VQC starts from), equivalent to the trained one in a finance task.
4. **There is only one backbone, on 28 × 28 images upsampled to 224.**
5. **Two explanations in the paper are untested:**
   - the shifted decision threshold under sensor noise;
   - the absence of duplicates across splits.

**Ground rule.** The paper's wording about the cause of the gain follows the outcome table in §8 and nothing else.

### 1. Rules common to every part

- **Seeds and cells:**
  - 40 `CONFIRMATORY_SEEDS`;
  - the four datasets;
  - n ∈ {5, 10, 20, 50, 100};
  - d = 4, L = 2;
  - with the squash (the primary setting).
- **Training settings:** 100 epochs, patience 30, checkpoint on validation AUC, clipping at 20. All as in Table 3, unless a part says otherwise.
- **Tuning** uses the 5 `TUNING_SEEDS` (90001–90005), which never overlap the confirmatory seeds. No test metric is read during tuning.
- **Grid edges.** If a selected value lies on the edge of its grid, the grid is extended by one point in that direction, with the same seeds, before the main runs (Amendment 3a's rule).
- **Statistics:**
  - the engine of `14_exploratory_table.py`, unchanged;
  - nested paired bootstrap, B = 2000;
  - runs paired on (dataset, n, seed), with test labels checked equal;
  - Benjamini–Hochberg within each analysis over its five n (m = 5) unless stated;
  - slopes are descriptive;
  - the 0.01 AUC practical-significance threshold of §5 of this plan applies throughout.
- **Per-dataset and leave-one-out.** The main study's gain is carried by BloodMNIST (without it, +0.0041 [−0.0071, +0.0155]). So every R and E analysis also reports:
  - per-dataset rows (descriptive);
  - the pooled contrast without BloodMNIST, as a stated sensitivity.

  Neither changes a criterion.
- **Device pairing.**
  - Every contrast pairs arms trained on the same device type.
  - Parts at 28 px run on Colab CPU (AMD EPYC 7B12). Their baselines are the existing CPU runs:
    - `quantum_vqc`, squashed, from `31_entangling_range`;
    - `matched_param_fullrank`, squashed, from `32_squash`;
    - `fourier_rff`, squashed, from `39_fourier_cpu`.
  - Each 224-px setting runs all its arms, baselines included, on one device type. That device type is recorded.
  - Every notebook stops at its device cell unless the processor is the one named for its part (Amendment 30's rule).
- **Re-execution:**
  - every new run is re-executed on its own device type (`replay.py --clip 20`), and must be identical;
  - every run in which clipping acted is re-executed without it (`--clip inf`) and must pass the step-level prefix check;
  - every analysis is reported recorded and unclipped.
- **New history keys.** Every new run saves `train_loss` and `train_auc` per epoch. The training loop already computes them; `01` did not save them.
  - They are optional keys: no earlier record changes.
  - Optional axes enter the shard key only when they differ from the default (`wd`, `dropout`, `fpen`, `frozen_circuit`, `nocnot`, `head_act`, `backbone`, `imgsize`). So every earlier run keeps its name.
- **Gates before any long run:**
  1. all tests pass, including the new ones;
  2. parity: `quantum_vqc`, `matched_param_fullrank`, `low_rank(rank=2)`, the no-CNOT VQC, the frozen-circuit VQC (24, none trainable) and the R4 and R5 heads each report 24 head parameters at d = 4;
  3. two cells, then `04_statistical_analysis.py` with no `SEED-LEVEL FALLBACK IN USE`;
  4. a timed pilot of each new arm type on **PathMNIST n = 100**.
  - The time estimate (§11) is revised from that pilot only, never from BreastMNIST.

### 2. R1 — how tightly each head fits its training images (no training)

**What.** For `quantum_vqc`, `matched_param_fullrank` and `fourier_rff` in `01_frozen_tuned`:
- rebuild each run from its saved weights (`R_01_frozen_tuned`, selected epoch: projection, head, classifier) and its cached features;
- compute, at the selected checkpoint, in evaluation mode:
  - train cross-entropy (unweighted; the n-shot sets are balanced);
  - test cross-entropy;
  - train AUC;
  - test AUC.
- **Check first:** each rebuilt run must reproduce its stored test probabilities to within 1e-6. If one does not, R1 stops and the mismatch is recorded.

**Measures:**
- **Loss gap** = test loss − train loss. This is the primary measure. The test-minus-train loss gap is the standard measure in recent QML regularisation claims.
- **Train loss** on its own.
- **AUC gap** = train AUC − test AUC. It is reported, but it is uninformative if train AUC sits at 1.0. **Rule, fixed now:** if train AUC is 1.0 in ≥ 90% of a cell's runs, the AUC gap is not interpreted for that cell. This is likely at n = 5, where every head can separate 10–18 training images.
- **Seed variance.** For each test image, the variance across the 40 seeds of the predicted probability of its true class. Averaged over images.

**Statistic.** VQC − matched, and VQC − sine–cosine, per n.
- Losses: a seed-level paired bootstrap, B = 2000. The gap is a property of a run, so this is declared here as the planned statistic, not a fallback.
- Seed variance: resampled over test images.

**Predictions (the regularisation account):**
- **R1-P1.** At n = 5 the VQC has a smaller loss gap than the matched head (interval below zero), and the difference shrinks as n grows.
- **R1-P2.** At n = 5 the VQC's seed variance is lower than the matched head's (interval below zero).
- **R1-P3.** At n = 5 the VQC's **train** loss is higher than the matched head's (interval above zero). A regulariser fits the training images less tightly.

**The feature-map account predicts the opposite of R1-P3:** the VQC's train loss is no higher than the matched head's, because its features fit these coordinates better.

**R1-P4 (descriptive, both accounts).** The sine–cosine model (324 parameters) has a larger loss gap than the VQC at n = 5. If it does not, while still matching the VQC's test AUC, "smallness" is not what protects the VQC.

### 3. R2 — the heads with tuned regularisation

**What.** Each arm gets the same regularisation grid. Each picks its own best setting, independently, **per n**, on the tuning seeds, by mean validation AUC over the four datasets.

| Setting | Weight decay | Dropout on the 256 input features |
|---|---|---|
| default (the study's) | 1e-4 | none |
| wd0 | 0 | none |
| wd3 | 1e-3 | none |
| wd2 | 1e-2 | none |
| wd1 | 1e-1 | none |
| do1 | 1e-4 | 0.1 |
| do2 | 1e-4 | 0.25 |
| do5 | 1e-4 | 0.5 |

**Decided** (main chat, 9 December):
- **Weight decay stays Adam's coupled L2, as in the main study,** so only the regularisation strength changes.
  - Decoupled weight decay (AdamW) would change the optimiser too.
  - Coupled L2 is not weak here. At large values the penalty dominates Adam's normalised step, and with about 100 updates at n = 5 a value of 1e-1 can pull weights strongly towards zero.
  - The grid spans four orders of magnitude around the study's 1e-4, and the edge rule (§1) extends it to 1 if 1e-1 is selected.
  - Recent QML work reports weight decay up to about 0.3 as tuned, and as the most influential setting (arXiv:2612.10250, AdamW). That supports a wide grid.
- **Dropout sits before the projection, on the 256 features, not on the four latent coordinates** (plan §6.5).
  - It is head-agnostic, so every arm gets the same options.
  - The rates 0.1–0.5 are the usual range. The edge rule extends to 0.7 if 0.5 is selected.
- **Selection is per n.** Regularisation needs differ with data size, and the tuning seeds keep the choice off the test data. This differs from the learning-rate rule (pooled over n) and is stated as such. At n = 5 each choice rests on 20 tuning runs per setting: possibly noisy, but blind to the test data.

**Arms:** `quantum_vqc`, `matched_param_fullrank`, `fourier_rff`, each at its tuned learning rate (1e-2). The interaction of rate and regularisation is not tuned; this is a stated limitation.

**Implementation requirements:**
- weight decay applies to every trainable parameter (projection, head, classifier), as in the study;
- dropout masks come from a generator seeded from the run seed, so the batch order and initialisation equal those of the default run. The batch order already uses its own generator (`01`, line 148).

**Main runs.** For each arm and n whose selection is not `default`: 40 seeds × 4 datasets at the selected setting. Where `default` wins, the existing CPU runs are that arm's runs.

**Analyses (m = 5 each):**
- `reg_best_vs_best`: VQC at its best − matched at its best. *The fair contest.*
- `reg_sufficiency`: matched at its best − matched at default.
- `reg_vqc_gain`: VQC at its best − VQC at default.

**Criterion "closes the gap"** (fixed now). The regularised matched head closes the gap at n = 5 only if both hold:
- `reg_sufficiency` at n = 5 has a point estimate ≥ +0.0071 (half the original +0.0142) **and** an interval with lower bound > 0;
- VQC at default − matched at its best, at n = 5, has a point estimate ≤ +0.005.

The first condition stops "no detectable difference" from counting as a closed gap. A true improvement of the full +0.014 would be detectable at this sample size.

**Predictions (regularisation account):**
- **R2-P1.** The criterion is met.
- **R2-P2.** `reg_best_vs_best` at n = 5 has a point estimate ≤ +0.005.
- **R2-P3.** `reg_vqc_gain` at n = 5 is smaller than `reg_sufficiency` at n = 5.

**The feature-map account predicts:** the criterion is not met. Regularising a GELU head cannot supply trigonometric features.

### 4. R3 — the sine–cosine model, regularised

**What.**
- `fourier_rff` gets the R2 grid.
- **Plus** a frequency-weighted penalty added to the loss: λ · Σ_k ‖ω_k‖² · (‖W_cos,k‖² + ‖W_sin,k‖²). Here W are the weights from feature k to the four outputs, ‖ω_k‖² ∈ {1, 2, 3, 4}, and the bias is not penalised. This is the smoothness prior of Knitter et al. (arXiv:2610.00841).
- **Decided:** λ ∈ {1e-4, 1e-3, 1e-2, 1e-1}, at default weight decay.
  - At typical weights (about 0.1–1, 80 features × 4 outputs), the penalty at 1e-4 is negligible against a cross-entropy of about 0.7, and at 1e-1 it is of the same order.
  - The edge rule extends the grid to 1.
- Selection is per n on the tuning seeds, over all 12 settings (8 + 4).

**Analyses:**
- `fourier_reg_vs_vqc`: sine–cosine at its best − VQC at default, per n;
- `fourier_reg_gain`: sine–cosine at its best − sine–cosine at default.

**Criterion.** The function class plus regularisation reproduces the circuit's small-data result if both hold:
- `fourier_reg_gain` at n = 5 has its lower bound > 0;
- `fourier_reg_vs_vqc` at n = 5 has a point estimate ≥ 0.

**Prediction R3-P1.** The criterion is met.

**Basis.** The circuit is a restricted way of choosing coefficients in this same 81-function space (Eq. 4). If its edge is regularisation, a regularised direct fit over the same space should have it too.

### 5. R4 — bounded matched head

**What.**
- A new arm, `matched_bounded`: r = tanh( GELU(A z̃ + a) ⊙ s ).
- It has the same 24 parameters as the matched head, and its outputs lie in (−1, 1), like the circuit's ⟨X⟩.
- Bounded parameter-matched heads have been used as controls before (Hardtanh, in the published version of arXiv:2603.16973).
- Its learning rate is tuned with the study's rule (`09` grid, tuning seeds, n ∈ {5, 20, 100}, pooled). It uses the default regularisation.

**Analyses.**
- `bounded_matched_gain`: bounded − matched (both default), per n.
- `vqc_vs_bounded`: VQC − bounded matched.

**Criterion.** As R2, with `bounded_matched_gain` in place of `reg_sufficiency`.

**Prediction R4-P1.** The criterion is **not** met.

**Basis.** The shared classifier can rescale any bounded output (Section 4.8), and the sensitivity measure found the trained VQC more sensitive than the matched head, not less.

### 6. R5 — a periodic matched head (new; the feature-map test)

**What.**
- A new arm, `matched_sine`: r = sin(A z̃ + a) ⊙ s.
- It has the same 24 parameters and the same structure as the matched head, with only GELU replaced by a sine.
- Its outputs are periodic in the inputs, as the circuit's are, but it is not restricted to the circuit's 81 frequencies.
- Its learning rate is tuned with the study's rule. It uses the default regularisation.

**Analyses:**
- `sine_vs_matched`: sine − GELU matched, per n;
- `vqc_vs_sine`: VQC − sine matched.

**Prediction R5-P1 (feature-map account).** `sine_vs_matched` at n = 5 is positive (interval above zero).

**The regularisation account predicts** no difference, because the sine head is no smaller or more bounded in its parameters than the GELU head (its output bound is ±|s|, not fixed).

**Why it is fair.** Same parameter count, same projection, same tuning rule. Only the nonlinearity differs.

### 7. E4 and E3 — the circuit itself

**E4. Is training the circuit needed?**
- `quantum_vqc_frozen`: the VQC with its 24 angles fixed at their initial draw, θ ∼ 0.1·N(0, I) with the run seed. This is the same freezing as Chen et al.
- Only the projection and the classifier train.
- Its learning rate is tuned with the study's rule.
- A test checks that the angles are unchanged after training.
- **Analysis:** `trained_vs_frozen_circuit`: VQC − frozen-circuit VQC, per n.
- **Criterion (equivalence).** The two are called equivalent at an n only if the 95% interval lies inside ±0.01. That is the practical threshold of §5 of this plan, declared before the study ran.
- **Prediction E4-P1.** Equivalent at n = 5.
- **Prediction E4-P2.** At n = 100 the trained VQC is ahead, with the interval above zero.
- **Limitation.** A near-identity initialisation makes the frozen circuit a fixed map close to the CNOT network. A circuit frozen at random angles is a different control and is not run.

**E3. The circuit without entanglement.**
- `quantum_vqc_nocnot`: the VQC with every CNOT removed. Same encoding, same Rot gates, same 24 parameters, same initialisation.
- Each output depends only on its own coordinate, ⟨X_i⟩ ∈ span{1, cos z̃_i, sin z̃_i}. A test checks this numerically, as for Eq. (4).
- Its learning rate is tuned with the study's rule.
- **Analyses:**
  - `nocnot_vs_vqc`: no-CNOT − VQC;
  - `nocnot_vs_matched`: no-CNOT − matched.
- **Predictions:**
  - **E3-P1.** `nocnot_vs_vqc` at n = 5 is not negative: the interval includes zero or lies above it. Bowles et al. and Siraj B et al. found removing entanglement did not hurt.
  - **E3-P2.** `nocnot_vs_vqc` at n = 100 is negative, with the interval below zero.
  - **E3-P3.** `nocnot_vs_matched` at n = 5 is positive.

  Both accounts predict E3-P3, so it does not separate them. It shows whether entanglement is needed for any of the gain.

### 8. Outcome table (fixed now): what the paper says in each case

There are three groups of evidence:
- **(i)** R1-P1 or R1-P3 holds: the VQC fits its training images less tightly or overfits less.
- **(ii)** At least one of the R2, R3 or R4 criteria is met: regularisation reproduces the gain.
- **(iii)** R5-P1 holds: periodic features alone help the matched head.

| (i) | (ii) | (iii) | The paper says (all exploratory) |
|---|---|---|---|
| yes | yes | no | "The gain is explained by regularisation: it is reproduced by regularising the classical heads, and the VQC fits its training images less tightly." |
| no | no | yes | "The gain comes from the trigonometric feature map, not from regularisation: a 24-parameter classical head with periodic features shows it, and tuned regularisation does not reproduce it." |
| yes | yes | yes | "Both regularisation and the periodic feature map reproduce the gain. The study cannot separate them." |
| yes | no | no | "The VQC overfits less, but none of the forms of regularisation tested reproduces the gain. The cause stays open." |
| no | yes | no | "Tuned regularisation lifts the classical head to the VQC's level, but the VQC does not fit less tightly. The gain is closed by regularisation; its mechanism in the circuit is not shown." |
| no | no | no | "Neither regularisation nor periodic features, as tested, explains the gain. The cause stays open." |
| other | | | Reported as it stands, with no wording stronger than the weakest row it touches. |

- **E4 is reported on its own:**
  - equivalent → "training the 24 angles is not needed; the learned projection does the work";
  - trained ahead → "training the circuit contributes".
- **E3 is reported on its own** (entanglement).
- **Under no outcome does the paper claim quantum advantage.** The circuit's output is classical either way (Eq. 4).

### 9. Generality: E1, E2 (and E5) at native 224 × 224

| Setting | Images | Backbone and features | Projection |
|---|---|---|---|
| **E1** | native 224 (MedMNIST+, `medmnist` 3.0.2, `size=224`) | ResNet-18 ImageNet, cut after the third stage, average-pooled, 256 features | Linear(256, 4) |
| **E2** | native 224 | ViT-B/16, torchvision `IMAGENET1K_V1`, class token after the final layer norm, 768 features | Linear(768, 4) |
| **E5** (optional; cut first) | native 224 | DenseNet-121 ImageNet, final pooled, 1,024 features | Linear(1024, 4) |

- **Why these.** ResNet-18, DenseNet-121 and ViT-B/16 are among the networks benchmarked on MedMNIST+ by Doerrich et al. (Scientific Reports 2025), so our numbers sit next to a published reference. That benchmark also found that higher resolution does not consistently improve performance beyond a certain size, so a null at 224 is a plausible outcome, not a failure.
- **Preprocessing.**
  - Images are scaled to [0, 1], greyscale copied to three channels, and normalised with the ImageNet channel means and standard deviations.
  - No resize or crop. The ViT's own transform resizes to 256 and crops to 224; native 224 is used instead, the same for every backbone. This is stated.
  - The backbone is frozen and in evaluation mode. Features are computed once and cached.
- **Arms** (E1, E2): `quantum_vqc`, `matched_param_fullrank`, `fourier_rff`, and `quantum_vqc` + `matched_param_fullrank` with the frozen PCA projection. E5 has the first three only.
  - PCA is fitted per backbone on the whole training split, without labels (a fixed 10,002-image subsample for PathMNIST), as in Amendment 7.
- **Learning rates.**
  - The learned-projection arms are tuned again per setting with the study's rule.
  - The frozen-PCA arms take the rate tuned for their learned-projection arm in the same setting. That is the rule of Amendment 16(a), where both arms ran at the learned-projection rate of 1e-2.
- **Gate for E1: same images.** For each dataset and split:
  - the 224 split sizes and label arrays must equal the 28-px ones;
  - each 224 image, area-downsampled to 28 × 28, must correlate with its 28-px image at r > 0.95 (median over the split), and at r > 0.8 for every image.
  - If the gate passes, E1 is paired with the main study: same images, same n-shot indices, same seeds. If it fails, E1 is reported as unpaired and the reason is recorded.
- **Analyses per setting:**
  - Δ(n) learned;
  - Δ(n) frozen PCA;
  - VQC − sine–cosine.
- **Predictions:**
  - **G-P1** (each of E1, E2). With the frozen PCA projection, VQC − matched at n = 5 is not positive (interval includes zero or lies below it). *Basis:* the strongest follow-up in the study (p_adj 0.002 and 0.005).
  - **G-P2** (each). VQC − sine–cosine is negative at n = 50 and n = 100, with intervals below zero. *Basis:* the function-class result held in every version run.
  - **G-P3** (each). With the learned projection, Δ(5) has a positive point estimate.
    - **Decided: kept.** A prediction we expect may fail is still a prediction, and dropping it because it might fail would weaken the record.
    - The main study shows the gain rests on one dataset and reverses at d = 8, so failure is plausible. A failure is reported with the same prominence: the gain is then specific to the 28-pixel setting.
- **Outcome wording:**
  - G-P3 holds in both settings → "the gain appears with native-resolution images and a transformer backbone";
  - it holds in neither → "the gain is specific to the 28-pixel setting";
  - mixed → stated per setting.
  - **G-P1 failing** would be the most important generality result, because it would mean the dependence on a learned projection is setting-specific. It is reported in the abstract either way.
- **Device.** Each setting, with its re-execution, runs entirely on one device type: Colab CPU, or the university GPUs if they become available.

### 10. Checks without training

**C1. Duplicates across splits.**
- **Method:**
  - exact duplicates (identical pixel arrays);
  - near duplicates (64-bit perceptual hash, Hamming distance ≤ 4);
  - across train, validation and test, for all four datasets, at 28 and at 224.
- **Prediction C1-P1.** In every reported n-shot training subset, fewer than 1% of the test images have an exact or near duplicate among that subset's training images.
- **If it fails,** the affected test images are listed. The primary contrast is recomputed without them, as an exploratory sensitivity.

**C2. The threshold under sensor noise** (saved predictions of `03_robustness_v2`, binary datasets).
- **Method.** For each run and σ:
  - split the noisy test images into two halves at random, stratified, with a seed fixed now (20261209);
  - choose the decision threshold that maximises macro-F1 on one half;
  - measure F1 on the other half;
  - compare with the threshold of 0.5 on the same half;
  - recompute G (Eq. 6) with the re-chosen threshold.
- **Prediction C2-P1.** Re-choosing the threshold reduces G by at least half for every head at every σ.
- **If it holds,** "a shifted threshold" becomes a tested statement. **If it fails,** that explanation is withdrawn from the paper.
- The multi-class datasets are not included: there is no single threshold to move. This is stated.

### 11. Time and order

**Basis.**
- `logs/colab_exp31/pilot_estimate.txt`: about 100 VQC-type runs per session-hour on AMD EPYC 7B12, measured on PathMNIST.
- Classical runs are assumed at about 2,000 per session-hour. To be checked in the pilot.
- Re-execution doubles every count.

| Part | VQC-type runs (before re-execution) | Classical runs | Session-hours (with re-execution) |
|---|---|---|---|
| R1, C1, C2 | – | – | < 3 (analysis) |
| R2–R5 tuning | 800 | ~6,500 | ~23 |
| R2–R5 main runs | ≤ 800 | ≤ 4,000 | ≤ 20 |
| E4 (tuning 360 + 800) | 1,160 | – | ~23 |
| E3 (tuning 360 + 800) | 1,160 | – | ~23 |
| E1 (tuning 360 + VQC 800 + PCA-VQC 800) | 1,960 | ~3,500 | ~43 |
| E2 (same) | 1,960 | ~3,500 | ~43 |
| **Total without E5** | **≤ 7,840** | **~17,500** | **~180** |
| E5 (optional) | 1,160 | ~1,500 | ~25 |

- Unclipped re-runs come on top of this. They are mostly classical and cheap.

**Compute and dates (Anish, 9 December 2026):**
- 1–2 Colab sessions a day.
- At about 12 hours per session, that is roughly 12–24 session-hours a day. The work therefore needs about 8–15 days of running, plus restarts and checks.
- **Hard stop for runs: 17 January 2027.** This replaces 3 January, because Anish chose to move the AQT submission to early February rather than cut experiments early.
- The v2 rewrite follows the runs; the submission is in early February.
- The pilot on PathMNIST n = 100 revises the per-run times. If it shows the work cannot finish by 17 January, the cut order below applies, and the cut is recorded here with its date.

**Priority, and the cut order if 17 January comes first:**
1. R1, C1, C2 (no training);
2. R2–R5;
3. E4;
4. E1;
5. E2;
6. E3;
7. E5.

**Cut first:** E5, then E3. If the re-execution can't finish, it is deferred, and the paper names exactly which runs were reproduced. Nothing is cut silently: every cut is recorded in this plan with its date.

### 12. What each outcome means for the paper

- **A new Results section, "What explains the gain?"**: R1–R5, E4 and E3, and the row of §8 that the results land on, stated plainly. The abstract, title and conclusion change wording only as §8 allows.
- **A new Results section, "Generality"**: E1, E2 (E5), with the wording in §9.
- C1 and C2 get one or two sentences each, in Methods and Results.
- Every failed prediction is reported with the same prominence as a held one, and Table 17 grows accordingly.

### References used in this amendment
- Doerrich et al., *Rethinking model prototyping through the MedMNIST+ dataset collection*, Scientific Reports 15:7669 (2025); arXiv:2404.15786.
- Bowles, Ahmed and Schuld, arXiv:2403.07059.
- Chen et al., *Trained, Frozen, or Absent*, arXiv:2611.10801.
- Siraj B et al., *Matched but Not Better*, arXiv:2611.05442.
- Knitter et al., arXiv:2610.00841.
- arXiv:2603.16973 (published version: a bounded, Hardtanh, parameter-matched head).
- arXiv:2612.10250 (weight decay as the most influential tuned setting).

## Record of 10 December 2026 — Amendment 33, stage 1 complete; selections; analysis details fixed before any test result (no run added; no analysis changed)

**Written before any test metric of `41_reg_main` or `43_new_arms` was computed or read.** The notebook cells displayed only run counts, exit codes and replay verdicts. The per-run log files on Drive also contain each run's test AUC; none of them was read in preparing what follows. The analysis code below is committed with this record, before it is run.

### 1. What ran (Colab CPU, AMD EPYC 7B12; recorded by commit `6b0cf0a8`)

| Namespace | Runs | What |
|---|---|---|
| `40_reg_tuning` | 2,800 | the regularisation menu on the tuning seeds: VQC 800, matched 800, sine–cosine 1,200 (validation only; no predictions stored) |
| `42_lr_new_arms` | 1,440 | the learning rate of the four new arms (09's grid and rule; validation only) |
| `41_reg_main` | 1,920 | 40 confirmatory seeds at each selected non-default setting: VQC 640, matched 480, sine–cosine 800 |
| `43_new_arms` | 3,200 | `matched_bounded`, `matched_sine`, `quantum_vqc_frozen`, `quantum_vqc_nocnot`, 800 each |

**Re-execution (section 1).** All 9,360 runs were re-executed on the same processor, with the thread count each was recorded with (circuits 2, classical heads 1), by the code of the recording commit (`replay.py --clip 20 --code-at 6b0cf0a8`): **9,360 of 9,360 IDENTICAL** (`C_40` 2,800, `C_41` 1,920, `C_42` 1,440, `C_43` 3,200).

**Clipping.** It acted in **no circuit run**, and in 593 classical runs: 286 in 40, 121 in 41, 29 in 42 and 157 in 43. Each was re-executed without clipping (`--clip inf`, `CU_`). Every one passed the step-level prefix check of Amendment 30 ("P1 (step level) HOLDS for every unclipped run"). The 29 runs of 42 store no per-epoch history, so their epoch-level check reads "not compared", as for every tuning namespace; the step-level check covers them (29 of 29).

**Operational fixes, no effect on any number.**
- The notebooks' environment cell now downloads micromamba from its GitHub release; the old address returned a page that is not an archive.
- The re-execution cell now creates the code worktree once, before its processes start. Four processes creating it at once made three fail with "already exists"; the re-run skipped every finished run.

### 2. Selections (validation AUC only; tuning seeds 90001–90005)

**Learning rates** (`artifacts/lr_selection_42_lr_new_arms.json`, 09's rule, pooled over n = 5, 20, 100): `matched_bounded`, `matched_sine`, `quantum_vqc_frozen` and `quantum_vqc_nocnot` all selected **1e-2**, interior to the grid. In the per-regime breakdown, which is a sensitivity display and not used for selection, `quantum_vqc_frozen` preferred 3e-2 at n = 5.

**Regularisation** (`artifacts/reg_selection.json`, per arm and n):

| Arm | n = 5 | 10 | 20 | 50 | 100 |
|---|---|---|---|---|---|
| `quantum_vqc` | do2 (dropout 0.25) | wd3 (1e-3) | wd3 | wd0 (0) | default |
| `matched_param_fullrank` | wd2 (1e-2) | do1 (dropout 0.10) | wd3 | default | default |
| `fourier_rff` | do2 | do2 | do1 | fp3 (penalty 1e-3) | fp3 |

No selection lies on the edge of its family, so no extension was run.

### 3. Analysis details fixed now (before any result), where Amendment 33 leaves them open

**Code.** `scripts/analyse_amendment33.py` (R2–R5, E3, E4, the outcome table), `scripts/r1_fit_gap.py` (R1), `scripts/checks_amendment33.py` (C1, C2), and the defaults check in `scripts/replay.py`. The tests are in `tests/test_amendment33_analysis.py`. Each script's docstring states its method in full.

**(a) The defaults check, a gate before any contrast.** The new runs are paired with baselines recorded by earlier commits. So the code of `6b0cf0a8` must reproduce baseline runs bit for bit on the same processor and thread count: `replay.py --defaults-check 6b0cf0a8`, target `D_<source>`.
- Runs: seed 42, all 20 cells, of each baseline arm:
  - `quantum_vqc` (lrh = lrq = 1e-02) from `31_entangling_range`;
  - `matched_param_fullrank` (notanh = 0) from `32_squash`;
  - `fourier_rff` (lrh = 1e-02) from `39_fourier_cpu`.
- Every one must be IDENTICAL. If any is not, no contrast is computed and the difference is recorded here.

**(b) The sides of each contrast.**
- Defaults: the baseline arms as in (a), each selected by an explicit predicate that also excludes any regularisation key.
- "At its best": at each n, the arm's selected setting. That is its `41_reg_main` runs, or its baseline runs where it selected `default`. A contrast between "best" and "default" of one arm is therefore exactly zero at an n where `default` was selected (estimate 0, p = 1).
- The new arms: from `43_new_arms`, at their selected rate.
- Two runs matching one (dataset, n, seed) stop the analysis. A contrast is computed only with all 20 cells and all 40 seeds on both sides.

**(c) Groups** (m = 5 each, BH within each, as section 1):
- `reg_best_vs_best`, `reg_sufficiency`, `reg_vqc_gain`;
- `reg_vqc_default_vs_matched_best` (the second part of the R2 criterion);
- `fourier_reg_vs_vqc`, `fourier_reg_gain`;
- `bounded_matched_gain`, `vqc_vs_bounded`;
- `sine_vs_matched`, `vqc_vs_sine`;
- `trained_vs_frozen_circuit`;
- `nocnot_vs_vqc`, `nocnot_vs_matched`;
- `reference_vqc_vs_matched` (VQC default − matched default on CPU, as Amendment 28's `primary_cpu`; a reference only).

**(d) Sensitivities.**
- **Per-dataset rows:** each cell alone, from the same bootstrap draws.
- **Without BloodMNIST:** the equal-weight mean of the other three cells, from the same draws, with BH within its own five rows.
- Both are descriptive and never enter a criterion.

**(e) Interval wording, applied mechanically.**
- "Interval above zero" means lower bound > 0.
- "Interval below zero" means upper bound < 0.
- "Not negative (includes zero or lies above it)", for E3-P1, means upper bound ≥ 0.
- "Positive", for E3-P3, means interval above zero: the plan's usage in R5-P1, and the stricter reading.
- "Inside ±0.01", for E4, means lower bound ≥ −0.01 and upper bound ≤ +0.01.
- The thresholds +0.0071 and +0.005 compare point estimates, as section 3 states.

**(f) Without clipping.** The same groups, with the same bootstrap draws, run on the views `X_<namespace>` (`build_unclipped_view.py`).
- The selections stay those of the procedure, made from the recorded tuning runs.
- `selection-check` reports, descriptively, whether the unclipped tuning runs would have selected differently: regularisation from `X_40_reg_tuning`, rates from `X_42_lr_new_arms`.

**(g) R1.**
- **Weights and integrity.** Rebuilt from the `R_01_frozen_tuned` weights with the code of the commit that trained them. Integrity tolerance 1e-6, as section 2 fixes: one failure stops R1, and the tolerance is not relaxed without a dated amendment.
- **Cross-entropy:** unweighted, from the model's logits on the cached features, in evaluation mode.
- **Loss and train-CE contrasts:** seed-level paired bootstrap, B = 2000. Resampling is within each (dataset, n) cell, with equal weight over datasets; the generator is seeded from the analysis name and n.
- **AUC-gap rule.** A cell where train AUC is 1.0 in ≥ 90% of runs of either arm is flagged. A pooled row containing such a cell is marked not interpreted.
- **Seed variance:** sample variance (ddof = 1) over the 40 seeds of the true-class probability, from the stored predictions; bootstrap over test images.
- **R1-P1's "shrinks as n grows":** |estimate at n = 100| < |estimate at n = 5|.
- **Without clipping:** the `U_01_frozen_tuned` run replaces each run whose R_ record shows a step above 20.
- **Outcome table:** the recorded table uses the recorded R1, and the unclipped table the unclipped R1.

**(h) C1.**
- Exact duplicates: SHA-1 of the pixel array.
- Near duplicates: 64-bit pHash, from luminance (ITU-R 601), Lanczos resize to 32 × 32, 2-D DCT-II, top-left 8 × 8 against their median. Hamming distance ≤ 4.
- The n-shot subsets are regenerated exactly as `get_loaders` draws them.
- The 224-px pass runs with stage 3.

**(i) C2.**
- One stratified split of each binary dataset's test images, `default_rng(20261209)`, shared by every run and σ.
- **Threshold:** chosen on half A over every distinct score; ties go to the value closest to 0.5.
- **G (half B):** the per-seed formula of `13_family_table.stat_calibration_gap`. The re-chosen version uses each σ's own threshold, σ = 0 included.
- **Pooling:** over seeds within cells, then equal weight over cells.
- **Pairs with G at 0.5 ≤ 0:** "not applicable" in C2-P1, counted neither for nor against.

## Record of 11 December 2026 — Amendment 33: the defaults check passed; C1 at 28 px fails; the C1 sensitivity method (fixed before it is computed)

**Defaults check (Record of 10 December, (a)).** The code of `6b0cf0a8` re-executed, on Colab CPU (AMD EPYC 7B12) with the recorded thread counts:
- 20 baseline runs of `31_entangling_range`;
- 20 of `32_squash`;
- 40 of `39_fourier_cpu`. Seed 42, every cell; both rows of 39 at a rate of 1e-02.

**All 80 are IDENTICAL.** The Amendment 33 options left the defaults unchanged, and the new runs may be paired with the baselines.

**C1 at 28 px (exploratory; method as fixed on 10 December, (h)).** C1-P1 **FAILS**, because of BreastMNIST. The other three datasets meet it.

**Share of test images with a duplicate in an n-shot subset:**

| Dataset | Largest share in any subset | Mean share at n = 100 |
|---|---|---|
| BreastMNIST | 1.92% at n = 5, rising to 14.74% at n = 100 | 11.47% |
| PneumoniaMNIST | 0.96% | — |
| BloodMNIST | 0.09% | — |
| PathMNIST | 0.06% | — |

**Exact duplicates (identical 28-px arrays):**
- BreastMNIST: 1 train–test;
- BloodMNIST: 5 train–test, 1 validation–test, 3 train–validation;
- PneumoniaMNIST: 10 train–validation;
- PathMNIST: none.

**Near duplicates (pHash, Hamming ≤ 4).** Test images with a near duplicate in the full training split:
- BreastMNIST: 49 of 156;
- PneumoniaMNIST: 28 of 624;
- BloodMNIST: 6 of 3,421;
- PathMNIST: 20 of 7,180.

**Consequences:**
- The manuscript's statement that no image appears in more than one split is **not true at 28 px**, even for exact copies, and must be corrected.
- A pHash match at 28 px can also join two different images that look alike. The criterion was fixed in advance, so the verdict stands as defined. A visual look at the flagged pairs may be reported as a description only.

**C1 sensitivity: method fixed now, before it is computed.**
- The primary contrast (VQC − matched, `01_frozen_tuned`, d = 4) is recomputed with the engine of `14_exploratory_table` (B = 2000), on all test images and without the affected ones.
- In each (dataset, n) cell, the removed test images are those with an exact or near duplicate in the training subset of **any** of the cell's 40 seeds (the union).
- Every seed is then scored on the same images, so the nested bootstrap is unchanged, and the removal is at least as large as each subset's own.
- The code is `scripts/checks_amendment33.py c1-sensitivity`, notebook cell 20.

**Data source.** `03_robustness_v2` (for C2) is not on Drive. It, and `01_frozen_tuned` with its R_/U_ re-executions where Drive lacks them, are taken from the published data record (10.5281/zenodo.24465986: `runs_03_robustness_v2.zip`, `runs_01_frozen_tuned.zip`). These are the same files as deposited.

**Run time of the contrasts (added 11 December 2026, morning; no analysis changed).**
- The recorded pass of `analyse_amendment33.py contrasts` takes about 45 minutes per group on Colab CPU (8 cores, 7 workers), about 11 hours for the 14 groups. The estimate of 1–2 hours given before the run was wrong.
- Three options were added before any unclipped result. None changes a number.
  - `--cache-dir` keeps each group's replicates on Drive as it finishes.
  - `--only` splits a pass across sessions.
  - `--reuse-from`, for the unclipped pass only, takes from the recorded cache every cell whose test probabilities, labels and seeds are identical to the recorded pass. The bootstrap seed depends only on the group and the cell, so those replicates are the same bit for bit. Only cells containing an unclipped re-execution are recomputed.
- On synthetic data the reused and fully recomputed caches were identical for all 14 groups.
- The recorded pass, already running at `f2a321ef`, is kept as it is; its cache is copied to Drive when it finishes.
- R1's per-run file and summary, and the C1 sensitivity's replicates, are written straight to Drive (`A33_RESULTS_DIR`, `--cache-dir`), for the same reason.

## Amendment 34 — written 11 December 2026, after R1's integrity check and before any R1 statistic. R1's integrity tolerance.

**What happened.** R1 (Amendment 33, section 2) rebuilds each run of `01_frozen_tuned` from the weights of its re-execution, `R_01_frozen_tuned`, and requires the rebuilt model to reproduce the stored test probabilities within 1e-6.
- All 2,400 runs were rebuilt on Colab CPU with the code of their own commits.
- 1,404 were within 1e-6. 996 were not.
- Over all runs the largest absolute difference had a median of 7.8e-7 and a maximum of 6.5e-6.
- By the rule, R1 stopped. No R1 statistic was computed.

**Why.** The stored probabilities were computed on the GPU of the re-execution, and the rebuild runs on CPU. In float32 the two devices sum in a different order, which moves probabilities by about 1e-7 to 1e-5. A wrong weight file, a wrong model or a wrong commit gives differences many orders larger. So the check still shows that every rebuilt model is the trained one. The tolerance of 1e-6 did not allow for the change of device.

**Change.** The tolerance becomes **1e-5**, the value Amendment 22 used for the same check on runs stored from the same cached features (`R_15`, `R_16`).

**Unchanged:**
- R1 still stops if any run fails; failing runs are not excluded.
- The measures, statistics, predictions and their thresholds.
- The unclipped version.

At 1e-5 all 2,400 runs pass; the largest difference is 6.5e-6. The effect on the measured cross-entropies is of the same order, far below any difference R1 can detect.

**Approved** by the PI on 11 December 2026. Code: `scripts/r1_fit_gap.py` (`TOL`). Each run's status is judged from its stored difference, so nothing was rebuilt again.

## Amendment 35 — written 11 December 2026, after Amendment 33's stage-1 results and before any code or run for it. Testing the periodic-head finding on runs it has not seen.

**Why.** Stage 1 of Amendment 33 found, by looking at data (exploratory):
- a 24-parameter matched head with a **sine** activation beats the GELU matched head: +0.0269 [+0.0173, +0.0369] at n = 5, and +0.0101 [+0.0010, +0.0197] without BloodMNIST. It also beats the VQC at every n.
- the VQC **without CNOTs** beats the full VQC at every n: +0.0266 at n = 5 and +0.0166 at n = 100.

Two tests, fixed here before they run, decide whether either can be reported as more than exploratory.

### Part A — fresh-seed replication at 28 px

**Design.**
- **Seeds:** 40 new seeds, 70001–70040. The code stops if any of them appears in any earlier seed list: confirmatory, tuning, `ALL_SEEDS` or otherwise.
  - Each seed draws a new n-shot training subset and a new initialisation. The test images are the same, so this is a replication across draws, not a new test set. The paper says so.
- **Arms:**
  - `quantum_vqc`, `matched_param_fullrank`, `matched_sine`;
  - each at a learning rate of 1e-2, as already tuned (Amendment 3a; Amendment 33 for `matched_sine`);
  - weight decay 1e-4, the squash, d = 4;
  - frozen 28-px ResNet-18 features, cached for the new seeds exactly as before;
  - the study's epochs, patience and checkpoint rule.
  - Nothing is re-tuned.
- **Device:** Colab CPU, AMD EPYC 7B12, with circuits on 2 threads and classical heads on 1, as recorded in stage 1.
- **Why these arms.** The claim under test is that a classical periodic head reproduces the gain. The original gain itself (VQC − matched) is replicated alongside, because it rests on one dataset and its replication is informative either way.

**Hypotheses, all at n = 5.** H1 and H3 form the confirmatory family: BH over m = 2, two-sided α = 0.05.
- **H1:** sine − matched > 0. *Prediction: holds.* Basis: the stage-1 interval excludes zero with and without BloodMNIST.
- **H3:** VQC − matched > 0, a replication of the original Δ(5). *Prediction: holds, with real risk.* Without BloodMNIST it was +0.0048 [−0.0066, +0.0160]. A failure is reported with the same prominence as a success.
- **H2** (non-inferiority, outside the BH family; margin fixed now): the upper 95% bound of VQC − sine is below +0.005. *Prediction: holds.*

**Statistic.** The study's nested bootstrap (`14_exploratory_table`'s engine): B = 2000, paired on dataset, n and seed, equal weight per cell.

**Secondary rows (descriptive):** every n, per dataset, without BloodMNIST, and slopes.

**Wording.**
- H1 holds → "replicated on fresh seeds: a 24-parameter classical head with a sine activation outperforms the GELU matched head at n = 5".
- H1 fails → the periodic-head result stays exploratory, and the paper says it did not replicate.
- H3 is reported either way, beside the original Δ(5).

**Re-execution:**
- every run is re-executed on its own device type and must be IDENTICAL;
- every run in which clipping acted is re-executed without it;
- the analysis is reported recorded and unclipped.

### Part B — stage 3 (E1, E2) gains two arms

**Arms added to E1 and E2** (learned projection only): `matched_sine` and `quantum_vqc_nocnot`. Each setting tunes their learning rate with the study's rule: the same grid and the same tuning seeds.

**Predictions** (each of E1, E2; BH within each analysis, m = 5):
- **G-P4:** sine − matched at n = 5 has its interval above zero.
- **G-P5:** at no n does no-CNOT − VQC have its interval below zero.
- **G-P6** (descriptive): VQC − sine at n = 5 has a point estimate ≤ 0.

Amendment 33's G-P1 to G-P3 are unchanged.

### Cost

**Basis.** In stage 1's re-execution, one Colab session (4 processes × 2 threads) ran about 300 circuit runs per hour, over all four datasets, PathMNIST included: 1,600 runs of `43_new_arms` in about 5 hours.

| Part | Circuit runs | Classical runs | Session-hours, with re-execution |
|---|---|---|---|
| A | 800 | 1,600 | ~6, plus the new-seed feature caches |
| B, no-CNOT (2 settings × (360 tuning + 800)) | 2,320 | – | ~16 |
| B, sine (2 settings × about 1,160) | – | about 2,320 | ~2 |

The time to build a feature cache for the new seeds is not yet measured. It is timed on PathMNIST n = 100 before Part A launches, and this estimate is revised then.

### Order and cuts

**Order:** Part A first, then E1 with both new arms, then E2. The run deadline stays 17 January 2027.

**Cut order if time runs out:** E5, then no-CNOT in E2, then no-CNOT in E1. Every cut is recorded here with its date.

**Approved** by the PI on 11 December 2026, before any code or run for it.

## Record of 11 December 2026 — Amendment 35, Part A: code details fixed before any run (no analysis changed)

Code: `scripts/build_fresh_caches.py`, `scripts/analyse_amendment35.py`, `tests/test_amendment35.py`, `scripts/a35_colab.ipynb`, and `config.FRESH_SEEDS` (70001–70040). `replay.py` and `build_unclipped_view.py` know `44_fresh_seeds`.

- **Seeds.** The fresh seeds are checked against every seed list the code defines (tests) and against every seed recorded in a shard file name on Drive (notebook, role T), before any cache is built.
- **Caches.** All 800 are built by `01.get_cached_features` itself, in a step of their own, before any run. A training run never builds one, because building draws from the random stream the head is initialised from. Each file is written to Drive under a temporary name and renamed only after its SHA-256 is checked. Runs read a local copy verified file by file.
- **Runs.** Namespace `44_fresh_seeds`, d = 4, learning rate 1e-2 (circuit rate 1e-2 for the VQC), weight decay 1e-4, the squash, no other option. Training curves are saved (`--train-history`), as in Amendment 33. Colab CPU, AMD EPYC 7B12; circuits 2 threads, classical heads 1.
- **Which pass decides.** H1, H2 and H3 are decided on the recorded runs (clip 20), as every confirmatory test of the study is. The pass without clipping is reported beside them with the same bootstrap draws. If the two disagree on any hypothesis, both are reported and the disagreement is stated.
- **H3's reference.** H3 is reported beside the original Δ(5) = +0.0142 [+0.0025, +0.0256] (GPU) and its CPU counterpart, +0.0155 [+0.0044, +0.0270] (Amendment 33's reference row), because Part A runs on CPU.

## Amendment 36 — written 11 December 2026, before any stage-3 code or run

**Why.** The main result is at 28 × 28 with one backbone (ResNet-18). Stage 3 as planned tests other backbones only at 224 × 224. If the gain does not appear at 224 (E1), the 224 backbones say nothing about whether the 28-px result holds with another backbone. A reviewer can fairly ask exactly that. This amendment adds that test. It was raised by the PI on 11 December 2026, after stage 1's results and before any stage-3 code or run. No stage-3 result exists.

### 1. New setting E6 — DenseNet-121 at 28 × 28

| Setting | Images | Backbone and features | Projection |
|---|---|---|---|
| **E6** (new) | the study's 28 × 28 images, through the study's own pipeline | DenseNet-121 ImageNet (`IMAGENET1K_V1`), final pooled, 1,024 features | Linear(1024, 4) |
| **E5** (kept) | native 224 | DenseNet-121 ImageNet, final pooled, 1,024 features | Linear(1024, 4) |

**Only the backbone differs from the main study.**
- The images, the upsampling (bilinear to 224, `align_corners=False`), the grey-to-three-channel copy, the ImageNet normalisation, the n-shot indices, the seeds (`CONFIRMATORY_SEEDS`), d = 4, the squash, weight decay, epochs, patience and checkpoint rule are the main study's. E6 is therefore paired with the main study image for image and seed for seed.
- The backbone is frozen and in evaluation mode. Features are computed once and cached.
- **Cut point: the final pooled features (1,024).** DenseNet *could* be cut earlier, but it is not:
  - Duong et al. (2026), the closest published study, used frozen DenseNet-121 with its "globally pooled penultimate activations" (1,024 features). MedMNIST+ also uses the final features. Our numbers then sit next to both.
  - E5 uses the same cut, so E6 vs E5 differs only in resolution.
  - The 2 December decision already dropped an early DenseNet cut, because no comparable study uses one.
  - ResNet-18 keeps its cut after the third stage, because that is the main study's setting. A DenseNet stage is not a ResNet stage, so "the same cut" has no exact meaning across the two. This is stated.
- **Not standardised.** Duong standardises features per training split; the main study does not, so neither does E6. Only the backbone changes.
- **The projection is larger** (4,100 parameters, against 1,028 for ResNet's 256 features). It is the same for every arm within a setting, so each head contrast stays fair within the setting. Settings are not compared head-to-head on this.

**Arms (E6), seven:** `quantum_vqc`, `matched_param_fullrank`, `fourier_rff`, `matched_sine`, `quantum_vqc_nocnot`, and `quantum_vqc` + `matched_param_fullrank` with the frozen PCA projection.
- PCA is fitted on the DenseNet features of the whole training split, without labels (the fixed 10,002-image subsample for PathMNIST), as in Amendment 7.

**Learning rates.** The learned-projection arms are tuned for E6 with the study's rule (`09_lr_selection.py`: the same grid, the same tuning seeds 90001–90005). The frozen-PCA arms take the rate tuned for their learned-projection arm (Amendment 16(a)).

### 2. E5 gets the same seven arms

E5 had three arms (VQC, matched, sine–cosine). It now has the same seven as E6, so every stage-3 setting (E1, E2, E5, E6) has one arm set and one set of analyses. E5's learning rates are tuned with the same rule; its PCA is fitted on its own features. E5 stays paired with the main study only if E1's same-image gate passes.

### 3. Predictions (fixed now; BH within each analysis, m = 5)

**E6** (analyses: Δ(n) learned; Δ(n) frozen PCA; VQC − sine–cosine; sine − matched; no-CNOT − VQC):
- **D-P1.** With the frozen PCA projection, VQC − matched at n = 5 is not positive (interval includes zero or lies below it). *Basis:* as G-P1.
- **D-P2.** VQC − sine–cosine is negative at n = 50 and n = 100, with intervals below zero. *Basis:* as G-P2.
- **D-P3.** With the learned projection, Δ(5) has a positive point estimate. *Basis:* as G-P3. Failure is plausible (the gain rests on one dataset in the main study) and is reported with the same prominence.
- **D-P4.** Sine − matched at n = 5 has its interval above zero. *Basis:* stage 1 (exploratory), and Amendment 35's H1.
- **D-P5.** At no n does no-CNOT − VQC have its interval below zero. *Basis:* stage 1 (exploratory), as G-P5.

**E5:** G-P1 to G-P5 apply, exactly as for E1 and E2.

**Outcome wording (E6):**
- D-P3 and D-P4 hold → "the 28-px results hold with a second backbone";
- D-P3 fails → "the VQC's gain at 28 px is specific to the ResNet-18 features";
- D-P4 fails → the sine result is stated as specific to ResNet-18 features.
- D-P5 is reported as G-P5 is (entanglement).

### 4. Re-execution and device

As every part of Amendment 33: every run re-executed on its own device type and IDENTICAL; every run in which clipping acted re-executed without it; the analysis reported recorded and unclipped. Colab CPU, AMD EPYC 7B12; circuits 2 threads, classical 1. Shard key: `backbone=densenet121` (an optional axis, set only when it differs from the default), so every earlier run keeps its name.

### 5. Cost

**Basis (measured in stage 1's re-execution, 28 px, Colab CPU):** about 300 circuit runs per session-hour (4 processes × 2 threads; 1,600 runs in about 5 hours) and about 1,900 classical runs per session-hour (8 × 1; 1,600 runs in about 50 minutes). The older pilot basis (about 100 circuit runs per session-hour, §11) was slower; if the first stage-3 runs are slower than 300, this table is revised. A head trains on cached features, so a run costs about the same at 28 and at 224. Re-execution doubles each count.

| Setting | Circuit runs | Classical runs | Session-hours, with re-execution |
|---|---|---|---|
| E6 (VQC: tuning 360 + 800; no-CNOT: tuning 360 + 800; PCA-VQC 800) | 3,120 | ~4,700 | ~26, plus feature extraction |
| E5 (the same arms) | 3,120 | ~4,700 | ~26, plus feature extraction |

**Not yet measured:** feature extraction. E6 feeds 224-px (upsampled) inputs to DenseNet, so it costs as much per image as E5. It is timed on PathMNIST before any stage-3 launch, and this table is revised then.

### 6. Order, and no cuts planned

**Order:** Amendment 35 Part A → E6 → E1 → E2 → E5. E3 and E4 are done.

**No cut is planned now.** Every arm above is meant to run. If time does run short, a cut is decided then, from run times only and never from any result, and recorded here with its date and reason. A cut setting is named in the paper as not run. This replaces the cut orders of Amendment 33 (§11) and Amendment 35.

### 7. What it changes in the paper

The "Generality" section reports E6 first, beside the main study, because it is the direct test of the 28-px result. E1, E2 and E5 follow.

**Approved** by the PI on 11 December 2026, before any code or run for it.

## Amendment 37 — written 12 December 2026, before any stage-3 run (no stage-3 result exists)

**Why.** Stage 3 needs two things the plan does not yet say: how its features are computed, and a check that its inputs are not stuck at the edge of the squash. Nothing here changes a test, a prediction or a rule of Amendments 33, 35 or 36.

### 1. Feature banks

**The problem.** The study's per-seed cache runs the backbone on every image a run uses, the whole test split included, for every seed. One PathMNIST cache took 244 s with ResNet-18 on Colab CPU (Amendment 35, role T). ViT-B/16 costs about ten times more per image, so this route would take weeks.

**The method.** For stage 3, each image of each split passes **once** through the frozen backbone (`src/feature_bank.py`). Each run then takes the rows of its own images:
- the images are chosen by `split_indices`, the function `get_loaders` itself uses (moved out of it unchanged; a test compares it with a copy of the previous code);
- the training rows are in the order the per-seed cache stores them (the training loader's first-epoch order);
- the image-to-input pipeline is the study's own (`GPUBatches`, no shuffling, no augmentation), in batches of 32.

A frozen backbone in evaluation mode maps an image to the same features in any subset, so the only possible difference is floating-point summation order inside a batch.

**The gate, before any stage-3 run.** On the study's own setting (ResNet-18, 28 px), features taken from a bank are compared with Amendment 35's per-seed caches, for every dataset and n and four seeds (80 caches). They must have the same meta, the same labels in the same order, the same shapes, and features within 1e-5 (Amendment 34's tolerance). **If the gate fails, no stage-3 run starts.**

**Also recorded with every bank file:** the SHA-256 of the image file read; a second extraction of 256 random images, in other batches (7 images) on other threads (2), with the largest difference; and, at 224 px, a check that the study's upsampling (bilinear to 224) leaves a 224-px image unchanged.

### 2. Saturation of the squash (descriptive)

**Why.** The projection feeds (π/2)·tanh. A larger backbone could push the four inputs to ±π/2 more often. Then a null result could mean "the inputs are stuck", not "there is no gain".

**What is reported**, with the measures of `17_latent_saturation.py` (E8): for each latent coordinate, the share of test images with |(π/2) tanh(z)| > 0.95·π/2; and n_active, the number of coordinates with a share below 0.5.
- **Frozen PCA projection:** before any run. It is fixed per dataset and setting, so it is computed from the pool and the test features, for every setting and for the study's own.
- **Learned projection:** after the runs, from the weights saved by the re-execution, for every run at n = 5 and n = 100, per arm.

It is reported beside the predictions of each setting. **It decides nothing:** no test, no threshold.

### 3. Runs, in the order of Amendment 36

| Setting | Backbone, images | Tuning namespace | Run namespace |
|---|---|---|---|
| E6 | DenseNet-121, 28 px | `51_e6_tune` | `52_e6` |
| E1 | ResNet-18, 224 px | `45_e1_tune` | `46_e1` |
| E2 | ViT-B/16, 224 px | `47_e2_tune` | `48_e2` |
| E5 | DenseNet-121, 224 px | `49_e5_tune` | `50_e5` |

- **Keys:** `bb` (backbone) and `img` (image size), each only when set, so every earlier run keeps its name.
- **Tuning:** `09_lr_selection.py` unchanged (the same 6 rates, tuning seeds 90001–90005, n = 5, 20, 100, mean validation AUC), per setting, for the five learned-projection arms. The frozen-PCA arms take the rate of their learned arm (Amendment 16(a)). Amendment 33's edge rule applies: one point further, 1e-4 below 3e-4 and 3e-1 above 1e-1.
- **Runs:** the 40 confirmatory seeds, n = 5–100, d = 4, training curves saved. Colab CPU, AMD EPYC 7B12; circuits 2 threads, classical heads 1.
- **Re-execution:** every tuning and main run re-executed and IDENTICAL; every run in which clipping acted re-executed without it.

### 4. The analysis of each setting (fixed now)

Six contrasts, each over n = 5–100, BH within each (m = 5), with the study's nested bootstrap (B = 2000):
1. VQC − matched, learned projection (Δ(n));
2. VQC − matched, frozen PCA projection;
3. VQC − sine–cosine model;
4. sine − matched;
5. no-CNOT − VQC;
6. VQC − sine.

The predictions are those of Amendments 33, 35 and 36: G-P1 to G-P5 for E1, E2 and E5 (G-P6 for E1 and E2), and D-P1 to D-P5 for E6. They are read with Amendment 33's conventions: "interval above zero" means a lower bound above 0; "below zero", an upper bound below 0; "not positive", a lower bound at or below 0. Contrast 6 is descriptive where no prediction names it.

Decided on the recorded runs; the analysis without clipping is reported beside, with the same bootstrap draws. Every stage-3 result is exploratory.

**Approved** by the PI on 12 December 2026 (10:59 IST), before any stage-3 run.

## Amendment 38 — written 12 December 2026: clinical metrics and cost (descriptive; no new training)

**Why.** Medical-imaging reviewers expect more than AUC: sensitivity, specificity, balanced accuracy and calibration. Matched-control papers (Duong et al. 2026) also report the cost of each model. Both can be computed from what every run already saved (test probabilities, labels, wall time), so no run is added. Some of the underlying AUC results have been seen, so everything here is **descriptive and exploratory**. The definitions are fixed now, before any of these numbers is computed.

### 1. Clinical metrics, from the saved test predictions

Computed on each run's test split, with the predicted class as the arg-max of the probabilities (no threshold is tuned, so nothing is chosen on test data).

| Metric | Datasets | Definition |
|---|---|---|
| Sensitivity, specificity | BreastMNIST, PneumoniaMNIST | Positive class = the disease: "malignant" (BreastMNIST label 0) and "pneumonia" (PneumoniaMNIST label 1), read from `medmnist.INFO` and checked by name |
| Balanced accuracy | all four | The mean of the per-class recalls |
| Macro F1 | all four | The mean of the per-class F1 scores |
| Expected calibration error (ECE) | all four | Top-label confidence, 15 equal-width bins, weighted by bin size |
| Brier score | all four | The mean over images of the squared error between the probability vector and the one-hot label |

**Contrasts:** the same pairs as the AUC analyses, each at n = 5–100:
- the main result, VQC − matched (`01_frozen_tuned`, the confirmatory seeds);
- Amendment 35 Part A: sine − matched, VQC − matched, VQC − sine (`44_fresh_seeds`);
- stage 3: the six contrasts of each setting (Amendment 37).

**Statistics:** the study's nested bootstrap design (seeds, then test images, within each dataset and n; equal weight per cell; B = 2000), in a script of its own. Estimates and 95% intervals only: no p-values, no BH, no prediction.

### 2. Cost, from the saved wall times

The main runs (`01_frozen_backbone_ablation.py`) do not record their training time; the tuning runs (`09_lr_selection.py`) do (`wall_time`), for every arm they tune, at n = 5, 20 and 100. So the cost table comes from the tuning namespaces: the stage-3 ones (all five learned-projection arms, Colab CPU) and `42_lr_new_arms`. For every arm: the median training time per run, per dataset and n and over all its runs, with the head's and the whole model's parameter counts, and core-seconds (time × threads; 2 for circuit arms, 1 for classical ones, the protocol's rule). Times are compared only **within one namespace** (one device and thread rule). The backbone's cost, the same for every arm, is not included.

### 3. Not done, and why (stated as limitations in the paper)
- **Real quantum hardware:** not feasible in time. Every result is simulated, noise included (`07_hardware_noise.py`).
- **Fine-tuned backbones and other image types (for example 3D scans):** each is a study of its own.
- **Full data:** already in the study (`17_fulldata`, exploratory); not repeated.

**Approved** by the PI on 12 December 2026 (18:20 IST), before any of these numbers was computed. (Section 2 names its source precisely: the wall times are those of the tuning runs, the only runs that record one.)

---

## Amendment 39 — written 13 December 2026: the frozen PCA projection at a usable scale (exploratory)

**Why.** Amendment 37's saturation check, computed from the feature banks before any stage-3 outcome existed, showed that the frozen PCA projection feeds the squash at very different scales. With ResNet-18 (the study's setting and E1) the principal coordinates have spreads of 0.1–0.4, so the angles (π/2)·tanh(z) use a small part of the circuit's range. With DenseNet-121 and ViT-B/16 (E6, E2, E5) the spreads are 2–6, and 50–85% of images sit at the ends of the squash (n_active 0–2 of 4). A learned projection sets its own scale; a frozen one cannot. So the result that the gain needs a projection trained with the head could be, in part, an effect of input scale, and in E2, E5 and E6 the frozen-PCA predictions (G-P1, D-P1) could hold trivially. This was not examined before: the saturation check of the main study (E8) measured learned-projection runs only, and only for inputs stuck at the ends of the squash, not for inputs that are too small.

### 1. The control
`bottleneck_policy = "pca_scaled"`: the same frozen principal directions, fitted on the same unlabelled pool; each coordinate is divided by its standard deviation on that pool, so every input of the squash has spread 1. Spread 1 is fixed now and not tuned (for Gaussian inputs, about 7% of images lie beyond the saturation level |z| > 1.83). Nothing else changes: squash, heads, training, selection rule and seeds are those of the setting. The scales are recorded per run (`pca_scale`).

### 2. Runs
Namespace `53_pca_scaled`; the 40 confirmatory seeds; n = 5, 10, 20, 50, 100; d = 4; Colab CPU (AMD EPYC 7B12), the thread rule of Amendment 33.

| Setting | Arms | Rates |
|---|---|---|
| main: ResNet-18 at 28 px, features from its bank (bit-identical to the per-seed caches; keys `bb=resnet18_l3`, `img=28`) | `quantum_vqc` and `matched_param_fullrank`, each with `pca_scaled` and with `pca` | 1e-2, the study's rate, for both |
| E6, E1, E2, E5 | `quantum_vqc` and `matched_param_fullrank` with `pca_scaled` | the setting's tuned rate of the learned arm (Amendment 16(a)) |

9,600 runs, 4,800 of them with circuits; about 30 session-hours, estimated from the PathMNIST timings of Amendment 37. Every run is re-executed and must be IDENTICAL; every run in which clipping acted is re-executed without clipping, as in Amendment 33.

### 3. Analysis and predictions
Nested bootstrap (B = 2000), BH within each analysis (m = 5), Amendment 33's reading of intervals.
- **Every setting:** VQC − matched, both `pca_scaled`.
- **Main only:** VQC − matched, both `pca` (the study's control, re-run on CPU with the same seeds).
- **Every setting:** VQC `pca_scaled` − VQC `pca`, and matched `pca_scaled` − matched `pca` (for E-settings, against the `pca` runs of the setting's own namespace).

**S-P1 (each setting):** with `pca_scaled`, VQC − matched at n = 5 is not positive (lower bound ≤ 0). Basis: the study's claim that the gain needs a projection trained with the head.
- Holds: "with the frozen projection at a usable scale the gain is still absent; input scale does not explain the frozen-PCA result."
- Fails (lower bound > 0): "the frozen-PCA result was at least in part an effect of scale; a fixed projection at a usable scale also gives the gain." If it fails in the main setting, this is stated in the abstract.

**S-P2 (main; descriptive):** VQC `pca_scaled` − VQC `pca` at n = 5 has a positive point estimate. Basis: unscaled angles stay near zero, where the circuit is close to linear.

Decided on the recorded runs; the analysis without clipping is reported beside, with the same draws. The saturation of the scaled projection is reported (descriptive). The frozen-PCA predictions of Amendments 33 and 36 are evaluated unchanged and reported with the saturation numbers beside them. **Every result of this amendment is exploratory.**

### 4. Code
`src/models/registry.py` gains the policy; no other policy changes. `src/01_frozen_backbone_ablation.py` accepts `--bottleneck pca_scaled`. `scripts/analyse_amendment39.py` computes section 3. The tests check that `pca_scaled` gives spread 1 on the pool with the same directions as `pca`, and that `quantum_vqc`, `matched_param_fullrank` and `low_rank(rank=2)` report 24 head parameters at d = 4 with and without each frozen projection.

**Approved** by the PI on 13 December 2026 (17:45 IST), before any run for it.

---

## Record of 13 December 2026: E6 learning-rate selections

Role TS of `51_e6_tune` (Amendment 16(a) rule, before any E6 confirmatory outcome): `fourier_rff` 3e-03, `matched_param_fullrank` 1e-03, `matched_sine` 3e-03, `quantum_vqc` 3e-03, `quantum_vqc_nocnot` 3e-03. All are interior to the grid. The selection file is `selections/51_e6_tune.json` on Drive.

---

## Amendment 40 — written 13 December 2026: four follow-up analyses of saved predictions (exploratory; no new training)

**Why.** Four questions were raised by results already seen, on 13 December 2026: Amendment 35 Part A (H3 did not replicate), stage 1 (most effects shrink without BloodMNIST; C1 failed at 28 px), and the E1 rate tuning (the VQC's best rate at n = 5 differs from its pooled choice). Because each was prompted by a result, **every result of this amendment is exploratory.** None can confirm or overturn a prespecified verdict, and none replaces one. H3's verdict (FAILS) stands as recorded.

All four use saved shards and per-sample predictions only. The engine is that of `14_exploratory_table` (nested bootstrap over seeds and test images, B = 2000); BH where stated (m = 5 within an analysis).

### A. How large is the VQC − matched effect at n = 5? (main setting, 28 px)

Two independent sets of 40 seeds were run with the same code path on the same processor type (Colab CPU, AMD EPYC 7B12), at the study's rate 1e-2:
- original seeds: `41_reg_main`, VQC default − matched default (Amendment 33's CPU reference row), +0.0155 [+0.0044, +0.0270];
- fresh seeds: `44_fresh_seeds` (Amendment 35, H3), +0.0062 [−0.0045, +0.0177].

**A1. Difference between the two seed sets:** Δ(original) − Δ(fresh) at every n, with a 95% interval from the two groups' bootstrap replicates taken as independent. Both sets share the test images, so this interval is wider than an exact one; it is conservative.

**A2. Pooled estimate:** VQC − matched over all 80 seeds at every n, both sets paired seed by seed, as one group. With all four datasets, and without BloodMNIST.

**Wording rule (fixed now):**
- If A1's interval contains 0, the two sets are reported as consistent, and A2 is reported as the best estimate of the effect's size.
- If A1's interval excludes 0, the two sets are reported as **inconsistent**, A2 is not used as a summary, and both are reported side by side.
- Whatever A2 shows, the text says: "the gain at n = 5 is small (about X AUC) and, on its own seed set, did not replicate". The paper never cites the original +0.0155 alone.

### B. Why does BloodMNIST carry the effects? (descriptive)

The datasets: BreastMNIST and PneumoniaMNIST (2 classes), BloodMNIST (8), PathMNIST (9). Both multi-class datasets are present, so class count alone cannot explain the result; with four datasets it cannot be separated from the dataset itself. This is stated as a limit.

For the contrasts VQC − matched, sine − matched and VQC − sine (main setting; Part A fresh seeds; each stage-3 setting when available):
- **B1. Per dataset and n:** Δ(n) for each dataset, with intervals. Already produced by the existing tables; collected into one table.
- **B2. Per class** (BloodMNIST and PathMNIST): one-vs-rest AUC difference per class at n = 5 and n = 100, with intervals. Shows whether a gain is spread across classes or sits in a few.
- **B3. Headroom:** across all (dataset, n, setting) cells, the matched head's AUC against Δ. Reported as a scatter and a Spearman correlation, with no p-value. A strong negative relation would mean the gain appears where the task is hard for the matched head.
- **B4. Input geometry:** for each dataset, the learned projection's saturation and spread at n = 5 (from the existing saturation outputs), beside Δ.

**Reading:** descriptive only. The paper may say that the effect is concentrated in BloodMNIST and give the pattern from B1–B4. It may not state a cause unless a later, prespecified test checks it.

### C. Duplicate images: the sensitivity, extended

The method is the C1 sensitivity of the Record of 11 December 2026, unchanged: in each (dataset, n) cell, drop the test images that have an exact or near duplicate in the training subset of any of the cell's 40 seeds, then recompute.

Applied to:
- **C-i.** Amendment 35 Part A: H1 (sine − matched), H3 (VQC − matched) and H2 (VQC − sine), fresh seeds, 28 px.
- **C-ii.** Stage 3:
  - E6 (28 px; duplicates from the 28-px check);
  - E1, E2, E5 (224 px; from C1 at 224, which Amendment 33 §10 already requires and which has not yet run).
  - In each: the learned-projection VQC − matched and sine − matched.

Reported beside the full-test-set numbers. If removal moves a reported n = 5 estimate by more than half its own interval half-width, the paper says so in the results text, not only in the supplement.

### D. One learning rate per arm: how much does it matter at n = 5?

The rule is one rate per arm, pooled over n = 5, 20 and 100 (Amendment 16(a), `09_lr_selection.py`), and it is not changed. Its sensitivity at n = 5 is shown from the tuning runs already on Drive:
- `09_lr_selection` (main setting);
- `42_lr_new_arms` (the sine head);
- the stage-3 tuning namespaces.

For each pair (VQC − matched, sine − matched, VQC − sine), the **validation** AUC difference at n = 5 is computed twice: (i) at each arm's pooled choice; (ii) at each arm's best rate at n = 5. Choosing the best rate on the same validation numbers is optimistic for both arms alike, so (ii) is a bound, not an estimate.

These are the tuning seeds (90001–90005) and validation AUC, not the confirmatory test AUC. This analysis shows whether the rate rule could hide or create a gap at n = 5. It does not give a new test result.

### E. Record of every prediction

A table for the supplement covering every prediction since Amendment 1. Each row gives the prediction's name, its amendment, the date it was fixed, confirmatory or exploratory, the verdict (holds / fails / not computed) and where it is reported. Failed and not-computed rows are shown with the same prominence as held ones. It is compiled from the plan's records, and the PI checks it against them.

### Cost
Analysis only; X-type roles run on any CPU.
- A: about 3 h (two groups, recorded and without clipping).
- B: about 1 h.
- C: about 1–2 h for C1 at 224, plus about 6 h for the sensitivity groups.
- D: under 1 h.
- E: writing.

C and the stage-3 parts of B run once each setting's role X has finished.

**Approved** by the PI on 13 December 2026 (23:40 IST), before any of these analyses was computed.

---

## Record of 13 December 2026: E1 learning-rate selections

Role TS of `45_e1_tune` (Amendment 16(a) rule, before any E1 confirmatory outcome): `fourier_rff`, `matched_param_fullrank`, `matched_sine`, `quantum_vqc` and `quantum_vqc_nocnot` all 1e-02. All are interior to the grid. In the per-regime display, which is not used for selection, `matched_param_fullrank` preferred 3e-03 at n = 20 and `quantum_vqc` 3e-02 at n = 5. The selection file is `selections/45_e1_tune.json` on Drive.

---

## Record of 14 December 2026: E2 learning-rate selections

Role TS of `47_e2_tune` (Amendment 16(a) rule, before any E2 confirmatory outcome): `fourier_rff`, `matched_param_fullrank`, `matched_sine`, `quantum_vqc` and `quantum_vqc_nocnot` all 3e-03. All are interior to the grid. In the per-regime display, which is not used for selection, `matched_param_fullrank`, `fourier_rff` and `quantum_vqc_nocnot` preferred 1e-03 at n = 100, and `quantum_vqc` preferred 1e-02 at n = 5 and 1e-03 at n = 100. The selection file is `selections/47_e2_tune.json` on Drive.

---

## Record of 14 December 2026: Amendment 40, details fixed in its code before any of its analyses was computed (no analysis changed)

**A correction to section A's text.** It names the original seed set's runs as `41_reg_main`. That is wrong. The row it means is the one it names: Amendment 33's CPU reference row, VQC default − matched default, +0.0155 [+0.0044, +0.0270]. Those runs are in `31_entangling_range` (VQC) and `32_squash` (matched). `41_reg_main` holds the regularised runs. The analysis uses the reference row, as section A intends; only the namespace name in the text was wrong.

**Code:** `scripts/analyse_amendment40.py`, with notebook roles `A40a` to `A40e` (`scripts/s3_colab.ipynb`, cell 24) and `tests/test_amendment40.py`.

**Contrasts.** Each contrast is taken from the script that defined it, under the same group name, so its runs, pairing and bootstrap draws are exactly those already reported:
- main setting: `reference_vqc_vs_matched`, `sine_vs_matched` and `vqc_vs_sine` (Amendment 33);
- fresh seeds: `a35_vqc_vs_matched`, `a35_sine_vs_matched` and `a35_vqc_vs_sine` (Amendment 35);
- each stage-3 setting: the learned-projection VQC − matched, sine − matched and VQC − sine (`analyse_stage3.py`).

A stage-3 setting enters parts B and C once its role X has finished.

**A2.** The pooled group joins the two seed sets cell by cell: original seeds first, then fresh ones, with every arm joined the same way. Each VQC run therefore stays paired with the matched run of its own seed. Its own bootstrap seed comes from its own name.

**B2.** For class c, every probability matrix of a cell is replaced by [1 − p_c, p_c] and the labels by (y = c). The study's binary AUC is then exactly the one-vs-rest AUC of class c. The mean over the classes of a cell's per-class differences equals the cell's macro difference (checked in the tests).

**B3.** The matched head's AUC of a cell is the mean over seeds of its test AUC, in that family's VQC − matched cell. Spearman correlations are computed per contrast, over every (family, dataset, n) cell.

**B4.** Geometry comes from these sources:
- main setting: `28_latent_saturation` (E8: first 10 seeds, n = 5 and 100);
- stage 3: the per-run files of `scripts/stage3_saturation.py`.

The fresh seeds have no saturation run, so none is reported for them.

**C.**
- **Fresh seeds:** the duplicate sets at 28 px are computed with the hashes and rule of `checks_amendment33.c1`, and the subsets with `split_indices`. Before they are used, the same code must reproduce `c1_duplicates_28.json`'s sets for the confirmatory seeds exactly, or it stops.
- **`checks_amendment33.phash`:** it now computes luminance in chunks of images, because a 224-px split does not fit in memory at once. Every hash is unchanged (checked in the tests).
- **E6:** uses the 28-px sets. **E1, E2 and E5:** use C1 at 224 px (Amendment 33 §10), computed by role `A40c1`.

**D.** In the main setting, VQC and matched come from `09_lr_selection`, and the sine head from `42_lr_new_arms`, which ran on another device and day. This is stated beside the row. For each stage-3 setting, the recomputed pooled choice must equal the stored selection, or it stops.

**E.** The ledger skeleton lists every prediction name the plan's text contains, with the heading where it first appears. The PI checks it against the records.

**Cost, revised from the code (estimated before running):**
- C: about 8 h (11 groups of about 45 minutes each), plus about 1.5 h for C1 at 224 px, including the download.
- B: about 2 h.
- A: about 3 h.
- D and E: minutes.

---

## Amendment 41 — written 15 December 2026: does input saturation explain the no-CNOT result? (exploratory; saved runs only)

**Why.** The saturation outputs of E6 and E1 (Amendment 37, descriptive) show that the CNOT circuit's learned projection is often stuck at the ends of the squash. The no-CNOT circuit's is not, and the no-CNOT circuit beats the VQC in every setting so far (E3, Amendment 33; D-P5). Mean n_active at n = 5:

| Setting | VQC | no-CNOT | matched | sine |
|---|---|---|---|---|
| E6 | 2.37 | 3.34 | 3.26 | 2.94 |
| E1 | 2.59 | 3.99 | 3.75 | 3.91 |

One possible story is that the CNOTs make training push the inputs to the ends of the squash, so the circuit uses fewer inputs and scores lower. This has not been tested. Saturation is measured after training, so it may follow from a weaker fit rather than cause it. The question was raised by results already seen, so **every result of this amendment is exploratory**.

### 1. What is already known
The recorded results of the main study's angle-scale (`19_angle`), tanh (`20_tanh`, `36_nosquash`) and E8 latent-saturation (`28_latent_saturation`) experiments are quoted beside the new analyses. Nothing is recomputed for them.

### 2. New analyses (saved weights and predictions only)
For every setting with saturation outputs (main, E6, E1, E2, E5), at n = 5 and n = 100:
- **A. Within an arm.** For the VQC and the no-CNOT circuit: in each (dataset, n) cell, the Spearman correlation between a run's n_active and its test AUC over the seeds, and its mean over cells.
- **B. Between the arms.** Across every (setting, dataset, n) cell: the Spearman correlation between the cell's no-CNOT − VQC AUC difference and its no-CNOT − VQC n_active difference.
- **C. Main setting.** The no-CNOT circuit's saturation (E8 measured only the VQC and the matched head), and the VQC's for all 40 seeds, computed from the weights saved by their re-executions with the measure of `scripts/stage3_saturation.py`.

Intervals come from resampling seeds within cells (B = 2000). Nothing is decided by a threshold.

### 3. Fixed reading
- **No link in A and no link in B:** "saturation does not account for the no-CNOT result"; the pattern is reported as an observation only.
- **A negative link within the VQC (A), or a link in B:** "saturation is associated with the no-CNOT result (exploratory; not shown to be its cause)".
  - A causal test would need new runs that change saturation and nothing else. That would be a separate amendment, with its prediction written before any run.
  - Whether to run it is the PI's decision then.
- **In every case**, the paper states that saturation is measured after training, so the direction of the link is unknown.

### 4. Cost
Analysis only, any CPU: about 1–2 h, plus about 1 h for the main setting's saturation. It runs after E2's and E5's role SAT.

**Approved** by the PI on 15 December 2026 (17:59 IST), before any of these analyses was computed.

---

## Record of 15 December 2026: E5 learning-rate selections

Role TS of `49_e5_tune` (Amendment 16(a) rule, before any E5 confirmatory outcome) selected:

| Arm | Rate |
|---|---|
| `fourier_rff` | 1e-03 |
| `matched_param_fullrank` | 1e-03 |
| `matched_sine` | 3e-03 |
| `quantum_vqc` | 1e-03 |
| `quantum_vqc_nocnot` | 1e-03 |

All are interior to the grid. The selection file is `selections/49_e5_tune.json` on Drive.

---

## Record of 15 December 2026: Amendment 41, details fixed in its code before any of its analyses was computed (no analysis changed)

**Code:**
- `scripts/analyse_amendment41.py`;
- `scripts/stage3_saturation.py --setting main_orig`;
- notebook roles `A41s` (the main setting's saturation) and `A41` (the analysis), in cell 24 of `scripts/s3_colab.ipynb`;
- `tests/test_amendment41.py`.

**Main setting's arms:** Amendment 33's E3 pair. The VQC is the default VQC of `31_entangling_range`, selected by the predicate of `analyse_amendment33.Sides.default`. The no-CNOT circuit is from `43_new_arms`, at its selected rate (`Sides.new`). Both use the 40 confirmatory seeds, d = 4 and all four datasets.

**Stage-3 settings' arms:** the learned-projection VQC and no-CNOT circuit at the setting's tuned rates (`analyse_stage3.want`).

**Main-setting saturation:** the runs carry no bb/img keys and were trained on the per-seed caches. Their test features are taken from the gate bank (ResNet-18, 28 px), which Amendment 37's gate showed to be bit-identical to those caches. Each rebuilt model must reproduce its stored test predictions within 1e-5, or it is left out with its status.

**Per-run AUC:** macro one-vs-rest, from the run's stored test predictions (recorded runs).

**A and B:**
- Runs are paired by seed within each cell.
- A cell where n_active does not vary has no correlation; it is left out and counted.
- Intervals: B = 2000 resamples of the seeds within each cell (the same draw for both arms of a pair), percentile 95%, random seed 41.

**The reading's "link":**
- A: the VQC's interval lies below 0 at a given n in some setting.
- B: the interval excludes 0.


---

## Record of 16 December 2026: the gate bank is not bit-identical to the 10 October caches (corrects wording in Amendment 39 and in the record of 15 December; changes where role A41s reads its features; no analysis changed)

**What happened.** Role A41s rebuilt the main setting's runs on test features from the gate bank (ResNet-18, 28 px). The integrity check rejected almost every run: 960 of 960 in `31_entangling_range` (median difference 2.6e-3, largest 2.6e-2) and 1,279 of 1,280 in `43_new_arms` (median 2.9e-3, largest 4.9e-2). No saturation number from that pass is used.

**Why.** Amendment 37's bank gate compared the bank only with Amendment 35's fresh-seed caches, built on Colab. The study's original runs on the per-seed path (31, 43 and the earlier namespaces) trained on the 10 October cache (`feature_cache_2026-10-10.tgz`), built on the study's first machine. A check on one VQC run of `C_31_entangling_range` per dataset (n = 5, seed 8):

| Dataset | Feature difference (largest) | Prediction difference, 10 October cache | Prediction difference, bank |
|---|---|---|---|
| BloodMNIST | 8.7e-4 | 0.0 | 1.8e-3 |
| BreastMNIST | 7.5e-4 | 0.0 | 3.1e-4 |
| PathMNIST | 2.1e-3 | 0.0 | 5.1e-3 |
| PneumoniaMNIST | 5.9e-4 | 0.0 | 1.1e-3 |

The labels were identical in every case.

**Corrections.**
1. "Bit-identical to the per-seed caches" (Amendment 39's table and docstring; `config.py`; the record of 15 December) holds for Amendment 35's caches only. Amendment 39's results do not change: all its main-setting comparisons are within `53_pca_scaled`, so both sides read the bank. Its "unscaled" main row is a re-run on the bank, not the study's original frozen-PCA runs, and is described so.
2. Role A41s (`stage3_saturation.py --setting main_orig --cache-dir`) reads the test features, and for a frozen-PCA run the projection's pool, from the 10 October cache: the files the runs trained on, read-only. A missing file is listed with its status and never built. The integrity check and its 1e-5 tolerance are unchanged. The first pass's files are moved to `saturation/superseded_bank/` and are not used; `analyse_amendment41.py` counts only entries marked as rebuilt from the 10 October cache.

**Note (not a change).** The two seed sets of Amendment 40 part A also differ in where their features were extracted (original seeds: the 10 October cache; fresh seeds: Colab-built caches, identical to the bank). A1 therefore compares the seeds together with the feature source. Amendment 42 measures the feature source on its own.

**Approved** by the PI on 16 December 2026 (10:13 IST), before the corrected saturation was computed.

---

## Amendment 42 — written 16 December 2026: does the feature source change VQC − matched at n = 5? (exploratory)

**Why.** Amendment 40 part A compared two seed sets that differ in two ways: the seeds (the original 40 against Amendment 35's fresh 40), and where their features were made (the 10 October cache against Colab-built caches identical to the gate bank). The two feature sources differ by up to about 2e-3 (record of 16 December). So A1 ("original − fresh") tests the seeds together with the feature source. This amendment measures the feature source on its own.

**What is run.**
- Namespace `54_feature_source`; the 40 confirmatory seeds; n = 5; all four datasets; d = 4.
- Arms: the original seeds' two sides of Amendment 40 part A (`analyse_amendment33.Sides.default`): the VQC of `31_entangling_range` (both rates 1e-2) and the matched head of `32_squash` (with the squash), each with the command-line settings of the runs it repeats.
- The only change: features from the gate bank (ResNet-18, 28 px; keys `bb=resnet18_l3`, `img=28`) instead of the 10 October cache.
- Colab CPU (AMD EPYC 7B12), like the originals. Every run is re-executed and must be IDENTICAL.
- 2 arms × 4 datasets × 40 seeds = 320 runs.

**What is compared.** D(5) = Δ_bank(5) − Δ_cache(5), where Δ = VQC − matched AUC at n = 5, paired by seed and dataset (the same seeds on both sides). Δ_cache(5) is the original value (+0.0155 [+0.0044, +0.0270]). Method: the nested bootstrap engine (B = 2000), as in Amendment 40 part A. The without-clipping analysis is printed beside, with the same draws. Descriptive only: per arm, the per-run AUC difference (bank run − cache run, same seed).

**Prediction (fixed now).** F-P1: D(5)'s 95% interval contains 0. Basis: rebuilding the trained models on the other features moved their test probabilities by at most 5e-3; moving training from GPU to CPU moved Δ(5) by 0.0013 (+0.0142 to +0.0155).

**Reading (fixed now).**
- Interval contains 0: "changing only the feature source gave no detectable change in VQC − matched at n = 5 (D = x [lo, hi])". A1 is then read as a comparison of seed sets, within D's precision.
- Interval excludes 0: "A1 compares the seeds together with the feature source, and the two cannot be separated". This sentence is added wherever A1 is reported.
- Either way, Amendment 40's pooled wording does not change.

**Cost.** About 1.5 session-hours with re-execution (about 300 circuit and 1,900 classical runs per session-hour on Colab CPU, measured over all four datasets including PathMNIST in stage 1; re-execution doubles it).

**Scope.** n = 5 only, where part A's wording rests. Nothing else is re-run.

**Approved** by the PI on 16 December 2026 (10:13 IST), before any run for it.

---

## Record of 16 December 2026: Amendment 42 and the A41s correction, details fixed in their code before any of their runs or analyses (no analysis changed)

**Code:**
- `scripts/analyse_amendment42.py`; `config.A42_NS`; namespace 54 known to `replay.py` (CPU-recorded) and `build_unclipped_view.py`;
- `scripts/stage3_saturation.py --setting main_orig --cache-dir`; `analyse_amendment41.sat_entries` counts only 10-October-cache entries for the main setting;
- notebook: roles `A42r` (runs, re-execution, unclipped re-runs, defaults check; AMD EPYC 7B12) and `A42` (analysis; any CPU) in cell 25; role `A41s` in cell 24 extracts the 10 October cache and moves the first pass's files apart; the helpers `link_any`, `to_art` and `oct10_cache` now sit in cell 6;
- `tests/test_amendment42.py`; `tests/test_amendment40.py` and `tests/test_amendment41.py` updated for the notebook and saturation changes.

**Runs.** `01_frozen_backbone_ablation.py --arms <arm> --dims 4 --regimes 5 --lr-head 1e-2 --backbone resnet18_l3 --imgsize 28 --experiment 54_feature_source`, plus `--lr-quantum 1e-2` for the VQC (as `31_entangling_range`) and `--with-tanh` for the matched head (as `32_squash`). No training curves (`--train-history` off, as in 31 and 32). Threads: VQC 2, matched 1 (the counts with which Amendment 33's defaults check reproduced both sources).

**An added gate (not in the amendment's text; decided before any run).** The defaults check of Amendment 33, at this commit: its code re-executes seed 42's runs of `31_entangling_range` (VQC) and `32_squash` (matched), all 20 cells, on the 10 October cache, and every one must be IDENTICAL. Then the code is the same on both sides of D and the features are the only change. Its records go to `stage3/a42/` on Drive, apart from Amendment 33's `D_` records. The analysis role refuses to run until it has passed.

**Analysis.**
- One cell per dataset at n = 5 with four arms on the same 40 seeds: `vb`, `mb` (54) and `vc`, `mc` (31, 32). The predicates are `Sides.default`'s, plus "no bb/img" for the cache side and "bb=resnet18_l3, img=28, nothing else set" for the bank side.
- One nested-bootstrap draw (13_family_table's: images and seed positions resampled within the cell) serves all four arms; the statistic returns Δ_bank, Δ_cache and D. Pooled with equal weight per dataset. Per-cell random seed `13_family_table.cell_seed("a42_feature_source", cell)`; the analysis without clipping uses the same seeds (views `X_54`, `X_31`, `X_32`).
- Descriptive: each dataset's D with its interval; per arm and dataset, the per-run AUC difference bank − cache (mean, SD, largest absolute value).
- Δ_cache's point estimate must agree with Amendment 40's +0.0155; its interval comes from other draws.

---

## Record of 18 December 2026: Amendment 41, the direction of its links

Amendment 41's reading (section 3) is triggered by "a negative link within the VQC, or a link in B".

**What the code did** (`scripts/analyse_amendment41.py`, 15 December):
- it took "a negative link within the VQC" to mean that A's interval for ρ(n_active, test AUC) lies below 0;
- it took "a link in B" to mean that B's interval excludes 0, in either direction.

**The problem:** the story the amendment checks is that the CNOTs push inputs to the ends of the squash and the stuck inputs lower the AUC. That story predicts ρ(n_active, AUC) **> 0** within the VQC, and a **positive** B. So the A trigger was written in the direction opposite to the story, and the B trigger states no direction. This was found when the results were read on 18 December.

**Results:** A for the VQC at n = 5 is −0.246 [−0.309, −0.181]; B is −0.294 [−0.427, −0.151]. Both run opposite to the story.

**Fixed by this record:**
- The analysis and the printed reading are not changed. The literal rule is met, and "saturation is associated with the no-CNOT result (exploratory; not shown to be its cause)" is reported as fixed.
- Wherever that sentence appears, this appears beside it, with the same prominence: "Both links run opposite to the story that stuck inputs lower the VQC's AUC: within the VQC at n = 5, runs with more active inputs score lower (ρ = −0.25 [−0.31, −0.18]); across cells, a larger gain in active inputs goes with a smaller no-CNOT gain (ρ = −0.29 [−0.43, −0.15]). The data do not support saturation as the reason the no-CNOT circuit scores higher."
- The per-dataset and per-setting breakdown of B (descriptive, from the 40 printed cells, no intervals) is reported beside it: the negative sign holds within each dataset; only the main setting is positive (+0.73, 8 cells).

**Approved** by the PI on 18 December 2026 (08:31 IST).

---

## Amendment 43 — written 16 December 2026: per-n learning rates at n = 5, on the confirmatory seeds (exploratory sensitivity analysis)

**Why.** Amendment 40 part D showed, on validation, that giving each arm its own best rate at n = 5 moves VQC − matched by 0.004 to 0.035, as large as the n = 5 gains reported on test. Five tuning seeds on validation cannot say what happens on test; this amendment measures it on the 40 confirmatory seeds.

**The rule (fixed from tuning data only).** Each arm's rate at n = 5 is its best validation rate at n = 5, as part D computed and stored it (`amendment40_D.json`). Where that equals the pooled rate, the existing runs are reused. Changed, so run again:

| Setting | Arm | Pooled rate | Best n = 5 rate |
|---|---|---|---|
| main | VQC | 1e-2 | 3e-2 |
| E1 | VQC | 1e-2 | 3e-2 |
| E2 | VQC | 3e-3 | 1e-2 |
| E5 | VQC | 1e-3 | 3e-3 |
| E5 | matched | 1e-3 | 3e-3 |
| E6 | matched | 1e-3 | 3e-3 |

**Runs.** Namespace `55_rate_n5`; n = 5; the 40 confirmatory seeds; four datasets; d = 4; 960 runs (640 circuit, 320 classical). Arguments as in the runs replaced, rate only changed. Main setting: the VQC trains on the 10 October cache, as the matched and sine runs it is compared with. E-settings: their banks. Every run re-executed (IDENTICAL); clipped runs re-run without clipping; same device and threads.

**Compared.** Per setting at n = 5: VQC − matched, sine − matched, VQC − sine under per-n rates (Δ_pern), beside Δ_pooled, and R = Δ_pern − Δ_pooled. Paired by seed; nested bootstrap, B = 2000; recorded and without clipping.

**Predictions.** RT-P1: for VQC − matched, R has part D's validation sign — main +, E6 −, E1 +, E2 +, E5 + (5 verdicts). RT-P2 (descriptive): sine − matched E6 −, E5 −; VQC − sine main +, E1 +, E2 +, E5 +.

**Reading.** The one-rate rule stays primary. Per setting and contrast: Δ_pern with Δ_pooled's sign and its interval on the same side of 0 (or both containing 0) → "the n = 5 result is robust to the rate rule in this setting"; otherwise → "the n = 5 result in this setting depends on the rate rule", reported beside the main result with the same prominence.

**Not in scope.** No-CNOT and Fourier heads (part D did not cover them); n > 5.

**Approved** by the PI on 16 December 2026 (15:04 IST), before any run for it.

---

## Amendment 44 — written 17 December 2026: closing the open reasons behind the E2 and Amendment 39 results (exploratory)

Written before PX's E1, E2 and E5 results were seen.

**Part A: does the no-CNOT circuit beat the classical heads?** (saved runs; descriptive.) No-CNOT − matched and no-CNOT − sine at every n, in main, E6, E1, E2 and E5. Main: no-CNOT and sine from `43_new_arms`, matched from `32_squash` (all 10 October cache, CPU, the same seeds); each E-setting within its own namespace. Same engine (B = 2000, BH within each contrast); recorded and without clipping. No prediction.

**Part B: were the frozen-PCA arms' rates right?** Amendment 39 fixed them at rates tuned for the learned projection, so rate and scale are mixed in its contrasts. The tuning protocol of Amendment 16(a), unchanged: seeds 90001–90005; grid 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1; n = 5, 20, 100; four datasets; validation AUC; one rate per arm pooled over n. Arms: VQC and matched with `pca`, `pca_scaled` and (Amendment 45's addition) `pca_common`, in every setting: 10,800 runs (5,400 circuit), namespace `57_pca_tune`. Every run re-executed (IDENTICAL).
- **B-P1** (per arm, projection and setting): the selected rate equals the rate used.
- **Reading:** where B-P1 holds, the rate is excluded as a reason for that arm's result. Where it fails, that arm is re-run on the 40 confirmatory seeds at every n at the selected rate (namespace `58_pca_retuned`), and Amendment 39's (or 45's) contrasts are reported again beside the original, as a sensitivity analysis. Amendment 39's results and wording do not change.

**Part C: are the scaled PCA inputs usable?** (role PS; the gap of 16 December: Amendment 39 promises the saturation of the scaled projection but no role computed it.) `stage3_saturation.py --ns 53_pca_scaled` for every setting, from C_53's weights, with the integrity check.
- **C-P1** (each setting): mean n_active of the scaled projection ≥ 3.5 of 4. Basis: spread 1; for Gaussian inputs about 7% of images lie beyond |z| > 1.83.
- **Reading:** if C-P1 holds, Amendment 39 tests what it meant to; if it fails in a setting, that setting's scaled result is reported as "inputs still stuck at the ends", and no scale conclusion is drawn there.

**Stated as a limit.** Why the sine head fails in E2: no clean, provable test exists (see Amendment 49).

**Approved** by the PI on 17 December 2026 (11:59 IST).

---

## Amendment 45 — written 17 December 2026: overall size vs equalisation in the scaled PCA control (exploratory)

Written after Amendment 39's results for main, E6, E1 and E2 and E5's first group; before E5's scaling contrasts and any result of Amendments 43 or 44.

**Why.** `pca_scaled` divides each coordinate by its own spread, so against `pca` it changes two things: the inputs' overall size, and their relative size (the weak 3rd and 4th coordinates are enlarged far more than the 1st). This is a confound in Amendment 39's control, which should have been seen when it was written.

**The control `pca_common`.** The same frozen directions and pool; all four coordinates divided by one number, the root-mean-square of their four spreads on the pool. Relative sizes as in `pca`; total input variance 4, as in `pca_scaled`. Against `pca_scaled` only the equalisation differs; against `pca` only the overall size. Fixed, not tuned.

**Runs.** Namespace `56_pca_common`; VQC and matched; main, E6, E1, E2, E5; 40 confirmatory seeds; n = 5–100; four datasets; d = 4; Colab CPU; 8,000 runs. Rates: Amendment 39's, so `pca_common` and `pca_scaled` are compared at the same rate (Amendment 44 B decides whether the rate needs revisiting). Features: as `53_pca_scaled` in each setting (main: the gate bank). Re-execution and unclipped re-runs; saturation reported.

**Analysis** (B = 2000; BH within each contrast). Per setting and arm: equalisation `pca_scaled` − `pca_common`; overall size `pca_common` − `pca` (main: `pca` from `53_pca_scaled`; E-settings: their own namespaces). Also VQC − matched under `pca_common`. No numeric prediction. Readings at n = 5, per setting and arm:

| Equalisation interval | Overall-size interval | Reading |
|---|---|---|
| excludes 0 | contains 0 | "the scaling effect comes from equalising the coordinates, not from their overall size" |
| contains 0 | excludes 0 | "the scaling effect comes from the overall size of the inputs" |
| excludes 0 | excludes 0 | "both the overall size and the equalisation matter" |
| contains 0 | contains 0 | "neither part alone is resolved at this sample size" |

**Addition** (approved 17 December, 17:44 IST): `pca_common` joins Amendment 44 B's rate tuning, with the same protocol and B-P1; where its selected rate differs, it is re-run at that rate and reported beside.

**Approved** by the PI on 17 December 2026 (17:42 IST).

---

## Amendment 46 — written 17 December 2026: why does the VQC respond more to input scale than the matched head? (exploratory)

Written after Amendment 39's point estimates for main, E6, E1 and E2; before any interval for the difference between the arms' scaling effects, E5's scaling contrasts, and any result of Amendments 43–45.

**Observation, not yet a finding.** At n = 5 the scaling effect (scaled − unscaled PCA) was larger for the VQC than for matched in all four settings then complete (main −0.121 vs −0.059; E6 +0.038 vs +0.013; E1 −0.091 vs −0.042; E2 +0.040 vs +0.030). No interval exists for the difference.

**Structural difference** (`heads.py`, `quantum_vqc.py`): the matched head's first layer multiplies its inputs by trainable weights; the VQC's inputs become rotation angles directly, with no trainable parameter multiplying them. **Hypothesis H:** the VQC responds more to input scale because it has no trainable input gain.

**Part 1** (saved runs). Per setting and n: I = (VQC scaled − VQC unscaled) − (matched scaled − matched unscaled), paired by seed, dataset and n; the difference-of-differences statistic of Amendment 42; B = 2000; BH; recorded and unclipped. Reading at n = 5: I's interval excludes 0 with the sign of the VQC's own scaling effect → "the VQC responds more to input scale than the matched head"; otherwise → "no difference in scale response is established". The 1.3–3× wording is used nowhere until this is read.

**Part 2** (saved weights). For each matched run, the input gain = mean column norm of `fc.weight`. **H-P1** (per setting, n = 5): the paired mean of log(gain_scaled / gain_unscaled) over 160 runs is below 0 where scaling enlarged the inputs (main, E1) and above 0 where it shrank them (E6, E2, E5); seed-cluster bootstrap interval. Holds → the matched head was seen to compensate (supports H); fails → H not supported by this check in that setting.

**Part 3** (new runs; all five settings, decided before Part 1). Arm `quantum_vqc_gain`: the VQC with four trainable input gains g_i (angle g_i·x_i), starting at 1, so at initialisation it is exactly the VQC. 28 parameters; never compared with the matched head on AUC; used only for its own scaling effect. `pca` and `pca_scaled`; 40 seeds; n = 5–100; four datasets: 8,000 circuit runs (namespace `60_vqc_gain`), after rate tuning by Amendment 44 B's protocol (3,600 runs, `59_vqc_gain_tune`). Re-execution and unclipped re-runs.
- J = (VQC_gain scaled − VQC_gain unscaled) − (VQC scaled − VQC unscaled).
- **H-P2** (n = 5, in each setting where Part 1 established a difference): J has the opposite sign to the VQC's own scaling effect, interval excluding 0.
- **Readings:** H-P1 and H-P2 hold → "the VQC's larger response to input scale is explained, at least in part, by its lack of a trainable input gain"; H-P2 fails → "the missing input gain does not explain the VQC's larger response to scale" (a limit). Where Part 1 finds no difference, Part 3 is descriptive.

**Approved** by the PI on 17 December 2026 (17:47 IST), with Part 3 in all five settings.

---

## Amendment 47 — written 18 December 2026: is the no-CNOT circuit a classical model in disguise? (exploratory)

Written after Amendment 41's results and stage 3's no-CNOT − VQC results in all five settings; before any run of an elementwise classical head.

**Why.** No-CNOT > VQC is stage 3's most robust result (+0.025 to +0.098 at n = 5, positive in every setting and at every n). Amendment 41 does not support saturation as its cause.

**The circuit.** The no-CNOT head (`entangle=False`, readout `single`) applies RY(x_i) to |0⟩ (Bloch vector (sin x_i, 0, cos x_i)), then two `Rot` gates on that qubit only (one rotation M_i of 3-D space), and measures ⟨X_i⟩. So **output_i = M_i[1,1]·sin x_i + M_i[1,3]·cos x_i = A_i sin(x_i + φ_i), A_i ≤ 1**: each output depends on its own input only, through one sinusoid; the 24 angles reduce to 8 numbers. **Hypothesis H47:** the no-CNOT circuit scores higher than the VQC because its function class is much more restricted (separable, one frequency per input); nothing quantum is involved.

**Part 1** (saved runs). For every saved no-CNOT run (5 settings × 4 datasets × n = 5 and 100 × 40 seeds): rebuild M_i from the saved `Rot` weights and compare the formula's outputs with the circuit's on the run's test inputs. **P47-1:** the largest absolute difference ≤ 1e-6 in every run. A failure means a bug, and everything after it stops.

**Part 2** (new runs). Arm `sine_elementwise`: output_i = a_i sin x_i + b_i cos x_i, 8 parameters, no mixing; a_i, b_i initialised from the same seed's initial no-CNOT angles through the formula, so at initialisation it is the same function. Only the parametrisation (and with it the training path) differs. A function-class control, not a parameter-matched one. Tuning (Amendment 44 B's protocol, 1,800 runs, `61_sine_elem_tune`), then 5 settings × 4 datasets × n = 5–100 × 40 seeds = 4,000 runs (`62_sine_elem`). Features as each setting's no-CNOT runs (main: the 10 October cache, CPU). Re-execution and unclipped re-runs.
- Contrasts (B = 2000, BH): `sine_elementwise` − no-CNOT; − VQC; − matched.
- **P47-2** (each setting, n = 5): contrast 1's interval lies inside [−0.01, +0.01]. The margin is below every no-CNOT − VQC effect at n = 5.
- **Readings:** holds → "an 8-parameter classical elementwise sinusoid reproduces the no-CNOT circuit; its advantage over the VQC comes from its restricted function class, not from anything quantum"; above +0.01 → "the classical form of the same function class does better than the circuit; the parametrisation matters"; below −0.01 → "the circuit's parametrisation does better than the classical form of the same function class; the function class alone does not explain the no-CNOT result"; straddling → "equivalence is not resolved at this sample size".

**Approved** by the PI on 18 December 2026 (08:31 IST).

---

## Amendment 48 — written 18 December 2026: why does the gain sit in BloodMNIST? (exploratory)

Written after Amendment 40 part B; before any analysis below.

**Hypotheses.** H48-1 (overfitting): at n = 5 the matched head overfits BloodMNIST more than the other datasets, and the VQC and sine heads gain there because they overfit less. H48-2 (headroom): at n = 5 the matched head scores lowest on BloodMNIST.

**Measure** (as fixed by the record of 18 December, F1): the loss gap, test cross-entropy − train cross-entropy, computed by Amendment 33 R1's method (`scripts/r1_fit_gap.py`): each run rebuilt from its saved weights at the selected checkpoint, evaluated in evaluation mode, with R1's integrity check (1e-5 against the stored test probabilities). The AUC gap (train − test) is reported, not interpreted in a cell where train AUC = 1.0 in ≥ 90% of runs (R1's rule). Arms: matched, VQC, sine, and the bounded matched head (main: `43_new_arms`; E-settings: Amendment 49 A). Settings: all five; n = 5 and 100.

**Predictions** (n = 5; seed bootstrap within cells, B = 2000):
- **P48-1a:** matched's loss gap is larger on BloodMNIST than on each other dataset, in main, E6 and E1.
- **P48-1b:** on BloodMNIST, gap(matched) − gap(VQC) > 0 and gap(matched) − gap(sine) > 0 (intervals above 0), in the same settings.
- **P48-1c:** across the 20 setting × dataset cells, Spearman(VQC − matched AUC, gap(matched) − gap(VQC)) > 0 (interval above 0).
- **P48-2** (descriptive): matched's test AUC at n = 5 is lowest on BloodMNIST in main, E6 and E1.

**Readings.** P48-1a–c hold → "the BloodMNIST gain goes with a smaller generalisation gap: consistent with regularisation (exploratory; association, not cause)"; P48-1 fails → "the BloodMNIST gain is not explained by overfitting". The bounded matched head separates "overfits less" from "less confident" (Amendment 49 A's readings). E2 and E5 (no Blood gain) are reported as the contrast.

**Approved** by the PI on 18 December 2026 (09:51 IST).

---

## Record of 18 December 2026: design review of Amendments 43–48 before any code (F1, F3–F6)

Checked against the code at cf6705d.

- **F1 (Amendment 48's measure).** The running train AUC of `--train-history` is measured during the epoch, not at the selected checkpoint, and is absent for the main-setting runs; at n = 5 train AUC is often 1.0. Amendment 48 therefore uses R1's loss gap, as written in it above.
- **F3 (Amendment 48's runs).** Main: the CPU runs of the study's main contrasts, rebuilt from their re-executions' weights — VQC `31`, matched `32`, sine and bounded matched `43`, on the 10 October cache. E-settings: their own namespaces. Every weight file is checked to exist before any statistic; a missing one stops the analysis.
- **F4 (Amendment 47, main features).** `sine_elementwise` in the main setting trains on the 10 October cache, CPU, as the no-CNOT runs of `43_new_arms`; its tuning uses the features of the no-CNOT tuning (`42_lr_new_arms`). E-settings use their banks.
- **F5 (Amendment 47).** A unit test checks the closed form against PennyLane's `Rot` directly, on random angles and inputs, before Part 1 runs. The study's coupled L2 (1e-4) acts on 8 coefficients in the classical form and on 24 angles in the circuit; this is part of "parametrisation" in the reading.
- **F6 (Amendment 46 part 3).** The gains g_i are trained with the quantum learning rate (the circuit's group). Every run of this arm uses one rate for both groups, as the tuning does. With g_i > 1 the angle can pass ±π/2; this is part of what an input gain does.
- **Facts recorded.** `53_pca_scaled` main used the gate bank, so the new PCA runs in the main setting (Amendments 44 B, 45, 46 part 3) use the bank. Every prediction's sign was checked against its hypothesis; the code tests assert each.

F2 (the bounded matched head in the E-settings) became Amendment 49 A.

**Approved** by the PI on 18 December 2026 (22:57 IST), before any code.

---

## Amendment 49 — written 18 December 2026: two gaps closed instead of stated as limits (exploratory)

Written after the design review; before any result of Amendments 43–48.

**Part A: the bounded matched head in every setting.** A smaller loss gap can mean "overfits less" or only "less confident": bounded outputs lower the loss gap (R1's caveat). The bounded matched head (R4: matched with a tanh on its output; 24 parameters) is bounded like the VQC and sine heads but has matched's function class. Arm `matched_bounded`, unchanged, in E6, E1, E2, E5: tuning by Amendment 44 B's protocol (1,440 runs, `63_bounded_tune`), then 40 seeds × n = 5–100 × four datasets (3,200 runs, `64_bounded`); each setting's bank; re-execution and unclipped re-runs. Used as a fourth comparator in Amendment 48, and for VQC − bounded matched AUC in every setting (R4's contrast, extended). Readings on BloodMNIST at n = 5, per setting:

| Loss gap of bounded matched | Reading |
|---|---|
| ≈ the VQC's (difference interval contains 0) and smaller than matched's | "the smaller gap comes with bounded outputs, not with the VQC's function class: it reflects confidence, not less overfitting" |
| ≈ matched's and larger than the VQC's | "the smaller gap is not explained by bounded outputs alone" |
| anything else | reported as observed |

**Part B: thresholded metrics vs AUC** (saved predictions). At n = 5, VQC − matched balanced accuracy is +0.016 (E5) and +0.029 (E6) while AUC shows no clear difference. AUC depends only on ranking; balanced accuracy also on the decision threshold. Method (Amendment 33 C2, unchanged where it applies): one stratified split of each dataset's test images into halves A and B (`numpy.default_rng(20261209)`), the same for every run. Per run, the decision rule is chosen on A and measured on B: binary datasets — the threshold on p(class 1) maximising balanced accuracy over every distinct score (ties to the value closest to 0.5); multi-class — additive per-class offsets to the log-probabilities maximising balanced accuracy, by coordinate ascent (grid −3 to +3 in steps of 0.1; 3 passes; classes in index order). Balanced accuracy on B with the argmax rule and with the re-chosen rule; AUC on B. VQC − matched at n = 5; B = 2000; BH; E5, E6, with main, E1, E2 beside.
- **P49-B1:** with the re-chosen rule, VQC − matched balanced accuracy at n = 5 in E5 and E6 lies inside [−0.01, +0.01].
- **Readings:** holds → "the VQC's advantage in thresholded metrics comes from where its default threshold falls, not from better ranking of the images"; fails → "the VQC's thresholded advantage persists with a re-chosen threshold, so it is not only a threshold effect".

**Not tested: why the sine head fails in E2.** A causal test would change more than one thing at once, and saved weights show only an association. It stays a stated limit.

**Approved** by the PI on 18 December 2026 (22:59 IST), before any code.

---

## Record of 20 December 2026 (11:43 IST): four stage-3 checks carried into the batch

Written after the code of Amendments 43–49 was committed (`8d3c7af`) and the first tuning sessions started; **before any result of this batch exists.** A role-by-role comparison of the batch notebook with stage 3's found four checks that stage 3 ran and the batch did not. Each is added as stage 3 ran it; none changes a prediction, a reading or a test.

1. **The edge rule** (Amendment 33's, as stage 3's role TS ran it). If a batch selection (Amendments 44 B, 46, 47, 49 A) lies on the edge of the rates tried for that arm, projection and setting, the grid is extended by one point in that direction (3e-4 → 1e-4 → 3e-5; 1e-1 → 3e-1 → 1), with the same tuning seeds, datasets and n, and the selection is made again; at most three extensions, then the role stops. The extension runs belong to the tuning namespace and are re-executed with it. The selection role therefore runs at the commit that recorded the tuning.
2. **The selection without clipping** (stage 3's role X). Each batch selection is made again on the tuning runs' unclipped view (`X_`). Any change is reported beside the result.
3. **Saturation of the new runs** (Amendment 37's definitions, `stage3_saturation.py`; descriptive). n = 5 and 100, every run namespace of the batch, every setting (main runs that trained on the 10 October cache are read from it). For `quantum_vqc_gain`, saturation is measured on (π/2)·tanh(z), the squash's output, as for every other arm. The gain acts after the squash and cannot un-pin an input, and one definition keeps the arms comparable. The circuit's own angles (gain × angle) can pass π/2, where a rotation wraps round rather than sticking, so "near the boundary" has no meaning for them. The learned gains |g_i| are reported beside.
4. **Clinical metrics** (Amendment 38's definitions and bootstrap, `clinical_metrics.py`; descriptive). Sensitivity, specificity, balanced accuracy, macro F1, ECE and Brier, beside every AUC contrast of Amendments 43, 44 A, 45, 46 and 47 and 49 A, on the same cells, for recorded runs only. A four-side contrast gives its two inner contrasts. There are no p-values, no BH and no predictions.

**Approved** by the PI on 20 December 2026 (11:43 IST): item 1 explicitly. For items 3 and 4 he asked for "the best research call"; the choices above are that call, made before any result. Item 2 repeats stage 3's check.

---

## Record of 22 December 2026 (22:39 IST): the edge rule's count, and the end of the grid

Written after role S44's first session stopped in the main setting, before any selection of `57_pca_tune` was used.
- **The count.** The record of 20 December says "at most three extensions, as stage 3's role TS ran it". TS counts *rounds*: each round extends every selection on the edge by one point, and there are at most three rounds. The notebook counted the total number of extensions over all arms instead. Main had four selections on the edge in its first round, so the role stopped after one round. Fixed to count rounds, as in TS. Rounds already run are counted from the saved runs: a selection's extensions are its rates beyond the base grid. The 240 runs of that first round are kept: main, 3e-1, the VQC under `pca`, `pca_scaled` and `pca_common`, and matched under `pca_scaled`. They belong to `57_pca_tune` and are re-executed with it.
- **The end of the grid.** The plan defines the extension points as 1e-4 and 3e-5 below, and 3e-1 and 1 above. Stage 3's role TS would stop if a selection reached 1 or 3e-5. For this batch, such a selection is **used, and reported as "at the end of the extended grid"**; the true optimum may lie beyond it. The selection file records it (`end_of_grid`), and the validation curve beside it shows how far the curve was still rising. Not extended further: the circuit's trained parameters are rotation angles, and a step of 1 radian or more per update is already a coarse search of a periodic parameter. For Amendment 44 B's question, a rate at 1 is in any case far closer to the arm's optimum than the rate its earlier runs used.

**Approved** by the PI on 22 December 2026 (22:39 IST); he asked for the best research call on both points. Approved before the main-setting selection was completed.

---

## Record of 23 December 2026: a code review before the batch's long runs

Written after a review of the batch's code against this plan, at the PI's request. At this point only `57_pca_tune`'s selections (validation AUC, tuning seeds) exist; no confirmatory result of the batch does.

1. **Amendment 44 B's sensitivity analysis had no code.** The reading says that where B-P1 fails, the arm is re-run (`58_pca_retuned`) and Amendments 39's and 45's contrasts are reported again beside the original. The notebook ran the re-runs, but no analysis used them. Added: family `a44r` of `analyse_batch.py` and role `Z44R`, recorded and without clipping, with clinical metrics beside.
   - Every contrast that has a re-run arm on a side is recomputed with that side replaced; the other side stays the run the original used.
   - Contrasts: Amendment 39's (VQC − matched under `pca_scaled`, and under `pca` in main; each arm's `pca_scaled` − `pca`) and Amendment 45's (`pca_scaled` − `pca_common`, `pca_common` − `pca`, VQC − matched under `pca_common`).
   - S-P1's criterion is printed beside, descriptive. Amendment 39's verdicts and wording do not change, as Amendment 44 B says.
2. **One contrast beyond the plan's words:** VQC − matched under `pca` in the E-settings. This is Amendment 33 G-P1's frozen-PCA contrast, and its arms are the same runs that B-P1 tests. It is reported in the same way, descriptive, with no verdict re-scored. **Approved** by the PI on 23 December 2026 (12:42 IST), before any re-run existed.
3. **A check before training on the 10 October cache.** If a cache file is missing, `01` builds it, and the backbone constructor then consumes random draws before the head is initialised (Amendment 26). Such a run would not start as its comparison runs did (31, 43). The notebook now checks every file a tuning or run unit on that cache needs (T47C; R43Q and R47C in main) and stops before training if any is missing. Nothing else changes.

---

## Record of 23 December 2026: Amendment 44 B's selections (`57_pca_tune`)

Written after role S44 finished (at `8d3c7af`, the commit that recorded the tuning), **before any run of `58_pca_retuned`**. Validation AUC on the tuning seeds; exploratory. The rule is the plan's (Amendment 16(a), Amendment 33's edge rule as recorded on 20 and 22 December); this record only states what it selected.

| Setting | VQC `pca` | VQC `pca_scaled` | VQC `pca_common` | matched `pca` | matched `pca_scaled` | matched `pca_common` | used (Amendment 39): VQC / matched |
|---|---|---|---|---|---|---|---|
| main | 1 | 1 | 1 | 3e-2 | 1e-1 | 3e-2 | 1e-2 / 1e-2 |
| E6 | 1 | 1 | 1 | 1e-1 | 1e-1 | 1e-1 | 3e-3 / 1e-3 |
| E1 | 1 | 1 | 1 | 1e-1 | 1e-1 | 1e-1 | 1e-2 / 1e-2 |
| E2 | 1 | 1 | 1 | 1e-1 | 1e-1 | 3e-2 | 3e-3 / 3e-3 |
| E5 | 1 | 1 | 1 | 3e-1 | 1e-1 | 1e-1 | 1e-3 / 1e-3 |

- **Edge extensions.** Every VQC label: two rounds (3e-1, then 1). Matched: main `pca_scaled`; E6 and E1, all three projections; E2 `pca` and `pca_scaled`; E5 `pca_scaled` and `pca_common` (3e-1 each); E5 `pca` (3e-1, then 1, where its validation AUC fell). Every extension run belongs to `57_pca_tune` and is re-executed with it.
- **End of the grid.** All 15 VQC labels selected 1, the last point the plan defines, with validation AUC still rising there. Each is used, and reported as "at the end of the extended grid" (record of 22 December). No matched label is at an end.
- **B-P1 fails for all 30 labels.** All 30 arms are re-run in `58_pca_retuned` at the rates above: the 40 confirmatory seeds, every n, four datasets (24,000 runs, 12,000 of them circuit runs). Amendment 39's and 45's contrasts are reported again beside the originals (family `a44r`, role `Z44R`). Amendment 39's results and wording do not change.
- Nothing else changes: no prediction, reading, test or rate of any other arm.

---

## Amendment 50 — written 23 December 2026: one rate beyond the end of the grid (exploratory; validation only)

Written after S44's selections (record above), **before any run of it, and before any selection of Amendments 46, 47 and 49 A existed** (roles S46, S47 and S49 had not run).

**Why.** The record of 22 December uses a selection at the end of the extended grid and reports it as such; the true optimum may lie beyond it. S44 put all 15 VQC labels at 1, still rising. An arm run below its own optimum is at a disadvantage in every contrast it enters, by an amount not yet known. One more rate measures it.

**What.** Every label that a batch selection file (S44, S46, S47, S49) lists as at the end of the grid is tuned at one rate beyond it: 3 beyond 1, 1e-5 beyond 3e-5. Amendment 16(a)'s protocol, unchanged: tuning seeds 90001–90005, n = 5, 20, 100, four datasets, validation AUC; the label's own setting, projection and feature source (main: the gate bank, or the 10 October cache where the label was tuned on it). Namespace `65_rate_probe`, recorded by one commit; every run re-executed (IDENTICAL), and the clipped runs run without clipping, as for every tuning namespace. Known now: 15 VQC labels, 900 circuit runs (about 3 session-hours); 60 more runs for each label S46, S47 or S49 leaves at an end.

**Analysis** (`scripts/analyse_rate_probe.py`, role `Z50`; descriptive; recorded and without clipping). Per label: the mean validation AUC at the selected rate (its tuning runs) and at the probe rate, over the same 60 cells, paired cell by cell (same seed, split, initialisation and data; only the rate differs); the mean difference; the cells that rise; the mean difference per dataset and per n. Check: the mean at the selected rate equals the selection file's own value, so the rows read are the rows the selection used. No p-value and no interval: five tuning seeds and 10–20 validation images per cell support a description, not a test.

**Reading** (fixed now).
- Probe mean lower: "turns down". The selected rate is the highest of the rates tried, and the next point is lower; the end-of-grid flag is reported with that.
- Probe mean not lower: "still rising". The arm's validation optimum lies at or beyond the probe rate. Every confirmatory result of that arm is reported as from an arm run below its validation optimum, by at least that difference in validation AUC, so its contrasts are conservative against it.
- **No selection, rate, run, prediction or verdict changes.** A probe rate is never used for a confirmatory run: that would be a selection made on one more point than the plan's grid, chosen after seeing where the curve went.

**Prediction:** none. The validation curves give no basis: the VQC's last increment shrinks in some labels (E1 `pca`: +0.009 to 3e-1, +0.002 to 1) and grows in others (E5 `pca`: +0.008, then +0.025).

**Approved** by the PI on 23 December 2026: the check of S44's 15 VQC labels at 3 at 15:20 IST, and its extension to every end-of-grid label of S46, S47 and S49, by the same rule, at 15:25 IST; both before any run of it, and the extension before any of those selections existed.

---

## Amendment 51 — written 23 December 2026: rate or steps? (exploratory)

Written after S44's selections and Amendment 50, **before any run or analysis of it**.

**Why.** S44 found the frozen-projection VQC selecting rate 1, 100 to 1,000 times the rates Amendment 39's runs used; the matched head selected 3e-2 to 3e-1. Training stops at 100 epochs (patience 30). At n = 5 an epoch is one batch, so a run has at most 100 Adam steps, each moving a parameter by about the rate. A low rate may therefore leave an arm short of steps rather than at a worse optimum. Amendments 19 and 20 measured the 100-epoch cap for the learned projection at the study's rate, where it did not bind. The frozen projection at Amendment 39's rates was never measured, and the paper's sentence about the rate depends on which it is.

**Part A: where does the best epoch fall?** (saved runs; minutes; any CPU; role `Z51A`.) For every batch tuning namespace that exists (57, 59, 61, 63, 65, 67), per setting, label, rate and n, and for the frozen-PCA runs `53_pca_scaled` and `58_pca_retuned` once they exist: runs, median best epoch, the share that ran all 100 epochs, and the share **at the end**, meaning the AUC-selected epoch is among the last 10 of the 100 in a run that used all 100.
- **The C list** (fixed now). An Amendment 44 B label (setting, arm, projection) enters Part C if, at its old rate (Amendment 39's), n = 5, at least 25% of its 20 tuning runs are at the end. Basis: with patience 30, a run that reaches epoch 100 has its best epoch at 70 or later, and a cap that does not bind leaves only some of those in the last ten; Amendment 19 found best epochs of 13–65 at n = 5. The list depends only on `57_pca_tune`; a second run of Part A must reproduce it.

**Part C: the same runs with 1,000 epochs** (roles `C51Q`, `C51C`; after `Z51A` and `L44T`). For each label on the C list, at its old and its selected rate: n = 5, its 20 tuning runs, re-executed by the code that recorded them with MAX_EPOCHS 1,000 and PATIENCE 200 (Amendment 20's budget) and nothing else changed (`replay.py --budget`, namespace `B_57_pca_tune`). Each long run's first steps must repeat the 100-epoch run's step norms bit for bit (against `C_57_pca_tune`); otherwise it stops as PREFIX DIFFERENT.
- **Statistic:** test AUC of the validation-selected checkpoint, mean over the 20 cells, with validation AUC beside. Validation AUC is not used: a run ten times longer has ten times more epochs in which to land on a lucky score on 10–20 validation images, so its validation maximum is biased upward by the longer search itself. The test images are the fixed MedMNIST test set; tuning seeds only, so no confirmatory split is touched, and nothing here selects anything.
- g_rate = T100(selected) − T100(old); g_steps = T1000(old) − T100(old); share = g_steps / g_rate; ample = T1000(selected) − T1000(old).
- **Reading:** g_rate < 0.005: "no rate effect at n = 5". share ≥ 0.8: "steps": the old rate reaches the selected rate's level given more steps. share ≤ 0.2: "rate": more steps at the old rate do not close the gap. Otherwise "both". `ample` is reported beside: the two rates compared when neither is short of steps.
- **Cost:** at most 30 labels × 2 rates × 20 runs at up to 1,000 epochs. Estimated at up to about 10–12 session-hours for the circuit runs if every VQC label enters, assuming an n = 5 run of 100 epochs costs about half an average tuning run; the first session's measured rate replaces this estimate.

**Part B: which part needed the rate?** (role `G51Q`, namespace `67_group_rates`; the VQC only.) Under a frozen projection the VQC trains two things: the circuit's 24 angles (the circuit's rate) and the classifier (the head's rate). For each of the 15 VQC labels, a 2 × 2 on the same 60 tuning cells: both parts at the old rate and both at the selected rate (`57_pca_tune`'s own runs), the circuit at the selected rate with the classifier at the old one, and the reverse (`09_lr_selection.py --lr-quantum`; key `lrq`, set only here). 1,800 circuit runs, about 6 session-hours; re-executed (IDENTICAL), and the clipped runs run without clipping (`L51G`, `U51G`). Validation AUC (the tuning criterion), with test AUC beside; recorded and without clipping (role `Z51`).
- gain = both_new − both_old; share_circuit = (circuit_new − both_old) / gain; share_classifier = (classifier_new − both_old) / gain; the interaction beside.
- **Reading:** gain < 0.005: "no rate effect to split". One share ≥ 0.8 with the other ≤ 0.2: "that part". Both ≥ 0.8: "either part alone". Both ≤ 0.2: "neither alone: the two together". Otherwise "both parts".
- **Prediction:** none. The angles are radians with gradients bounded by 1, and the classifier reads four values in [−1, 1]; each could need large steps, and the curves give no basis to choose. The matched head has one rate group and is not split.

**What does not change.** No selection, rate, run, prediction or verdict. No p-values or intervals: five tuning seeds support a description. Part C's rates are re-executions of tuning runs and are never used for a confirmatory run.

**Approved** by the PI on 23 December 2026 (about 15:45 IST), before any run or analysis of it: Parts A and C explicitly. For Part B and for running Part C at the selected rate as well as the old one, he asked for "the best research decision that analyses things deeply"; the choices above are that decision, made before any result.

---

## Amendment 52 — written 23 December 2026: per-n rates for the frozen projection (exploratory sensitivity analysis)

Written after S44's selections, **before any run of `58_pca_retuned` and before any run or analysis of this amendment**.

**Why.** Each frozen-PCA arm gets one rate pooled over n (Amendment 16(a)). S44's per-n display, which the selection does not use, shows the best rate changing with n: for example, E1 VQC with `pca` is best at 1 pooled but at 3e-2 at n = 100. An arm run far from its best rate at large n looks worse at large n. That has the same shape as an advantage confined to scarcity, so the frozen-projection slope over n could partly be a rate artefact. Amendment 43 asks this for the learned projection at n = 5; this asks it for the frozen projection at every tuned n.

**The rule** (computed by code from `57_pca_tune` before any run; role `Z52T`, any CPU). For every Amendment 44 B label (setting, arm, projection) and tuned n (5, 20, 100): the rate with the highest mean validation AUC over that n's 20 tuning cells, among every rate tried for the label. Where it differs from the pooled selection, the label is re-run at that n only, at its per-n rate, on the 40 confirmatory seeds and four datasets (namespace `68_pca_pern`; roles `R52Q`, `R52C`; re-executed, IDENTICAL, and the clipped runs without clipping: `L52`, `U52`). Ties go to the first rate in sorted order. The untuned n (10, 50) keep the pooled rate; there is no per-n validation optimum for them. A second run of `Z52T` must reproduce the table.

**Contrast** (family `a52`, role `Z52`, after `L44`, `U44`, `L52`, `U52`). VQC − matched under each projection, at each tuned n where either arm's rate changes, as Amendment 43's four-side statistic on one draw: delta_1 with per-n rates (`68_pca_pern` for a changed arm, `58_pca_retuned` for an unchanged one), delta_0 with the pooled rates (`58_pca_retuned`), and D = R = delta_1 − delta_0. Same engine (B = 2000, BH within each output), recorded and without clipping, clinical metrics beside.
- **P52** (each such projection and n): the sign of R is the sign of the VQC's validation gain from its per-n rate minus the matched head's. The gains are recorded in `Z52T`'s table before any run.
- **Reading** (Amendment 43's): delta_1 and delta_0 with the same sign and the same interval verdict: "robust to the rate rule"; otherwise "depends on the rate rule".

**What does not change.** Amendments 39 and 44 B, and every prediction, verdict and wording. The per-n rates are a sensitivity analysis beside the pooled result, never a replacement.

**Cost.** From S44's per-n display, about 14 VQC and 15 matched label-n cells, 160 runs each: about 2,200 circuit runs (about 7–8 session-hours) and 2,400 classical runs (under 1); re-execution about the same. `Z52T` prints the exact list.

**Approved** by the PI on 23 December 2026 (16:07 IST), before any run of it: every tuned n (5, 20, 100), not n = 5 only.

---

## Record of 23 December 2026 (about 16:40 IST): Amendment 46 on the re-tuned runs (before any of its results)

Written after a trace of every analysis that reads runs at Amendment 39's untuned rates. **No Amendment 46 result existed** when this was written: role `Z46A` writes `batch_a46p1_<setting>.json` to `stage3/batch` as its first output, and on 23 December that folder held only `batch_a44b.json` (checked by the PI).

**What the trace found.** Amendment 44 B's reading re-reports Amendments 39 and 45 on the re-tuned runs (family `a44r`), but Amendment 46 also reads those runs and was not listed. All three of its parts used Amendment 39's runs, at rates that S44 shows were 10 to 1,000 times below each arm's own:
- Part 1 (I): the VQC's and the matched head's scaling effects, both at untuned rates.
- Part 2 (H-P1): the matched head's input gain from `fc.weight`. At 1e-3 with at most 100 steps, `fc.weight` can barely move from its initialisation, so the check could not see compensation even where it exists.
- Part 3 (J): the gain head at **its tuned rate** against the VQC at **its untuned rate**. The two arms of the contrast differed in tuning as well as in the input gain, a confound of the kind the study removes everywhere else.

**The change.** Every part compares each arm at its own tuned rate: the VQC and matched sides come from `58_pca_retuned` at S44's selections (Part 2: the matched head's weights from its re-execution `C_58_pca_retuned`). The version first written, on Amendment 39's runs, is computed with the same draws and reported beside, descriptive. The hypotheses, predictions (H-P1, H-P2), thresholds and readings are unchanged. Roles `Z46A` and `Z46B` now run after `L44` and `U44`.

**Every other use of Amendment 39's rates** (found by searching the analysis code for them): Amendment 44 B's B-P1 (the comparison itself), `a44r`'s original sides (by design), Amendment 45 (by design, with `a44r` beside), Amendment 51's "old rate" (by design). No other.

**Approved** by the PI on 23 December 2026 (about 16:40 IST).

---

## Amendment 53 — written 23 December 2026: per-n rates for the learned projection at n = 20 and 100 (exploratory sensitivity analysis)

Written with the record above, **before any run or analysis of it**.

**Why.** Amendment 52 tests per-n rates for the frozen projection at n = 5, 20 and 100. The learned projection carries the study's main results, including how VQC − matched changes with n, and its per-n rates were tested at n = 5 only (Amendment 40 part D, then Amendment 43). A rate that is right pooled but wrong at n = 100 can bend the curve over n in the same way. The same rule is applied so the two projections are treated alike.

**The rule** (role `Z53T`, any CPU; computed from saved tuning runs before any run). Per setting, arm (VQC, matched) and n ∈ {20, 100}: the rate with the highest mean validation AUC over that n's 20 tuning cells, in the setting's own tuning runs (main: `09_lr_selection`, the study's; an E-setting: its stage-3 tuning namespace). Where it differs from the arm's pooled rate (the rate of its reported runs), the arm is re-run at that n only, at its per-n rate, on the 40 confirmatory seeds and four datasets (namespace `69_learned_pern`; roles `R53Q`, `R53C`; re-executed and the clipped runs without clipping: `L53`, `U53`). The main setting's re-runs use the features and arguments of the runs they are compared with: the 10 October cache with `31_entangling_range`'s arguments (VQC) or `32_squash`'s (matched, `--with-tanh`), the rate only changed. n = 5 is Amendment 43's; n = 10 and 50 have no per-n optimum. Ties go to the first rate in sorted order; a second run of `Z53T` must reproduce the table.

**Contrast** (family `a53`, role `Z53`). VQC − matched at each n where either arm's rate changes, as Amendment 43's four-side statistic: delta_1 with per-n rates, delta_0 with the reported runs, D = R. Same engine, recorded and without clipping, clinical metrics beside.
- **P53:** the sign of R is the sign of the VQC's validation gain from its per-n rate minus the matched head's (recorded in `Z53T`'s table before any run).
- **Reading:** Amendment 43's ("robust to the rate rule" / "depends on the rate rule").

**What does not change.** Every reported result, prediction and wording. The per-n result is reported beside the pooled one, never instead of it.

**Cost.** Known when `Z53T` prints its list: 160 runs per changed arm-n cell, at most 20 cells (5 settings × 2 arms × 2 n).

**Approved** by the PI on 23 December 2026 (about 16:40 IST), before any run or analysis of it.

---

## Record of 23 December 2026: run units named with their n (no analysis changed)

A role that runs one arm at several n (Amendments 52 and 53) built two run units with one name, so they would share a log file and a slot in the notebook's job queue. Each unit's name now carries its n. Found before any run of `68_pca_pern`; names only, no run or result changes.

---

## Amendment 54 — written 23 December 2026: the tuning score beside the test score (exploratory; saved records)

Written after S44's selections, **before any run of Amendment 50 and before any analysis below**.

**Why.** Every rate in the study is selected on a run's best validation AUC over its epochs: the maximum of the per-epoch validation AUC, on 2 × n images per class (20 for a binary task at n = 5). The maximum of a noisy series is biased upward, and more so the noisier the series. A high rate trains more noisily, so its score is inflated more: the criterion can favour a noisy rate that is not better. S44 put all 15 frozen-projection VQC labels at rate 1, still rising, and Amendment 50 compares 1 with 3. These are the two places where the bias acts most. The tuning records also store the test AUC of the checkpoint chosen on validation; nothing is maximised over on the test set, so it carries no such inflation.

**What is reported** (`scripts/analyse_amendment54.py`, role `Z54`, any CPU, minutes). For every tuning namespace there is: the batch's (57, 59, 61, 63, with Amendment 50's probe rate merged into its label's curve), the stage-3 settings' (45, 47, 49, 51) and the study's main tuning (`09_lr_selection`). Per setting, label and rate, pooled and per n: the mean validation score and the mean test AUC over the same cells; the rate where each curve peaks; the selected rate.
- **Reading per label:** "same peak"; "test peaks lower" (the validation score favoured a higher rate than the test AUC does: the confirmatory arm may run above its test optimum, a disadvantage to it); or "test peaks higher" (the reverse).

**Amendment 50's reading** (before any of its runs) uses the test AUC of the validation-selected checkpoint instead of the validation score, for the reason above; the validation score is printed beside. Its thresholds and wording are otherwise unchanged.

**What does not change.** Every selection, rate, run, prediction and verdict. The test images are MedMNIST's fixed test set, the one the confirmatory runs are scored on, which is why nothing is chosen from this table: it describes the selection criterion and does not replace it. Tuning seeds only.

**Approved** by the PI on 23 December 2026 (between 17:10 and 17:15 IST), before any run of Amendment 50 and before any analysis here.

---

## Amendment 55 — written 24 December 2026: is any head better than none, and is the VQC's handicap its readout?

Written after a full audit of the study on 24 December 2026, **before any run or analysis below**.

**What the audit found (exploratory, post hoc).**
1. **The study never compared its heads with no head.** The arm exists (`linear`, the identity head: projection, bound, shared classifier; no head parameters). Amendment 18 ran it at d = 4 at its tuned rate, 3e-2, on 10 of the 40 confirmatory seeds, only to compare d = 256 with d = 4. Paired by seed with the reported runs, and read from the committed logs (intervals over seeds only), no head minus VQC is +0.013 [-0.005, +0.029] at n = 5 and +0.029, +0.027, +0.016, +0.017 at n = 10, 20, 50, 100; no head minus matched is +0.044, +0.035, +0.023, +0.013, +0.008. It was not run in any stage-3 setting, on the fresh seeds, or with a tuned frozen projection. This should have been compared from the start: a head that beats another head has shown nothing about needing a head.
2. **The VQC starts as products of its inputs.** With every angle at zero, the CNOTs turn the four measured X operators into X-strings, and the outputs are sin x1 sin x2 sin x3 sin x4, sin x1 sin x3 sin x4, sin x1 sin x2 and sin x2 sin x3. The study's angles start at N(0, 0.1^2), and Amendment 33 (E4) found the circuit frozen there equivalent to the trained one. On simulated Gaussian latents a linear classifier recovers 98 to 99% of the variance of the inputs from the no-CNOT outputs and at most 2% from the VQC's. Holding a suitable pair of inputs at the bound (+-pi/2, where the sine is +-1) turns the products back into single inputs, which would explain the inputs seen stuck at the bound behind the VQC. A small synthetic check (16 seeds, not MedMNIST) with the changed readout of part B recovered the no-CNOT gain at n = 5 and was unclear at n = 50.

**Part A: the no-head control.** Arm `linear`, unchanged.
- **Tuning:** Amendment 16(a)'s protocol, edge rule included, in all five settings: learned projection (`70_nohead_tune`; main on the 10 October cache) and the three frozen projections of Amendment 44 B (`71_nohead_pca_tune`).
- **Runs:** 40 confirmatory seeds, n = 5 to 100, four datasets: learned (`73_nohead`), frozen (`74_nohead_pca`).
- **Fresh seeds (confirmatory):** seeds 70001 to 70040, main setting, learned projection, the rate selected for main (`76_nohead_fresh`), against the VQC and matched runs of `44_fresh_seeds`. The no-head arm has never been run on these seeds; the results of the other two arms on them are known. Four tests, Benjamini-Hochberg over m = 4: **A-F1** no head - VQC > 0 at n = 5; **A-F2** the same at n = 100; **A-F3** no head - matched > 0 at n = 5; **A-F4** the same at n = 100. This family is separate from the study's 23 tests and changes none of them.
- **Exploratory contrasts** in every setting and at every n: learned, no head minus VQC, matched, sine, no-CNOT and elementwise sinusoid; frozen, no head minus VQC and matched (each arm at its tuned rate, `58_pca_retuned`).
  - **A-P1** (each E-setting, n = 5): no head - VQC > 0, interval above 0.
  - No prediction for the sine and no-CNOT contrasts or for the frozen projections. **Reading at n = 5, per setting, for no head minus sine:** interval above 0, "the sine head does worse than no head"; interval containing 0, "no benefit of the sine head over no head is shown"; interval below 0, "the sine head improves on no head". The same wording is used for every other head.
- **Reference:** L2-regularised logistic regression on the setting's full standardised features, no bottleneck (`77_logreg`, `scripts/logreg_reference.py`): C from 1e-4 to 1e2 in decades, chosen per run on validation AUC (ties to the smaller C). Descriptive: it shows what the four-dimensional models give up. It is not a head and not parameter-matched.

**Part B: the same circuit with another readout.** Arm `quantum_vqc_unmixed`: `quantum_vqc` with every gate, CNOT, angle and initial draw unchanged. Only the four measured operators differ: X-strings chosen so that, at zero angles, output i is sin x_i. 24 parameters, four outputs, the same 81-function span.
- Tuning `72_unmixed_tune`, runs `75_unmixed`: learned projection, five settings, 40 confirmatory seeds, n = 5 to 100.
- **B-P1** (each setting, n = 5): unmixed - VQC > 0, interval above 0.
- **B-P2** (each setting, n = 5): unmixed - no-CNOT has its interval inside +-0.01.
- **Readings per setting:** B-P1 and B-P2 hold, "the VQC's deficit against the circuit without CNOTs comes from what is measured after the CNOTs, not from entanglement as such"; only B-P1 holds, "the readout explains part of the deficit"; B-P1 fails, "the readout does not explain the deficit". Values at n = 100 are reported beside with no prediction, because the synthetic check was unclear there.

**Part C: what the trained heads pass on** (saved weights, no training; `batch_rebuild.py --mode headmap`). Learned projection, n = 5 and 100, every setting; VQC, no-CNOT, matched, sine and unmixed. On each run's test latents: the inputs stuck at the bound (at least half the test images beyond 0.95 pi/2, as E8); the readable share, the mean over the inputs not stuck of the linear R^2 of that input from the head's four outputs; for circuits, the mean absolute angle.
- **C-P1** (each setting, n = 5): readable share, no-CNOT - VQC > 0, interval above 0 (paired by seed).
- **C-P2** (each setting, n = 5): the VQC's mean absolute angle is below 0.5 rad in at least 90% of runs.
- **C-P3** (all settings and both n together): among VQC runs with exactly two stuck inputs, the share whose pair is (1,3), (1,4), (2,4) or (3,4), the pairs that leave both other inputs readable at zero angles, is above 4/6 (seed-cluster bootstrap interval above 2/3). The no-CNOT and matched runs are reported beside, where no preference is expected. Partly post hoc: per-coordinate shares of ten main-setting seeds, and one figure's run, were seen first.

**Rules common to every part.** Statistics, re-execution (IDENTICAL), the clipped runs without clipping, the selection check without clipping and the clinical metrics are the batch's. Amendment 50's rule for a label selected at the end of the grid, and Amendment 54's table, cover the three new tuning namespaces too. No reported result, selection or verdict changes.

**What the paper may say.** If A-F1 to A-F4 hold: in the study's setting a head-free model does better than both the VQC and the parameter-matched head, so the comparison of those two does not show that either head is useful. If a test fails, it is reported with the same prominence, and that sentence is limited to the sizes where it holds. Under no outcome is anything here evidence for or against quantum advantage in general.

**Order and cost.** The tuning depends on no other run and can start at once; the fresh-seed test comes first. About 14 session-hours for part A, 37 for part B (from measured rates, re-execution included), under one for part C. If 17 January comes first, the cut order is Amendment 46 part 3, then Amendment 52, before anything here; any cut is recorded with its date.

**Approved** by the PI on 24 December 2026 (before 13:39 IST): the no-head control and the changed readout, in all five settings. Part C, the logistic-regression reference and the predictions were written after that answer and before any run; committing this text is the PI's approval of them.

---

## Amendment 56 — written 24 December 2026: a second parameter-matched control

Written after a second pass over the committed logs on 24 December 2026, **before any analysis of Amendment 55's runs and before any run of this arm in its namespaces**.

**What the second pass found (exploratory, post hoc; intervals over seeds only).** The study's result at n = 5 is "the VQC beats the parameter-matched classical head", and that head is one design: a dense 4 x 4 layer, randomly initialised, then GELU and scales. The study has another head with exactly 24 parameters at d = 4, the low-rank head with k = 2, which starts near an elementwise map. It was never compared with the VQC at d = 4. In the committed logs, at the rate 1e-2:
- On 10 seeds (the clean images of the noise sweep), VQC minus low-rank k = 2 is -0.008 [-0.020, +0.004] at n = 5. On the same seeds VQC minus matched is +0.031.
- On all 40 seeds, VQC minus low-rank k = 0 (8 parameters) is -0.007 [-0.015, +0.002] at n = 5, and VQC minus low-rank k = 8 (72 parameters) is +0.003 [-0.005, +0.012].

So the n = 5 result may belong to the control chosen and not to the VQC. The confirmatory verdict of H-P1 stands as declared, for the control it declared.

**A correction to Amendment 55's motivation.** Its estimates of no head minus matched use the first ten seeds, on which the matched head did worse than on all forty (mean AUC at n = 5: 0.770 against 0.782). The +0.044 at n = 5 is therefore probably too large. Amendment 55's 40-seed and fresh-seed runs give the estimate to report.

**The arm.** `low_rank` at its default k = 2, unchanged: 24 parameters. It joins Amendment 55 part A's roles and namespaces, learned projection only: `70_nohead_tune` (tuned by the same protocol; Amendment 29 selected 3e-3 for it in the main setting), `73_nohead` (five settings, 40 confirmatory seeds, n = 5 to 100) and `76_nohead_fresh` (fresh seeds, main setting). Same statistics, re-execution and checks.

**Predictions.**
- **A-F5** (fresh seeds, main, n = 5): the upper bound of the 95% interval of VQC - low-rank is below +0.01, the study's practical threshold. A non-inferiority check, reported beside Amendment 55's family of four tests and not part of its correction, as H2 was in Amendment 35.
- **D-P1** (each setting, 40 confirmatory seeds, n = 5; exploratory): the interval of VQC - low-rank is not above 0.
- Also reported at every n: no head minus low-rank.

**Readings at n = 5.** If A-F5 holds, "the VQC's lead over a parameter-matched head at five images per class is specific to one design of that head; against a second design with the same 24 parameters it does not lead by a practically relevant amount". If A-F5 fails and the interval lies above 0, "the lead holds against two parameter-matched designs". Otherwise, "not resolved".

**A post hoc check of Amendment 55's readout idea, on saved runs.** At zero angles, the two-qubit readout (`14_readout`) contains sin x2 by itself, the product of its first two outputs; no other entangled variant run passes on more than about 6% of any set of inputs. It is also the entangled variant whose change of readout raised AUC: +0.014, +0.014, +0.014, +0.007 and +0.007 over the padded readout at n = 5 to 100. Padding, which adds no input, changed nothing (within +-0.004), nor did CNOT range 1 (within +-0.003), which also passes on nothing. This agrees with the idea and was found after it, so it is support, not a test; part B is the test. It does not explain everything: re-uploading (+0.009 to +0.013 from n = 10) and the other depths, L = 1 and L = 4 (up to +0.009 and +0.012, 10 seeds), also raised AUC while passing on almost nothing by themselves.

**Cost.** About 4 session-hours, all classical.

**Approved** by the PI on 24 December 2026 (between 14:39 and 14:43 IST), in answer to the question whether to add this head to the no-head control's runs.

---

## Amendment 57 — written 24 December 2026: the circuit's starting angles, the epoch cap outside the main setting, and a check of every fixed setting

Written after a third pass over the committed logs on 24 December 2026, **before any run or analysis below**.

**What the third pass found (exploratory, post hoc; main setting; intervals over seeds only).** The study's head differences come mostly from its two multi-class datasets. Averaged over BloodMNIST and PathMNIST (8 and 9 classes), no head - VQC is +0.044, +0.056, +0.052, +0.033 and +0.033 at n = 5 to 100; averaged over the two binary datasets it is -0.019, +0.003, +0.003, 0.000 and +0.001. Sine-cosine - VQC and re-upload - VQC show the same split (at n >= 10, +0.033 to +0.044 and +0.017 to +0.026 against at most 0.004 in size), and VQC - matched at n >= 20 does too (-0.015 to -0.018 against +0.002 to +0.005).

**New datasets: considered, not run.** A test on four other MedMNIST datasets was designed on 24 December 2026, approved, and withdrawn by the PI the same day, before any feature was extracted or any model trained on them, to keep the study to its four datasets. Only their labels and pixels were looked at. **What the paper must state instead:** the pooled results rest mostly on the two multi-class datasets; per-dataset values, and averages over the binary and over the multi-class datasets, stand beside every pooled head comparison; class count cannot be separated from dataset, and nothing is claimed beyond these four datasets.

### Part A: does the VQC's starting point matter? (exploratory)

**Why.** Every circuit this study trained starts its angles at N(0, 0.1^2), close to zero, where the outputs are almost pure products of the inputs (Amendment 55). PennyLane's own default is uniform on [0, 2 pi). So the VQC's deficits could belong to that start and not to the circuit. This was never tested: Amendment 24 measured gradients under uniform angles and trained nothing, and Amendment 33 (E4) said a circuit at random angles was not run. The project's first code, in March 2026, did use uniform angles, for a different circuit, one seed and two datasets; the start and the readout were changed together on 1 April, so those runs do not answer the question. On simulated Gaussian latents (60 draws) a linear classifier recovers 23% of the variance of the inputs from the outputs of a randomly started VQC, on average, and 0.7% from the near-zero start.

**The arm.** `quantum_vqc_uniform`: `quantum_vqc` in everything but the 24 starting angles, which are uniform on [0, 2 pi). Each is the study's own normal draw passed through its cumulative distribution, so for every seed the projection, the classifier and the batches start exactly as in the VQC run it is paired with. Its rate is tuned by the same protocol, edge rule included. Weight decay is the study's, for both starts.

**Runs** (40 confirmatory seeds, n = 5 to 100, four datasets):
- **Main setting, learned projection:** `78_start_tune`, `79_start`; the 10 October cache, as the runs it is compared with.
- **Main setting, frozen PCA projection (`pca`):** `80_start_pca_tune`, `81_start_pca`. A learned projection can adapt to a poor start and a frozen one cannot, so the study's frozen-projection result needs its own test. Compared with `58_pca_retuned` and `74_nohead_pca`, each arm at its tuned rate.
- **The other four settings, learned projection:** `82_start_ext_tune`, `83_start_ext`, **only if** in the main setting with the learned projection the point estimate of random start - near-zero start is larger than 0.01 AUC in size at any n (recorded runs, pooled over the four datasets). Role `Z7A` applies the rule; the roles for these settings refuse to start unless it is met.

**Analyses** (`Z7A`, `Z7P`, `Z7E`; the batch's statistics, recorded and without clipping).
- Random start - near-zero start, at every n.
- Every contrast that has the VQC in it, with the random-start VQC beside the recorded one on the same draws (Amendment 43's four-side statistic): VQC - matched, no-CNOT - VQC, sine - VQC, sine-cosine - VQC, no head - VQC. **Reading, per contrast and n:** "same with either start" if both have the same sign and both or neither interval excludes 0; otherwise "depends on the starting angles", and the paper's sentence is limited to the start it was tested with.
- **P57-A1** (each setting run, learned projection, n = 5): random start - near-zero start > 0, interval above 0. Basis: Amendment 55's readout idea, by which a start that passes on more of the inputs should help. If it fails, that idea loses support and the paper says so.
- **P57-A2** (each setting run, learned projection, n = 100): the interval of random-start VQC - matched is not above 0.
- No prediction for the frozen projection: the VQC selected rate 1 there (Amendment 44 B), at which the angles leave their start within a few steps.

**Limits, stated.** The no-CNOT, unmixed and re-uploading circuits keep the near-zero start; if the reading of no-CNOT - VQC depends on the start, a like-for-like comparison needs the no-CNOT circuit from random angles too, and is put to the PI as a new amendment. The frozen projection is tested in the main setting only. Two starts are compared, not every possible one.

### Part B: does the 100-epoch cap bind in the other settings? (exploratory)

**Why.** Amendments 19 and 20 checked the cap in the main setting only. At n = 5 an epoch is one or two steps, and the DenseNet and ViT settings run at rates up to ten times lower.
- **Role `Z7T`** (saved runs, minutes): per setting, for VQC, matched, sine, no-CNOT, no head and unmixed (in the main setting also the random-start VQC), learned projection, n = 5: the share of the 160 runs whose selected epoch is among the last 10 of the 100 (Amendment 51 A's measure). A setting is listed if any arm's share is at least 25%.
- **Roles `C7BQ`, `C7BC`:** in a listed setting every one of those arms' n = 5 runs is re-executed with 1,000 epochs and patience 200 (Amendment 20's budget), so that every contrast compares equal budgets. Each long run must repeat its recorded run exactly up to that run's last epoch.
- **Role `Z7B`:** VQC - matched, sine - matched, no-CNOT - VQC, no head - VQC and unmixed - VQC (main also random start - VQC), long budget (delta_1) beside the recorded one (delta_0). Reading: "robust to the training budget" if both have the same sign and both or neither interval excludes 0; otherwise "depends on the training budget".
- **P57-B:** every listed setting reads "robust" for no-CNOT - VQC. No prediction for the others.

### Part C: two contrasts Amendment 55 left out (saved runs, no training; role `Z7C`)

No head - sine-cosine in every setting, and no head - re-uploading circuit in the main setting (the only one it was run in), at every n, with Amendment 55's reading ("the head does worse than no head", "no benefit is shown", "the head improves on no head"). Without them the paper could not say whether its two strongest circuit-like heads are better than none. No prediction. Exploratory.

### Part D: every fixed setting, and what was done about it

To check for gaps by a rule and not by eye, every setting the code holds fixed (`src/config.py`, the trainer, the model builders) was listed and matched to the plan. Each is tested, planned, or a stated limit.

| Setting | Status |
|---|---|
| Learning rate, per arm | tuned per arm; Amendments 3, 29, 31, 44 B |
| One rate for all n | Amendments 43, 52, 53 |
| End of the rate grid | the edge rule; Amendment 50 |
| Epochs and patience | Amendments 19, 20, 51; Part B here |
| Gradient clipping | Amendment 21, and every analysis repeated without it |
| Checkpoint metric | Amendment 2 (F1 selection beside) |
| Weight decay and dropout | Amendment 33, R2 and R3 |
| Input bound (tanh) | Amendments 28, 31, 32 |
| Angle scale | `19_angle` |
| Circuit depth | `18_depth` |
| Entangling pattern and ansatz | Amendments 14, 26; no CNOTs, Amendment 33 E3 |
| Readout | `14_readout`; Amendment 55 B |
| Re-uploading | H-S1; Amendment 16 |
| **Circuit's starting angles** | **never varied until now: Part A here** |
| Bottleneck width | d = 8 and 16 |
| Projection: learned, PCA, random, scaled | H-S6; Amendments 16, 39, 44, 45 |
| Backbone and image size | Amendments 33, 36, 37 (E1, E2, E5, E6) |
| Frozen or trained encoder | H-S4 |
| The control head | matched, low-rank (Amendment 56), sine, bounded, sine-cosine |
| No head | Amendment 55 A; Part C here |
| Images shared between splits | Amendments 33 (C1), 40 C |
| Seeds | 40 confirmatory; fresh seeds, Amendments 35 and 55 |
| CPU or GPU | paired by device; Amendment 27 |
| One dataset dominating | per-dataset and leave-one-out rows |
| Optimiser and its schedule (Adam, plateau halving) | **stated limit**: the same for every arm, never varied |
| Batch size (32) | **stated limit**: the same for every arm, never varied |
| Augmentation (none) | **stated limit** |
| Validation size (up to 2n per class) | **stated limit** |
| Encoding axis (RY) and single-axis (X) measurement | **stated limit**: varied only through the readouts above |
| Simulated circuits of 4 to 16 qubits | **stated limit** |
| Four datasets | **stated limit** |

The optimiser, its schedule, the batch size and the encoding axis are not yet named as limits in the manuscript; they are to be added. The table shows that no fixed setting was overlooked in silence. It does not prove that nothing else can matter.

**The experiments are not declared closed by this amendment.** If a result shows something important that has not been investigated, it is investigated, by a dated amendment written before its runs.

**What does not change.** No reported result, selection or verdict.

**Cost** (measured rates, re-execution included). Part A: about 16 session-hours for the main setting, half of it for the frozen projection; about 30 more only if the rule is met. Part B: up to about 6. Part C: minutes. Amendment 50's probe and Amendment 54's table cover the new tuning runs too, so the probe waits for their selections. The cut order of Amendment 55 stands.

**Approved** by the PI on 24 December 2026: the epoch check between 14:52 and 15:00 IST; the random start in the main setting with its rule for the other settings, and then the frozen projection, between 15:13 and 15:19 IST. Its predictions and readings, and Parts C and D, were written after those answers; committing this text is the PI's approval of them.

---

## Record of 24 December 2026 (15:43 IST): two statistical assumptions stated as limits, prior work on two controls, the order of the runs, and how the experiments close (no analysis changed)

Written after a fourth pass over the study, before any run of Amendments 55, 56 or 57. **Approved** by the PI at 15:43 IST.

**1. Test images are treated as independent.** The nested bootstrap resamples test images one by one, but one patient can have given several. MedMNIST releases no patient identifiers for the study's datasets, so patients cannot be resampled, and an overlap of patients between training and test images cannot be excluded either; the latter reaches every arm alike. The intervals may therefore be too narrow. How much this could matter was estimated from the committed logs (exploratory, approximate): the share of each contrast's variance that comes from test images (the reported nested interval against the standard error over seeds alone), and the factor by which that part would have to grow before the interval reaches zero.

| Contrast (main setting, 40 seeds) | Share from test images | Factor |
|---|---|---|
| VQC - matched, n = 5 | 4% | 13 |
| Re-upload - VQC, n = 10 | 35% | 4 |
| Re-upload - VQC, n = 20, 50, 100 | 30%, 19%, 20% | 20, 29, 69 |
| VQC - sine-cosine, n = 10 | 46% | 18 |
| VQC - sine-cosine, n = 20, 50, 100 | 38%, 21%, 32% | 42, 145, 71 |

The re-uploading result at n = 10 is the one this assumption could overturn most easily. The paper states the limit and gives this table.

**2. Seeds share training images.** Every seed draws its n images per class from the same training split. For BreastMNIST at n = 100 two seeds share, on average, 68% of the malignant class (147 images) and 47% averaged over its two classes; in the other datasets at most 12% of any class at n = 100, and at n = 5 at most 3% anywhere. The seeds are valid draws from these datasets, so the intervals hold for these datasets, but they are not independent evidence about new data sources. The fresh seeds (Amendments 35, 55) are new draws from the same training pool with the same test images. The paper states both.

**3. Prior work on two controls.** Duong et al. (2026), already cited, compared a circuit head with a head without the circuit and found the circuit 7.8 points lower; the literature check of 22 December had recorded only its CNOT result. Amendment 55's no-head comparison is therefore a replication, over more settings, sizes and seeds, and is reported as one, like the no-CNOT comparison. That a circuit of CNOTs alone turns each output into one product of sines and cosines of the inputs is stated by Plodzien (arXiv:2610.37116) for a fixed, untrained circuit and is cited where Amendment 55 B's motivation is given. The two tests for which no earlier study was found, by a search that was not exhaustive, are Amendment 55 B (the same circuit with other measured operators) and Amendment 57 A (random against near-zero starting angles).

**4. Order of the runs.** The fresh-seed test first, as Amendment 55 says (`T5AC`, `S5A`, `R5FC`, `L5F`, `U5F`, `Z5F`); then `T5CQ` and `T7AQ` with the roles that follow from them, before the rest of the batch. Only the order changes. The cut order of Amendment 55 stands.

**5. How the experiments close.** (a) Everything planned is run and analysed. (b) All results are then reviewed once, together, and everything unexpected is listed. (c) Each item on that list is either tested, by a dated amendment written before its runs, or stated in the paper as open. (d) When the list is empty the experiments are closed. An actual error is corrected at any time.

---

## Amendment 58 — written 24 December 2026: an unclear result is never read as a finding (rules and wording only; no run added or changed)

Written after a check of every remaining rule, **before any result of Amendments 43, 45 (its readings), 46, 47 part 2, 48, 49, 52, 53, 55, 56 or 57 exists or has been seen** (no analysis role of them has run; the PI does not recall running `Z49B`, and no output of it is in the records). Prompted by reading the rules, not by any result.

**What was wrong.** Two kinds of mistake, found by asking of each rule: can it hold if the idea is true, can it fail if it is false, and what does it print when the data cannot tell?
1. **Rules too strict for the noise.** B-P2 (Amendment 55) and P47-2 (Amendment 47) need a 95% interval at n = 5 inside +-0.01. Measured half-widths of such intervals are 0.007 for the least noisy pairs of heads (main and E1) and 0.011 to 0.018 for others. At 0.007 the rule passes in about 62% of cases when the two heads are truly equal, and from 0.010 it can never pass. P49-B1 (balanced accuracy) has the same margin and half-widths of about 0.014 to 0.018, so it could not hold.
2. **Rules that read "cannot tell" as an answer.** For instance, "depends on the rate" was printed whenever two verdicts differed. With no true change, this happens by noise alone in about 14 to 40% of cases at n = 5, 10 and 20 (simulated with the measured effects and standard errors of VQC - matched, main setting).

**The first rules stay in the plan, are computed, and are printed beside** (`reading_first_rule`). The readings below are the ones the paper uses. All are exploratory, as before.

**1. Does a change of rate, budget or start matter?** (Amendments 43, 52, 53, 57 A, B and C.) With delta_1 and delta_0 the two versions of a contrast and D their difference on the same draws:

| D's interval | The verdict (sign, and whether the interval excludes 0) | Reading |
|---|---|---|
| excludes 0 | changes | "the result depends on ..." |
| excludes 0 | stays | "same verdict; its size changes with ..." |
| contains 0 | stays | "same verdict; no effect of ... is shown" |
| contains 0 | changes | "not resolved" |

With no true change, "depends" is then printed in at most about 5% of cases. RT-P1, P52, P53 and P57-B keep their rules; RT-P1, P52 and P53 are predictions of a sign only, each right half the time by chance, and are reported as such.

**2. Does the readout explain the VQC's deficit?** (Amendment 55 B.) **B-P3** (n = 5; new, and the one that sets the reading): (unmixed - VQC) - (no-CNOT - VQC)/2 has its interval above 0: the readout explains more than half of the deficit. Computed per setting and, as the main result, averaged over the five settings on common draws (they share seeds and test images); role `Z5C`, family `a55s`; the share explained is given with its interval. Needs a deficit whose own interval is above 0.
- Holds: "more than half of the VQC's deficit against the circuit without CNOTs comes from what is measured after the CNOTs, not from entanglement as such", with whether a remaining deficit is shown.
- Its interval below 0: "less than half". Otherwise: "whether it explains more than half is not resolved". In both cases with whether any effect of the readout is shown.
- **Prediction:** holds averaged over the five settings. Basis: Amendment 55's synthetic check.
- Simulated chance to hold when the readout explains everything: 71 to 99% in main and E1, 99% or more in E6, E2 and E5; when it explains exactly half, 2.5%. B-P1 and B-P2 are reported as written.

**3. Thresholded metrics** (Amendment 49 B). Added: the change of VQC - matched balanced accuracy when the threshold is re-chosen, with its interval. "Persists" needs the re-chosen contrast's interval above 0. If it is not, and the change is above 0: "re-choosing the threshold removes at least part of the advantage, and none is shown afterwards". Otherwise "not resolved".

**4. The input gain** (Amendment 46 part 3). Where H-P2 fails: "explains less than half of the VQC's larger response to scale" only if J's interval rules out half of Part 1's I (its point estimate); otherwise "not resolved".

**5. BloodMNIST and overfitting** (Amendment 48, 49 A). If P48-1 does not hold in all its parts: "contradicted", naming the parts whose interval lies on the other side of 0; if there are none, "not resolved". Amendment 49 A's first reading becomes: "bounded outputs alone give a smaller gap than the matched head's, and no difference from the VQC's is shown: the VQC's smaller gap need not mean less overfitting".

**6. Size or equalisation** (Amendment 45). Where one part's interval excludes 0 and the other's does not: "an effect of [the one] is shown; none of [the other] is shown". The paper does not say that the other has no effect.

**7. Predictions of the form "not above 0"** (D-P1, P57-A2): where they hold, the words are "no lead is shown", never "no difference". **P57-A1**, if it fails: "the readout idea loses support" only if the interval's upper bound is below 0.01; otherwise "not resolved".

**8. Descriptions on the five tuning seeds** (Amendments 50, 51 B and C, 54). Their readings came from point estimates alone. Each now also needs a 95% t interval over the five seed means (the seeds are the units, not the 20 or 60 cells):
- Amendment 50: "turns down" or "still rising" only if the interval of the test-AUC difference excludes 0; otherwise "not resolved".
- Amendment 54: a test peak at another rate counts only if its lead over the selected rate has its interval above 0; otherwise "not resolved". ("Same peak" is unchanged.)
- Amendment 51: a share of 0.8 or more needs (part - 0.2 x whole) above 0; a share of 0.2 or less needs (part - 0.8 x whole) below 0; a share between needs both. Otherwise "not resolved". "No rate effect" below 0.005 means "none is shown".
- These stay descriptions: they select nothing and support no claim. Amendment 51's sentence "No p-values or intervals" is replaced by this for the readings only.

**9. Finished results: wording to use in the paper** (the numbers do not change). The finished conclusions were read again with the same question. Five say more than their intervals allow:

| Earlier wording | Interval | Wording to use |
|---|---|---|
| The gain "appears in three of five settings" (summary of 17 December) | E6: +0.012 [-0.003, +0.029] | shown in main and E1; not resolved in E6 and E5; reversed in E2 |
| "In no setting does it survive removing BloodMNIST" | main without it: +0.004 [-0.007, +0.016] | without BloodMNIST no gain is shown. In the main setting the gain is larger on BloodMNIST than on the other three: +0.041 [+0.006, +0.075] (approximate, from the published intervals; exploratory) |
| The lead "grew" when both heads lost the input bound | change at n = 5: +0.004 [-0.005, +0.014] (approximate) | the lead remains without the bound; no change in it is shown at n = 5 |
| E5: "the gain does not appear in this setting" | -0.010 [-0.028, +0.008] | no gain is shown in this setting |
| E4: "training the 24 angles is not needed" | +0.0024 [+0.0006, +0.0045] | training the angles adds less than 0.005 AUC at n = 5 |

Sound as worded: the frozen projection (learned minus frozen lead: +0.044 [+0.028, +0.061] for PCA, approximate), no-CNOT above the VQC, sine against the VQC, the sine-cosine comparison, the scaled projection, H-S5, full data, the training budget.

**Checked and left as they are.** Amendment 47's reading already has "not resolved"; A-F1 to A-F5, Amendment 55 A's readings, Amendment 46 parts 1 and 2 and Part C say "not shown" or have three outcomes. In Amendment 57 A the rule for the other settings uses a point estimate; with no true effect it would trigger in about 10% of cases, which costs runs and no wrong sentence. Amendment 48's intervals vary the seeds and not the test images (as in Amendment 33's R1); this matters most for P48-1a, which compares datasets, BreastMNIST having 156 test images, and is stated as a limit. The scripts behind Amendments 46, 48, 50, 51 and 54 were run on invented data with known answers and gave them.

**Prior work to cite beside Amendment 55 B.** None of these chose the measured operators to undo the entangling gates, which is the test here.
- Freinberger and Moser (arXiv:2601.04732, already cited): one-qubit measurements better than one measurement of all qubits in angle-encoded hybrid models, on two of three medical datasets.
- Fulton et al. (already cited): a circuit without CNOTs 9 points above the entangled one with rich features; they give possible reasons and say that they did not test them.
- Dhiman and Chouksey (2026, doi:10.11648/j.mlr.20261102.19, published 11 December): six-qubit head on NoduleMNIST3D; no difference shown without CNOTs, and the circuit furthest behind a matched head with the least training data. Both differ from what our main setting shows and must be discussed.
- Chen et al. (arXiv:2611.10801): a circuit equivalent to the same circuit frozen near zero; the network without a circuit ahead in point estimate only.

**Approved** by the PI on 24 December 2026: points 2 and 3 at 16:49 IST; points 1 and 4 to 7 between 16:49 and 16:52 IST. Points 8 and 9 were found after that, in the further search he asked for at 16:52 IST. They apply the same principle and take effect with his commit of this text.

---

## Record of 25 December 2026: the learning rates selected for Amendments 46 (part 3), 47 (part 2) and 49 A

Written after roles `S46`, `S47` and `S49`, and **before any confirmatory run** of `60_vqc_gain`, `62_sine_elem` or `64_bounded`. Read from the selection files on 25 December (09:06 IST). Selection as fixed: highest validation AUC averaged over the tuning cells (seeds 90001 to 90005, n = 5, 20, 100, four datasets), with Amendment 33's edge rule.

| Setting | `quantum_vqc_gain`, `pca` | `quantum_vqc_gain`, `pca_scaled` | `sine_elementwise`, learned | `matched_bounded`, learned |
|---|---|---|---|---|
| main | 3e-1 | 3e-1 | 1e-2 | 1e-2 (Amendment 33) |
| E6 | 3e-1 | 3e-1 | 3e-3 | 3e-3 |
| E1 | 3e-1 | 3e-1 | 1e-2 | 1e-2 |
| E2 | 1e-1 | 3e-1 | 3e-3 | 3e-3 |
| E5 | 3e-1 | 3e-1 | 1e-3 | 3e-3 |

- **Edge extensions.** `quantum_vqc_gain`: two rounds (3e-1, then 1) for every label except E2 `pca` (one round, 3e-1). None for the other two arms.
- **End of the grid.** No label. These selections add nothing to Amendment 50's list.
- **Near tie.** `matched_bounded` in E1: validation AUC 0.9091 at 1e-2 and 0.9081 at 3e-3. The rule's choice, 1e-2, is used.
- The confirmatory runs use these rates: roles `R46Q`, `R47C` and `R49C`. No prediction, reading or test changes.

---

## Record of 25 December 2026 (09:40 IST): the learning rates selected for the no-head model and the rank-2 head (Amendments 55 and 56, learned projection)

Written after role `S5A` (at `f83f94f`), and **before any run** of `73_nohead` or `76_nohead_fresh`. Tuning: 3,600 runs of `70_nohead_tune`, complete. Selection as fixed: highest validation AUC averaged over the tuning cells, with Amendment 33's edge rule.

| Setting | `linear` (no head) | `low_rank` (rank 2) |
|---|---|---|
| main | 3e-2 | 3e-3 |
| E6 | 3e-3 | 1e-3 |
| E1 | 1e-2 | 3e-3 |
| E2 | 3e-3 | 1e-3 |
| E5 | 3e-3 | 1e-3 |

- All ten are inside the grid: no edge extension, nothing added to Amendment 50's list.
- Main, no head: 3e-2 is also the rate that Amendment 18 used.
- Near tie: E1, no head, validation AUC 0.9335 at 1e-2 and 0.9326 at 3e-2. The rule's choice, 1e-2, is used.
- The fresh-seed test (`R5FC`) uses main's rates; `R5AC` uses each setting's. No prediction, reading or test changes.

---

## Record of 25 December 2026 (11:07 IST): the learning rates selected for the changed readout and the random start (Amendments 55 B and 57 A, learned projection)

Written after roles `S5C` and `S7A` (both at `f83f94f`), and **before any run** of `75_unmixed` or `79_start`. Tuning complete: 1,800 runs of `72_unmixed_tune`, 360 of `78_start_tune`. Selection as fixed, with Amendment 33's edge rule.

| Setting | `quantum_vqc_unmixed` | `quantum_vqc_uniform` |
|---|---|---|
| main | 1e-2 | 1e-2 |
| E6 | 3e-3 | not tuned (runs only if `Z7A` says so) |
| E1 | 1e-2 | not tuned |
| E2 | 3e-3 | not tuned |
| E5 | 1e-3 | not tuned |

- All are inside the grid: no edge extension, nothing added to Amendment 50's list.
- Every selected rate equals the plain VQC's rate in the same setting (record of 23 December). So neither comparison with the VQC mixes in a change of rate.
- Used by roles `R5CQ` and `R7AQ`. No prediction, reading or test changes.

---

## Record of 25 December 2026 (14:43 IST): the learning rate selected for the random start, frozen PCA (Amendment 57 A, main setting)

Written after role `S7P` (at `f83f94f`), and **before any run** of `81_start_pca`. `quantum_vqc_uniform` with `pca`: **1**, after two rounds of the edge rule (3e-1, then 1). Validation AUC by rate, 1e-1 / 3e-1 / 1: 0.8608 / 0.8636 / 0.8709, still rising at the last point the plan defines. It is used, reported as "at the end of the extended grid", and joins Amendment 50's list (one rate beyond, 3; validation only). The plain VQC selected the same rate, 1, on this projection, so `R7PQ`'s comparison with it does not mix in a change of rate. No prediction, reading or test changes.

---

## Record of 26 December 2026 (19:55 IST): the random start is extended to the other four settings, and its learning rates (Amendment 57 A, learned projection)

**The rule was met.** Role `Z7A` (at `58d63a0`, output complete at 10:26 IST; exploratory): random start - near-zero start, main setting, is +0.0105 at n = 10 and +0.0128 at n = 20, larger than the 0.01 the plan fixed. So `82_start_ext_tune` and `83_start_ext` run.

Written after role `S7E` (at `58d63a0`), and **before any run** of `83_start_ext`. Tuning complete: 1,440 runs of `82_start_ext_tune`, all at `58d63a0`. Selection as fixed: highest validation AUC averaged over the tuning cells (seeds 90001 to 90005, n = 5, 20, 100, four datasets), with Amendment 33's edge rule.

| Setting | 3e-4 | 1e-3 | 3e-3 | 1e-2 | 3e-2 | 1e-1 | Selected | Plain VQC's rate |
|---|---|---|---|---|---|---|---|---|
| E6 | 0.8036 | 0.8227 | 0.8320 | 0.7377 | 0.6398 | 0.5815 | **3e-3** | 3e-3 |
| E1 | 0.7958 | 0.8740 | 0.9078 | 0.9213 | 0.8761 | 0.7937 | **1e-2** | 1e-2 |
| E2 | 0.8281 | 0.8459 | 0.8643 | 0.8092 | 0.7200 | 0.6845 | **3e-3** | 3e-3 |
| E5 | 0.8241 | 0.8526 | 0.8618 | 0.7291 | 0.6663 | 0.6047 | **3e-3** | 1e-3 |

- All four are inside the grid: no edge extension, nothing added to Amendment 50's list.
- **E5: the two starts selected different rates** (3e-3 random, 1e-3 near zero). Each is used at its own selected rate, as the plan fixes for every arm. So in E5 random start - near-zero start compares two tuned circuits, and a difference there includes the change of rate; this is stated wherever E5's result is given. In the other three settings, as in main, the rate is the same.
- Best rate per n (sensitivity only): E6 1e-3 at n = 100; E5 1e-3 at n = 20 and 100; otherwise the selected one.
- Used by role `R7EQ`. No prediction, reading or test changes.

---

## Record of 26 December 2026: prior work found on the products and on the random start (no analysis changed)

Written while `R5CQ` (`75_unmixed`) was running and before any result of `Z5C`. Read through automatic summaries of the paper's text; its numbers are to be checked against the paper before they are quoted.

A. Greene, "Products of Cosines: How the Entangling Layers of Quantum Classifier Heads Shape the CNN Representations Trained Through Them" (October 2026; preprint on the author's site, arkaeyuh.github.io, not peer reviewed; code at github.com/Arkaeyuh/quantcnn). MNIST and CIFAR-10, 8 qubits, 3 to 10 seeds, the network trained through the head. It reports:
- that near zero angles the CNOTs make each output a product of several inputs, which is Amendment 55's motivation for `quantum_vqc_unmixed`;
- that the cost follows the number of inputs multiplied and not entanglement as such: an entangling ring of CZ gates costs almost nothing, and a circuit without CNOTs loses accuracy when several qubits are read out together;
- no detectable change from a random start (3 seeds).

**Consequences, fixed now.**
- The paper claims neither the product explanation nor "the readout, not entanglement" as new, and cites this work with Plodzien (arXiv:2610.37116) where Amendment 55 B is introduced.
- Amendment 55 B is described as the converse test: every CNOT is kept and only the measured operators change, on a frozen backbone with few medical images. Its predictions and readings stand as written.
- Amendment 57 A is not described as the first test of a random start. A difference from Greene's result is discussed with the differences in design (seeds, data size, metric), not called a contradiction.

---

## Amendment 59 — written 28 December 2026: the circuits compared from the same start, the random start on fresh seeds, and one confound in E5

Written **before any run below**, and after the results of `Z7A`, `Z7E`, `Z5C` and `Z5F`, which prompted it.

**What the results left open.** Amendment 57 A gave a random start to the VQC only. Its "Limits, stated" said that the no-CNOT and changed-readout circuits keep the near-zero start and that a like-for-like comparison needs a new amendment. This is it. Four questions can be asked of the results as they stand:
1. "The circuit without CNOTs beats the VQC with either start" was shown only with **the VQC's** start varied. The no-CNOT circuit always started near zero, its best case (below).
2. "The changed readout explains the VQC's deficit" (Amendment 55 B, n = 5: 0.95 [0.84, 1.03] of it in the main setting, 0.99 [0.97, 1.02] averaged over the five) was shown only from the near-zero start, the point for which that readout was chosen.
3. Every result with a random start is exploratory, on the confirmatory seeds.
4. In E5 the two starts selected different rates (3e-3 random, 1e-3 near zero). There random start - near-zero start was +0.0191, +0.0136, +0.0094, -0.0038 and -0.0108 at n = 5 to 100, and the change of rate is part of each number.

**Simulation, no training** (200 draws of the angles, 4,000 simulated Gaussian latents through the study's tanh; it reproduces Amendment 57's 0.7% and 23%). Share of the variance of the inputs that a linear classifier recovers from the four outputs:

| Circuit | Near-zero start | Random start |
|---|---|---|
| VQC | 0.007 | 0.228 |
| No CNOTs | 0.983 | 0.682 |
| Changed readout | 0.984 | 0.364 |

So the near-zero start favours the two controls and the random start favours the VQC. With both circuits random the distance to the VQC shrinks from 0.976 to 0.454 (no CNOTs) and from 0.977 to 0.136 (changed readout).

### Part A: the other two circuits from random angles (exploratory)

**Arms.** `quantum_vqc_nocnot_uniform` and `quantum_vqc_unmixed_uniform`: the no-CNOT and changed-readout circuits in everything but their 24 starting angles, uniform on [0, 2 pi) as in `quantum_vqc_uniform`. For each seed the three random-start circuits get the **same** 24 angles, and the projection, the classifier and the batches start as in every other arm. Each arm's rate is tuned by the study's protocol, edge rule included.

**Runs.** Main setting, learned projection, 40 confirmatory seeds, n = 5 to 100, four datasets: `84_like_start_tune`, `85_like_start`. **The no-CNOT circuit in the other four settings** (`86_like_start_ext_tune`, `87_like_start_ext`) **only if** in the main setting the point estimate of its random start - near-zero start is larger than 0.01 AUC in size at any n (Amendment 57's rule; role `Z9A` applies it and the roles for these settings refuse to start unless it is met).

**Analyses** (`Z9A`, `Z9E`; the batch's statistics, recorded and without clipping, every n).
- Random start - near-zero start, each circuit.
- No CNOTs - VQC, changed readout - VQC and no CNOTs - changed readout: both circuits from random angles (delta_1) beside both from near zero (delta_0), and their difference D, on the same draws. Reading: Amendment 58's table.
- No head - each circuit, with either start. Amendment 55 A's readings for each start.
- Main setting, n = 5: the share of the VQC's deficit that the readout explains, from either start, on common draws (Amendment 58's B-P3 statistic and readings; family `a59s`).

**Predictions** (basis: the simulation; all at n = 5).
- **P59-A1:** no CNOTs, random start - near-zero start < 0 (main).
- **P59-A2:** no CNOTs - VQC > 0 with both from random angles (main).
- **P59-A3:** the changed readout gains less over the VQC from random angles than from near zero: D < 0 (main).
- **P59-A4:** from random angles the readout explains **less** than half of the deficit: (changed readout - VQC) - (no CNOTs - VQC)/2 < 0, with a deficit above 0 (main).
- **P59-A5:** as P59-A2, in each other setting, if run.

Each holds if its 95% interval lies wholly on the predicted side. **What follows if they fail:** if P59-A2 fails, the paper limits "the circuit without CNOTs does better" to the near-zero start. Whatever P59-A3 and P59-A4 give, the paper's sentence on the readout names the start it was tested from.

### Part B: the random-start VQC on the fresh seeds (confirmatory)

`89_start_fresh`: `quantum_vqc_uniform` on the 40 fresh seeds of Amendment 35 (70001 to 70040), main setting, learned projection, every n, at the rate `S7A` selected (1e-2). No rate is tuned again. Compared with `44_fresh_seeds` (VQC, matched) and `76_nohead_fresh` (no head, low-rank).

**The family** (four one-directional claims, Benjamini-Hochberg over the four, 5%). A claim is supported if its estimate is above 0, its 95% interval is above 0 and its adjusted p is below 0.05. Role `Z9F`.

| | Claim | Estimate on the confirmatory seeds (exploratory) |
|---|---|---|
| S-F1 | no head - random-start VQC > 0 at n = 5 | main: not computed yet (`Z7C`); above 0 in all four other settings |
| S-F2 | no head - random-start VQC > 0 at n = 100 | main: not computed yet (`Z7C`); above 0 in all four other settings |
| S-F3 | random start - near-zero start > 0 at n = 20 | +0.0128 |
| S-F4 | random-start VQC - matched > 0 at n = 20 | +0.0091 |

**Disclosed.** (a) The four claims were chosen after seeing these estimates; S-F3's n is the one with the largest estimate, so a smaller value is to be expected here. (b) The other arms' results on the fresh seeds are already known (`Z5F`); only the random-start VQC is new. (c) The fresh seeds are new draws from the same training images with the same test images (record of 24 December). All other sizes, and random-start VQC - low-rank, are reported beside the family as descriptions. No fresh-seed test is made of the random-start VQC's lead in E1; it stays exploratory and is reported so.

### Part C: E5 with one rate for both starts (exploratory)

`88_e5_same_rate`: the near-zero VQC of E5 at 3e-3, the random start's rate, 40 confirmatory seeds, every n. Role `Z9R`, at every n:
- random start - near-zero start, both at 3e-3: the start alone;
- near-zero VQC at 3e-3 - at 1e-3: the rate alone;
- no head - near-zero VQC at 3e-3.

**P59-C** (n = 100): the interval of random start - near-zero start at one rate is not wholly below 0, that is, E5's -0.0108 is not shown to come from the start. The reported comparison (each arm at its own selected rate) stays the study's; this one stands beside it. At n = 5 these are Amendment 43's E5 runs again (`55_rate_n5`), recorded by another commit: `Z9R` compares the 160 pairs, and any difference stops the analysis.

### Part D: the epoch check and the random start (a change to Amendment 57 B, before `Z7T` has run)

The random-start VQC is in every setting's table of `Z7T`, and in a listed setting its n = 5 runs are lengthened with the others; `Z7B` then also gives random start - VQC there. **Which settings are listed is still decided by the arms Amendment 57 named** (the random start in the main setting only). If the random start alone reaches 25% in an unlisted setting, the script prints it and the paper says that its budget there is unchecked.

### Limits, stated

- Two starts are compared, not every possible one.
- The matched head, and every other classical head, has one start: its library default.
- The changed readout from random angles is run in the main setting only.
- The two new arms are not part of the epoch check.
- With a frozen PCA projection only the VQC has a random start.

**What does not change.** No reported result, selection or verdict. Until `Z9A` is read, the paper says that the circuit without CNOTs did better than the VQC with the VQC started from either point and the no-CNOT circuit started near zero.

**Cost** (measured rates, re-execution included): about 24 session-hours, and about 28 more if the rule of Part A is met. Amendment 50's probe covers the new selections, so `P50Q` and `P50C` also wait for `S9A` (and for `S9E` if it runs). The cut order of Amendment 55 stands.

**Approved** by the PI on 28 December 2026: the no-CNOT circuit from random angles with its 0.01 rule, the fresh-seed test and E5's rate at 23:30 IST; the changed readout from random angles and Part D between 23:30 and 23:33 IST. The predictions, the four claims of Part B and the listing rule of Part D were written after those answers; committing this text is the PI's approval of them.

---

## Amendment 60 — written 29 December 2026: three limits of Amendment 59 tested instead of stated

Written **before any run of Amendment 59 or of this amendment**. Asked for by the PI on 29 December 2026, 00:19 IST: three limits that Amendment 59 only states can be tested. It adds to Amendment 59 and changes two of its rules, both named here. No result prompted it.

### Part A: both random-start circuits in every setting (exploratory)

**Change of a rule.** Amendment 59 ran the no-CNOT circuit in the other four settings only if it moved by more than 0.01 AUC in the main setting, and the changed readout in the main setting only. **Both now run in all four, in any case** (`86_like_start_ext_tune`, `87_like_start_ext`; each arm tuned per setting, edge rule included). Why: the main setting cannot stand for the others (in E5 the VQC's start mattered with both signs, in E6 and E2 no effect was shown), and the share that the readout explains needs both circuits in a setting.

**Analyses.** `Z9E` gives Amendment 59 Part A's contrasts for both circuits in each setting. New: the share of the VQC's deficit that the readout explains, from either start, per setting and averaged over the five settings, on common draws at n = 5 (family `a60s`; Amendment 58's statistic and readings). This is the counterpart of Amendment 55 B's main result (0.99 [0.97, 1.02], both near zero).
- **P60-A:** averaged over the five settings, from random starts, the readout explains **less** than half of the deficit: (changed readout - VQC) - (no CNOTs - VQC)/2 has its interval below 0, with a deficit above 0. Basis: Amendment 59's simulation. This average sets the paper's sentence; the per-setting rows stand beside it.
- **P60-B:** in each other setting, n = 5, the changed readout gains less over the VQC from random starts than from near zero: D < 0. P59-A5 stands.

### Part B: E1 on the fresh seeds (confirmatory)

**Why.** With a random start the VQC was ahead of the matched head in E1 at n = 5 to 50 (`Z7E`, exploratory). Apart from the main setting, which Amendment 59 Part B tests, it is the only setting where the study finds the circuit ahead over a range of sizes, so it must be tested on seeds that did not suggest it.

**Runs.** `90_e1_fresh`: the 40 fresh seeds (70001 to 70040), E1 (ResNet-18, 224 px), learned projection, every n, four datasets. Five arms, each at the rate already selected for it in E1, none tuned again: random-start VQC, near-zero VQC, matched, no head, low-rank (k = 2). The features come from E1's feature bank, which holds every image of every split; the seed only chooses the images.

**The family** (four one-directional claims, Benjamini-Hochberg over the four, 5%; supported if the estimate and its 95% interval are above 0 and the adjusted p is below 0.05). Role `Z9G`.

| | Claim | Estimate on the confirmatory seeds (exploratory) |
|---|---|---|
| E-F1 | random-start VQC - matched > 0 at n = 5 | +0.0208 |
| E-F2 | random-start VQC - matched > 0 at n = 20 | +0.0118 |
| E-F3 | random start - near-zero start > 0 at n = 20 | +0.0131 |
| E-F4 | no head - random-start VQC > 0 at n = 100 | +0.0083 |

**Reading, fixed now.** If E-F1 and E-F2 are supported: "in this setting the circuit from random angles did better than a parameter-matched head at n = 5 and 20, on two sets of seeds; a model with no head did better than both kinds of head there" (the last part only as far as the results show it). If one or both are not supported, the paper says which lead was not confirmed, with the same prominence. On the confirmatory seeds no lead was shown without BloodMNIST, so every claim is printed with and without BloodMNIST, and the lead is stated as resting on BloodMNIST if that is what the fresh seeds show too. Neither outcome is called a quantum advantage.

**Disclosed.** The claims were chosen after seeing those estimates. The fresh seeds share training pool and test images with the others (record of 24 December). This family stands beside Amendment 59's; the adjusted p over all eight claims together is printed too. All other sizes, random-start VQC - low-rank and near-zero VQC - matched are descriptions.

### Part C: the epoch check of the random-start circuits (exploratory)

**Role `Z9T`**, after `Z7T`: the share of each random-start circuit's 160 runs at n = 5 whose selected epoch is among the last 10 of the 100 (Amendment 57 B's measure and 25% threshold), in every setting. A setting is listed if
- (a) `Z7T` listed it: the two new circuits are re-executed with 1,000 epochs and patience 200, beside the arms `Z7T` lengthens there; or
- (b) any random-start circuit reaches 25% there: **every** arm is, Amendment 57's seven and the two new ones.

**Change of a rule.** (b) replaces the sentence of Amendment 59 Part D by which a setting where the random start alone reached 25% was only reported as unchecked. `Z7T`'s own list is unchanged.

**Roles `C9BQ`, `C9BC`, `Z9B`.** Each long run must repeat its recorded run exactly up to that run's last epoch. Contrasts, n = 5, long budget (delta_1) beside the recorded one (delta_0), Amendment 58's readings: no CNOTs - VQC, changed readout - VQC, no head - VQC, VQC - matched, every circuit from random angles. In a setting first listed here, Amendment 57 B's contrasts too.
- **P60-C:** in every listed setting, no CNOTs - VQC from random starts keeps its sign and its verdict.

### Limits that remain, stated

Two starts are compared, not every possible one; the classical heads have one start; with a frozen projection only the VQC has a random start; the fresh seeds share training pool and test images with the others; the epoch check is at n = 5.

**What does not change.** No reported result, selection or verdict; Amendment 59's Parts B and C.

**Cost** (measured rates, re-execution included). Part A: about 56 session-hours, 28 of which Amendment 59 already allowed for under its rule. Part B: about 11. Part C: a few, only if a setting is listed. `P50Q` and `P50C` wait for `S9A` and `S9E`. The cut order of Amendment 55 stands.

**Approved.** The three tests: asked for by the PI on 29 December 2026 at 00:19 IST. The design (both rules changed above, the claims, the predictions and the readings) was written after that; committing this text is the PI's approval of it.

---

## Record of 2 January 2027 (00:15 IST): the learning rates selected for the random-start circuits (Amendments 59 A and 60 A) and for the no-head model on a frozen projection (Amendment 55 A)

Written after roles `S9A`, `S9E` and `S5B` (all at `27a0836`, the commit of their tuning), and **before any run** of `85_like_start`, `87_like_start_ext` or `74_nohead_pca`. Tuning complete: 720 runs of `84_like_start_tune`, 2,880 of `86_like_start_ext_tune`, 7,200 of `71_nohead_pca_tune` (1,800 of them edge extensions). Selection as fixed: highest validation AUC averaged over the tuning cells (seeds 90001 to 90005, n = 5, 20, 100, four datasets), with Amendment 33's edge rule.

**The circuits from random angles, learned projection.** The last two columns are the rates already in use: the same circuit from near zero, and the VQC from random angles.

| Setting | Arm | 3e-4 | 1e-3 | 3e-3 | 1e-2 | 3e-2 | 1e-1 | Selected | Near-zero start | Random-start VQC |
|---|---|---|---|---|---|---|---|---|---|---|
| main | `quantum_vqc_nocnot_uniform` | 0.7486 | 0.8423 | 0.8824 | 0.8984 | 0.8805 | 0.7666 | **1e-2** | 1e-2 | 1e-2 |
| main | `quantum_vqc_unmixed_uniform` | 0.7685 | 0.8378 | 0.8758 | 0.8887 | 0.8473 | 0.7535 | **1e-2** | 1e-2 | 1e-2 |
| E6 | `quantum_vqc_nocnot_uniform` | 0.8328 | 0.8528 | 0.8502 | 0.7677 | 0.6605 | 0.6101 | **1e-3** | 3e-3 | 3e-3 |
| E6 | `quantum_vqc_unmixed_uniform` | 0.8105 | 0.8406 | 0.8450 | 0.7508 | 0.6545 | 0.6122 | **3e-3** | 3e-3 | 3e-3 |
| E1 | `quantum_vqc_nocnot_uniform` | 0.7727 | 0.8726 | 0.9150 | 0.9262 | 0.9107 | 0.7668 | **1e-2** | 1e-2 | 1e-2 |
| E1 | `quantum_vqc_unmixed_uniform` | 0.7937 | 0.8703 | 0.9088 | 0.9223 | 0.8841 | 0.7504 | **1e-2** | 1e-2 | 1e-2 |
| E2 | `quantum_vqc_nocnot_uniform` | 0.8764 | 0.8977 | 0.9045 | 0.8571 | 0.7336 | 0.6891 | **3e-3** | 3e-3 | 3e-3 |
| E2 | `quantum_vqc_unmixed_uniform` | 0.8353 | 0.8537 | 0.8595 | 0.7878 | 0.7381 | 0.6736 | **3e-3** | 3e-3 | 3e-3 |
| E5 | `quantum_vqc_nocnot_uniform` | 0.8597 | 0.8899 | 0.8786 | 0.7690 | 0.6442 | 0.6104 | **1e-3** | 1e-3 | 3e-3 |
| E5 | `quantum_vqc_unmixed_uniform` | 0.8439 | 0.8665 | 0.8728 | 0.7546 | 0.6421 | 0.5906 | **3e-3** | 1e-3 | 3e-3 |

- All ten are inside the grid: no edge extension, nothing added to Amendment 50's list.
- **In E6 and E5 some comparisons include a change of rate**, because every arm is used at its own selected rate, as the plan fixes. This is stated wherever these results are given:
  - E6, no CNOTs: 1e-3 from random angles, 3e-3 from near zero; the other two random-start circuits use 3e-3. So its random start - near-zero start, and its difference from either of the other two with random angles, include the change. A near tie: validation AUC 0.8528 at 1e-3 and 0.8502 at 3e-3.
  - E5, no CNOTs: 1e-3 from both starts; the other two random-start circuits use 3e-3. So its difference from either of them with random angles includes the change.
  - E5, changed readout: 3e-3 from random angles, 1e-3 from near zero. So its random start - near-zero start includes the change; its difference from the random-start VQC does not.
  - The share of the VQC's deficit that the readout explains, from random angles (`a60s`), uses the no-CNOT circuit, so its rows for E6 and E5 include the change too. Its rows for main, E1 and E2 do not, and are shown beside the average over the five.
- In the main setting, E1 and E2 all the circuits compared use one rate, whatever their start.
- Used by roles `R9AQ` and `R9EQ`.

**No head, frozen projection.** Selected rate, and validation AUC at 1e-1 / 3e-1 / 1.

| Setting | `pca` | `pca_scaled` | `pca_common` |
|---|---|---|---|
| main | **1** (0.8511 / 0.8566 / 0.8574) | **1** (0.8504 / 0.8556 / 0.8570) | **1** (0.8498 / 0.8533 / 0.8557) |
| E6 | **1** (0.7936 / 0.7972 / 0.7992) | **1** (0.8302 / 0.8322 / 0.8344) | **1** (0.8305 / 0.8312 / 0.8324) |
| E1 | **1** (0.8704 / 0.8711 / 0.8733) | **1** (0.8631 / 0.8680 / 0.8732) | **1** (0.8627 / 0.8670 / 0.8713) |
| E2 | **3e-1** (0.8431 / 0.8442 / 0.8431) | **1** (0.8657 / 0.8689 / 0.8712) | **3e-1** (0.8665 / 0.8701 / 0.8684) |
| E5 | **1** (0.8869 / 0.8917 / 0.8923) | **3e-1** (0.8989 / 0.9017 / 0.8999) | **3e-1** (0.8981 / 0.9021 / 0.8993) |

- **Edge extensions.** All 15 labels: two rounds (3e-1, then 1).
- **End of the grid.** 11 of the 15 selected 1, the last point the plan defines: all three projections in main, E6 and E1, `pca_scaled` in E2 and `pca` in E5. Each is used, reported as "at the end of the extended grid", and joins Amendment 50's list (one rate beyond, 3; validation only). From 3e-1 to 1 these gain 0.0006 to 0.0052 in validation AUC.
- **Amendment 50's list is now complete:** 27 labels, the 15 VQC labels of Amendment 44 B, the random start with `pca` (record of 25 December) and these 11. Every selection that `P50Q` and `P50C` wait for exists.
- Used by role `R5BC`.

No prediction, reading or test changes.
