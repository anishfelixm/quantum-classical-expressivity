# Project State

**Updated:** 2 January 2027. This is the handoff document.

## Now (2 January 2027): the last rates are recorded

- **Rates** of the random-start circuits (`S9A`, `S9E`) and of the no-head model on
  a frozen projection (`S5B`): recorded in the plan (2 January, 00:15 IST). `R9AQ`,
  `R9EQ` and `R5BC` run at the commit of that record. `P50Q` and `P50C` can start.
- **Done since 30 December:** `L46`, `U46`, `U47`, `K5L`, `T9AQ`, `T9EQ`, `T5BC`,
  `R9FQ`, `L9F`, `U9F`, `R9RQ`. `Z9F` (fresh seeds, confirmatory) can run.
- `Z46A`: main results of all five settings saved; its gain rebuild still needs E2
  and E5.

## Now (28 December 2026): Amendment 59, the circuits from the same start

- **Why:** only the VQC had a random start. In a simulation the near-zero start
  favours the no-CNOT and changed-readout circuits, and the random start the VQC.
- **Part A** (main): both circuits from random angles. `T9AQ`, `S9A`, `R9AQ`,
  `L9AT`/`U9AT`, `L9A`/`U9A`, `V9A`, `Z9A`.
- **Part B** (fresh seeds, confirmatory, four claims): `R9FQ`, `L9F`, `U9F`, `Z9F`.
- **Part C** (E5, one rate for both starts): `R9RQ`, `L9R`, `U9R`, `Z9R`.
- **Part D:** the random start joins the epoch check in every listed setting.
  `Z7T`, `C7BQ`, `C7BC`, `Z7B`, `P50Q`, `P50C`, `Z50`, `Z54` and every role 9
  need Amendment 60's code commit or a later one. `P50Q`/`P50C` also wait for
  `S9A` and `S9E`.
- **Amendment 60 (29 December), three limits of Amendment 59 tested:**
  (A) both random-start circuits in the other four settings, in any case (the
  0.01 rule is dropped): `T9EQ`, `S9E`, `R9EQ`, `L9ET`/`U9ET`, `L9E`/`U9E`,
  `V9E`, `Z9E`. (B) E1 on the fresh seeds, confirmatory, four claims: `R9GQ`,
  `R9GC`, `L9G`, `U9G`, `Z9G` (after `Z9F`). (C) the epoch check of the
  random-start circuits: `Z9T` (after `Z7T`), `C9BQ`, `C9BC`, `Z9B`.
- Namespaces: 84, 86 (tuning); 85, 87, 88, 89, 90 (runs).
- **Done since 26 December:** `Z7E` (exploratory), `Z5C`, `R44Q` (12,000), and the
  re-executions of `75_unmixed` and `83_start_ext`. Running: `L44`.

## Now (24 December 2026): Amendment 55 added after a full audit

- The study had never compared its heads with **no head** (`linear`); on 10 seeds
  no head scored above the VQC (from n = 10) and the matched head (every n).
  Exploratory until Amendment 55's fresh-seed test (`76_nohead_fresh`).
- At its near-zero start the VQC's outputs are products of its inputs;
  `quantum_vqc_unmixed` (same circuit, other readout) tests whether that
  explains its deficit.
- **Amendment 56:** the low-rank head (k = 2, also 24 parameters) joins T5AC, S5A,
  R5AC and R5FC: on 10 seeds it was level with the VQC at n = 5, so the VQC's
  lead may belong to one design of the control.
- **Amendment 57:** (A) the VQC from random starting angles, never tested before:
  T7AQ, T7PQ, then S, R, L, U, V and Z7A, Z7P; the other settings (7E roles) run
  only if Z7A says so. (B) The 100-epoch cap in every setting: Z7T, C7BQ, C7BC,
  Z7B. (C) Two no-head contrasts on saved runs: Z7C. (D) A table of every fixed
  setting and how it was checked. New datasets were considered and not run. The
  main-setting head differences come mostly from the two multi-class sets.
- **Amendment 58:** readings corrected so that an unclear result is never read as
  a finding; first rules printed beside. T5CQ's question is now B-P3 (Z5C, family
  a55s). No run changes. Every Z role and T5CQ need this commit or a later one.
- **Rates of Amendments 46, 47 and 49 A:** recorded in the plan (25 December).
  `R46Q`, `R47C` and `R49C` run at the commit of that record or a later one.
- **Runs, 25 December, 09:06 IST:** `72_unmixed_tune` complete (1,800, at
  `f83f94f`); `58_pca_retuned` at 6,000 (circuit parts 1/4 and 2/4 done).
- **Rates of the no-head model and the rank-2 head:** recorded in the plan (25
  December, 09:40 IST). `R5FC`, then `R5AC`, run at the commit of that record.
- **Rates of the changed readout and the random start:** recorded in the plan (25
  December, 11:07 IST). `R5CQ` and `R7AQ` run at the commit of that record.
- **Analysis roles, 25 December:** a Z role now builds only the unclipped views
  its family reads, and a checked view is kept on Drive (`stage3/views`) as its
  list of links. Time only: no number changes. Z roles use this commit or later.
- **Faster bootstrap, 26 December** (`scripts/fast_stats.py`): the test images are
  sorted once instead of in every draw. Same draws, same numbers to the last bit;
  every cell compares its first draws with the original code and stops if a bit
  differs. Results already in the cache stay valid.
- **Result, 26 December:** A-F1 to A-F4 supported, A-F5 holds (`Z5F`, fresh seeds,
  main setting): no head does better than the VQC and the matched head.
- **Random start, other settings (26 December, 19:55 IST):** Z7A met the plan's rule, so
  `83_start_ext` runs. Rates recorded in the plan (E6 3e-3, E1 1e-2, E2 3e-3, E5
  3e-3; in E5 the near-zero VQC uses 1e-3). `R7EQ` runs at the commit of that
  record or a later one.
- **Runs, 26 December, 19:55 IST:** `73_nohead` complete (8,000) and re-executed
  identically; `82_start_ext_tune` complete (1,440); `75_unmixed` at about 3,500
  of 4,000.
- **Prior work, 26 December:** Greene (October 2026) already explains the CNOT cost
  by products of inputs. Not ours to claim; recorded in the plan before Z5C.
- **Order (record of 24 December, 15:43):** T5AC, S5A, R5FC, L5F, U5F, Z5F; then
  T5CQ and T7AQ with their S, R, L, U, V and Z roles; then the rest.
- **Closing:** run everything planned, review all results once, test or state as
  open each unexpected item, then close.
- **To add to the paper's limits:** test images treated as independent (no patient
  identifiers in MedMNIST); seeds share training images (BreastMNIST n = 100);
  Adam and its schedule, batch size, encoding axis. The no-head and no-CNOT
  results are replications (Duong et al. 2026).
- Namespaces: 70-72 (tuning), 73-76 (runs), 77 (logistic regression); 78, 80, 82
  (tuning) and 79, 81, 83 (runs) for the random start. Amendment 50's probe (P50Q,
  P50C) waits for S5A, S5B, S5C, S7A and S7P as well.

## Now (20 December 2026): the batch of Amendments 43–49

- **All runs before this batch are done:** stage 3 (E6, E1, E2, E5), Amendment 39
  (PX, all five settings), Amendments 40 b–d, 41, 42. Results are in the project
  docs `RESULTS_*_2026-12-1[5-8]`; all exploratory.
- **Plan text** of Amendments 43–49, the record of 18 December (Amendment 41's
  direction) and the design-review record (F1, F3–F6) are appended to
  `docs/analysis_plan.md` and committed **alone, before any code**.
- **Namespaces of this batch:** 55_rate_n5 (A43), 56_pca_common (A45),
  57_pca_tune and 58_pca_retuned (A44 B), 59_vqc_gain_tune and 60_vqc_gain
  (A46), 61_sine_elem_tune and 62_sine_elem (A47), 63_bounded_tune and
  64_bounded (A49 A).
- **Commits:** plan `66c3e5b`; code `8d3c7af`; the four stage-3 checks (record of
  20 December 11:43: edge rule, selection without clipping, saturation, clinical
  metrics) in the next commit.
- **Notebook:** `scripts/b43_colab.ipynb`, roles T, S, R, L, U, V, Y, Z (the order
  is in its first cell). A tuning namespace is recorded by one commit: `57_pca_tune`
  by `8d3c7af`, so its role S44 runs with `EXPECTED_SHA` = `8d3c7af`.
- **Compute:** from 20 December, Colab allows only **2 sessions** at once. The
  batch is about 215 session-hours (basis: about 300 circuit and 1,900 classical
  runs per session-hour, measured on LQ E2 and stage 1, PathMNIST included), so
  about 4.5 days non-stop and 6–7 days in practice; about 55 compute units.
- **After the runs:** role A40e is rerun so the prediction ledger includes the
  new predictions.

## Now: Amendment 33 (exploratory), stage 1

- **Branch:** `feature/journal-expansion-V2`. `feature/journal-expansion` stays
  at `466f91f`, the state that matches the arXiv v1 manuscript.
- **Amendment 33** (`docs/analysis_plan.md`) was committed alone, before any
  code, at `8bb7a37` on 9 December 2026. It asks what explains the VQC head's
  gain (regularisation or the periodic feature map: R1–R5, E3, E4) and how
  general it is (E1, E2 at native 224 px; E5 optional).
- **Stage 1 code** (the 28-pixel parts): four new arms (`matched_bounded`,
  `matched_sine`, `quantum_vqc_frozen`, `quantum_vqc_nocnot`); weight decay,
  feature dropout and the frequency penalty as keyed options of `src/01`;
  `src/18_regularisation_selection.py`; training curves saved with
  `--train-history`; `tests/test_amendment33.py`; `scripts/a33_stage1_colab.ipynb`.
- **Gates passed (9 December, Colab AMD EPYC 7B12):** 113 tests; pilot on
  PathMNIST n = 100 / n = 5 for every new arm type (circuits about 200 / 30 s
  per run, classical heads about 14 / 8 s); the statistics gate (4 runs
  re-scored from stored predictions, difference 0). Stage 1 is estimated at
  about 25 session-hours, about 50 with re-execution.
- **Stage 1 runs done (10 December):** 2,800 tuning, 1,440 rate-tuning,
  1,920 regularised and 3,200 new-arm runs; all 9,360 re-executed IDENTICAL;
  clipping acted in 593 classical runs and none of the circuit runs, and every
  unclipped re-run passed the step-level check. Selections and the analysis
  details are recorded in the plan ("Record of 10 December 2026").
- **Stage 1 analysed (11 December):** defaults check (80 runs IDENTICAL),
  R2-R5, E3, E4 recorded and without clipping, R1, C1 and its sensitivity, C2,
  and the outcome table ("other": (i) yes, (ii) no, (iii) yes). Results in the
  project doc `RESULTS_A33_stage1_2026-12-11`; all exploratory.
- **Amendment 34** (R1 tolerance 1e-5) and **Amendment 35** (fresh-seed test of
  the sine head; sine and no-CNOT added to stage 3), both approved 11 December.
- **Next:** `scripts/a35_colab.ipynb` (Part A, namespace `44_fresh_seeds`,
  Drive `QML-backup-run/a35/`): roles T, F, then V and K, then LQ and LC, M, X.
  Then stage 3 (E1, E2 at 224 px, with the sine and no-CNOT heads).
- **Amendment 36** (DenseNet-121 at 28 px, E6; E5 and E6 with all seven heads),
  approved 11 December. **Amendment 37** (feature banks; saturation reported):
  approved 12 December, before any stage-3 run.
- **Stage 3, package 1 (12 December):** `scripts/s3_colab.ipynb` with
  `src/feature_bank.py`, `src/models/backbones.py`, `scripts/stage3_checks.py`.
  Order: T, B28 (banks at 28 px and the bank gate), B224, S; then per setting
  (E6, E1, E2, E5) TQ+TC, TS, RQ+RC, LQ+LC, M. Drive: `QML-backup-run/stage3/`.
  The analysis (package 2) comes before any stage-3 run finishes.
- **Stage 3, package 2 (12 December, before any stage-3 run):**
  `scripts/analyse_stage3.py` (the six contrasts and the predictions of each
  setting, recorded and without clipping) and `scripts/stage3_saturation.py`
  (learned-projection saturation, descriptive); notebook roles SAT and X.
- **Amendment 38** (approved 12 December): clinical metrics (sensitivity,
  specificity, balanced accuracy, macro F1, ECE, Brier) from the saved test
  predictions, and a cost table from the tuning runs' wall times; descriptive.
  `scripts/clinical_metrics.py`, `scripts/cost_table.py`; notebook role CL, and
  role X adds each setting's clinical metrics.
- **Amendment 39** (approved 13 December, before any run for it): the frozen
  PCA projection scaled to spread 1 (`--bottleneck pca_scaled`), namespace
  `53_pca_scaled`; main setting (ResNet-18, 28 px, from its bank; scaled and
  unscaled) and E6, E1, E2, E5 (scaled). Notebook roles PQ and PC (runs; PQ
  and PC for an E-setting after its TS), then PLQ and PLC (re-execution of all
  of 53), PM, PX (`scripts/analyse_amendment39.py`). Exploratory.
- **Stage-3 rates:** E6, E1 and E2 recorded in the plan. E6 runs and circuit re-execution done (LQ: 3,120
  IDENTICAL); E1 runs done, LQ E1 in progress; E2 and E5 tuned (E5 TS pending).
- **Amendment 39:** main, E6 and E1 runs done (6,400 of 9,600); E2 and E5 after their TS.
- **Amendment 41** (approved 15 December; exploratory; saved runs only): does input saturation go with the
  no-CNOT result? `scripts/analyse_amendment41.py`; roles A41s (main-setting saturation) and A41 (the analysis),
  any CPU, after E2's and E5's SAT. **Record of 16 December:** the gate bank is not bit-identical to the 10 October
  caches the original runs trained on (differences up to about 2e-3), so A41s now reads the 10 October cache; the
  first pass (gate bank) failed its integrity check and is kept apart, unused.
- **Amendment 42** (approved 16 December; exploratory): the original seeds' VQC and matched at n = 5 again, with
  the gate bank's features and nothing else changed (`54_feature_source`), to measure the feature source behind
  Amendment 40's A1. Roles A42r (runs, re-execution, defaults check; AMD EPYC 7B12) and A42 (analysis).
- **Amendment 40** (approved 13 December; exploratory; saved predictions only):
  `scripts/analyse_amendment40.py`, notebook roles A40a (seed sets), A40b (BloodMNIST), A40c1 (C1 at 224 px),
  A40c (duplicates), A40d (rates at n = 5), A40e (prediction ledger), any CPU. Details fixed in the Record of
  14 December 2026, which also corrects a namespace name in section A.
- **Namespaces:** `33_pilot` (never analysed), `40_reg_tuning`, `40_reg_quick`
  (never analysed), `41_reg_main`, `42_lr_new_arms`, `43_new_arms`; on Drive
  under `QML-backup-run/a33/`.
- **Run deadline:** 17 January 2027; AQT submission early February 2027.

The sections below describe the study as submitted, which is unchanged.

Read `docs/MASTER_RESEARCH_DOCUMENT.md` first. Then read:
- `docs/analysis_plan.md`: binding; the amendments, with records at the end;
- `docs/RESULTS.md`: every number, by tier;
- `docs/CLAIMS_LEDGER.md`: the status of every manuscript claim;
- `paper/`: the manuscript as submitted.

---

## Status

**Manuscript in revision** as *Tracing the Small-Data Gain of a Variational Quantum Head in Medical Image Classification*. The first
submission (21 November 2026) was declined at prescreening on 25 November,
without review and without comments (Record of 26 November 2026 in the plan).
The tag `submitted-2026-11-21` (commit `ca5e12d`) marks the code on
21 November; the manuscript source of that day is in `paper/`, added at
`e0aed52`.

**Data deposit published on 24 November 2026:** Zenodo,
DOI [10.5281/zenodo.24465986](https://doi.org/10.5281/zenodo.24465986)
(all versions: 10.5281/zenodo.24465985). It was made against commit `e0aed52`
(tag `zenodo-data-v1.0`).

**Nothing is running.** All experiments are finished and frozen. Any further
run needs a new amendment, written and committed before it runs.

## Final counts

| What | Count |
|---|---|
| Reported runs reproduced bit for bit on the device type that recorded them | 35,740 (GPU 20,220; CPU 15,520) |
| GPU runs in which clipping acted, re-run without clipping (Amendment 21) | 1,998 (plus 524 re-run though not required; see the Record of 24 November 2026 in the plan) |
| CPU runs in which clipping acted, re-run without clipping | 6 (full data, Amendment 27) + 2,480 (Amendments 30–32, all step-level identical up to the first clipped step; 805,769 steps) |
| Confirmatory tests | 23: 14 supported, 7 not, 1 opposite, 1 difference without prediction |
| Exploratory checks with predictions written before they ran | 19: 8 held, 8 failed, 3 held in part (paper, Table 17) |
| Amendments | 33 (1–32, plus 3a) |

## Next

1. **Revised manuscript** (writing chat; brief in the project,
   `claude/HANDOVER_tmlr_rewrite_2026-11-26.md`): a neutral preprint version
   for arXiv first, then one version per journal, submitted one journal at a
   time. Any new run needs a new amendment first. The revision includes:
   - put the DOI into Data and Code Availability;
   - cite arXiv:2611.10544 (Bhalgami *et al.*), read on 22 November 2026:
     related, not pre-empting;
   - report that Amendment 21's prediction P2 failed (59 circuit runs exceeded
     the clipping norm; no confirmatory verdict changed);
   - correct the processor sentence: the original full-data runs ran on the GPU
     server's CPU, whose model is not recorded; their Colab re-execution ran on
     AMD EPYC 7B12;
   - widen the statement on AI assistance.
2. **Reviews**, when they come: answer them from the records.
3. **After acceptance:** add the article DOI to `CITATION.cff`, `README.md` and
   the Zenodo record ("is supplement to"), and tag the accepted version.

## Where everything is

| What | Where |
|---|---|
| Code, docs, logs, small analysis outputs | GitHub, `feature/journal-expansion` (the default branch) |
| Manuscript source of 21 November 2026 | `paper/` |
| Run logs | `logs/` (see `logs/README.md`); GPU job logs in the Zenodo deposit |
| Analysis outputs of Amendments 26–32 | `results/analysis/` |
| Run records, predictions, step norms, weights, caches (GPU and CPU) | Zenodo, 10.5281/zenodo.24465986; also the backups of 10 and 21 October and Google Drive `QML-backup-run/` |
| Intel session (not analysed) | Zenodo, `notcounted_quarantined_intel_session.zip` |
| Notebooks for the Colab runs | `scripts/entangling_colab.ipynb`, `week_colab.ipynb`, `a30_colab.ipynb`, `a31_colab.ipynb`, `a32_colab.ipynb`, `cpu17_colab.ipynb`; the copies with saved outputs are in the Zenodo deposit (`support_logs.zip`, `notebooks_as_run/`) |

## Repository changes after the experiments

- **21 November 2026, clean-up** (no code path changed):
  - the earlier draft's files were removed; they remain in git history;
  - the old manuscript source was replaced by the submitted source;
  - the logs were moved into `logs/`, and the Colab logs and analysis outputs
    were added from Google Drive;
  - three one-time text-edit helpers and two working notes were removed.
- **24 November 2026, documentation only** (no code changed):
  - the DOI added to `README.md`, `CITATION.cff`, `paper/README.md`,
    `logs/README.md` and the claims ledger;
  - `README.md` rewritten as the front page of the paper;
  - `data/README.md` removed: it described the earlier draft, and the code
    caches MedMNIST in `artifacts/data_cache/`, not in `data/`;
  - a dated record added to the analysis plan (deposit, and a correction about
    the 524 extra unclipped runs).

## Operational rules that still apply

- If anything is ever re-run on CPU, use AMD EPYC 7B12 only. The notebooks
  stop at their device cell otherwise.
- Never `git pull` on a machine that is running a sweep.
- No analysis is changed after its result is seen.
- Never rewrite git history. Run records store the commit they ran on, and
  commit dates show that each amendment was written before its runs.
