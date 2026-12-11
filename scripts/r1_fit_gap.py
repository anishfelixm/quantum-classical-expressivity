"""
AMENDMENT 33, R1 - HOW TIGHTLY EACH HEAD FITS ITS TRAINING IMAGES. No training. Exploratory.

    python scripts/r1_fit_gap.py run --code-at <commit>            # once per commit of the R_ shards
    python scripts/r1_fit_gap.py summary          # statistics and predictions (CPU, minutes)
    python scripts/r1_fit_gap.py run --unclipped --code-at <commit> # once per commit of the R_/U_ shards used
    python scripts/r1_fit_gap.py summary --unclipped

Written on 10 December 2026, before any R1 number existed.

WHAT IT DOES
------------
For quantum_vqc, matched_param_fullrank and fourier_rff in 01_frozen_tuned (the
main study: 40 confirmatory seeds, 4 datasets, n = 5..100, d = 4), each run is
rebuilt from the weights its re-execution kept (R_01_frozen_tuned, Amendment
21: projection, head and classifier at the AUC-selected epoch) with the model
code of the commit that trained it (scripts/codeat.py, as Amendment 22 did),
and evaluated in evaluation mode on its cached features:

    train cross-entropy  unweighted mean over the run's n-shot training images
                         (the sets are balanced, so unweighted = class-weighted
                         up to the clip of the class weights; fixed in the plan)
    test cross-entropy   unweighted mean over the test split
    train AUC, test AUC  train.metrics._roc_auc, the study's own AUC
    test probabilities   for the integrity check and the seed variance

WITHOUT CLIPPING (Amendment 33, section 1: every analysis recorded and unclipped)
--unclipped uses, for every run whose R_ record shows a step above 20 (or a
non-finite step), its unclipped re-execution U_01_frozen_tuned (Amendment 21:
weights and predictions kept the same way), and the R_ run everywhere else -
the rule of analyse_replay.py and build_unclipped_view.py. Each rebuilt run is
checked against the predictions of the record it was rebuilt from.

INTEGRITY CHECK (Amendment 33, section 2; tolerance changed by Amendment 34)
---------------------------------------------------------------------------
Each rebuilt run must reproduce the test probabilities stored by its
re-execution (largest absolute difference). If any run does not, R1 STOPS:
`summary` refuses to compute anything and prints the mismatches.
Amendment 33 fixed the tolerance at 1e-6. On 11 December 2026, before any R1
statistic existed, 996 of 2,400 runs exceeded it (median 7.8e-7, largest
6.5e-6): the stored probabilities were computed on the GPU of the re-execution
and the rebuild runs on CPU, so float32 sums round differently. Amendment 34
sets 1e-5, the tolerance Amendment 22 used for the same check. A wrong weight
file or a wrong model gives differences many orders larger.
The status of each run is judged in `summary` from its stored difference, so
the tolerance applies without rebuilding anything.

MEASURES AND STATISTICS (section 2; the details below fixed 10 December, before any number)
------------------------------------------------------------------------------------------
Per run:  loss gap = test CE - train CE  (primary);  train CE;  AUC gap = train AUC - test AUC.
Contrasts per n:  VQC - matched,  VQC - sine-cosine  (paired on dataset and seed).
  Losses and AUC gap: seed-level paired bootstrap, B = 2000. In each (dataset, n)
    cell the 40 per-seed differences are resampled with replacement; the cell
    means are pooled with equal weight over the four datasets. Percentile 95%
    interval; +1-corrected two-sided p (13_family_table.ci_p); BH within each
    analysis over its five n (m = 5). The generator is seeded from the analysis
    name and n (crc32), so the draws are fixed.
  AUC-gap rule: if train AUC is 1.0 in >= 90% of a cell's runs (either arm),
    the AUC gap is not interpreted for that cell; a pooled row with any such
    cell is printed but marked NOT INTERPRETED.
  Seed variance: for each test image, the sample variance (ddof = 1) over the 40
    seeds of the predicted probability of its true class; averaged over images.
    Difference VQC - partner per cell, bootstrap over test images (B = 2000),
    pooled with equal weight over datasets. Computed from the stored test
    probabilities of 01_frozen_tuned (the reported runs).

PREDICTIONS
    R1-P1  at n = 5, loss gap VQC - matched has its interval below zero, and the
           difference shrinks as n grows: |estimate at n = 100| < |estimate at n = 5|.
    R1-P2  at n = 5, seed variance VQC - matched has its interval below zero.
    R1-P3  at n = 5, train CE VQC - matched has its interval above zero.
    R1-P4  (descriptive) at n = 5, loss gap VQC - sine-cosine has a negative point
           estimate (the 324-parameter model has the larger gap).
"""
import argparse
import json
import os
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import codeat                                          # noqa: E402

NS_REC, NS_PRED, NS_UNC = "R_01_frozen_tuned", "01_frozen_tuned", "U_01_frozen_tuned"
ARMS = ("quantum_vqc", "matched_param_fullrank", "fourier_rff")
TOL = 1e-5            # Amendment 34 (11 December 2026); 1e-6 in Amendment 33
B = 2000
REGIMES = (5, 10, 20, 50, 100)
DATASETS = ("breastmnist", "pneumoniamnist", "bloodmnist", "pathmnist")
ART = os.environ.get("QML_ARTIFACT_ROOT", os.path.join(codeat.REPO, "artifacts"))
# Where R1 writes its per-run file and summary. The notebook points this at Drive, so a lost session
# loses nothing that has been saved (every 50 runs).
OUT_DIR = os.environ.get("A33_RESULTS_DIR", ART)
FILES = {False: (os.path.join(OUT_DIR, "amendment33_r1_runs.json"), os.path.join(OUT_DIR, "amendment33_r1.json")),
         True: (os.path.join(OUT_DIR, "amendment33_r1_runs_unclipped.json"),
                os.path.join(OUT_DIR, "amendment33_r1_unclipped.json"))}


def clipped(rec):
    rr = rec.get("recorded") or {}
    return (rr.get("above_threshold") or 0) > 0 or (rr.get("nonfinite") or 0) > 0


# ------------------------------------------------------------------ run (torch)
def run(sha, unclipped=False):
    PER_RUN = FILES[unclipped][0]
    codeat.setup(sha)
    import numpy as np
    import torch
    import config
    import shards
    from data.medmnist_loader import num_classes_of
    from models.registry import build_arm
    from train.metrics import _roc_auc
    import inspect
    m01 = codeat.load_by_path("01_frozen_backbone_ablation",
                              os.path.join(os.path.dirname(config.__file__), "01_frozen_backbone_ablation.py"))
    done = {}
    if os.path.exists(PER_RUN):
        with open(PER_RUN, encoding="utf-8") as f:
            done = json.load(f)
    rows = [r for r in shards.load_all(NS_REC)
            if r["keys"]["arm"] in ARMS and int(r["keys"]["dim"]) == 4
            and str(r["keys"]["regime"]) in {str(n) for n in REGIMES}]
    for r in rows:
        r["_ns"] = NS_REC
    if unclipped:
        unc = {json.dumps(r["keys"], sort_keys=True): r for r in shards.load_all(NS_UNC)}
        view = []
        for r in rows:
            if clipped(r):
                u = unc.get(json.dumps(r["keys"], sort_keys=True))
                if u is None:
                    raise SystemExit(f"clipping acted in {r['keys']} but {NS_UNC} has no run for it")
                u["_ns"] = NS_UNC
                view.append(u)
            else:
                view.append(r)
        rows = view
    rows = [r for r in rows if str(r.get("git_sha", "")).startswith(sha[:8])]
    if unclipped and os.path.exists(FILES[False][0]):
        # A run without clipping events IS its unclipped run: its recorded R1 entry is reused.
        with open(FILES[False][0], encoding="utf-8") as f:
            rec_done = json.load(f)
        for r in rows:
            name = shards.shard_name(NS_REC, **r["keys"])
            if r["_ns"] == NS_REC and name in rec_done and name not in done:
                done[name] = dict(rec_done[name], source=NS_REC)
    accepted = inspect.signature(build_arm).parameters
    dev = config.DEVICE
    print(f"R1{' WITHOUT CLIPPING' if unclipped else ''} | {NS_REC} @ {sha[:8]} | {len(rows)} runs "
          f"({sum(r['_ns'] == NS_UNC for r in rows)} from {NS_UNC}) | {len(done)} already done | {dev}", flush=True)

    def ce(logits, y):
        return float(torch.nn.functional.cross_entropy(logits, y).item())

    for i, r in enumerate(rows, 1):
        k = r["keys"]
        name = shards.shard_name(NS_REC, **k)
        src_ns = r["_ns"]
        if name in done:
            continue
        entry = {"arm": k["arm"], "dataset": k["dataset"], "regime": str(k["regime"]), "seed": int(k["seed"]),
                 "source": src_ns}
        rec = r.get("recorded", {})
        wfile = os.path.join(config.ARTIFACT_ROOT, rec.get("weights_file", ""))
        if not rec.get("weights_file") or not os.path.exists(wfile):
            entry["status"] = "no weights file"
            done[name] = entry
            continue
        seed = int(k["seed"])
        C = num_classes_of(k["dataset"])
        config.set_determinism(seed)
        c = r.get("config", {})
        args = dict(n_layers=c.get("n_layers"), seed=seed, build_backbone=False,
                    use_tanh=c.get("use_tanh"), angle_scale=c.get("angle_scale"),
                    bottleneck_policy=c.get("bottleneck_policy"), head_rank=c.get("head_rank"))
        args = {a: v for a, v in args.items() if a in accepted and v is not None}
        model = build_arm(k["arm"], d=4, num_classes=C, **args).to(dev).eval()
        sd = torch.load(wfile, map_location=dev, weights_only=True)
        msd = model.state_dict()
        trainable = [n for n, p in model.named_parameters() if p.requires_grad]
        unexpected = [n for n in sd if n not in msd]
        missing = [n for n in trainable if n not in sd]
        if unexpected or missing:
            entry.update(status="weights do not match the model", unexpected=unexpected, missing=missing)
            done[name] = entry
            continue
        model.load_state_dict(sd, strict=False)
        loaders, _ = m01.get_cached_features(k["dataset"], str(k["regime"]), seed)
        with torch.no_grad():
            out = {}
            for split in ("train", "test"):
                ld = loaders[split]
                logits = model.forward_from_features(ld.feats)
                y = ld.labels.long()
                P = torch.softmax(logits, dim=1).double().cpu().numpy()
                yy = y.cpu().numpy()
                out[split] = {"ce": ce(logits, y), "auc": float(_roc_auc(yy, P, C)), "P": P, "y": yy}
        stored, labels = shards.load_predictions(src_ns, **k)
        if stored is None or stored.shape != out["test"]["P"].shape:
            entry["status"] = "no comparable stored predictions"
            done[name] = entry
            continue
        if not np.array_equal(np.asarray(labels).ravel(), out["test"]["y"]):
            entry["status"] = "test labels differ from the stored ones"
            done[name] = entry
            continue
        diff = float(np.abs(stored - out["test"]["P"]).max())
        entry.update(integrity_max_abs_prob_diff=diff,
                     status="ok" if diff <= TOL else f"integrity check failed ({diff:.2e} > {TOL:.0e})",
                     train_ce=out["train"]["ce"], test_ce=out["test"]["ce"],
                     train_auc=out["train"]["auc"], test_auc=out["test"]["auc"],
                     n_train=int(len(out["train"]["y"])))
        done[name] = entry
        if i % 50 == 0 or i == len(rows):
            _save(done, PER_RUN)
            print(f"  [{i}/{len(rows)}] {k['arm']} {k['dataset']} n={k['regime']} s={seed} "
                  f"integrity {diff:.1e}", flush=True)
        del model
    _save(done, PER_RUN)
    import collections
    st = collections.Counter(e["status"] if e["status"] == "ok" else e["status"].split(" (")[0]
                             for e in done.values())
    print(f"done: {dict(st)}")


def _save(done, PER_RUN):
    os.makedirs(os.path.dirname(PER_RUN), exist_ok=True)
    with open(PER_RUN + ".tmp", "w", encoding="utf-8") as f:
        json.dump(done, f)
    os.replace(PER_RUN + ".tmp", PER_RUN)


# ------------------------------------------------------------------ summary (numpy)
def _rng(name, n):
    return __import__("numpy").random.default_rng(20261209 + zlib.crc32(f"{name}|{n}".encode()))


def _ci_p(est, reps):
    import numpy as np
    r = reps[np.isfinite(reps)]
    lo, hi = np.percentile(r, [2.5, 97.5])
    k_le, k_ge = int((r <= 0).sum()), int((r >= 0).sum())
    p = min(1.0, 2 * min(k_le + 1, k_ge + 1) / (r.size + 1))
    return {"estimate": float(est), "ci_lo": float(lo), "ci_hi": float(hi), "p": float(p)}


def _bh(p):
    import numpy as np
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    adj = p[order] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out


def seed_paired(name, runs, measure, a, b):
    """Per n: seed-level paired bootstrap of mean(a - b) per cell, equal weight over datasets."""
    import numpy as np
    rows = []
    for n in REGIMES:
        rng = _rng(name, n)
        obs, reps = [], []
        for ds in DATASETS:
            A = {s: e[measure] for (arm, d, rg, s), e in runs.items() if arm == a and d == ds and rg == str(n)}
            Bm = {s: e[measure] for (arm, d, rg, s), e in runs.items() if arm == b and d == ds and rg == str(n)}
            seeds = sorted(set(A) & set(Bm))
            if len(seeds) != 40 or len(A) != 40 or len(Bm) != 40:
                raise SystemExit(f"{name}: {ds} n={n} has {len(seeds)} paired seeds, need 40")
            d = np.array([A[s] - Bm[s] for s in seeds], float)
            obs.append(d.mean())
            reps.append(d[rng.integers(0, len(d), (B, len(d)))].mean(1))
        rows.append((n, _ci_p(np.mean(obs), np.mean(np.stack(reps), 0))))
    return _finish(name, rows)


def _finish(name, rows):
    adj = _bh([r["p"] for _, r in rows])
    out = []
    for (n, r), a in zip(rows, adj):
        out.append({"analysis": name, "n": n, **r, "p_adj_within": float(a)})
    return out


_CACHE = {}


def seed_variance(name, a, b, use_unc=frozenset()):
    """Per n: mean over test images of var_seeds(p_true; a) - var_seeds(p_true; b); bootstrap over images.
    use_unc: (arm, dataset, regime, seed) whose predictions come from U_01_frozen_tuned (--unclipped)."""
    import numpy as np
    codeat.setup(None)
    import config  # noqa: F401
    import shards
    if NS_PRED not in _CACHE:
        _CACHE[NS_PRED] = shards.load_all(NS_PRED)
    rows = []
    for n in REGIMES:
        rng = _rng(name, n)
        obs, reps = [], []
        for ds in DATASETS:
            v = {}
            for arm in (a, b):
                recs = [r for r in _CACHE[NS_PRED]
                        if r["keys"]["arm"] == arm and r["keys"]["dataset"] == ds
                        and str(r["keys"]["regime"]) == str(n) and int(r["keys"]["dim"]) == 4]
                if len(recs) != 40:
                    raise SystemExit(f"{name}: {arm} {ds} n={n} has {len(recs)} runs, need 40")
                pt, y0 = [], None
                for r in sorted(recs, key=lambda r: int(r["keys"]["seed"])):
                    kk = r["keys"]
                    ns = NS_UNC if (kk["arm"], kk["dataset"], str(kk["regime"]), int(kk["seed"])) in use_unc \
                        else NS_PRED
                    P, y = shards.load_predictions(ns, **kk)
                    y = np.asarray(y).ravel().astype(int)
                    if y0 is not None and not np.array_equal(y, y0):
                        raise SystemExit(f"{name}: labels differ across seeds")
                    y0 = y
                    pt.append(P[np.arange(len(y)), y])
                v[arm] = np.var(np.stack(pt), axis=0, ddof=1)
            d = v[a] - v[b]
            obs.append(d.mean())
            N = len(d)
            reps.append(np.array([d[rng.integers(0, N, N)].mean() for _ in range(B)]))
        rows.append((n, _ci_p(np.mean(obs), np.mean(np.stack(reps), 0))))
    return _finish(name, rows)


def auc_saturation(runs, arms, threshold=0.9):
    """Cells where train AUC is 1.0 in >= 90% of runs, for any of the given arms."""
    flagged = set()
    for n in REGIMES:
        for ds in DATASETS:
            for arm in arms:
                v = [e["train_auc"] for (a, d, rg, s), e in runs.items() if a == arm and d == ds and rg == str(n)]
                if v and sum(x == 1.0 for x in v) / len(v) >= threshold:
                    flagged.add((ds, n))
    return flagged


def summary(unclipped=False):
    import numpy as np
    PER_RUN, SUMMARY = FILES[unclipped]
    print("R1 WITHOUT CLIPPING (U_ runs where clipping acted)" if unclipped else "R1 (recorded runs)")
    with open(PER_RUN, encoding="utf-8") as f:
        per = json.load(f)
    for e in per.values():               # judged here, so the tolerance is the current one
        d = e.get("integrity_max_abs_prob_diff")
        if d is not None and (e["status"] == "ok" or e["status"].startswith("integrity check failed")):
            e["status"] = "ok" if d <= TOL else f"integrity check failed ({d:.2e} > {TOL:.0e})"
    bad = {k: e for k, e in per.items() if e.get("status") != "ok"}
    print(f"R1: {len(per)} runs rebuilt; {len(per) - len(bad)} pass the integrity check (|diff| <= {TOL:.0e})")
    if bad:
        worst = sorted((e.get("integrity_max_abs_prob_diff", float("inf")), k) for k, e in bad.items())[-5:]
        print("R1 STOPS (Amendment 33, section 2): these runs do not reproduce their stored probabilities:")
        for d, k in worst:
            print(f"   {d:.2e}  {k}  {bad[k]['status']}")
        diffs = np.array([e.get("integrity_max_abs_prob_diff", np.nan) for e in per.values()], float)
        print(f"   integrity |diff| over all runs: median {np.nanmedian(diffs):.2e}, max {np.nanmax(diffs):.2e}, "
              f"runs above {TOL:.0e}: {len(bad)}")
        sys.exit(1)
    expected = len(ARMS) * len(DATASETS) * len(REGIMES) * 40
    if len(per) != expected:
        sys.exit(f"R1: {len(per)} runs, expected {expected}")
    runs = {}
    for e in per.values():
        e = dict(e, loss_gap=e["test_ce"] - e["train_ce"], auc_gap=e["train_auc"] - e["test_auc"])
        runs[(e["arm"], e["dataset"], e["regime"], e["seed"])] = e

    V, M, F = ARMS
    res = []
    res += seed_paired("loss_gap_vqc_vs_matched", runs, "loss_gap", V, M)
    res += seed_paired("loss_gap_vqc_vs_fourier", runs, "loss_gap", V, F)
    res += seed_paired("train_ce_vqc_vs_matched", runs, "train_ce", V, M)
    res += seed_paired("train_ce_vqc_vs_fourier", runs, "train_ce", V, F)
    res += seed_paired("auc_gap_vqc_vs_matched", runs, "auc_gap", V, M)
    res += seed_paired("auc_gap_vqc_vs_fourier", runs, "auc_gap", V, F)
    use_unc = frozenset((e["arm"], e["dataset"], e["regime"], e["seed"]) for e in per.values()
                        if e.get("source") == NS_UNC)
    res += seed_variance("seed_var_vqc_vs_matched", V, M, use_unc)
    res += seed_variance("seed_var_vqc_vs_fourier", V, F, use_unc)

    sat = {"matched": auc_saturation(runs, (V, M)), "fourier": auc_saturation(runs, (V, F))}
    print("\nR1 (exploratory). Per n: estimate [95% CI] p_adj (BH within each analysis, m = 5)")
    for name in dict.fromkeys(r["analysis"] for r in res):
        print(f"--- {name}")
        for r in (x for x in res if x["analysis"] == name):
            note = ""
            if name.startswith("auc_gap"):
                cells = sat["matched" if name.endswith("matched") else "fourier"]
                flagged = sorted(ds for ds, n in cells if n == r["n"])
                if flagged:
                    note = f"  NOT INTERPRETED (train AUC = 1.0 in >= 90% of runs: {', '.join(flagged)})"
                    r["not_interpreted"] = flagged
            print(f"    n={r['n']:<4d} {r['estimate']:+.5f} [{r['ci_lo']:+.5f},{r['ci_hi']:+.5f}] "
                  f"p_adj {r['p_adj_within']:.4f}{note}")
    print("\nMeans per arm (descriptive):")
    for arm in ARMS:
        line = []
        for n in REGIMES:
            v = [e for (a, d, rg, s), e in runs.items() if a == arm and rg == str(n)]
            line.append(f"n={n}: train {np.mean([e['train_ce'] for e in v]):.3f} "
                        f"gap {np.mean([e['loss_gap'] for e in v]):+.3f}")
        print(f"  {arm:24s} " + " | ".join(line))

    get = {(r["analysis"], r["n"]): r for r in res}
    g5, g100 = get[("loss_gap_vqc_vs_matched", 5)], get[("loss_gap_vqc_vs_matched", 100)]
    pred = {
        "R1_P1": {"n5": g5, "n100": g100,
                  "holds": bool(g5["ci_hi"] < 0 and abs(g100["estimate"]) < abs(g5["estimate"]))},
        "R1_P2": {"n5": get[("seed_var_vqc_vs_matched", 5)],
                  "holds": bool(get[("seed_var_vqc_vs_matched", 5)]["ci_hi"] < 0)},
        "R1_P3": {"n5": get[("train_ce_vqc_vs_matched", 5)],
                  "holds": bool(get[("train_ce_vqc_vs_matched", 5)]["ci_lo"] > 0)},
        "R1_P4": {"n5": get[("loss_gap_vqc_vs_fourier", 5)],
                  "holds": bool(get[("loss_gap_vqc_vs_fourier", 5)]["estimate"] < 0)},
    }
    print("\nPREDICTIONS (Amendment 33, section 2)")
    print(f"R1-P1  loss gap VQC - matched: n=5 interval below zero and |n=100| < |n=5| -> "
          f"{'HOLDS' if pred['R1_P1']['holds'] else 'FAILS'}")
    print(f"R1-P2  seed variance VQC - matched at n=5, interval below zero -> "
          f"{'HOLDS' if pred['R1_P2']['holds'] else 'FAILS'}")
    print(f"R1-P3  train CE VQC - matched at n=5, interval above zero -> "
          f"{'HOLDS' if pred['R1_P3']['holds'] else 'FAILS'}")
    print(f"R1-P4  (descriptive) loss gap VQC - sine-cosine at n=5 negative -> "
          f"{'HOLDS' if pred['R1_P4']['holds'] else 'FAILS'}")
    with open(SUMMARY, "w") as f:
        json.dump({"rows": res, "predictions": pred, "tolerance": TOL, "B": B,
                   "auc_saturated_cells": {k: sorted(map(list, v)) for k, v in sat.items()}}, f, indent=1)
    print(f"\nWritten: {SUMMARY}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "summary"])
    ap.add_argument("--code-at", default=None, help="a commit recorded in the R_ (or U_) shards")
    ap.add_argument("--unclipped", action="store_true")
    args = ap.parse_args()
    if args.stage == "run":
        if not args.code_at:
            ap.error("run needs --code-at <commit>")
        run(args.code_at, args.unclipped)
    else:
        summary(args.unclipped)


if __name__ == "__main__":
    main()
