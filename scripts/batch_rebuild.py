"""
AMENDMENTS 46 (part 2), 47 (part 1), 48 AND 49 A: ANALYSES THAT READ TRAINED WEIGHTS. Exploratory. No training.

    python scripts/batch_rebuild.py --mode closed-form --setting E5 --selection-dir <...> --out-dir <...> [--part 1/2]
    python scripts/batch_rebuild.py --mode fit-gap     --setting main --cache-dir /content/fc_extract/... ...
    python scripts/batch_rebuild.py --mode gain        --setting E6 ...
    python scripts/batch_rebuild.py --summary --selection-dir <...> --out-dir <...>      (every mode, every setting)

Written on 20 December 2026, after the plan text of Amendments 43-49 and the design-review record (F1, F3-F6)
were committed, BEFORE any of these numbers existed.

THE REBUILD (as stage3_saturation.py and Amendment 33 R1)
--------------------------------------------------------
Each run is rebuilt from the weights its re-execution kept (C_<namespace>: projection, head and classifier at
the AUC-selected epoch), with the model arguments of its record, and evaluated in evaluation mode on the
features it trained on:
    main (learned projection): the 10 October cache, read-only (--cache-dir; a missing file is listed, never
          built) - 31 (VQC), 32 (matched), 43 (sine, no-CNOT, bounded matched);
    every other run: the setting's feature bank (the frozen PCA's pool fitted as in 01).
INTEGRITY: each rebuilt run must reproduce the test probabilities stored by its re-execution to 1e-5
(Amendment 34's tolerance). A run that does not, or whose weight file is missing, is listed, and the summary
REFUSES to compute anything for that mode (record of 18 December 2026, F3).

MODES
-----
closed-form  (Amendment 47, part 1) every no-CNOT run at n = 5 and n = 100: the head's outputs on the run's
             test latents against the closed form a_i sin x_i + b_i cos x_i of models.heads.nocnot_coefficients.
             P47-1: the largest absolute difference <= 1e-6 in every run. A failure means a bug; everything of
             Amendment 47 stops.
fit-gap      (Amendment 48, with the record's F1; Amendment 49 A) matched, VQC, sine and bounded matched at
             n = 5 and n = 100: train and test cross-entropy (unweighted means; the n-shot sets are balanced)
             and train and test AUC. Loss gap = test CE - train CE (primary). The AUC gap (train - test) is not
             interpreted in a cell where train AUC = 1.0 in >= 90% of runs (R1's rule).
gain         (Amendment 46, part 2) the matched head's input gain, the mean column norm of head.fc.weight, in
             every matched frozen-PCA run at n = 5, scaled (53) and unscaled (main 53; an E-setting its own
             namespace). Weights only.

headmap      (Amendment 55, part C) VQC, no-CNOT, matched, sine and the unmixed readout, learned projection, at
             n = 5 and n = 100: on the run's test latents, the inputs stuck at the bound, how much of each other
             input a linear map recovers from the head's outputs, and a circuit's mean absolute angle.

PREDICTIONS (the plan's; their signs are asserted in tests/test_batch43_49_analysis.py)
    P47-1   max |circuit - closed form| <= 1e-6, every run.
    P48-1a  main, E6, E1, n = 5: matched's loss gap on BloodMNIST - on each other dataset > 0 (each interval
            above 0; seeds resampled independently per dataset, B = 2000).
    P48-1b  same settings, BloodMNIST, n = 5: gap(matched) - gap(VQC) > 0 and gap(matched) - gap(sine) > 0
            (paired by seed; intervals above 0).
    P48-1c  over the 20 setting x dataset cells at n = 5: Spearman(VQC - matched test AUC,
            gap(matched) - gap(VQC)) > 0 (seeds resampled within each cell; interval above 0).
    P48-2   (descriptive) matched's test AUC at n = 5 is lowest on BloodMNIST in main, E6 and E1.
    A49 A   per setting, BloodMNIST, n = 5: the bounded matched head's gap against the VQC's and matched's
            decides between "confidence" and "less overfitting" (the plan's table).
    H-P1    per setting, n = 5: mean log(gain_scaled / gain_unscaled) over 160 runs (seed clusters resampled,
            B = 2000) below 0 where scaling enlarged the inputs (main, E1), above 0 where it shrank them
            (E6, E2, E5).
"""
import argparse
import importlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
ab = importlib.import_module("analyse_batch")
VQC, MATCHED, SINE, NOCNOT, BOUNDED = ab.VQC, ab.MATCHED, ab.SINE, ab.NOCNOT, ab.BOUNDED
TOL = 1e-5                      # Amendment 34
CF_TOL = 1e-6                   # P47-1
AUC_ONE_SHARE = 0.9             # R1's rule for the AUC gap
B = 2000
FIT_ARMS = (MATCHED, VQC, SINE, BOUNDED)
BLOOD = "bloodmnist"
P48_SETTINGS = ("main", "E6", "E1")
HEADMAP_ARMS = (VQC, NOCNOT, MATCHED, SINE, ab.UNMIXED)                  # Amendment 55 C
STUCK = 0.95                    # E8's definition: |angle| > 0.95 of the bound for at least half the test images
GOOD_PAIRS = {(1, 3), (1, 4), (2, 4), (3, 4)}      # stuck pairs that leave both other inputs readable at zero angles
SMALL_ANGLE = 0.5               # C-P2, rad


def head_map(z, r, bound):
    """z [N, 4] the head's inputs, r [N, 4] its outputs, on the test images. Stuck inputs (counted from 1); the
    linear R^2 of each other input from the outputs (least squares with an intercept) and their mean, None when
    every input is stuck."""
    z, r = np.asarray(z, np.float64), np.asarray(r, np.float64)
    stuck = [j + 1 for j in range(z.shape[1]) if np.mean(np.abs(z[:, j]) > STUCK * bound) >= 0.5]
    X = np.c_[r, np.ones(len(r))]
    fit = X @ np.linalg.lstsq(X, z, rcond=None)[0]
    tot = ((z - z.mean(0)) ** 2).sum(0)
    r2 = {j + 1: float(1 - ((z[:, j] - fit[:, j]) ** 2).sum() / tot[j]) for j in range(z.shape[1])
          if j + 1 not in stuck and tot[j] > 0}
    return {"stuck": stuck, "r2": r2, "readable": float(np.mean(list(r2.values()))) if r2 else None}



# ------------------------------------------------------------------ which runs
def sources(mode, name, rates):
    """[(arm tag, namespace of the re-execution, predicate, regimes)]."""
    S = ab.setting(name)
    out = []
    if mode == "headmap":
        for arm in HEADMAP_ARMS:
            ns, pred = ab.a55_learned(name, arm, rates, False)
            out.append((arm, ns, pred, (5, 100)))
    elif mode == "closed-form":
        if name == "main":
            ns, pred = ab.main_legacy(NOCNOT, rates.lr42())
        else:
            ns, pred = S["runs"], ab.want(NOCNOT, rates.learned(name, NOCNOT), S)
        out.append((NOCNOT, ns, pred, (5, 100)))
    elif mode == "fit-gap":
        for arm in FIT_ARMS:
            if name == "main":
                ns, pred = ab.main_legacy(arm, rates.lr42())
            elif arm == BOUNDED:
                ns, pred = ab.NS["a49"], ab.want(BOUNDED, rates.batch(ab.NS["a49t"], name, BOUNDED), S)
            else:
                ns, pred = S["runs"], ab.want(arm, rates.learned(name, arm), S)
            out.append((arm, ns, pred, (5, 100)))
    elif mode == "gain":
        # Record of 23 December 2026: the matched head at its tuned rate (58_pca_retuned, S44's selection) is the
        # primary H-P1; Amendment 39's runs (untuned rates; at 1e-3 a hundred steps barely move fc.weight from its
        # initialisation) are reported beside under the tags *_old.
        for tag, bn in (("scaled", "pca_scaled"), ("unscaled", "pca")):
            ns, pred = ab.tuned_side(name, MATCHED, bn, rates, False)
            out.append((tag, ns, pred, (5,)))
        out.append(("scaled_old", ab.NS53, ab.want(MATCHED, rates.pca(name, MATCHED), S, bn="pca_scaled"), (5,)))
        if name == "main":
            out.append(("unscaled_old", ab.NS53, ab.want(MATCHED, ab.MAIN_RATE, S, bn="pca"), (5,)))
        else:
            out.append(("unscaled_old", S["runs"], ab.want(MATCHED, rates.pca(name, MATCHED), S, bn="pca"), (5,)))
    return out


def out_path(out_dir, mode, name, part=None):
    return os.path.join(out_dir, f"batch_{mode}_{name}" + (f".part{part}" if part else "") + ".json")


def _save(done, path):
    with open(path + ".tmp", "w") as f:
        json.dump(done, f)
    os.replace(path + ".tmp", path)


# ------------------------------------------------------------------ the rebuild
def rebuild_all(mode, name, rates, out_dir, part, cache_dir):
    import torch
    import inspect
    import config
    import shards
    from data.medmnist_loader import num_classes_of
    from models.registry import build_arm
    from models.heads import nocnot_coefficients
    from train.metrics import _roc_auc
    m01 = importlib.import_module("01_frozen_backbone_ablation")
    i, K = (int(x) for x in part.split("/"))
    todo = []
    for tag, ns, pred, regimes in sources(mode, name, rates):
        for n in regimes:
            for ds, recs in sorted(ab.pick(_Ctx(), "C_" + ns, pred, n).items()):
                for s, r in sorted(recs.items()):
                    todo.append((tag, ns, r))
    todo = todo[i - 1::K]
    path = out_path(out_dir, mode, name, f"{i}of{K}")
    done = json.load(open(path)) if os.path.exists(path) else {}
    accepted = inspect.signature(build_arm).parameters
    dev = config.DEVICE
    print(f"{mode.upper()} {name} part {part}: {len(todo)} runs, {len(done)} done", flush=True)
    t0 = time.time()
    for j, (tag, ns, r) in enumerate(todo, 1):
        k = r["keys"]
        key = shards.shard_name(ns, **k)
        if key in done:
            continue
        e = {"tag": tag, "arm": k["arm"], "dataset": k["dataset"], "regime": str(k["regime"]), "seed": int(k["seed"]),
             "namespace": ns}
        rr = r.get("recorded") or {}
        wfile = os.path.join(config.ARTIFACT_ROOT, rr.get("weights_file", ""))
        if not rr.get("weights_file") or not os.path.exists(wfile):
            done[key] = dict(e, status="no weights file")
            continue
        sd = torch.load(wfile, map_location=dev, weights_only=True)
        if mode == "gain":
            W = sd.get("head.fc.weight")
            if W is None:
                done[key] = dict(e, status="no head.fc.weight in the weights")
                continue
            done[key] = dict(e, status="ok", gain=float(W.double().norm(dim=0).mean()))
            continue
        seed, C, c = int(k["seed"]), num_classes_of(k["dataset"]), r.get("config", {})
        bb = str(k["bb"]) if "bb" in k else None
        img = int(k["img"]) if "img" in k else None
        config.set_determinism(seed)
        args = dict(n_layers=c.get("n_layers"), seed=seed, build_backbone=False, use_tanh=c.get("use_tanh"),
                    angle_scale=c.get("angle_scale"), bottleneck_policy=c.get("bottleneck_policy"),
                    head_rank=c.get("head_rank"))
        args = {a: v for a, v in args.items() if a in accepted and v is not None}
        if bb is not None:
            args["feature_dim"] = config.FEATURE_DIMS[bb]
        model = build_arm(k["arm"], d=4, num_classes=C, **args).to(dev)
        if c.get("bottleneck_policy") in ("pca", "pca_scaled", "pca_common"):
            model.fit_bottleneck(m01.get_pool_features(k["dataset"], backbone=bb, imgsize=img))
        missing = [nm for nm, p in model.named_parameters() if p.requires_grad and nm not in sd]
        unexpected = [nm for nm in sd if nm not in model.state_dict()]
        if missing or unexpected:
            done[key] = dict(e, status="weights do not match the model", missing=missing, unexpected=unexpected)
            continue
        model.load_state_dict(sd, strict=False)
        model.eval()
        if bb is None and img is None:            # main, learned projection: the 10 October cache, read-only
            f = os.path.join(cache_dir or "", f"{k['dataset']}__r{k['regime']}__s{seed}.pt")
            if not cache_dir or not os.path.exists(f):
                done[key] = dict(e, status="no cache file")
                continue
            blob = torch.load(f, map_location=dev, weights_only=True)
            feats = {sp: (blob[f"{sp}_x"].to(dev), blob[f"{sp}_y"].to(dev)) for sp in ("train", "test")}
        else:
            loaders, _ = m01.get_features(k["dataset"], str(k["regime"]), seed, bb, img)
            feats = {sp: (loaders[sp].feats, loaders[sp].labels) for sp in ("train", "test")}
        with torch.no_grad():
            out = {}
            for sp, (x, y) in feats.items():
                logits, z = model.forward_from_features(x, return_latent=True)
                yl = y.long()
                P = torch.softmax(logits, dim=1).double().cpu().numpy()
                out[sp] = {"ce": float(torch.nn.functional.cross_entropy(logits, yl).item()),
                           "auc": float(_roc_auc(yl.cpu().numpy(), P, C)), "P": P, "z": z}
        stored, _ = shards.load_predictions("C_" + ns, **k)
        if stored is None or np.asarray(stored).shape != out["test"]["P"].shape:
            done[key] = dict(e, status="no comparable stored predictions")
            continue
        diff = float(np.abs(np.asarray(stored, dtype=np.float64) - out["test"]["P"]).max())
        e["integrity_max_abs_prob_diff"] = diff
        if diff > TOL:
            done[key] = dict(e, status=f"integrity check failed ({diff:.2e} > {TOL:.0e})")
            continue
        if mode == "closed-form":
            with torch.no_grad():
                z = out["test"]["z"].double()
                a, b = nocnot_coefficients(model.head.q_layer.weights)
                cf = a.to(z.device) * torch.sin(z) + b.to(z.device) * torch.cos(z)
                e["closed_form_max_abs_diff"] = float((model.head(out["test"]["z"]).double() - cf).abs().max())
        elif mode == "headmap":
            with torch.no_grad():
                z = out["test"]["z"]
                e.update(head_map(z.cpu().numpy(), model.head(z).cpu().numpy(), float(model.angle_scale)))
                if hasattr(model.head, "q_layer"):
                    e["mean_abs_angle"] = float(model.head.q_layer.weights.abs().mean())
        else:
            e.update(train_ce=out["train"]["ce"], test_ce=out["test"]["ce"], train_auc=out["train"]["auc"],
                     test_auc=out["test"]["auc"], loss_gap=out["test"]["ce"] - out["train"]["ce"],
                     auc_gap=out["train"]["auc"] - out["test"]["auc"])
        done[key] = dict(e, status="ok")
        if j % 50 == 0 or j == len(todo):
            _save(done, path)
            rate = j / max(time.time() - t0, 1e-9)
            print(f"  [{j}/{len(todo)}] {k['arm']} {k['dataset']} n={k['regime']} s={seed} "
                  f"integrity {diff:.1e} ({(len(todo) - j) / rate / 60:.0f} min left)", flush=True)
        del model
    _save(done, path)
    bad = {v["status"] for v in done.values() if v["status"] != "ok"}
    print(f"written: {path} ({len(done)} runs; statuses other than ok: {sorted(bad) or 'none'})")


class _Ctx:
    """The two attributes analyse_batch.pick needs."""

    def __init__(self):
        import config
        import shards
        self.config, self.shards = config, shards


# ------------------------------------------------------------------ the summary
def load_mode(out_dir, mode, name):
    entries = {}
    for fn in sorted(os.listdir(out_dir)):
        if fn.startswith(f"batch_{mode}_{name}.part") and fn.endswith(".json"):
            with open(os.path.join(out_dir, fn)) as f:
                entries.update(json.load(f))
    return list(entries.values())


# Runs each mode must hold per setting before its summary counts it (4 datasets x 40 seeds x n x sides).
EXPECTED = {"headmap": 4 * 40 * 2 * len(HEADMAP_ARMS), "closed-form": 4 * 40 * 2, "gain": 4 * 40 * 2 * 2, "fit-gap": 4 * 40 * 2 * len(FIT_ARMS)}


def complete(entries, mode, name):
    if len(entries) != EXPECTED[mode]:
        print(f"{mode} {name}: {len(entries)} of {EXPECTED[mode]} runs rebuilt - not summarised yet "
              f"(run every PART of the role first)")
        return False
    return True


def refuse_if_bad(entries, what):
    bad = [e for e in entries if e.get("status") != "ok"]
    if bad:
        kinds = sorted({e["status"].split(" (")[0] for e in bad})
        raise SystemExit(f"{what}: {len(bad)} runs not usable ({kinds}) - nothing is computed (record of 18 "
                         f"December 2026, F3). First: {bad[0]}")


def boot_ci(obs, reps):
    reps = np.asarray(reps, float)
    reps = reps[np.isfinite(reps)]
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return {"estimate": float(obs), "ci_lo": float(lo), "ci_hi": float(hi)}


def table(entries, field):
    """(tag or arm, dataset, regime) -> {seed: value}."""
    t = {}
    for e in entries:
        t.setdefault((e.get("tag") or e["arm"], e["dataset"], str(e["regime"])), {})[int(e["seed"])] = e[field]
    return t


def summary_closed_form(entries):
    refuse_if_bad(entries, "closed-form")
    worst = max(e["closed_form_max_abs_diff"] for e in entries)
    return {"runs": len(entries), "worst": worst, "P47-1": "HOLDS" if worst <= CF_TOL else "FAILS (a bug: Amendment 47 stops)"}


def summary_gain(name, entries, rng):
    """H-P1 at the tuned rates (primary; record of 23 December 2026), and at Amendment 39's rates beside."""
    refuse_if_bad(entries, f"gain {name}")
    t = table(entries, "gain")
    out = _gain_stat(name, t, "scaled", "unscaled", rng)
    if any(k[0] == "scaled_old" for k in t):
        out["at_amendment_39_rates (beside)"] = _gain_stat(name, t, "scaled_old", "unscaled_old", rng)
    return out


def _gain_stat(name, t, ts, tu, rng):
    dsets = sorted({d for (_, d, _) in t})
    seeds = sorted(t[(ts, dsets[0], "5")])
    L = np.array([[np.log(t[(ts, d, "5")][s] / t[(tu, d, "5")][s]) for d in dsets] for s in seeds])
    per_seed = L.mean(1)
    obs = float(per_seed.mean())
    reps = [per_seed[rng.integers(0, len(seeds), len(seeds))].mean() for _ in range(B)]
    st = boot_ci(obs, reps)
    enl = ab.SCALING_ENLARGES[name]
    holds = (st["ci_hi"] < 0) if enl else (st["ci_lo"] > 0)
    return dict(st, runs=int(L.size), scaling_enlarges=enl, predicted="below 0" if enl else "above 0",
                **{"H-P1": "HOLDS" if holds else "FAILS"},
                reading=("the matched head was seen to compensate for the input scale (supports H)" if holds else
                         "H is not supported by this check in this setting"))


def gap_stats(all_entries, rng):
    """Amendment 48's predictions and Amendment 49 A's readings, from the fit-gap entries of every setting."""
    res = {"P48-1a": {}, "P48-1b": {}, "P48-2": {}, "A49A": {}, "auc_gap_interpretable": {}, "cells": {}}
    T = {}
    for name, entries in all_entries.items():
        refuse_if_bad(entries, f"fit-gap {name}")
        T[name] = (table(entries, "loss_gap"), table(entries, "test_auc"), table(entries, "train_auc"))
    for name, (G, A, TA) in T.items():
        dsets = sorted({d for (_, d, _) in G})
        for (arm, d, n), v in TA.items():
            share = float(np.mean([x >= 1.0 - 1e-12 for x in v.values()]))
            res["auc_gap_interpretable"][f"{name} {arm} {d} n={n}"] = {"share_train_auc_1": share,
                                                                        "interpreted": share < AUC_ONE_SHARE}

        def g(arm, d, n="5"):
            return G[(arm, d, n)]
        seeds = sorted(g(MATCHED, dsets[0]))
        # P48-2 (descriptive)
        m_auc = {d: float(np.mean(list(A[(MATCHED, d, "5")].values()))) for d in dsets}
        res["P48-2"][name] = {"matched_test_auc": m_auc, "lowest": min(m_auc, key=m_auc.get),
                              "blood_lowest": min(m_auc, key=m_auc.get) == BLOOD}
        # P48-1a: matched gap, Blood - each other dataset; independent resampling per dataset
        blood = np.array([g(MATCHED, BLOOD)[s] for s in seeds])
        rows = {}
        for d in dsets:
            if d == BLOOD:
                continue
            other = np.array([g(MATCHED, d)[s] for s in seeds])
            reps = [blood[rng.integers(0, len(seeds), len(seeds))].mean()
                    - other[rng.integers(0, len(seeds), len(seeds))].mean() for _ in range(B)]
            rows[d] = boot_ci(blood.mean() - other.mean(), reps)
        res["P48-1a"][name] = {"rows": rows, "holds": all(r["ci_lo"] > 0 for r in rows.values())}
        # P48-1b and Amendment 49 A: paired by seed on BloodMNIST
        def paired(a1, a2):
            x = np.array([g(a1, BLOOD)[s] - g(a2, BLOOD)[s] for s in seeds])
            return boot_ci(x.mean(), [x[rng.integers(0, len(seeds), len(seeds))].mean() for _ in range(B)])
        mv, ms = paired(MATCHED, VQC), paired(MATCHED, SINE)
        res["P48-1b"][name] = {"matched_minus_vqc": mv, "matched_minus_sine": ms,
                               "holds": mv["ci_lo"] > 0 and ms["ci_lo"] > 0}
        bv, bm = paired(BOUNDED, VQC), paired(BOUNDED, MATCHED)
        if bv["ci_lo"] <= 0 <= bv["ci_hi"] and bm["ci_hi"] < 0:
            reading = ("bounded outputs alone give a smaller gap than the matched head's, and no difference from the "
                       "VQC's is shown: the VQC's smaller gap need not mean less overfitting")
        elif bm["ci_lo"] <= 0 <= bm["ci_hi"] and bv["ci_lo"] > 0:
            reading = "the smaller gap is not explained by bounded outputs alone"
        else:
            reading = "reported as observed"
        res["A49A"][name] = {"bounded_minus_vqc": bv, "bounded_minus_matched": bm, "reading": reading}
        # the cells of P48-1c
        for d in dsets:
            res["cells"][f"{name} {d}"] = {
                "auc_diff": [A[(VQC, d, "5")][s] - A[(MATCHED, d, "5")][s] for s in seeds],
                "gap_diff": [g(MATCHED, d)[s] - g(VQC, d)[s] for s in seeds]}
    # P48-1c: Spearman over the cells, seeds resampled within each cell (paired across the two quantities)
    from scipy.stats import spearmanr
    cells = list(res["cells"].values())
    if len(cells) == 20:
        x = np.array([np.mean(c["auc_diff"]) for c in cells])
        y = np.array([np.mean(c["gap_diff"]) for c in cells])
        reps = []
        for _ in range(B):
            xs, ys = [], []
            for c in cells:
                ix = rng.integers(0, len(c["auc_diff"]), len(c["auc_diff"]))
                xs.append(np.mean(np.asarray(c["auc_diff"])[ix]))
                ys.append(np.mean(np.asarray(c["gap_diff"])[ix]))
            reps.append(spearmanr(xs, ys)[0])
        st = boot_ci(spearmanr(x, y)[0], reps)
        res["P48-1c"] = dict(st, holds=st["ci_lo"] > 0)
    else:
        res["P48-1c"] = {"status": f"{len(cells)} of 20 cells"}
    a = all(res["P48-1a"].get(s, {}).get("holds") for s in P48_SETTINGS)
    b = all(res["P48-1b"].get(s, {}).get("holds") for s in P48_SETTINGS)
    c = bool(res["P48-1c"].get("holds"))
    # Amendment 58: a part whose interval only contains 0 is not evidence against the explanation; one whose
    # interval lies on the other side of 0 is.
    against = ([f"1a {s} {d}" for s in P48_SETTINGS for d, r in res["P48-1a"].get(s, {}).get("rows", {}).items()
                if r["ci_hi"] < 0]
               + [f"1b {s} {k}" for s in P48_SETTINGS for k in ("matched_minus_vqc", "matched_minus_sine")
                  if res["P48-1b"].get(s, {}).get(k, {}).get("ci_hi", 0) < 0]
               + (["1c"] if res["P48-1c"].get("ci_hi", 0) < 0 else []))
    res["against"] = against
    res["reading"] = ("the BloodMNIST gain goes with a smaller generalisation gap: consistent with regularisation "
                      "(exploratory; association, not cause)" if (a and b and c) else
                      "overfitting as the reason for the BloodMNIST gain is contradicted by: " + ", ".join(against)
                      if against else
                      "not resolved: overfitting as the reason for the BloodMNIST gain is neither shown nor contradicted")
    res["reading_first_rule"] = None if (a and b and c) else "the BloodMNIST gain is not explained by overfitting"
    res["P48-1"] = {"1a": a, "1b": b, "1c": c}
    return res


def headmap_stats(all_entries, rng):
    """Amendment 55 C. C-P1 and C-P2 per setting at n = 5; C-P3 over every setting and both n."""
    res = {"C-P1": {}, "C-P2": {}, "means": {}, "C-P3": {}}
    pairs = {a: {} for a in HEADMAP_ARMS}
    for name, entries in all_entries.items():
        refuse_if_bad(entries, f"headmap {name}")
        by = {}
        for e in entries:
            by.setdefault((e["arm"], str(e["regime"])), {})[(e["dataset"], int(e["seed"]))] = e
            if len(e["stuck"]) == 2:
                pairs[e["arm"]].setdefault(int(e["seed"]), []).append(tuple(e["stuck"]) in GOOD_PAIRS)
        for (arm, n), v in by.items():
            rd = [e["readable"] for e in v.values() if e["readable"] is not None]
            res["means"][f"{name} {arm} n={n}"] = {
                "readable": float(np.mean(rd)) if rd else None, "runs_all_stuck": len(v) - len(rd),
                "n_stuck": float(np.mean([len(e["stuck"]) for e in v.values()])),
                "mean_abs_angle": (float(np.mean([e["mean_abs_angle"] for e in v.values()]))
                                   if all("mean_abs_angle" in e for e in v.values()) else None)}
        v, c = by[(VQC, "5")], by[(NOCNOT, "5")]
        dsets, seeds = sorted({d for d, _ in v}), sorted({s for _, s in v})
        D = np.array([[(c[(d, s)]["readable"] - v[(d, s)]["readable"])
                       if None not in (c[(d, s)]["readable"], v[(d, s)]["readable"]) else np.nan
                       for d in dsets] for s in seeds])
        reps = [np.nanmean(np.nanmean(D[rng.integers(0, len(seeds), len(seeds))], 0)) for _ in range(B)]
        st = boot_ci(np.nanmean(np.nanmean(D, 0)), reps)
        res["C-P1"][name] = dict(st, pairs_without_a_value=int(np.isnan(D).sum()),
                                 verdict="HOLDS" if st["ci_lo"] > 0 else "FAILS")
        share = float(np.mean([e["mean_abs_angle"] < SMALL_ANGLE for e in v.values()]))
        res["C-P2"][name] = {"share_below": share, "verdict": "HOLDS" if share >= 0.9 else "FAILS"}
    for arm, by_seed in pairs.items():
        seeds = sorted(by_seed)
        runs = sum(len(x) for x in by_seed.values())
        if len(seeds) < 2:
            res["C-P3"][arm] = {"runs": runs, "verdict": "too few runs with exactly two stuck inputs"}
            continue
        reps = []
        for _ in range(B):
            pick_ = [x for i in rng.integers(0, len(seeds), len(seeds)) for x in by_seed[seeds[i]]]
            reps.append(np.mean(pick_))
        st = boot_ci(np.mean([x for y in by_seed.values() for x in y]), reps)
        res["C-P3"][arm] = dict(st, runs=runs, **({"verdict": "HOLDS" if st["ci_lo"] > 2 / 3 else "FAILS"}
                                                  if arm == VQC else {"verdict": "beside (no preference expected)"}))
    return res


def summary(out_dir):
    rng = np.random.default_rng(20261220)
    res = {}
    cfs = {name: load_mode(out_dir, "closed-form", name) for name in ab.SETTINGS}
    cf = [e for name, x in cfs.items() if x and complete(x, "closed-form", name) for e in x]
    if cf and len([n for n, x in cfs.items() if x and len(x) == EXPECTED["closed-form"]]) == len(ab.SETTINGS):
        res["P47-1"] = summary_closed_form(cf)
        print("P47-1:", json.dumps(res["P47-1"]))
    gains = {}
    for name in ab.SETTINGS:
        e = load_mode(out_dir, "gain", name)
        if e and complete(e, "gain", name):
            gains[name] = summary_gain(name, e, rng)
            print(f"H-P1 {name}: {ab.show(gains[name])} predicted {gains[name]['predicted']} -> {gains[name]['H-P1']}")
    res["H-P1"] = gains
    fit = {name: load_mode(out_dir, "fit-gap", name) for name in ab.SETTINGS}
    fit = {k: v for k, v in fit.items() if v and complete(v, "fit-gap", k)}
    if len(fit) == len(ab.SETTINGS):
        res["A48"] = gap_stats(fit, rng)
        r = res["A48"]
        for name in P48_SETTINGS:
            print(f"P48-1a {name}: {'HOLDS' if r['P48-1a'][name]['holds'] else 'FAILS'}  "
                  + "  ".join(f"{d[:-5]} {ab.show(x)}" for d, x in r["P48-1a"][name]["rows"].items()))
            print(f"P48-1b {name}: {'HOLDS' if r['P48-1b'][name]['holds'] else 'FAILS'}  M-V "
                  f"{ab.show(r['P48-1b'][name]['matched_minus_vqc'])}  M-S {ab.show(r['P48-1b'][name]['matched_minus_sine'])}")
        print(f"P48-1c: {json.dumps(r['P48-1c'])}")
        for name, x in r["P48-2"].items():
            print(f"P48-2 {name}: lowest {x['lowest']}")
        for name, x in r["A49A"].items():
            print(f"A49 A {name}: bounded - VQC {ab.show(x['bounded_minus_vqc'])}, bounded - matched "
                  f"{ab.show(x['bounded_minus_matched'])} -> {x['reading']}")
        print("READING (Amendment 48): " + r["reading"])
    else:
        print(f"fit-gap: {sorted(fit)} of {list(ab.SETTINGS)} - Amendment 48 waits for every setting")
    hm = {name: load_mode(out_dir, "headmap", name) for name in ab.SETTINGS}
    hm = {k: v for k, v in hm.items() if v and complete(v, "headmap", k)}
    if len(hm) == len(ab.SETTINGS):
        # its own generator, so the draws of the modes above are the same with and without it
        r = res["A55C"] = headmap_stats(hm, np.random.default_rng(20261224))
        for name in ab.SETTINGS:
            print(f"C-P1 {name}: readable share, no-CNOT - VQC {ab.show(r['C-P1'][name])} -> {r['C-P1'][name]['verdict']}"
                  f" | C-P2: {r['C-P2'][name]['share_below']:.2f} of VQC runs below {SMALL_ANGLE} rad -> "
                  f"{r['C-P2'][name]['verdict']}")
        for arm, x in r["C-P3"].items():
            print(f"C-P3 {arm}: {ab.show(x) if 'ci_lo' in x else 'not computed'} ({x['runs']} runs) -> {x['verdict']}")
        for k, x in sorted(r["means"].items()):
            print(f"  {k}: " + json.dumps(x))
    path = os.path.join(out_dir, "batch_rebuild_summary.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1, default=float)
    print(f"written: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["closed-form", "fit-gap", "gain", "headmap"])
    ap.add_argument("--setting", choices=ab.SETTINGS)
    ap.add_argument("--selection-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--part", default="1/1")
    ap.add_argument("--cache-dir", default=None, help="the extracted 10 October caches (main, learned projection)")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.summary:
        return summary(args.out_dir)
    if not (args.mode and args.setting):
        raise SystemExit("--mode and --setting, or --summary")
    import config
    rates = ab.Rates(args.selection_dir, config.ARTIFACT_ROOT)
    if args.setting == "main" and args.mode != "gain" and not (args.cache_dir and os.path.isdir(args.cache_dir)):
        raise SystemExit("main: --cache-dir, the extracted 10 October caches")
    rebuild_all(args.mode, args.setting, rates, args.out_dir, args.part, args.cache_dir)


if __name__ == "__main__":
    main()
