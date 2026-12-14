"""
AMENDMENT 33, C1 AND C2 - TWO EXPLANATIONS IN THE PAPER, TESTED WITHOUT TRAINING. Exploratory.

    python scripts/checks_amendment33.py c1 --size 28     # duplicates across splits
    python scripts/checks_amendment33.py c2               # the threshold under sensor noise
    python scripts/checks_amendment33.py c1-sensitivity --size 28 --workers 7

Written on 10 December 2026, before either check was run. The details below
that Amendment 33 (section 10) leaves open were fixed on that date, in
docs/analysis_plan.md ("Record of 10 December 2026").

C1. DUPLICATES ACROSS SPLITS
----------------------------
The paper says no image appears in more than one split. Untested until now.
For each dataset, every image of train, validation and test gets:
  - an exact fingerprint: SHA-1 of its uint8 pixel array (shape included);
  - a 64-bit perceptual hash (pHash, the standard construction): luminance
    (ITU-R 601 weights for RGB), resized to 32 x 32 with Lanczos (Pillow), 2-D
    DCT-II (scipy), the top-left 8 x 8 coefficients, one bit per coefficient:
    above their median or not. Near duplicate: Hamming distance <= 4.
Reported: exact and near pairs across train-test, validation-test and
train-validation. Then, for EVERY n-shot training subset the study used (5
values of n x 40 confirmatory seeds; the indices are regenerated exactly as
src/data/medmnist_loader.get_loaders draws them: _stratified with
numpy.default_rng(seed), then _drop_singleton), the share of test images with
an exact or near duplicate among that subset's training images.
  C1-P1: that share is below 1% in every subset.
  If it fails, the affected test images are written per subset to
  artifacts/c1_duplicates_<size>.json, for the exploratory sensitivity the plan
  names (the primary contrast without them); that recomputation is a separate
  step and is not done here.
--size 224 uses the native 224-pixel images (MedMNIST+), same method.

C1 SENSITIVITY (run because C1-P1 failed at 28 px on 11 December 2026; method
fixed that day, before the sensitivity was computed)
  The primary contrast (VQC - matched, 01_frozen_tuned, d = 4) is recomputed
  with the engine of 14_exploratory_table (B = 2000), once on all test images
  and once without the affected ones. In each (dataset, n) cell, the test images
  removed are those with an exact or near duplicate in the training subset of
  ANY of the cell's 40 seeds (the union): every seed is then scored on the same
  images, so the nested bootstrap is unchanged, and the removal is at least as
  large as each subset's own. Each version has its own fixed bootstrap seed. Exploratory.

C2. THE THRESHOLD UNDER SENSOR NOISE
-------------------------------------
The paper explains the larger fall of macro-F1 than of AUC under noise (G,
Eq. 6) by a shifted decision threshold. Test: re-choose the threshold on half
the noisy test images and measure on the other half.
  - Binary datasets only (breastmnist, pneumoniamnist): there is no single
    threshold to move in a multi-class problem. Stated in the paper.
  - Saved predictions of 03_robustness_v2, every head, every n, every seed,
    sigma = 0 and the four noise levels.
  - One stratified random split of each dataset's test images into halves A and
    B, numpy.default_rng(20261209); the same split for every run and sigma, so
    everything stays paired.
  - For each run and sigma: the threshold t on p(class 1) that maximises
    macro-F1 on half A, over every distinct score on half A (predict 1 when
    p >= t); ties go to the t closest to 0.5. Macro-F1 on half B at t, and at
    0.5 (the argmax rule of the study). AUC on half B.
  - G on half B, as 13_family_table.stat_calibration_gap computes it per seed:
    G = (F1_0 - F1_s) / F1_0 - (AUC_0 - AUC_s) / AUC_0, with the threshold of
    0.5 (G_05) and with each sigma's own re-chosen threshold, sigma = 0
    included (G_re). Seeds with F1_0 = 0 are skipped, as there.
  - Pooled per head and sigma: mean over seeds within each (dataset, n) cell,
    then equal weight over cells. Point estimates; descriptive.
  C2-P1: G_re <= G_05 / 2 for every head at every sigma. A pair with G_05 <= 0
  has nothing to reduce; it is listed as not applicable and does not count
  for or against.
"""
import argparse
import hashlib
import importlib
import json
import os
import sys
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

SPLIT_SEED = 20261209
HAMMING = 4
SHARE = 0.01


# ------------------------------------------------------------------ C1
def _gray(imgs):
    """[N, H, W] or [N, H, W, 3] uint8 -> [N, H, W] float luminance."""
    x = imgs.astype(np.float64)
    if x.ndim == 4:
        x = x[..., 0] * 0.299 + x[..., 1] * 0.587 + x[..., 2] * 0.114
    return x


def phash(imgs, chunk=2048):
    """64-bit pHash of every image, as uint64.

    The luminance is computed per chunk of images (added 14 December 2026, Amendment 40): at 224 px a whole
    split in float64 does not fit in memory (PathMNIST train: about 36 GB). The arithmetic per image is the
    same, so every hash is unchanged (tests/test_amendment40.py checks it against the one-pass version).
    """
    from PIL import Image
    from scipy.fft import dct
    out = np.empty(len(imgs), np.uint64)
    weights = (1 << np.arange(63, -1, -1, dtype=np.uint64))
    for start in range(0, len(imgs), chunk):
        _phash_into(out, start, _gray(imgs[start:start + chunk]), weights, Image, dct)
    return out


def _phash_into(out, start, g, weights, Image, dct):
    for i0, im in enumerate(g):
        i = start + i0
        small = np.asarray(Image.fromarray(im.astype(np.float32)).resize((32, 32), Image.LANCZOS),
                           np.float64)
        c = dct(dct(small, axis=0, norm=None), axis=1, norm=None)[:8, :8].ravel()
        bits = (c > np.median(c)).astype(np.uint64)
        out[i] = np.bitwise_or.reduce(bits * weights)
    return out


_POP = np.array([bin(i).count("1") for i in range(256)], np.uint8)


def near_pairs(h_query, h_ref, limit=HAMMING, chunk=128):
    """For each query hash, the reference indices within `limit` bits."""
    out = []
    for i in range(0, len(h_query), chunk):
        q = h_query[i:i + chunk]
        x = (q[:, None] ^ h_ref[None, :]).view(np.uint8).reshape(len(q), len(h_ref), 8)
        d = _POP[x].sum(2)
        for row in d:
            out.append(np.flatnonzero(row <= limit))
    return out


def exact_ids(imgs):
    return np.array([hashlib.sha1(np.ascontiguousarray(im).tobytes() + str(im.shape).encode()).hexdigest()
                     for im in imgs])


def c1(size):
    import config
    import medmnist
    from data import medmnist_loader as ml
    report, affected, worst = {}, {}, []
    for ds in config.DATASETS:
        info = medmnist.INFO[ds]
        C = len(info["label"])
        DataClass = getattr(medmnist, info["python_class"])
        kw = {} if size == 28 else {"size": size}
        sp = {s: DataClass(split=s, download=True, root=config.DATA_CACHE, **kw) for s in ("train", "val", "test")}
        imgs = {s: np.asarray(d.imgs) for s, d in sp.items()}
        ytr = np.asarray(sp["train"].labels).ravel()
        print(f"{ds} ({size} px): train {len(imgs['train'])}, val {len(imgs['val'])}, test {len(imgs['test'])}",
              flush=True)
        h = {s: phash(imgs[s]) for s in imgs}
        e = {s: exact_ids(imgs[s]) for s in imgs}
        counts = {}
        near_test_train = None
        for a, b in (("train", "test"), ("val", "test"), ("train", "val")):
            nb = near_pairs(h[b], h[a])
            ea = {}
            for i, x in enumerate(e[a]):
                ea.setdefault(x, []).append(i)
            exact = sum(len(ea.get(x, [])) for x in e[b])
            counts[f"{a}-{b}"] = {"exact_pairs": int(exact), "near_pairs": int(sum(len(x) for x in nb)),
                                  f"{b}_images_with_exact": int(sum(x in ea for x in e[b])),
                                  f"{b}_images_with_near": int(sum(len(x) > 0 for x in nb))}
            if (a, b) == ("train", "test"):
                near_test_train = nb
                for j, x in enumerate(e[b]):                  # exact duplicates count too
                    if x in ea:
                        near_test_train[j] = np.union1d(near_test_train[j], ea[x])
        print("   " + json.dumps(counts), flush=True)
        # every n-shot subset of the study
        test_dups = [set(map(int, x)) for x in near_test_train]
        has = [j for j, s in enumerate(test_dups) if s]
        sub = {}
        for n in (5, 10, 20, 50, 100):
            shares = []
            for seed in config.CONFIRMATORY_SEEDS:
                rng = np.random.default_rng(seed)
                idx, _ = ml._stratified(ytr, n, C, rng)
                idx = set(map(int, ml._drop_singleton(idx, config.BATCH_SIZE)))
                hit = [j for j in has if test_dups[j] & idx]
                share = len(hit) / len(test_dups)
                shares.append(share)
                if hit:
                    affected[f"{ds}|{n}|{seed}"] = hit
                worst.append((share, ds, n, seed))
            sub[str(n)] = {"max_share": float(max(shares)), "mean_share": float(np.mean(shares)),
                           "subsets_at_or_above_1pct": int(sum(s >= SHARE for s in shares))}
            print(f"   n={n:<4d} share of test images with a duplicate in the subset: "
                  f"max {max(shares):.4%}, mean {np.mean(shares):.4%}", flush=True)
        report[ds] = {"pairs": counts, "subsets": sub,
                      "test_images_with_any_train_duplicate": len(has)}
    holds = all(v["subsets"][n]["subsets_at_or_above_1pct"] == 0 for v in report.values() for n in v["subsets"])
    print(f"\nC1-P1 (every n-shot subset: < 1% of test images duplicated in it) -> {'HOLDS' if holds else 'FAILS'}")
    if not holds:
        print("   worst subsets:", sorted(worst)[-5:])
    art = os.environ.get("QML_ARTIFACT_ROOT", os.path.join(HERE, "..", "artifacts"))
    out = os.path.join(art, f"c1_duplicates_{size}.json")
    with open(out, "w") as f:
        json.dump({"size": size, "hamming": HAMMING, "report": report, "C1_P1": holds,
                   "affected_test_images": affected}, f, indent=1)
    print(f"Written: {out}")


# ------------------------------------------------------------------ C2
def macro_f1_binary(y, pred):
    out = []
    for c in (0, 1):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        d = 2 * tp + fp + fn
        present = (y == c).any() or (pred == c).any()
        if present:
            out.append(2 * tp / d if d else 0.0)
    return float(np.mean(out)) if out else 0.0


def best_threshold(y, p):
    """Threshold on p(class 1) maximising macro-F1 (predict 1 when p >= t); ties -> closest to 0.5."""
    cand = np.unique(p)
    best, bt = -1.0, 0.5
    for t in cand:
        f = macro_f1_binary(y, (p >= t).astype(int))
        if f > best + 1e-12 or (abs(f - best) <= 1e-12 and abs(t - 0.5) < abs(bt - 0.5)):
            best, bt = f, float(t)
    return bt


def halves(y, seed=SPLIT_SEED):
    rng = np.random.default_rng(seed)
    A = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        rng.shuffle(idx)
        A.extend(idx[: len(idx) // 2].tolist())
    A = np.array(sorted(A))
    B = np.setdiff1d(np.arange(len(y)), A)
    return A, B


def c2(experiment):
    ft = importlib.import_module("13_family_table")
    ctx = ft.Ctx()
    arms = sorted({r["keys"]["arm"] for r in ctx.shards.load_all(experiment)})
    sig = ("0.00",) + tuple(ft.SIGMAS)
    res = {}
    for arm in arms:
        cells = [c for c in ft.load_noise(ctx, experiment, arm)
                 if c["arms"]["0.00"].shape[2] == 2]
        if not cells:
            continue
        per_sigma = {s: {"G_05": [], "G_re": []} for s in ft.SIGMAS}
        for c in cells:
            y = c["y"]
            A, Bh = halves(y)
            yB = y[Bh]
            g05 = {s: [] for s in ft.SIGMAS}
            gre = {s: [] for s in ft.SIGMAS}
            for k in range(c["n_seeds"]):
                f05, fre, auc = {}, {}, {}
                for s in sig:
                    p = c["arms"][s][k][:, 1]
                    t = best_threshold(y[A], p[A])
                    f05[s] = macro_f1_binary(yB, (c["arms"][s][k][Bh].argmax(1)).astype(int))
                    fre[s] = macro_f1_binary(yB, (p[Bh] >= t).astype(int))
                    auc[s] = float(ft.auc_batch(yB, c["arms"][s][k][Bh][None])[0])
                for s in ft.SIGMAS:
                    ra = (auc["0.00"] - auc[s]) / auc["0.00"]
                    if f05["0.00"] > 0:
                        g05[s].append((f05["0.00"] - f05[s]) / f05["0.00"] - ra)
                    if fre["0.00"] > 0:
                        gre[s].append((fre["0.00"] - fre[s]) / fre["0.00"] - ra)
            for s in ft.SIGMAS:
                per_sigma[s]["G_05"].append(float(np.mean(g05[s])) if g05[s] else np.nan)
                per_sigma[s]["G_re"].append(float(np.mean(gre[s])) if gre[s] else np.nan)
        res[arm] = {s: {"G_05": float(np.nanmean(v["G_05"])), "G_re": float(np.nanmean(v["G_re"])),
                        "cells": len(cells)} for s, v in per_sigma.items()}
    print(f"C2 (exploratory, descriptive): G on half B, threshold 0.5 vs re-chosen on half A | {experiment}")
    print(f"{'head':26s} " + " ".join(f"{'s=' + s:>18s}" for s in ft.SIGMAS))
    verdicts = []
    for arm, row in res.items():
        line = []
        for s in ft.SIGMAS:
            a, b = row[s]["G_05"], row[s]["G_re"]
            if a <= 0:
                ok = None
            else:
                ok = b <= a / 2
            row[s]["halved"] = ok
            verdicts.append(ok)
            line.append(f"{a:+.3f}->{b:+.3f}{'' if ok else (' n/a' if ok is None else ' X')}")
        print(f"{arm:26s} " + " ".join(f"{x:>18s}" for x in line))
    applicable = [v for v in verdicts if v is not None]
    holds = bool(applicable) and all(applicable)
    print(f"\nC2-P1 (re-choosing the threshold at least halves G, every head, every sigma) -> "
          f"{'HOLDS' if holds else 'FAILS'}  ({len(applicable)} applicable pairs, "
          f"{verdicts.count(None)} with G_05 <= 0 not applicable)")
    art = ctx.config.ARTIFACT_ROOT
    out = os.path.join(art, "c2_threshold.json")
    with open(out, "w") as f:
        json.dump({"experiment": experiment, "split_seed": SPLIT_SEED, "by_head": res, "C2_P1": holds},
                  f, indent=1)
    print(f"Written: {out}")


def c1_sensitivity(size, workers, B, cache=None):
    ex = importlib.import_module("14_exploratory_table")
    ft = ex.ft
    ctx = ft.Ctx()
    path = os.path.join(ctx.config.ARTIFACT_ROOT, f"c1_duplicates_{size}.json")
    with open(path) as f:
        affected = json.load(f)["affected_test_images"]
    drop = {}
    for key, idx in affected.items():
        ds, n, _ = key.split("|")
        drop.setdefault((ds, str(n)), set()).update(int(i) for i in idx)

    def masked(c, e):
        out = []
        for cell in ft.load_pairs(c, e, "quantum_vqc", "matched_param_fullrank"):
            d = drop.get((cell["dataset"], str(cell["regime"])), set())
            keep = np.array([i for i in range(len(cell["y"])) if i not in d])
            out.append(ft._cell(cell["dataset"], cell["regime"], cell["seeds"], cell["y"][keep],
                                {a: P[:, keep] for a, P in cell["arms"].items()}))
        return out

    ex.GROUPS.update({
        "c1_primary_all": ("01_frozen_tuned",
                           lambda c, e: ft.load_pairs(c, e, "quantum_vqc", "matched_param_fullrank"),
                           "diff", True, 40, "VQC - matched, all test images (reference)"),
        "c1_primary_without_duplicates": ("01_frozen_tuned", masked, "diff", True, 40,
                                          f"VQC - matched, without test images duplicated in training ({size} px)"),
    })
    print(f"C1 SENSITIVITY ({size} px, exploratory). Test images removed per cell (union over the 40 seeds):")
    for (ds, n), d in sorted(drop.items()):
        print(f"   {ds:16s} n={n:<4s} {len(d)}")
    cache = cache or os.path.join(ctx.config.ARTIFACT_ROOT, f"c1_sensitivity_cache_{size}")
    rows = []
    for g in ("c1_primary_all", "c1_primary_without_duplicates"):
        r = ex.run_group(ctx, g, B, workers, cache, False)
        if r:
            rows += ex.summarise(g, r, B)
    out = os.path.join(ctx.config.ARTIFACT_ROOT, f"c1_sensitivity_{size}.json")
    with open(out, "w") as f:
        json.dump({"size": size, "removed": {f"{k[0]}|{k[1]}": len(v) for k, v in drop.items()},
                   "rows": rows, "B": B}, f, indent=1)
    print(f"Written: {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=["c1", "c2", "c1-sensitivity"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--cache-dir", default=None, help="c1-sensitivity: where each group's replicates are kept")
    ap.add_argument("--size", type=int, default=28, choices=[28, 224])
    ap.add_argument("--experiment", default="03_robustness_v2")
    args = ap.parse_args()
    if args.check == "c1":
        c1(args.size)
    elif args.check == "c1-sensitivity":
        c1_sensitivity(args.size, args.workers, args.B, args.cache_dir)
    else:
        c2(args.experiment)


if __name__ == "__main__":
    main()
