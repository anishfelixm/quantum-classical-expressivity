"""
STAGE 3: feature banks, and the checks that come before any stage-3 run.

    python scripts/stage3_checks.py --time
    python scripts/stage3_checks.py --build --size 28  --backbones resnet18_l3 densenet121
    python scripts/stage3_checks.py --build --size 224 --datasets pathmnist --backbones resnet18_l3 densenet121
    python scripts/stage3_checks.py --bank-gate --caches <folder of Amendment 35's per-seed caches>
    python scripts/stage3_checks.py --pca-saturation
    python scripts/stage3_checks.py --verify --settings E6 E1
    python scripts/stage3_checks.py --copy-to /content/bank --settings E6

Written on 12 December 2026, before any stage-3 run (Amendment 37).

--time
    Feature extraction speed of each backbone, measured on PathMNIST, the
    largest dataset (images of its test split, the study's pipeline, all
    threads), and the download speed of pathmnist_224.npz (the first 64 MB).
    Projects the time of every bank from the image counts. ASSUMPTION, stated
    in the output: a 28-px image costs what a 224-px image costs, because both
    enter the network at 224 x 224 (the 28-px image is upsampled first).

--build
    Feature banks (src/feature_bank.py) for the given datasets, backbones and
    image size, written to config.FEATURE_BANK. At 224 px the 224 file is
    downloaded first (resuming, MD5 checked) and THE SAME-IMAGE GATE of
    Amendment 33, section 9, runs on each split before its banks are built,
    while the images are in memory:
        - the 224 split has the 28 split's size and labels, exactly;
        - each 224 image, area-downsampled to 28 x 28 (the mean of each 8 x 8
          block), correlates with its 28-px image at r > 0.95 (median over the
          split) and r > 0.8 for every image.
    Written to image_gate_<dataset>.json. A failed gate does not stop the
    build: the setting is then reported unpaired, and the reason recorded
    (Amendment 33).

--bank-gate
    THE EQUIVALENCE OF A BANK WITH THE STUDY'S CACHES, on the study's own
    setting (ResNet-18 at 28 px). For every dataset and n and the given seeds
    (default the first four fresh seeds), feature_bank.gather() must give the
    per-seed cache of Amendment 35 (built by 01.get_cached_features): the same
    meta, the same labels in the same order, the same shapes, and features
    within 1e-5 (Amendment 34's tolerance; batches of the training subset differ
    from the bank's, so summation order can differ). Written to bank_gate.json.
    If it fails, no stage-3 run starts.

--pca-saturation
    Descriptive (Amendment 37). The frozen PCA projection is fixed per dataset
    and setting (pool of the training split, no labels), so its saturation can
    be measured before any run: on the test split, for each of the 4 latent
    coordinates, the share of images with |(pi/2) tanh(z_j)| > 0.95 (pi/2),
    and n_active = coordinates with that share below 0.5 (the definitions of
    17_latent_saturation.py, E8). For every setting with a bank, the study's
    setting included. Written to pca_saturation.json. Decides nothing.

--verify, --copy-to
    Every bank of the settings named is present and matches its sidecar
    (bytes, SHA-256); --copy-to also copies them to a local folder and checks
    each copy.
"""
import argparse
import glob
import json
import os
import re
import shutil
import sys
import time
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import config                                                    # noqa: E402

TOL = 1e-5
GATE_MEDIAN, GATE_MIN = 0.95, 0.8
SATURATION_LEVEL = 0.95


def out_path(name):
    return os.path.join(config.FEATURE_BANK, name)


def write_json(name, obj):
    path = out_path(name)
    with open(path + ".part", "w") as f:
        json.dump(obj, f, indent=1, default=float)
    os.replace(path + ".part", path)
    print(f"written: {path}")


def settings_banks(names):
    """(backbone, size) pairs of the named settings; 'gate' = the study's setting."""
    out = []
    for n in names:
        if n == "gate":
            out.append(("resnet18_l3", 28))
            continue
        s = config.STAGE3_SETTINGS[n]
        out.append((s["backbone"] or config.DEFAULT_BACKBONE, s["imgsize"] or config.DEFAULT_IMAGE_SIZE))
    return out


# ------------------------------------------------------------------ the same-image gate
def area_down(imgs224):
    """[n, 224, 224(, C)] uint8 -> [n, 28, 28(, C)] float64: the mean of each 8 x 8 block."""
    a = imgs224.astype(np.float64)
    n = a.shape[0]
    if a.ndim == 3:
        return a.reshape(n, 28, 8, 28, 8).mean(axis=(2, 4))
    return a.reshape(n, 28, 8, 28, 8, a.shape[-1]).mean(axis=(2, 4))


def correlations(imgs28, imgs224, chunk=1024):
    """Per-image Pearson r between each 28-px image and its 224 image area-downsampled."""
    rs, n_const = [], 0
    for s in range(0, len(imgs28), chunk):
        raw_a = area_down(imgs224[s:s + chunk]).reshape(min(chunk, len(imgs28) - s), -1)
        raw_b = imgs28[s:s + chunk].astype(np.float64).reshape(len(raw_a), -1)
        a = raw_a - raw_a.mean(1, keepdims=True)
        b = raw_b - raw_b.mean(1, keepdims=True)
        den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
        r = np.where(den > 0, (a * b).sum(1) / np.where(den > 0, den, 1.0), np.nan)
        const = den == 0
        n_const += int(const.sum())
        # A constant image on either side has no correlation; it counts as r = 1
        # only if the two images agree after downsampling (within one grey level), else 0.
        same = np.all(np.abs(raw_a - raw_b) <= 1.0, axis=1)
        r = np.where(const, np.where(same, 1.0, 0.0), r)
        rs.append(r)
    return np.concatenate(rs), n_const


def gate_split(dataset, split, imgs28, y28, imgs224, y224):
    res = {"dataset": dataset, "split": split, "n_28": int(len(imgs28)), "n_224": int(len(imgs224))}
    res["same_size"] = len(imgs28) == len(imgs224)
    res["same_labels"] = bool(res["same_size"] and np.array_equal(y28, y224))
    if res["same_size"]:
        r, n_const = correlations(imgs28, imgs224)
        res.update({"median_r": float(np.median(r)), "min_r": float(r.min()),
                    "share_below_0.9": float((r < 0.9).mean()), "constant_images": n_const,
                    "worst_index": int(r.argmin())})
    res["passes"] = bool(res["same_size"] and res["same_labels"]
                         and res.get("median_r", 0) > GATE_MEDIAN and res.get("min_r", 0) > GATE_MIN)
    return res


# ------------------------------------------------------------------ build
def build(datasets, backbones, size):
    import torch
    import feature_bank as fb
    from models.backbones import build_extractor, check_dim
    print(f"BUILD | size {size} | datasets {datasets} | backbones {backbones} | "
          f"threads {torch.get_num_threads()} | sha {config.git_sha()[:8]}", flush=True)
    extractors = {}
    for bb in backbones:
        extractors[bb] = build_extractor(bb)
        check_dim(bb, extractors[bb])
    for ds in datasets:
        fb.fetch_npz(ds, 28)
        if size == 224:
            print(f"{ds}: downloading the 224-px file (resumable, MD5 checked)", flush=True)
            fb.fetch_npz(ds, 224)
        gate = []
        for split in fb.SPLITS:
            todo = [bb for bb in backbones
                    if not (os.path.exists(fb.bank_path(ds, bb, size, split))
                            and os.path.exists(fb.bank_path(ds, bb, size, split) + ".json"))]
            gate_file = out_path(f"image_gate_{ds}.json")
            need_gate = size == 224 and not os.path.exists(gate_file)
            if not todo and not need_gate:
                print(f"{ds} {split}: every bank present", flush=True)
                continue
            imgs, y, npz = fb.load_split(ds, split, size)
            if size == 224:
                i28, y28, _ = fb.load_split(ds, split, 28)
                g = gate_split(ds, split, i28, y28, imgs, y)
                gate.append(g)
                print(f"{ds} {split}: same-image gate {'PASSES' if g['passes'] else 'FAILS'} "
                      f"(median r {g.get('median_r', float('nan')):.4f}, min r {g.get('min_r', float('nan')):.4f}, "
                      f"labels {'same' if g['same_labels'] else 'DIFFERENT'})", flush=True)
                del i28
            for bb in todo:
                fb.build_split(ds, split, bb, size, extractors[bb], imgs, y, npz)
            del imgs
        if size == 224 and gate:
            prev = {}
            gf = out_path(f"image_gate_{ds}.json")
            if os.path.exists(gf):
                with open(gf) as f:
                    prev = {g["split"]: g for g in json.load(f)["splits"]}
            for g in gate:
                prev[g["split"]] = g
            splits = [prev[s] for s in fb.SPLITS if s in prev]
            write_json(f"image_gate_{ds}.json", {
                "dataset": ds, "splits": splits,
                "passes": bool(len(splits) == 3 and all(g["passes"] for g in splits)),
                "rule": f"labels and sizes equal; median r > {GATE_MEDIAN}, every r > {GATE_MIN}",
                "git_sha": config.git_sha()})


# ------------------------------------------------------------------ bank gate
def bank_gate(cache_dir, seeds):
    import torch
    import feature_bank as fb
    rows, ok = [], True
    for ds in config.DATASETS:
        for reg in map(str, config.N_PER_CLASS):
            for seed in seeds:
                f = os.path.join(cache_dir, f"{ds}__r{reg}__s{seed}.pt")
                if not os.path.exists(f):
                    print(f"MISSING per-seed cache {f}")
                    ok = False
                    continue
                leg = torch.load(f, map_location="cpu", weights_only=True)
                new = fb.gather(ds, reg, seed, "resnet18_l3", 28)
                row = {"dataset": ds, "regime": reg, "seed": seed}
                extra = set(new["meta"]) - set(leg["meta"])
                row["meta_same"] = (extra == {"features"}
                                    and all(new["meta"][k] == leg["meta"][k] for k in leg["meta"]))
                for sp in ("train", "val", "test"):
                    a, b = leg[f"{sp}_x"].float(), new[f"{sp}_x"].float()
                    row[f"{sp}_shape_same"] = tuple(a.shape) == tuple(b.shape)
                    row[f"{sp}_labels_same"] = bool(torch.equal(leg[f"{sp}_y"].long(), new[f"{sp}_y"].long()))
                    row[f"{sp}_max_abs_diff"] = (float((a - b).abs().max()) if row[f"{sp}_shape_same"]
                                                 and a.numel() else (0.0 if row[f"{sp}_shape_same"] else None))
                good = (row["meta_same"] and all(row[f"{sp}_shape_same"] and row[f"{sp}_labels_same"]
                                                 and row[f"{sp}_max_abs_diff"] is not None
                                                 and row[f"{sp}_max_abs_diff"] <= TOL
                                                 for sp in ("train", "val", "test")))
                row["passes"] = bool(good)
                ok &= good
                rows.append(row)
                diffs = []
                for sp in ("train", "val", "test"):
                    v = row[f"{sp}_max_abs_diff"]
                    diffs.append(f"{sp} {v:.1e}" if v is not None else f"{sp} n/a")
                print(f"  {ds:15s} n={reg:<4s} s={seed}  " + "  ".join(diffs)
                      + ("" if good else "   FAILS"), flush=True)
    worst = max((r[f"{sp}_max_abs_diff"] or 0.0) for r in rows for sp in ("train", "val", "test")) if rows else None
    identical = sum(all(r[f"{sp}_max_abs_diff"] == 0.0 for sp in ("train", "val", "test")) for r in rows)
    ok = bool(ok and len(rows) == len(config.DATASETS) * len(config.N_PER_CLASS) * len(seeds))
    print(f"\nBANK GATE {'PASSES' if ok else 'FAILS'}: {len(rows)} caches compared, {identical} bit-identical, "
          f"largest difference {worst if worst is not None else float('nan'):.2e} (tolerance {TOL:.0e})")
    write_json("bank_gate.json", {"passes": ok, "tolerance": TOL, "rows": rows, "largest": worst,
                                  "bit_identical": identical, "git_sha": config.git_sha()})
    return ok


# ------------------------------------------------------------------ PCA saturation (descriptive)
def pca_saturation(names):
    import math
    import torch
    import feature_bank as fb
    s01 = __import__("01_frozen_backbone_ablation")
    scale = float(config.ANGLE_SCALE) if hasattr(config, "ANGLE_SCALE") else math.pi / 2
    out = []
    for name, (bb, size) in zip(names, settings_banks(names)):
        for ds in config.DATASETS:
            try:
                bank = fb.load(ds, bb, size)
            except FileNotFoundError as e:
                print(f"  {name} {ds}: {e}")
                continue
            pool = fb.gather(ds, "full", s01.POOL_SEED, bb, size)["train_x"].float()
            mu = pool.mean(0)
            _, S, Vh = torch.linalg.svd(pool - mu, full_matrices=False)
            W = Vh[:4]
            z = (bank["test"]["x"].float() - mu) @ W.T
            zt = torch.tanh(z) * scale
            near = (zt.abs() > SATURATION_LEVEL * scale).float().mean(0)
            # Amendment 39: the same with each coordinate scaled to spread 1 on the pool.
            s_pool = ((pool - mu) @ W.T).std(0, unbiased=False)
            near_s = ((torch.tanh(z / s_pool) * scale).abs() > SATURATION_LEVEL * scale).float().mean(0)
            row = {"setting": name, "backbone": bb, "imgsize": size, "dataset": ds,
                   "near_boundary": [float(v) for v in near],
                   "n_active": int((near < 0.5).sum()),
                   "pc_std": [float(v) for v in z.std(0)],
                   "variance_retained": float((S[:4] ** 2).sum() / (S ** 2).sum()),
                   "scaled_near_boundary": [float(v) for v in near_s],
                   "scaled_n_active": int((near_s < 0.5).sum()),
                   "pool_std": [float(v) for v in s_pool]}
            out.append(row)
            print(f"  {name:5s} {ds:15s} n_active {row['n_active']}  near-boundary "
                  + " ".join(f"{v:.2f}" for v in row["near_boundary"])
                  + "  PC std " + " ".join(f"{v:.2f}" for v in row["pc_std"])
                  + f"  | scaled: n_active {row['scaled_n_active']}  near-boundary "
                  + " ".join(f"{v:.2f}" for v in row["scaled_near_boundary"]), flush=True)
    write_json("pca_saturation.json", {"rows": out, "level": SATURATION_LEVEL,
                                       "note": "descriptive (Amendment 37); decides nothing",
                                       "git_sha": config.git_sha()})


# ------------------------------------------------------------------ timing
def timing():
    import torch
    import feature_bank as fb
    from models.backbones import build_extractor, check_dim
    fb.fetch_npz("pathmnist", 28)
    imgs, _, _ = fb.load_split("pathmnist", "test", 28)
    counts = {}
    for ds in config.DATASETS:
        fb.fetch_npz(ds, 28)
        with np.load(fb.npz_source(ds, 28)[2]) as z:
            counts[ds] = sum(int(z[f"{s}_labels"].shape[0]) for s in fb.SPLITS)
    total = sum(counts.values())
    print(f"TIMING on PathMNIST (the largest dataset), {torch.get_num_threads()} threads, "
          f"sha {config.git_sha()[:8]}")
    print(f"images per dataset (train + val + test): {counts}; all: {total}")
    rate = {}
    for bb in config.BACKBONES:
        m = build_extractor(bb)
        check_dim(bb, m)
        fb._extract(m, imgs[:64], 3)                       # warm-up
        t0 = time.time()
        fb._extract(m, imgs[:1024], 3)
        rate[bb] = 1024 / (time.time() - t0)
        print(f"  {bb:12s} {rate[bb]:7.1f} images/s")
        del m
    print("\nASSUMPTION: a 28-px image costs what a 224-px image costs (both enter the network at "
          "224 x 224). Extraction only; the 224 download is extra.")
    plan = {"gate (ResNet-18, 28 px)": "resnet18_l3"}
    for name in config.STAGE3_ORDER:
        s = config.STAGE3_SETTINGS[name]
        plan[f"{name} ({s['backbone'] or 'resnet18_l3'}, {s['imgsize'] or 28} px)"] = s["backbone"] or "resnet18_l3"
    hours = {}
    for label, bb in plan.items():
        hours[label] = total / rate[bb] / 3600
        path_h = counts["pathmnist"] / rate[bb] / 3600
        print(f"  {label:32s} all datasets {hours[label]:5.1f} h (PathMNIST alone {path_h:4.1f} h)")
    sizes = {}
    for ds in config.DATASETS:
        url, _, _ = fb.npz_source(ds, 224)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
                sizes[ds] = int(r.headers.get("Content-Length", 0))
        except Exception as e:
            sizes[ds] = None
            print(f"  size of {ds}_224.npz unknown ({e})")
    mbps = None
    try:
        url, _, _ = fb.npz_source("pathmnist", 224)
        t0, got = time.time(), 0
        with urllib.request.urlopen(url, timeout=60) as r:
            while got < 64 * 2 ** 20 and time.time() - t0 < 90:
                b = r.read(1 << 20)
                if not b:
                    break
                got += len(b)
        mbps = got / (time.time() - t0) / 1e6
    except Exception as e:
        print(f"  download speed not measured ({e})")
    print("\nDOWNLOADS (224 px):")
    for ds, b in sizes.items():
        eta = f", about {b / 1e6 / mbps / 3600:.1f} h at {mbps:.1f} MB/s" if (b and mbps) else ""
        print(f"  {ds}_224.npz  {b / 1e9 if b else float('nan'):.2f} GB{eta}")
    write_json("timing.json", {"rates_images_per_s": rate, "image_counts": counts,
                               "hours_extraction": hours, "npz_224_bytes": sizes,
                               "download_MB_per_s": mbps, "threads": torch.get_num_threads(),
                               "git_sha": config.git_sha()})


# ------------------------------------------------------------------ verify, copy
def bank_files(names):
    import feature_bank as fb
    return [fb.bank_path(ds, bb, size, sp) for bb, size in settings_banks(names)
            for ds in config.DATASETS for sp in fb.SPLITS]


def verify(names):
    import feature_bank as fb
    bad = [m for m in (fb.verify_file(p) for p in bank_files(names)) if m]
    n = len(bank_files(names))
    print(f"{n - len(bad)} of {n} bank files present and intact" + ("" if not bad else ":"))
    for m in bad:
        print("  " + m)
    return not bad


def copy_to(names, dest):
    import feature_bank as fb
    os.makedirs(dest, exist_ok=True)
    for p in bank_files(names):
        q = os.path.join(dest, os.path.basename(p))
        if not (os.path.exists(q) and os.path.exists(q + ".json") and fb.verify_file(q) is None):
            m = fb.verify_file(p)
            if m:
                raise SystemExit(f"cannot copy: {m}")
            shutil.copyfile(p + ".json", q + ".json")
            shutil.copyfile(p, q + ".part")
            os.replace(q + ".part", q)
            m = fb.verify_file(q)
            if m:
                raise SystemExit(f"copy failed its check: {m}")
    print(f"{len(bank_files(names))} bank files copied to {dest} and verified")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--size", type=int, choices=[28, 224], default=None)
    ap.add_argument("--datasets", nargs="+", default=config.DATASETS)
    ap.add_argument("--backbones", nargs="+", default=None, choices=list(config.BACKBONES))
    ap.add_argument("--bank-gate", action="store_true")
    ap.add_argument("--caches", default=None, help="folder of Amendment 35's per-seed caches")
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--pca-saturation", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--copy-to", default=None)
    ap.add_argument("--settings", nargs="+", default=["gate"] + list(config.STAGE3_ORDER),
                    help="for --verify, --copy-to, --pca-saturation: setting names, 'gate' = ResNet-18 at 28 px")
    args = ap.parse_args()
    if args.time:
        timing()
    if args.build:
        if args.size is None or not args.backbones:
            ap.error("--build needs --size and --backbones")
        build(args.datasets, args.backbones, args.size)
    if args.bank_gate:
        if not args.caches:
            ap.error("--bank-gate needs --caches")
        if not bank_gate(args.caches, args.seeds or config.FRESH_SEEDS[:4]):
            sys.exit(1)
    if args.pca_saturation:
        pca_saturation(args.settings)
    if args.verify and not verify(args.settings):
        sys.exit(1)
    if args.copy_to:
        copy_to(args.settings, args.copy_to)


if __name__ == "__main__":
    main()
