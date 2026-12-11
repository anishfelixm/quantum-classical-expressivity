"""
AMENDMENT 35, PART A - FEATURE CACHES FOR THE FRESH SEEDS, BUILT BEFORE ANY RUN.

    python scripts/build_fresh_caches.py --out <drive folder> --download     # datasets and backbone weights, once
    python scripts/build_fresh_caches.py --out <drive folder> --time         # one per dataset at n = 100, timed
    python scripts/build_fresh_caches.py --out <drive folder> --part 0/4     # this process's share of all 800
    python scripts/build_fresh_caches.py --out <drive folder> --verify       # every file there, intact
    python scripts/build_fresh_caches.py --out <drive folder> --copy-to <local folder>   # verified local copy

WHY A SEPARATE STEP
-------------------
A training run that finds no feature cache builds one, and building one
constructs a torchvision ResNet-18 whose random initialisation draws from the
same global stream the head is initialised from next (replay.py, FEATURE-CACHE
STATE). Every cache is therefore built here, before any run, and the notebook
stops a run session if any of the 800 files is missing.

EXACTLY AS BEFORE
-----------------
Each file is made by 01_frozen_backbone_ablation.get_cached_features(dataset,
n, seed) itself: the same n-shot draws (numpy default_rng(seed): training
subset, then validation subset), the same frozen backbone in evaluation mode,
the same file name and format. Nothing here changes how a cache is computed.

SAFE ON DRIVE
-------------
A file is built in a local folder, checked (it loads; its sizes and labels
match the split it claims), copied to Drive under a temporary name and only
then renamed, so a lost session never leaves a half-written file under a real
name. Next to each file, <name>.json records its size, its SHA-256, the
processor, the thread count and the build time; --verify and --copy-to check
every file against it. Runs read a verified local copy, never Drive.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
sys.path.insert(0, SRC)
import config                                                     # noqa: E402

REGIMES = ("5", "10", "20", "50", "100")


def tasks():
    return [(d, r, s) for s in config.FRESH_SEEDS for d in config.DATASETS for r in REGIMES]


def tag(d, r, s):
    return f"{d}__r{r}__s{s}.pt"


def known_seed_lists():
    """Every seed list the code defines. The fresh seeds must share no value with any of them."""
    lists = {"ALL_SEEDS": config.ALL_SEEDS, "CONFIRMATORY_SEEDS": config.CONFIRMATORY_SEEDS}
    for d, s in config.SEEDS_BY_DIM.items():
        lists[f"SEEDS_BY_DIM[{d}]"] = s
    for name in ("09_lr_selection", "18_regularisation_selection"):
        txt = open(os.path.join(SRC, name + ".py"), encoding="utf-8").read()
        for line in txt.splitlines():
            if line.startswith("TUNING_SEEDS = ["):
                lists[f"{name}.TUNING_SEEDS"] = json.loads(line.split("=", 1)[1].split("#")[0].strip())
    m01 = load01()
    lists["01.POOL_SEED"] = [m01.POOL_SEED]
    return lists


def check_fresh():
    fresh = set(config.FRESH_SEEDS)
    if len(fresh) != 40 or len(config.FRESH_SEEDS) != 40:
        raise SystemExit("config.FRESH_SEEDS must hold 40 distinct seeds")
    for name, seeds in known_seed_lists().items():
        clash = fresh & set(seeds)
        if clash:
            raise SystemExit(f"FRESH_SEEDS overlap {name}: {sorted(clash)}")


_M01 = None


def load01():
    global _M01
    if _M01 is None:
        spec = importlib.util.spec_from_file_location("m01", os.path.join(SRC, "01_frozen_backbone_ablation.py"))
        _M01 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_M01)
    return _M01


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cpu_name():
    try:
        out = subprocess.run("lscpu | grep 'Model name' | sed 's/.*: *//'", shell=True,
                             capture_output=True, text=True).stdout.strip()
        return out or platform.processor()
    except Exception:
        return platform.processor()


def check_blob(path, d, r, s):
    """The file loads, and its sizes and labels are those of the split it claims."""
    import numpy as np
    import torch
    blob = torch.load(path, map_location="cpu", weights_only=True)
    meta = blob["meta"]
    n = int(r)
    C = meta["num_classes"]
    assert meta["dataset"] == d and meta["seed"] == s and meta["regime"] == f"{n}/class", meta
    for split in ("train", "val", "test"):
        x, y = blob[f"{split}_x"], blob[f"{split}_y"]
        assert x.ndim == 2 and x.shape[0] == y.shape[0] and x.shape[1] == 256, (split, tuple(x.shape))
        assert bool(torch.isfinite(x).all()), f"{split}: non-finite features"
    assert blob["train_x"].shape[0] == meta["n_train"] and blob["test_x"].shape[0] == meta["n_test"]
    counts = np.bincount(blob["train_y"].numpy(), minlength=C)
    assert counts.max() <= n, f"train counts {counts.tolist()} exceed {n} per class"
    return meta


def build_one(out, d, r, s, tmp):
    final = os.path.join(out, tag(d, r, s))
    if os.path.exists(final) and os.path.exists(final + ".json"):
        return None
    import torch
    m01 = load01()
    config.FEATURE_CACHE = tmp                       # get_cached_features reads it at call time
    os.makedirs(tmp, exist_ok=True)
    local = os.path.join(tmp, tag(d, r, s))
    if os.path.exists(local):
        os.remove(local)
    t0 = time.time()
    m01.get_cached_features(d, r, s)
    secs = time.time() - t0
    meta = check_blob(local, d, r, s)
    digest = sha256(local)
    shutil.copy(local, final + ".part")
    if sha256(final + ".part") != digest:
        raise SystemExit(f"{final}: the copy on Drive differs from the local file")
    os.replace(final + ".part", final)
    rec = {"file": tag(d, r, s), "bytes": os.path.getsize(local), "sha256": digest, "seconds": round(secs, 2),
           "cpu": cpu_name(), "threads": torch.get_num_threads(), "n_train": meta["n_train"],
           "n_val": meta["n_val"], "n_test": meta["n_test"], "built": time.strftime("%Y-%m-%d %H:%M:%S"),
           "git_sha": config.git_sha()}
    with open(final + ".json.part", "w") as f:
        json.dump(rec, f, indent=1)
    os.replace(final + ".json.part", final + ".json")
    os.remove(local)
    return rec


def verify(out, copy_to=None):
    missing, bad = [], []
    for d, r, s in tasks():
        f = os.path.join(out, tag(d, r, s))
        if not (os.path.exists(f) and os.path.exists(f + ".json")):
            missing.append(tag(d, r, s))
            continue
        rec = json.load(open(f + ".json"))
        if copy_to:
            os.makedirs(copy_to, exist_ok=True)
            dst = os.path.join(copy_to, tag(d, r, s))
            if os.path.exists(dst) and os.path.getsize(dst) == rec["bytes"] and sha256(dst) == rec["sha256"]:
                continue
            shutil.copy(f, dst + ".part")
            if sha256(dst + ".part") != rec["sha256"]:
                bad.append(tag(d, r, s))
                continue
            os.replace(dst + ".part", dst)
        elif sha256(f) != rec["sha256"]:
            bad.append(tag(d, r, s))
    print(f"{len(tasks()) - len(missing) - len(bad)} of {len(tasks())} cache files present and intact"
          + (f" (local copy: {copy_to})" if copy_to else ""))
    if missing:
        print(f"MISSING {len(missing)}: {missing[:5]}{' ...' if len(missing) > 5 else ''}")
    if bad:
        print(f"DIFFERENT FROM THEIR RECORD {len(bad)}: {bad[:5]}")
    return not missing and not bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="the folder on Drive that keeps the caches")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--download", action="store_true")
    g.add_argument("--time", action="store_true")
    g.add_argument("--part", default=None, metavar="I/K")
    g.add_argument("--verify", action="store_true")
    g.add_argument("--copy-to", default=None)
    ap.add_argument("--tmp", default="/content/fc35_build")
    args = ap.parse_args()
    check_fresh()
    os.makedirs(args.out, exist_ok=True)
    if args.download:
        import medmnist
        for d in config.DATASETS:
            info = medmnist.INFO[d]
            for split in ("train", "val", "test"):
                getattr(medmnist, info["python_class"])(split=split, download=True, root=config.DATA_CACHE)
        # The ImageNet weights, fetched once here so parallel builders never download them at the same time.
        from models.backbone import TruncatedResNet18
        TruncatedResNet18(freeze_policy=load01().FROZEN)
        print("datasets and backbone weights ready")
        return
    if args.verify or args.copy_to:
        sys.exit(0 if verify(args.out, args.copy_to) else 1)
    if args.time:
        print("TIMING: one cache per dataset at n = 100, seed", config.FRESH_SEEDS[0])
        recs = {}
        for d in config.DATASETS:
            r = build_one(args.out, d, "100", config.FRESH_SEEDS[0], args.tmp + "_time")
            if r is None:
                r = json.load(open(os.path.join(args.out, tag(d, "100", config.FRESH_SEEDS[0])) + ".json"))
            recs[d] = r
            print(f"  {d:16s} {r['seconds']:7.1f} s  {r['bytes'] / 1e6:6.1f} MB  "
                  f"({r['threads']} threads, {r['cpu']})", flush=True)
        per = 5 * 40                       # files per dataset
        serial = sum(r["seconds"] for r in recs.values()) * per
        size = sum(r["bytes"] for r in recs.values()) * per
        print(f"\nASSUMPTION: every n costs about what n = 100 costs (the test split, the same for every n,")
        print(f"dominates). All 800 files: about {serial / 3600:.1f} h in one process at this thread count,")
        print(f"and about {size / 1e9:.1f} GB on Drive.")
        return
    i, k = map(int, args.part.split("/"))
    mine = tasks()[i::k]
    tmp = f"{args.tmp}_{i}"
    done = 0
    t0 = time.time()
    for j, (d, r, s) in enumerate(mine, 1):
        rec = build_one(args.out, d, r, s, tmp)
        if rec is not None:
            done += 1
            print(f"[{j}/{len(mine)}] built {rec['file']} in {rec['seconds']:.1f} s", flush=True)
    print(f"part {i}/{k}: {done} built, {len(mine) - done} already there, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
