"""
FEATURE BANKS for stage 3 (Amendment 37): every image passed once through a
frozen backbone, and each run's features taken from it.

WHY
---
The study's per-seed cache (01.get_cached_features) runs the backbone on the
images of one (dataset, n, seed): the n-shot training subset, its validation
subset, and the whole test split. The test split is the same for every seed, so
it is recomputed 200 times per dataset; on Colab CPU one PathMNIST cache took
244 s with ResNet-18 (Amendment 35, role T). ViT-B/16 costs roughly ten times
more per image, so the per-seed route would take weeks.

A frozen backbone in evaluation mode maps an image to the same features in any
subset. So each image of each split goes through the backbone ONCE, and a run
takes the rows of its own subset:

    train  bank_train[idx_train][order]   order = the permutation the study's
                                          train loader drew in its first epoch
                                          (seed * 100003), which is the order
                                          the per-seed cache stores
    val    bank_val[idx_val]              sorted, as the cache stores it
    test   bank_test                      the whole split, in order

idx_train and idx_val come from data/medmnist_loader.split_indices, the same
function get_loaders uses, so the images are the study's images by
construction. The equivalence is also checked on the study's own setting
(ResNet-18 at 28 px): scripts/stage3_checks.py --bank-gate compares gathered
features with the per-seed caches of Amendment 35. The only allowed difference
is floating-point summation order inside a batch (tolerance 1e-5, Amendment 34).

The pipeline from image to network input is the study's own (GPUBatches with
shuffle and augmentation off), batches of config.BATCH_SIZE in index order, so
test batches are the batches the per-seed cache used.

FILES
-----
config.FEATURE_BANK/<dataset>__<backbone>__img<size>__<split>.pt
    {"x": float32 [N, F], "y": int64 [N], "meta": {...}}
plus <file>.json beside it: bytes, sha256 and the same meta. A file is written
under a temporary name and renamed only when complete. Extraction is resumable:
a partial file (<file>.partial) holds the rows done so far.

meta records: dataset, split, backbone, image size, feature width, n, the
torchvision weights URL, the SHA-256 of the image file read, the SHA-1 of the
labels, versions, processor, threads, batch size, seconds, git SHA, and a
re-extraction check (256 random images again, in batches of 7 on 2 threads; the
largest absolute difference is stored).
"""
import hashlib
import json
import os
import platform
import shutil
import subprocess
import time
import urllib.request

import numpy as np
import torch

import config
import medmnist
from data.medmnist_loader import GPUBatches, split_indices

SPLITS = ("train", "val", "test")
CHUNK = 2048                      # a multiple of config.BATCH_SIZE: batches stay aligned
RESPOT_N, RESPOT_BATCH, RESPOT_THREADS = 256, 7, 2


# ------------------------------------------------------------------ names
def resolve(backbone, imgsize):
    """(None, None) is the study's setting; returns explicit (backbone, size)."""
    bb = backbone or config.DEFAULT_BACKBONE
    size = int(imgsize) if imgsize is not None else config.DEFAULT_IMAGE_SIZE
    if bb not in config.BACKBONES:
        raise ValueError(f"unknown backbone {bb!r}")
    if size not in config.IMAGE_SIZES:
        raise ValueError(f"unknown image size {size}")
    return bb, size


def bank_name(dataset, backbone, imgsize, split):
    bb, size = resolve(backbone, imgsize)
    return f"{dataset}__{bb}__img{size}__{split}.pt"


def bank_path(dataset, backbone, imgsize, split, root=None):
    return os.path.join(root or config.FEATURE_BANK, bank_name(dataset, backbone, imgsize, split))


# ------------------------------------------------------------------ images
def npz_source(dataset, size):
    """(url, md5, local path) of the MedMNIST(+) file for this size."""
    info = medmnist.INFO[dataset]
    if size == 28:
        url, md5, fname = info["url"], info["MD5"], f"{dataset}.npz"
    else:
        url, md5 = info.get(f"url_{size}"), info.get(f"MD5_{size}")
        fname = f"{dataset}_{size}.npz"
    if not url or not md5:
        raise RuntimeError(f"medmnist.INFO has no url/MD5 for {dataset} at size {size}")
    return url, md5, os.path.join(config.DATA_CACHE, fname)


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


_SHA = {}


def sha256_file(path, remember=False):
    """SHA-256 of a file. remember=True keeps it for the process (the large image files,
    read once per split and backbone; keyed on size and modification time)."""
    st = os.stat(path)
    key = (os.path.abspath(path), st.st_size, st.st_mtime)
    if remember and key in _SHA:
        return _SHA[key]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    if remember:
        _SHA[key] = h.hexdigest()
    return h.hexdigest()


def fetch_npz(dataset, size, log=print):
    """Download (resuming a partial file) and check the MD5 MedMNIST publishes."""
    url, md5, path = npz_source(dataset, size)
    if os.path.exists(path) and _md5(path) == md5:
        return path
    part = path + ".download"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for attempt in range(1, 6):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                if have and r.status != 206:           # the server ignored the range
                    have = 0
                total = have + int(r.headers.get("Content-Length", 0))
                t0, last = time.time(), 0.0
                with open(part, "ab" if have else "wb") as f:
                    while True:
                        b = r.read(1 << 22)
                        if not b:
                            break
                        f.write(b)
                        have += len(b)
                        if time.time() - last > 120:
                            last = time.time()
                            rate = (have / (last - t0 + 1e-9)) / 1e6 if have else 0
                            log(f"  {os.path.basename(path)}: {have / 1e9:.2f} of {total / 1e9:.2f} GB "
                                f"({rate:.1f} MB/s this attempt)")
            break
        except Exception as e:                         # network drop: resume from the partial file
            log(f"  download interrupted ({e}); resuming, attempt {attempt + 1}")
            time.sleep(10)
    else:
        raise RuntimeError(f"download of {url} failed five times")
    got = _md5(part)
    if got != md5:
        os.remove(part)
        raise RuntimeError(f"{path}: MD5 {got} differs from MedMNIST's {md5}; deleted, run again")
    os.replace(part, path)
    return path


def load_split(dataset, split, size):
    """(images uint8 [N, H, W] or [N, H, W, C], labels int64 [N], npz path) of one split."""
    _, _, path = npz_source(dataset, size)
    with np.load(path) as z:
        imgs = z[f"{split}_images"]
        labels = np.asarray(z[f"{split}_labels"]).ravel().astype(np.int64)
    if imgs.shape[1] != size or imgs.shape[2] != size:
        raise RuntimeError(f"{path} {split}: images of shape {imgs.shape}, expected size {size}")
    return imgs, labels, path


def _to_nchw(chunk):
    """data/medmnist_loader._raw_images, for one chunk: [N, C, H, W] uint8."""
    if chunk.ndim == 3:
        chunk = chunk[:, :, :, None]
    return torch.from_numpy(np.ascontiguousarray(chunk)).permute(0, 3, 1, 2).contiguous()


def _n_channels(dataset):
    return medmnist.INFO[dataset]["n_channels"]


@torch.no_grad()
def _extract(extractor, imgs_u8, n_channels, batch_size=None):
    """The study's pipeline (GPUBatches, no shuffle, no augmentation), batches in index order."""
    t = _to_nchw(imgs_u8)
    gb = GPUBatches(t, torch.zeros(len(t), dtype=torch.long), batch_size or config.BATCH_SIZE,
                    False, False, config.DEVICE, 0, n_channels)
    return torch.cat([extractor(x).cpu() for x, _ in gb]) if len(t) else torch.zeros(0)


@torch.no_grad()
def interpolation_is_identity(imgs_u8, n_channels):
    """At 224 px the study's upsampling (bilinear to 224) must leave the image unchanged."""
    t = _to_nchw(imgs_u8[:config.BATCH_SIZE]).float().div(255.0)
    up = torch.nn.functional.interpolate(t, size=(config.IMAGE_SIZE, config.IMAGE_SIZE),
                                         mode="bilinear", align_corners=False)
    return bool(up.shape == t.shape and torch.equal(up, t))


# ------------------------------------------------------------------ build
def _cpu():
    try:
        out = subprocess.check_output(["lscpu"], text=True)
        for line in out.splitlines():
            if line.startswith("Model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def _atomic_save(obj, dest, tmp_dir):
    """torch.save to local disk, copy as .part, rename: no half-written file is ever visible."""
    os.makedirs(tmp_dir, exist_ok=True)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    local = os.path.join(tmp_dir, os.path.basename(dest))
    torch.save(obj, local)
    shutil.copyfile(local, dest + ".part")
    os.replace(dest + ".part", dest)
    os.remove(local)


def build_split(dataset, split, backbone, imgsize, extractor, imgs, labels, npz_path,
                out_dir=None, tmp_dir="/tmp/bank_build", checkpoint_every=10, log=print):
    """Extract one split into a bank file. Resumable; skips a complete file."""
    bb, size = resolve(backbone, imgsize)
    dest = bank_path(dataset, bb, size, split, out_dir)
    if os.path.exists(dest) and os.path.exists(dest + ".json"):
        log(f"  {os.path.basename(dest)}: present, skipped")
        return dest
    n_ch = _n_channels(dataset)
    if size == 224 and not interpolation_is_identity(imgs, n_ch):
        raise RuntimeError("bilinear upsampling to 224 changed a 224-px image; stop and report")
    partial = dest + ".partial"
    done, parts = 0, []
    if os.path.exists(partial):
        p = torch.load(partial, weights_only=True)
        if p["n"] == len(imgs) and p["backbone"] == bb and p["size"] == size:
            done, parts = int(p["done"]), [p["x"]]
            log(f"  {os.path.basename(dest)}: resuming at {done} of {len(imgs)}")
    t0, done0 = time.time(), done
    k = 0
    for start in range(done, len(imgs), CHUNK):
        parts.append(_extract(extractor, imgs[start:start + CHUNK], n_ch))
        done = min(start + CHUNK, len(imgs))
        k += 1
        if k % checkpoint_every == 0 and done < len(imgs):
            _atomic_save({"n": len(imgs), "done": done, "backbone": bb, "size": size,
                          "x": torch.cat(parts)}, partial, tmp_dir)
            rate = (done - done0) / max(time.time() - t0, 1e-9)
            log(f"  {os.path.basename(dest)}: {done} of {len(imgs)} ({rate:.0f} images/s)")
    x = torch.cat(parts) if parts else torch.zeros(0, config.FEATURE_DIMS[bb])
    if x.shape != (len(imgs), config.FEATURE_DIMS[bb]) or not torch.isfinite(x).all():
        raise RuntimeError(f"{dest}: features of shape {tuple(x.shape)} or not finite")
    seconds = time.time() - t0

    # Re-extraction check: other images per batch, other thread count.
    rng = np.random.default_rng(20261212)
    pick = np.sort(rng.choice(len(imgs), size=min(RESPOT_N, len(imgs)), replace=False))
    threads = torch.get_num_threads()
    torch.set_num_threads(RESPOT_THREADS)
    try:
        again = _extract(extractor, imgs[pick], n_ch, batch_size=RESPOT_BATCH)
    finally:
        torch.set_num_threads(threads)
    respot = float((again - x[torch.as_tensor(pick)]).abs().max()) if len(pick) else 0.0

    import torchvision
    meta = {"dataset": dataset, "split": split, "backbone": bb, "imgsize": size,
            "feature_dim": int(x.shape[1]), "n": int(len(imgs)),
            "weights_url": getattr(extractor, "weights_url", None),
            "npz": os.path.basename(npz_path), "npz_sha256": sha256_file(npz_path, remember=True),
            "labels_sha1": hashlib.sha1(np.ascontiguousarray(labels).tobytes()).hexdigest(),
            # str(): torch.__version__ is a TorchVersion object, which torch.load(weights_only=True)
            # refuses to unpickle (found by the Colab gate, 12 December 2026).
            "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
            "cpu": _cpu(), "threads": threads, "batch_size": config.BATCH_SIZE, "chunk": CHUNK,
            "seconds": round(seconds, 1), "git_sha": config.git_sha(),
            "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "respot_max_abs_diff": respot, "respot": [RESPOT_N, RESPOT_BATCH, RESPOT_THREADS]}
    blob = {"x": x.contiguous(), "y": torch.from_numpy(labels.copy()), "meta": meta}
    _atomic_save(blob, dest, tmp_dir)
    side = dict(meta, bytes=os.path.getsize(dest), sha256=sha256_file(dest))
    with open(dest + ".json.part", "w") as f:
        json.dump(side, f, indent=1)
    os.replace(dest + ".json.part", dest + ".json")
    if os.path.exists(partial):
        os.remove(partial)
    log(f"  {os.path.basename(dest)}: {len(imgs)} images, {seconds / 60:.1f} min, "
        f"re-extraction max diff {respot:.2e}")
    return dest


# ------------------------------------------------------------------ verify and load
def verify_file(path):
    """The file matches its sidecar (bytes, SHA-256) and holds what its name says."""
    side = path + ".json"
    if not (os.path.exists(path) and os.path.exists(side)):
        return f"missing: {os.path.basename(path)}"
    with open(side) as f:
        s = json.load(f)
    if os.path.getsize(path) != s["bytes"]:
        return f"size differs: {os.path.basename(path)}"
    if sha256_file(path) != s["sha256"]:
        return f"SHA-256 differs: {os.path.basename(path)}"
    return None


_LOADED = {}


def load(dataset, backbone, imgsize, root=None):
    """{split: {"x", "y", "meta"}} for one dataset and setting. Keeps the last one in memory."""
    bb, size = resolve(backbone, imgsize)
    key = (dataset, bb, size, root or config.FEATURE_BANK)
    if key in _LOADED:
        return _LOADED[key]
    out = {}
    for split in SPLITS:
        path = bank_path(dataset, bb, size, split, root)
        if not os.path.exists(path):
            raise FileNotFoundError(f"feature bank missing: {path}. Build it first (stage-3 notebook).")
        blob = torch.load(path, map_location="cpu", weights_only=True)
        m = blob["meta"]
        if (m["dataset"], m["split"], m["backbone"], int(m["imgsize"])) != (dataset, split, bb, size):
            raise RuntimeError(f"{path}: its meta names {m['dataset']}/{m['split']}/{m['backbone']}/{m['imgsize']}")
        if blob["x"].shape != (m["n"], config.FEATURE_DIMS[bb]) or len(blob["y"]) != m["n"]:
            raise RuntimeError(f"{path}: shapes disagree with its meta")
        out[split] = blob
    _LOADED.clear()
    _LOADED[key] = out
    return out


def gather(dataset, regime, seed, backbone, imgsize, root=None):
    """
    The blob a per-seed cache would hold, from the bank:
    {"meta", "train_x", "train_y", "val_x", "val_y", "test_x", "test_y"} on CPU.

    meta is get_loaders' meta for this (dataset, regime, seed), plus "features"
    naming the bank. Draws no global random number.
    """
    bank = load(dataset, backbone, imgsize, root)
    bb, size = resolve(backbone, imgsize)
    full = str(regime) == "full"
    labels = {s: bank[s]["y"].numpy() for s in ("train", "val")}
    s = split_indices(labels, dataset, None if full else int(regime), int(seed),
                      config.BATCH_SIZE, full)
    tr = torch.as_tensor(s["train"], dtype=torch.long)
    va = torch.as_tensor(s["val"], dtype=torch.long)
    # The order the study's cache stores: its train loader's first-epoch permutation.
    g = torch.Generator().manual_seed(int(seed) * 100_003 + 0)
    order = torch.randperm(len(tr), generator=g)
    tr = tr[order]
    out = {"train_x": bank["train"]["x"][tr], "train_y": bank["train"]["y"][tr],
           "val_x": bank["val"]["x"][va], "val_y": bank["val"]["y"][va],
           "test_x": bank["test"]["x"], "test_y": bank["test"]["y"]}
    num_classes = len(medmnist.INFO[dataset]["label"])
    n_tr, n_va = len(s["train"]), len(s["val"])
    out["meta"] = {
        "dataset": dataset, "num_classes": num_classes, "regime": s["regime"],
        "seed": int(seed), "augment": config.AUGMENT_FROZEN,
        "hflip_allowed": bool(dataset not in getattr(config, "NO_HFLIP_DATASETS", ())),
        "n_train": int(n_tr), "n_val": int(n_va), "n_test": int(len(out["test_y"])),
        "train_class_counts": s["train_counts"], "val_class_counts": s["val_counts"],
        "val_train_ratio": round(n_va / max(n_tr, 1), 3),
        "features": {"backbone": bb, "imgsize": size},
    }
    return out
