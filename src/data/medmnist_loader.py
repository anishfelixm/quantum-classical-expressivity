"""
MedMNIST loader - GPU-resident pipeline.

WHY THIS IS NOT A TORCH DataLoader
----------------------------------
Measured on the project hardware (bloodmnist, 800 training images, batch 32):

    data loading only      28.03 s/epoch
    loading + fwd/bwd      32.58 s/epoch
    GPU compute alone       0.89 s/epoch-equivalent

97% of wall-clock was CPU data preparation. Scaled to the full sweep that is
~150 days of compute to do ~5 days of arithmetic.

The cause: MedMNIST stores 28x28 images, ResNet-18 wants 224x224, and the old
pipeline performed that upsample on a single CPU thread for every image, every
epoch, every run - the identical interpolation repeated millions of times.

The fix: raw images are tiny (a 900-image scarcity subset is 2.1 MB as uint8;
PathMNIST's full test split is 17 MB). Load the entire split onto the GPU once
as uint8 at native resolution, then do augment -> upsample -> normalize on the
GPU per batch. DataLoader leaves the hot path completely.

Adding num_workers would have parallelised work that should not happen at all.

EXPERIMENTAL PROPERTIES PRESERVED FROM THE PREVIOUS VERSION
-----------------------------------------------------------
- Stratified shots-per-class sampling (a class is never dropped)
- Validation subsampled to match training scarcity, capped by availability
- Seed-reproducible subsets, shuffling, and augmentation
- No final batch of size 1 (BatchNorm1d raises on it)
"""
import numpy as np
import torch
import torch.nn.functional as F
import medmnist

import config


# ------------------------------------------------------------------ helpers
def _labels_of(ds) -> np.ndarray:
    return np.asarray(ds.labels).ravel()


def _raw_images(ds) -> torch.Tensor:
    """Native-resolution uint8 tensor [N, C, H, W]. No resize, no normalize."""
    imgs = np.asarray(ds.imgs)
    if imgs.ndim == 3:                      # [N,H,W] grayscale
        imgs = imgs[:, :, :, None]
    return torch.from_numpy(imgs).permute(0, 3, 1, 2).contiguous()


def _stratified(labels, n_per_class, num_classes, rng):
    idx, realised = [], []
    for c in range(num_classes):
        cls = np.where(labels == c)[0]
        take = min(n_per_class, len(cls))
        if take:
            idx.extend(rng.choice(cls, size=take, replace=False).tolist())
        realised.append(int(take))
    return np.array(sorted(idx)), realised


def _proportional(labels, cap, num_classes, rng):
    n = len(labels)
    if cap is None or cap >= n:
        return np.arange(n), np.bincount(labels, minlength=num_classes).tolist()
    idx, realised = [], []
    for c in range(num_classes):
        cls = np.where(labels == c)[0]
        take = min(max(1, int(round(len(cls) * cap / n))), len(cls))
        idx.extend(rng.choice(cls, size=take, replace=False).tolist())
        realised.append(int(take))
    return np.array(sorted(idx)), realised


def _drop_singleton(idx, batch_size):
    return idx[:-1] if (len(idx) > 2 and len(idx) % batch_size == 1) else idx


# ------------------------------------------------------------------ batching
class GPUBatches:
    """
    Iterable yielding (x, y) with x already normalized at 224x224 on device.

    Augmentation is per-sample (not per-batch) and runs as a single batched
    affine warp, so it costs microseconds instead of a Python loop.
    """

    def __init__(self, images_u8, labels, batch_size, shuffle, augment,
                 device, seed, n_channels, allow_hflip=True):
        self.images = images_u8.to(device, non_blocking=True)
        self.labels = labels.to(device, non_blocking=True)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.augment = augment
        self.device = device
        self.n_channels = n_channels
        self.allow_hflip = allow_hflip
        self.epoch = 0
        self._seed = seed
        self._mean = torch.tensor(config.NORM_MEAN, device=device).view(1, 3, 1, 1)
        self._std = torch.tensor(config.NORM_STD, device=device).view(1, 3, 1, 1)

    def __len__(self):
        return (len(self.labels) + self.batch_size - 1) // self.batch_size

    @property
    def n_samples(self):
        return len(self.labels)

    def _augment(self, x, g):
        """
        Random rotation, plus horizontal flip WHERE ANATOMICALLY VALID.

        Horizontal flip is standard for natural images and wrong for chest
        radiographs. Mirroring a chest X-ray moves the heart to the right side,
        which is situs inversus - a rare congenital condition, not a benign
        view of the same patient. Training on mirrored chests teaches the model
        that laterality carries no information, and medical-imaging reviewers
        raise this specifically.

        Flip is therefore disabled for the datasets listed in
        config.NO_HFLIP_DATASETS. Rotation is kept everywhere: +/-10 degrees is
        within normal patient-positioning variation for every modality here.
        """
        b = x.size(0)
        if self.allow_hflip:
            flip = torch.rand(b, generator=g).to(self.device) < 0.5
            x = torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)

        deg = (torch.rand(b, generator=g) * 2 - 1) * 10.0     # +/- 10 degrees
        th = (deg * torch.pi / 180.0).to(self.device)
        cos, sin = torch.cos(th), torch.sin(th)
        mat = torch.zeros(b, 2, 3, device=self.device, dtype=x.dtype)
        mat[:, 0, 0], mat[:, 0, 1] = cos, -sin
        mat[:, 1, 0], mat[:, 1, 1] = sin, cos
        grid = F.affine_grid(mat, x.shape, align_corners=False)
        return F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")

    def _to_input(self, x):
        """
        Native-resolution [0,1] tensor -> normalised network input.

        Split out of _prepare so the noise sweep can corrupt images BEFORE this
        step. The operations and their order are unchanged, so every training
        and evaluation batch is bit-identical to what it was before the split.
        """
        # Upsample on GPU. This is the operation that cost 28 s/epoch on CPU.
        x = F.interpolate(x, size=(config.IMAGE_SIZE, config.IMAGE_SIZE),
                          mode="bilinear", align_corners=False)
        if self.n_channels == 1:
            x = x.repeat(1, 3, 1, 1)
        return (x - self._mean) / self._std

    def _prepare(self, imgs_u8, g):
        x = imgs_u8.float().div_(255.0)
        if self.augment:
            x = self._augment(x, g)
        return self._to_input(x)

    def iter_with_sensor_noise(self, sigma, seed):
        """
        Yield (input, label) batches with additive Gaussian sensor noise applied
        at the image's NATIVE resolution and NATIVE channel count.

        WHY THIS REPLACES noise.add_gaussian_noise FOR THE NOISE SWEEP. The
        previous sweep corrupted the tensor AFTER _prepare, which had already
        (1) upsampled 28x28 -> 224x224 and (2) replicated grayscale to three
        channels. That produced
            - 64 independent noise draws per native pixel (8x8 upsampling), and
            - 3 independent draws per pixel on grayscale sets (BreastMNIST,
              PneumoniaMNIST), where a real single-channel sensor produces one.
        The ResNet stem (7x7 stride-2 conv, then max-pool) averages most of that
        high-frequency noise away, so every arm looked more robust than it would
        be to sensor noise of the same sigma. The comparison between arms stayed
        fair - all arms saw identical corruption - but the quantity measured was
        not sensor noise.

        Here the physical order is respected: a sensor records at native
        resolution, noise enters there, and only then does the pipeline upsample.

        RNG PARITY. The generator is seeded explicitly and batches are taken in
        fixed order, so every arm evaluated with the same (sigma, seed) sees
        bit-identical corrupted inputs.
        """
        g = torch.Generator(device=self.device).manual_seed(int(seed))
        n = len(self.labels)
        order = torch.arange(n, device=self.device)
        for i in range(0, n, self.batch_size):
            sel = order[i:i + self.batch_size]
            x = self.images[sel].float().div(255.0)
            if sigma > 0:
                eps = torch.randn(x.shape, generator=g, device=self.device,
                                  dtype=x.dtype)
                x = torch.clamp(x + eps * sigma, 0.0, 1.0)
            yield self._to_input(x), self.labels[sel]

    def __iter__(self):
        # Seeded per epoch: reproducible, and different shuffling each epoch.
        g = torch.Generator().manual_seed(self._seed * 100_003 + self.epoch)
        n = len(self.labels)
        order = (torch.randperm(n, generator=g).to(self.device)
                 if self.shuffle else torch.arange(n, device=self.device))
        for i in range(0, n, self.batch_size):
            sel = order[i:i + self.batch_size]
            yield self._prepare(self.images[sel], g), self.labels[sel]
        self.epoch += 1


# ------------------------------------------------------------------ indices
def split_indices(labels, dataset_name, n_per_class=None, seed=42, batch_size=None,
                  full_data=False):
    """
    Which images of each split a run uses: the one place this is decided.

    labels: {"train": array, "val": array, ...} of integer class labels.
    Returns {"train", "val": index arrays (sorted), "train_counts",
    "val_counts": realised per-class counts, "regime": the meta string}.

    Moved out of get_loaders unchanged on 12 December 2026 (stage 3), so that a
    feature bank (src/feature_bank.py) selects exactly the images the study's
    per-seed caches hold, from labels alone. The random draws are the same calls
    in the same order on the same generator, so every earlier subset is
    unchanged; tests/test_stage3.py checks this against a copy of the previous
    code.
    """
    batch_size = batch_size or config.BATCH_SIZE
    num_classes = len(medmnist.INFO[dataset_name]["label"])
    y_tr = np.asarray(labels["train"]).ravel()
    y_va = np.asarray(labels["val"]).ravel()
    rng = np.random.default_rng(seed)

    if full_data:
        cap = config.FULL_DATA_CAP.get(dataset_name)
        tr_idx, tr_counts = _proportional(y_tr, cap, num_classes, rng)
        va_idx = np.arange(len(y_va))
        va_counts = np.bincount(y_va, minlength=num_classes).tolist()
        regime = f"full(cap={cap})" if cap else "full"
    else:
        if n_per_class is None:
            raise ValueError("n_per_class required when full_data=False")
        tr_idx, tr_counts = _stratified(y_tr, n_per_class, num_classes, rng)
        va_idx, va_counts = _stratified(
            y_va, config.VAL_MULTIPLIER * n_per_class, num_classes, rng)
        regime = f"{n_per_class}/class"

    tr_idx = _drop_singleton(tr_idx, batch_size)
    return {"train": tr_idx, "val": va_idx, "train_counts": tr_counts,
            "val_counts": va_counts, "regime": regime}


# ------------------------------------------------------------------ public
def get_loaders(dataset_name: str,
                n_per_class: int = None,
                seed: int = 42,
                batch_size: int = None,
                augment: bool = False,
                full_data: bool = False,
                device=None):
    """Returns (train, val, test, meta). Signature unchanged from the CPU version."""
    batch_size = batch_size or config.BATCH_SIZE
    device = device or config.DEVICE

    info = medmnist.INFO[dataset_name]
    DataClass = getattr(medmnist, info["python_class"])
    num_classes = len(info["label"])
    n_channels = info["n_channels"]

    splits = {s: DataClass(split=s, download=True, root=config.DATA_CACHE)
              for s in ("train", "val", "test")}
    y = {s: _labels_of(d) for s, d in splits.items()}
    x = {s: _raw_images(d) for s, d in splits.items()}

    s = split_indices(y, dataset_name, n_per_class, seed, batch_size, full_data)
    tr_idx, tr_counts = s["train"], s["train_counts"]
    va_idx, va_counts = s["val"], s["val_counts"]
    regime = s["regime"]

    # Laterality matters for radiographs; see GPUBatches._augment.
    allow_hflip = dataset_name not in getattr(config, "NO_HFLIP_DATASETS", ())

    def make(split, idx, shuffle, aug):
        return GPUBatches(x[split][idx],
                          torch.from_numpy(y[split][idx]).long(),
                          batch_size, shuffle, aug, device, seed, n_channels,
                          allow_hflip=allow_hflip)

    train = make("train", tr_idx, True, augment)
    val = make("val", va_idx, False, False)
    test = make("test", np.arange(len(y["test"])), False, False)

    meta = {
        "dataset": dataset_name,
        "num_classes": num_classes,
        "regime": regime,
        "seed": seed,
        "augment": augment,
        "hflip_allowed": bool(allow_hflip),
        "n_train": int(len(tr_idx)),
        "n_val": int(len(va_idx)),
        "n_test": int(len(y["test"])),
        "train_class_counts": tr_counts,
        "val_class_counts": va_counts,
        # >1 means model selection sees more labels than training does.
        # Reported, not hidden.
        "val_train_ratio": round(len(va_idx) / max(len(tr_idx), 1), 3),
    }
    return train, val, test, meta


def num_classes_of(dataset_name: str) -> int:
    return len(medmnist.INFO[dataset_name]["label"])
