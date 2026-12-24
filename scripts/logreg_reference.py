"""
AMENDMENT 55, PART A (REFERENCE): LOGISTIC REGRESSION ON THE FULL FROZEN FEATURES. Exploratory, descriptive.

    python scripts/logreg_reference.py --setting E5 [--part 1/8] [--cache-dir <10 October caches>, main only]
    python scripts/logreg_reference.py --setting E5 --verify     (fit again; every run must be bit-identical)

WHY. Every model of the study passes four numbers to its classifier. The plain alternative a reader would try
first uses all the features (256, 1,024 or 768) and no bottleneck. This shows what the four-dimensional models
give up. It is NOT a head and NOT parameter-matched, and it enters no test.

HOW, AND WHY IT IS FAIR. The same frozen features, n-shot training images, validation images, test images and
seeds as every other arm (main: the 10 October cache; an E-setting: its bank). Features are standardised with the
training images' mean and standard deviation (a constant feature is left at zero). L2-regularised multinomial
logistic regression (scikit-learn, lbfgs), C in 1e-4 ... 1e2 by decades, chosen per run by validation AUC, ties to
the smaller C: the validation images every other arm uses for its checkpoint. The model is trained on the
training images only. Test images are scored once, by the chosen model. There is no random draw.

Records: namespace 77_logreg, arm "logreg", dim = the feature width, st = the setting; predictions saved.
"""
import argparse
import importlib
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
NS, ARM = "77_logreg", "logreg"
C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
REGIMES = ("5", "10", "20", "50", "100")


def fit(train, val, test, C):
    """train, val, test: (features, labels). Returns (test probabilities, chosen C, validation AUC per C)."""
    from sklearn.linear_model import LogisticRegression
    from train.metrics import _roc_auc
    x, y = np.asarray(train[0], np.float64), np.asarray(train[1]).astype(int)
    mu, sd = x.mean(0), x.std(0)
    keep = sd > 1e-12

    def z(a):
        return (np.asarray(a, np.float64)[:, keep] - mu[keep]) / sd[keep]
    if sorted(set(y)) != list(range(C)):
        raise RuntimeError("a class is missing from the training images")
    best, val_auc = None, {}
    for c in C_GRID:
        m = LogisticRegression(C=c, max_iter=10000).fit(z(x), y)
        a = float(_roc_auc(np.asarray(val[1]).astype(int), m.predict_proba(z(val[0])), C))
        val_auc[f"{c:.0e}"] = a
        if best is None or a > best[0]:                 # strict: a tie keeps the smaller C
            best = (a, c, m)
    return best[2].predict_proba(z(test[0])), best[1], val_auc


def main():
    import config
    import shards
    import torch
    from data.medmnist_loader import num_classes_of
    from train.metrics import compute_metrics
    ab = importlib.import_module("analyse_batch")
    m01 = importlib.import_module("01_frozen_backbone_ablation")
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=ab.SETTINGS)
    ap.add_argument("--part", default="1/1")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    S = ab.setting(a.setting, cache=True)
    i, K = (int(v) for v in a.part.split("/"))
    todo = [(d, n, s) for d in config.DATASETS for n in REGIMES for s in ab.confirmatory_seeds()][i - 1::K]
    new = same = 0
    for d, n, s in todo:
        if a.setting == "main":
            f = os.path.join(a.cache_dir or "", f"{d}__r{n}__s{s}.pt")
            if not a.cache_dir or not os.path.exists(f):
                raise SystemExit(f"main reads the 10 October cache: {f} not found")
            b = torch.load(f, map_location="cpu", weights_only=True)
            get = {sp: (b[f"{sp}_x"].cpu().numpy(), b[f"{sp}_y"].cpu().numpy().ravel()) for sp in ("train", "val", "test")}
        else:
            L, _ = m01.get_features(d, n, s, S["backbone"], S["imgsize"])
            get = {sp: (L[sp].feats.cpu().numpy(), L[sp].labels.cpu().numpy().ravel()) for sp in ("train", "val", "test")}
        C = num_classes_of(d)
        keys = dict(dataset=d, regime=n, dim=get["train"][0].shape[1], seed=s, arm=ARM, st=a.setting)
        if shards.exists(NS, **keys) and not a.verify:
            continue
        P, c, val_auc = fit(get["train"], get["val"], get["test"], C)
        P = np.asarray(P, np.float32)
        y = get["test"][1].astype(int)
        if a.verify:
            Q, yq = shards.load_predictions(NS, **keys)
            if Q is None or not np.array_equal(np.asarray(Q, np.float32), P) or not np.array_equal(yq, y):
                raise SystemExit(f"NOT IDENTICAL: {keys}")
            same += 1
            continue
        pf = shards.save_predictions(NS, y, P, **keys)
        shards.write(NS, {"test_metrics": compute_metrics(y, P.argmax(1), P, C), "chosen_C": c, "val_auc_by_C": val_auc,
                          "predictions_file": pf}, **keys)
        new += 1
    print(f"{NS} {a.setting} part {a.part}: " + (f"{same} of {len(todo)} runs IDENTICAL" if a.verify
                                                   else f"{new} new runs, {len(todo) - new} already there"))


if __name__ == "__main__":
    main()
