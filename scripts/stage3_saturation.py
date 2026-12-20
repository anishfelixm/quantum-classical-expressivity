"""
STAGE 3 - SATURATION OF THE LEARNED PROJECTION (Amendment 37, section 2). Descriptive.

    python scripts/stage3_saturation.py --setting E6 --out-dir <drive>/saturation --part 1/8
    python scripts/stage3_saturation.py --setting E6 --out-dir <drive>/saturation --summary-only

Written on 12 December 2026, before any stage-3 run.

WHAT
----
For every run of the setting at n = 5 and n = 100 (every arm, learned and
frozen-PCA projection), the trained model is rebuilt from the weights its
re-execution saved (namespace C_<runs>, scripts/recorders.py), its test
features are taken from the setting's feature bank, and the four angles the
head receives, (pi/2) tanh(z), are measured with the definitions of
17_latent_saturation.py (E8):

    near_boundary_j = share of test images with |angle_j| > 0.95 (pi/2)
    n_active        = number of coordinates with near_boundary_j < 0.5

WHY
---
A larger backbone could push the inputs of the squash to its ends more often;
a null result would then mean "the inputs are stuck", not "there is no gain".
Reported beside the setting's predictions. It decides nothing: no test, no
threshold (Amendment 37).

MAIN SETTING'S ORIGINAL RUNS (--setting main_orig; Amendment 41, 15 December 2026;
corrected by the record of 16 December 2026)
-------------------------------------------------------------------------------------
The study's own 28-px runs (31_entangling_range, 43_new_arms) carry no bb/img keys
and were trained on the per-seed feature caches of the 10 October backup
(feature_cache_2026-10-10.tgz, built on the study's first machine). Their test
features are read here from those same files (--cache-dir, read-only; a missing
file is listed with its status and never built), and for a frozen-PCA run the
projection's pool from the same backup (<dataset>__rfull__s0.pt).

Why not the gate bank, as first written. Amendment 37's gate showed the bank
bit-identical to Amendment 35's per-seed caches, which were built on Colab. The 10
October caches differ from the bank by up to about 2e-3 (a check on one run per
dataset, 16 December: rebuilt from the 10 October cache every model reproduced its
stored predictions exactly; from the bank it missed by 3e-4 to 5e-3). The first
pass read the bank, and the integrity check below rejected 2,239 of its 2,240 runs;
none of its numbers is used (its files are kept apart, in superseded_bank/).

INTEGRITY
---------
A rebuilt model counts only if it reproduces the test probabilities its
re-execution stored within 1e-5 (Amendment 34's tolerance); otherwise the run
is listed with its status and left out of the means.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
import config                                                    # noqa: E402

BOUNDARY = 0.95                    # 17_latent_saturation.py
TOL = 1e-5
REGIMES = ("5", "100")


def saturation(z, scale):
    """17_latent_saturation.saturation, copied (tests/test_stage3.py checks they agree)."""
    near = (np.abs(z) > BOUNDARY * scale).mean(axis=0)
    q75, q25 = np.percentile(z, [75, 25], axis=0)
    return {"near_boundary": [float(x) for x in near],
            "iqr": [float(x) for x in (q75 - q25)],
            "std": [float(x) for x in z.std(axis=0)],
            "n_active": int((near < 0.5).sum())}


def label_of(k):
    bn = {"pca": " (frozen PCA)", "pca_scaled": " (frozen PCA, scaled)",
          "pca_common": " (frozen PCA, common divisor)"}.get(str(k.get("bn")), "")
    return f"{k['arm']}{bn} n={k['regime']}"


def multi_setting(ns):
    """Namespaces that hold runs of several settings: 53 and every run namespace of Amendments 43-49."""
    return ns in (config.A39_NS, config.A43_NS, config.A45_NS, config.A44_RERUN_NS, config.A46_NS, config.A47_NS,
                  config.A49_NS)


def file_key(S):
    """The file name part: the namespace, plus the setting when one namespace holds several."""
    return f"{S['runs']}_{S['name']}" if multi_setting(S["runs"]) else S["runs"]


FEATURES_ORIG = "10 October cache"


def head_gain(model):
    """quantum_vqc_gain (Amendment 46): the learned input gain of each circuit input, else None.

    Why saturation is still measured on (pi/2) tanh(z) for this arm (record of 20 December 2026). The
    squash is where an input can be pinned at its end; the gain acts after the squash and cannot un-pin it.
    Measured there, the arm is comparable with every other arm under one definition. The circuit's own
    angles (gain x angle) can pass pi/2, where a rotation wraps round rather than sticking, so "near the
    boundary" has no meaning for them; the gains are reported beside instead."""
    g = getattr(getattr(model, "head", None), "input_gain", None)
    return None if g is None else [float(x) for x in g.detach().double().cpu()]


def cache_split(cache_dir, dataset, regime, seed, split, dev):
    """(features of one split of a per-seed cache file, None), or (None, why). Read-only: never builds a file
    (building one would draw from the global random stream, and would not be the file the run read)."""
    import torch
    path = os.path.join(cache_dir, f"{dataset}__r{regime}__s{seed}.pt")
    if not os.path.exists(path):
        return None, "no cache file"
    blob = torch.load(path, map_location="cpu", weights_only=True)
    return blob[f"{split}_x"].to(dev), None


def out_file(out_dir, ns, part=None):
    return os.path.join(out_dir, f"stage3_saturation_{ns}" + (f".part{part}" if part else "") + ".json")


def run(S, out_dir, part):
    import torch
    import inspect
    import shards
    from data.medmnist_loader import num_classes_of
    from models.registry import build_arm
    import importlib
    m01 = importlib.import_module("01_frozen_backbone_ablation")
    ns, cns = S["runs"], "C_" + S["runs"]
    i, K = (int(x) for x in part.split("/"))
    a3 = importlib.import_module("analyse_stage3")
    recs = sorted((r for r in shards.load_all(cns) if str(r["keys"]["regime"]) in REGIMES
                   and a3.setting_keys_ok(r["keys"], S)),          # one setting (namespace 53 holds five)
                  key=lambda r: shards.shard_name(ns, **r["keys"]))
    mine = recs[i - 1::K]
    path = out_file(out_dir, file_key(S), f"{i}of{K}")
    done = {}
    if os.path.exists(path):
        with open(path) as f:
            done = json.load(f)
    accepted = inspect.signature(build_arm).parameters
    dev = config.DEVICE
    t0 = time.time()
    print(f"SATURATION {S['name']} | {cns} | part {part}: {len(mine)} runs, {len(done)} done", flush=True)
    for j, r in enumerate(mine, 1):
        k = r["keys"]
        name = shards.shard_name(ns, **k)
        if name in done:
            continue
        e = {"label": label_of(k), "dataset": k["dataset"], "seed": int(k["seed"])}
        if S.get("cache_dir"):
            e["features"] = FEATURES_ORIG
        rr = r.get("recorded") or {}
        wfile = os.path.join(config.ARTIFACT_ROOT, rr.get("weights_file", ""))
        if not rr.get("weights_file") or not os.path.exists(wfile):
            done[name] = dict(e, status="no weights file")
            continue
        seed, C, c = int(k["seed"]), num_classes_of(k["dataset"]), r.get("config", {})
        bb = str(k["bb"]) if "bb" in k else None
        img = int(k["img"]) if "img" in k else None
        config.set_determinism(seed)
        args = dict(n_layers=c.get("n_layers"), seed=seed, build_backbone=False,
                    use_tanh=c.get("use_tanh"), angle_scale=c.get("angle_scale"),
                    bottleneck_policy=c.get("bottleneck_policy"), head_rank=c.get("head_rank"))
        args = {a: v for a, v in args.items() if a in accepted and v is not None}
        if bb is not None and "bb" in k:
            args["feature_dim"] = config.FEATURE_DIMS[bb]
        model = build_arm(k["arm"], d=4, num_classes=C, **args).to(dev)
        if c.get("bottleneck_policy") in ("pca", "pca_scaled", "pca_common"):
            if S.get("cache_dir"):             # main_orig: the pool of the same backup
                pool, why = cache_split(S["cache_dir"], k["dataset"], "full", m01.POOL_SEED, "train", dev)
                if why:
                    done[name] = dict(e, status="no pool " + why)
                    continue
                model.fit_bottleneck(pool)
            else:
                model.fit_bottleneck(m01.get_pool_features(k["dataset"], backbone=bb, imgsize=img))
        sd = torch.load(wfile, map_location=dev, weights_only=True)
        missing = [n for n, p in model.named_parameters() if p.requires_grad and n not in sd]
        unexpected = [n for n in sd if n not in model.state_dict()]
        if missing or unexpected:
            done[name] = dict(e, status="weights do not match the model", missing=missing, unexpected=unexpected)
            continue
        model.load_state_dict(sd, strict=False)
        model.eval()
        if S.get("cache_dir"):                 # main_orig: the files the run trained on
            test_x, why = cache_split(S["cache_dir"], k["dataset"], str(k["regime"]), seed, "test", dev)
            if why:
                done[name] = dict(e, status=why)
                continue
        else:
            loaders, _ = m01.get_features(k["dataset"], str(k["regime"]), seed, bb, img)
            test_x = loaders["test"].feats
        with torch.no_grad():
            logits, z = model.forward_from_features(test_x, return_latent=True)
            P = torch.softmax(logits, dim=1).double().cpu().numpy()
        stored, labels = shards.load_predictions(cns, **k)
        if stored is None or stored.shape != P.shape:
            done[name] = dict(e, status="no comparable stored predictions")
            continue
        diff = float(np.abs(np.asarray(stored, dtype=np.float64) - P).max())
        e.update(integrity_max_abs_prob_diff=diff, angle_scale=float(model.angle_scale),
                 status="ok" if diff <= TOL else f"integrity check failed ({diff:.2e} > {TOL:.0e})",
                 **saturation(z.cpu().numpy(), float(model.angle_scale)))
        g = head_gain(model)
        if g is not None:
            e["input_gain"] = g
        done[name] = e
        if j % 25 == 0 or j == len(mine):
            _save(done, path)
            rate = j / max(time.time() - t0, 1e-9)
            print(f"  [{j}/{len(mine)}] {e['label']} {k['dataset']} s={seed} n_active {e.get('n_active')} "
                  f"integrity {diff:.1e}  ({(len(mine) - j) / rate / 60:.0f} min left)", flush=True)
        del model
    _save(done, path)
    print("done", flush=True)


def _save(done, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(done, f, indent=0)
    os.replace(path + ".tmp", path)


def summary(S, out_dir):
    ns = file_key(S)
    done = {}
    for p in sorted(glob.glob(out_file(out_dir, ns, "*of*"))):
        with open(p) as f:
            done.update(json.load(f))
    if S["name"] == "main_orig":               # only entries read from the 10 October cache count
        done = {n: (e if e.get("features") == FEATURES_ORIG else dict(e, status="superseded (gate bank)"))
                for n, e in done.items()}
    from collections import Counter, defaultdict
    status = Counter(e["status"].split(" (")[0] for e in done.values())
    by = defaultdict(list)
    for e in done.values():
        if e["status"] == "ok":
            by[e["label"]].append(e)
    summ = {}
    print(f"SATURATION, learned and frozen-PCA projections, {S['name']} ({ns}); descriptive (Amendment 37)")
    print(f"runs: {dict(status)}")
    for label in sorted(by):
        es = by[label]
        summ[label] = {"runs": len(es), "mean_n_active": float(np.mean([x["n_active"] for x in es])),
                       "mean_near_boundary": [float(v) for v in np.mean([x["near_boundary"] for x in es], axis=0)],
                       "share_all_four_active": float(np.mean([x["n_active"] == 4 for x in es]))}
        s = summ[label]
        print(f"  {label:44s} mean n_active {s['mean_n_active']:.2f}  all four active {s['share_all_four_active']:.2f}"
              f"  ({s['runs']} runs)")
        gains = [x["input_gain"] for x in es if "input_gain" in x]
        if gains:                               # quantum_vqc_gain: the learned gains, beside (descriptive)
            G = np.abs(np.asarray(gains, dtype=np.float64))
            s["mean_abs_input_gain"] = [float(v) for v in G.mean(axis=0)]
            s["median_abs_input_gain"] = float(np.median(G))
            print(f"  {'':44s} input gain |g|: mean per input {np.round(G.mean(axis=0), 3).tolist()}, "
                  f"median {np.median(G):.3f}")
    worst = max((e.get("integrity_max_abs_prob_diff") or 0.0) for e in done.values()) if done else None
    out = out_file(out_dir, ns)
    with open(out + ".tmp", "w") as f:
        json.dump({"setting": S["name"], "summary": summ, "status": dict(status), "worst_integrity": worst,
                   "features": FEATURES_ORIG if S["name"] == "main_orig" else "feature bank of the setting",
                   "boundary": BOUNDARY, "regimes": list(REGIMES), "git_sha": config.git_sha(),
                   "note": "descriptive (Amendment 37); decides nothing"}, f, indent=1)
    os.replace(out + ".tmp", out)
    print(f"written: {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=["main", "main_orig", "E6", "E1", "E2", "E5"])
    ap.add_argument("--ns", default=None, help="namespace (default the setting's runs; Amendment 39: 53_pca_scaled)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--part", default="1/1")
    ap.add_argument("--cache-dir", default=None,
                    help="main_orig only: the extracted 10 October per-seed caches (read-only)")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    if args.setting == "main":
        S = {"backbone": config.A39_MAIN["backbone"], "imgsize": config.A39_MAIN["imgsize"],
             "runs": config.A39_NS, "name": "main"}
    elif args.setting == "main_orig":
        if not args.ns:
            raise SystemExit("--setting main_orig needs --ns (31_entangling_range or 43_new_arms)")
        if not args.summary_only and not (args.cache_dir and os.path.isdir(args.cache_dir)):
            raise SystemExit("--setting main_orig needs --cache-dir: the extracted 10 October caches")
        S = {"backbone": None, "imgsize": None, "runs": args.ns, "name": "main_orig",
             "cache_dir": args.cache_dir}
    else:
        if args.cache_dir:
            raise SystemExit("--cache-dir is for --setting main_orig only")
        S = dict(config.STAGE3_SETTINGS[args.setting], name=args.setting)
    if args.ns:
        S["runs"] = args.ns
    if not args.summary_only:
        run(S, args.out_dir, args.part)
    else:
        summary(S, args.out_dir)


if __name__ == "__main__":
    main()
