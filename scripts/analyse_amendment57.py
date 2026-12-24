"""
AMENDMENT 57, PART B: WHERE DOES THE 100-EPOCH CAP BIND? Exploratory. No training.

    python scripts/analyse_amendment57.py --selection-dir <drive>/selections

WHY. Amendments 19 and 20 checked the cap in the main setting only. The other settings use other backbones and
rates up to ten times lower, and at n = 5 an epoch is one or two optimisation steps, so a run could stop before it
has converged. If the arms differ in how much they lose, a contrast at 100 epochs is partly about training time.

WHAT. Per setting, for the six learned-projection arms of the paper's main contrasts (in main also the random-start
VQC of part A), n = 5: the share of the 160 recorded runs whose validation-selected epoch is among the last 10 of
the 100 (Amendment 51 A's measure). A setting is LISTED if any arm's share is >= 25%. In a listed setting ALL its arms are run again with 1,000 epochs, so every
contrast compares arms with the same budget: lengthening only the arm that needed it would favour it.

OUTPUT. artifacts/batch_a57t.json: the table, the listed settings, and the units to re-execute (namespace, the
commit that recorded it, arm, dataset, and the exact run names), read by roles C7BQ and C7BC.
"""
import argparse
import importlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
ab = importlib.import_module("analyse_batch")
a51 = importlib.import_module("analyse_amendment51")
ARMS = (ab.VQC, ab.MATCHED, ab.SINE, ab.NOCNOT, ab.NOHEAD, ab.UNMIXED)


def arms_of(name):
    """The random-start VQC (part A) joins in the main setting, where it is run in any case."""
    return ARMS + ((ab.START,) if name == "main" else ())


RUNS = 4 * 40


def share_at_end(records):
    out = []
    for r in records:
        b, e = a51.epochs(r)
        if b is None or e is None:
            raise SystemExit(f"a run without its selected epoch: {r['keys']}")
        if e > a51.CAP:
            raise SystemExit(f"a run of {e} epochs is not of the 100-epoch protocol: {r['keys']}")
        out.append(a51.at_end(b, e))
    return sum(out) / len(out)


def build(ctx, rates, settings=ab.SETTINGS):
    table, units, listed = [], [], []
    for name in settings:
        here = []
        for arm in arms_of(name):
            ns, pred = ab.a57_side(name, arm, rates, False)
            picked = ab.pick(ctx, ns, pred, 5)
            recs = [r for d in sorted(picked) for _, r in sorted(picked[d].items())]
            if len(recs) != RUNS:
                raise SystemExit(f"{name} {arm}: {len(recs)} of {RUNS} runs at n = 5 in {ns} - finish its roles first")
            table.append({"setting": name, "arm": arm, "namespace": ns, "share_at_end": share_at_end(recs)})
            by = {}
            for r in recs:
                by.setdefault((str(r["git_sha"])[:8], r["keys"]["dataset"]), []).append(
                    ctx.shards.shard_name(ns, **r["keys"]))
            here += [{"setting": name, "arm": arm, "namespace": ns, "sha": sha, "dataset": d, "names": names}
                     for (sha, d), names in sorted(by.items())]
        if any(e["share_at_end"] >= a51.BINDS for e in table if e["setting"] == name):
            listed.append(name)
            units += here
    return {"table": table, "listed": listed, "units": units}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection-dir", required=True)
    args = ap.parse_args()
    ctx = ab.ft.Ctx()
    root = ctx.config.ARTIFACT_ROOT
    res = build(ctx, ab.Rates(args.selection_dir, root))
    print(f"AMENDMENT 57 B | sha={ctx.config.git_sha()[:8]} | share of the 160 runs at n = 5 whose best epoch is in the "
          f"last {a51.LAST} of {a51.CAP}")
    for e in res["table"]:
        print(f"  {e['setting']:5s} {e['arm']:24s} {e['share_at_end']:.2f}"
              + ("   <-- >= 25%" if e["share_at_end"] >= a51.BINDS else ""))
    print(f"LISTED (all its arms run again with 1,000 epochs): {res['listed'] or 'none'}; "
          f"{sum(len(u['names']) for u in res['units'])} runs")
    out = os.path.join(root, "batch_a57t.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"written: {out}")


if __name__ == "__main__":
    main()
