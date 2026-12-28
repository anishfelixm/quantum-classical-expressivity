"""
AMENDMENT 60, PART C: DOES THE 100-EPOCH CAP BIND FOR THE RANDOM-START CIRCUITS? Exploratory. No training.

    python scripts/analyse_amendment60.py --selection-dir <drive>/selections --a57t <drive>/batch/batch_a57t.json

WHY. Amendment 57 B checks the cap for the arms it named. Three circuits start from random angles (the VQC, the circuit
without CNOTs, the changed readout). A random start can need more epochs than a near-zero one, and if the three differ
in how much they lose, their comparison is partly about training time.

THE RULE (written before any of these runs exists). Per setting, n = 5, the share of each random-start circuit's 160 runs
whose selected epoch is among the last 10 of the 100 (Amendment 57 B's measure and its 25%). A setting is LISTED if
  (a) Z7T listed it: then the two new circuits are run with 1,000 epochs beside the arms Z7T lengthens; or
  (b) any random-start circuit reaches 25% there: then EVERY arm is, Amendment 57's seven and the two new ones.
Either way every arm of a listed setting has the same budget; lengthening only the arm that needed it would favour it.

OUTPUT. artifacts/batch_a60t.json: the table, the listed settings, those listed here for the first time, and the units
to re-execute, read by roles C9BQ and C9BC.
"""
import argparse
import importlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
a57 = importlib.import_module("analyse_amendment57")
ab, a51 = a57.ab, a57.a51
NEW = (ab.NOCNOT_U, ab.UNMIXED_U)
RANDOM = (ab.START,) + NEW


def build(ctx, rates, listed57, settings=ab.SETTINGS):
    table, units, listed, newly = [], [], [], []
    for name in settings:
        got = {arm: a57.arm_units(ctx, rates, name, arm) for arm in RANDOM}
        table += [{"setting": name, "arm": arm, "namespace": g["namespace"], "share_at_end": g["share_at_end"]}
                  for arm, g in got.items()]
        if name in listed57:
            arms = NEW
        elif any(g["share_at_end"] >= a51.BINDS for g in got.values()):
            arms = a57.ARMS + NEW
            newly.append(name)
        else:
            continue
        listed.append(name)
        for arm in arms:
            units += (got.get(arm) or a57.arm_units(ctx, rates, name, arm))["units"]
    return {"table": table, "listed": listed, "newly_listed": newly, "units": units}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection-dir", required=True)
    ap.add_argument("--a57t", required=True, help="Z7T's list")
    args = ap.parse_args()
    ctx = ab.ft.Ctx()
    root = ctx.config.ARTIFACT_ROOT
    res = build(ctx, ab.Rates(args.selection_dir, root), ab.read_json(args.a57t, "Z7T's list")["listed"])
    print(f"AMENDMENT 60 C | sha={ctx.config.git_sha()[:8]} | share of the 160 runs at n = 5 whose best epoch is in the last "
          f"{a51.LAST} of {a51.CAP}")
    for e in res["table"]:
        print(f"  {e['setting']:5s} {e['arm']:28s} {e['share_at_end']:.2f}"
              + ("   <-- >= 25%" if e["share_at_end"] >= a51.BINDS else ""))
    print(f"LISTED: {res['listed'] or 'none'} (first listed here: {res['newly_listed'] or 'none'}); "
          f"{sum(len(u['names']) for u in res['units'])} runs")
    out = os.path.join(root, "batch_a60t.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"written: {out}")


if __name__ == "__main__":
    main()
