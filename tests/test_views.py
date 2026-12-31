"""The unclipped views: each analysis builds only what it reads, and a checked view is made again from its saved links."""
import importlib
import json
import os
import shutil
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", x) for x in ("scripts", "src")]
ab = importlib.import_module("analyse_batch")


class _Rates:
    seldir = root = "/nonexistent"

    def lr42(self):
        return {ab.SINE: 1e-2, ab.NOCNOT: 1e-2}

    def learned(self, name, arm):
        return 1e-2

    def pca(self, name, arm):
        return 1e-2

    def batch(self, ns, name, label):
        return 3e-2


MAIN = {"31_entangling_range", "32_squash", "43_new_arms", "53_pca_scaled"}


@pytest.mark.parametrize("family", ["a43", "a44a", "a44r", "a45", "a46p1", "a46p3", "a47", "a49a", "a55a", "a55b", "a55c", "a55f"])
def test_views_are_what_the_groups_open(family):
    names = ["main"] if family == "a55f" else [s for s in ab.SETTINGS if not (family == "a49a" and s == "main")]
    for name in names:
        got = ab.views_of(family, name, _Rates())
        opened = {ns for g in ab.FAMILIES[family](name, _Rates(), True).values() for ns, _ in g[2].values()}
        assert opened - {"77_logreg"} == {"X_" + x for x in got} and got  # views only
        recorded = {ns for g in ab.FAMILIES[family](name, _Rates(), False).values() for ns, _ in g[2].values()}
        assert recorded - {"77_logreg"} == set(got)                             # and the same sources as the recorded pass


def test_fresh_seeds_need_two_views_only():
    assert ab.views_of("a55f", "main", _Rates()) == ["44_fresh_seeds", "76_nohead_fresh"]


def test_five_settings_share_is_the_union():
    want = set().union(*(ab.views_of("a55c", s, _Rates()) for s in ab.SETTINGS))
    assert set(ab.views_of("a55s", None, _Rates())) == want


def _cell(tmp, built):
    nb = json.load(open(os.path.join(HERE, "..", "scripts", "b43_colab.ipynb")))
    s = "".join(nb["cells"][8]["source"])
    i, j = s.index("    VIEWD = "), s.index("    def fam(family")
    src = "\n".join(l[4:] for l in s[i:j].split("\n")).replace("/content/drive/", str(tmp) + "/drive/")
    g = {"os": os, "json": json, "shutil": shutil, "OUT": str(tmp / "drive"), "ART": str(tmp / "art"), "PY": "python",
         "SELD": "sel", "ROLE": "Zx", "warm": lambda folder, root=None: None}      # reading ahead changes no value

    def sh(cmd, log=None):
        if "--list-views" in cmd:
            return "note\nVIEWS 10_a\n"
        ns = cmd.split("--build ")[1]
        built.append(ns)
        for sub in ("shards", "predictions"):
            d = tmp / "art" / sub / f"X_{ns}"
            shutil.rmtree(d, ignore_errors=True)
            os.makedirs(d)
            for k in range(3):
                src_ns = "CU_" + ns if k == 0 else ns           # run 0 was clipped
                os.symlink(tmp / "drive" / sub / src_ns / f"{k}.json", d / f"{k}.json")
        return ""

    g["sh"] = sh
    exec(src, g)
    return g


def test_a_checked_view_is_made_again_and_a_changed_source_is_not(tmp_path):
    for sub in ("shards", "predictions"):
        for ns, n in (("10_a", 3), ("C_10_a", 3), ("CU_10_a", 1)):
            os.makedirs(tmp_path / "drive" / sub / ns)
            for k in range(n):
                (tmp_path / "drive" / sub / ns / f"{k}.json").write_text(ns)
            os.makedirs(tmp_path / "art" / sub, exist_ok=True)
            os.symlink(tmp_path / "drive" / sub / ns, tmp_path / "art" / sub / ns)
    built = []
    _cell(tmp_path, built)["views_for"]("f", ["main", "E1"])
    assert built == ["10_a"]                                    # once in a session, whatever the settings
    for sub in ("shards", "predictions"):
        shutil.rmtree(tmp_path / "art" / sub / "X_10_a")        # a new session
    _cell(tmp_path, built)["views_for"]("f", ["main"])
    d = tmp_path / "art" / "shards" / "X_10_a"
    assert built == ["10_a"] and [(d / f"{k}.json").read_text() for k in range(3)] == ["CU_10_a", "10_a", "10_a"]
    (tmp_path / "drive" / "shards" / "CU_10_a" / "2.json").write_text("one more unclipped run")
    _cell(tmp_path, built)["views_for"]("f", ["main"])
    assert built == ["10_a", "10_a"]                            # the numbers changed: checked and built again
