"""The notebook's reading of a namespace from Drive (30 December 2026): 32 files at a time in place of one after another.
The values must be those that opening every file gives, also while files are being written."""
import glob
import json
import os
import time

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


@pytest.fixture
def nb(tmp_path):
    cell = "".join(json.load(open(os.path.join(HERE, "..", "scripts", "b43_colab.ipynb")))["cells"][1]["source"])
    g = {}
    exec(cell, g)
    g["OUT"] = str(tmp_path)
    return g


def _put(root, ns, i, **r):
    d = root / "shards" / ns
    d.mkdir(parents=True, exist_ok=True)
    rec = dict({"git_sha": "abc", "keys": {"arm": "linear", "seed": i, "lr": "1e-02"}}, **r)
    (d / f"{ns}__arm{rec['keys']['arm']}__seed{i}.json").write_text(json.dumps(rec))


def test_same_values_as_one_by_one(nb, tmp_path):
    for i in range(200):
        _put(tmp_path, "58_x", i, git_sha="abc" if i else "def", keys={"arm": "linear" if i % 2 else "quantum_vqc", "seed": i % 5})
        _put(tmp_path, "C_58_x", i, replay_check={"verdict": "IDENTICAL (bit for bit)" if i % 7 else "DIFFERENT"})
    assert nb["shas_of"]("58_x") == {"abc", "def"}
    files = [json.load(open(f)) for f in glob.glob(f"{tmp_path}/shards/58_x/*.json")]
    for where in ({}, {"arm": "linear"}, {"seed": 3}, {"seed": [1, 2]}, {"arm": ["linear"], "seed": "4"}):
        want = sum(all(str(r["keys"][k]) in [str(x) for x in (v if isinstance(v, list) else [v])] for k, v in where.items())
                   for r in files)
        assert nb["count"]("58_x", **where) == want, where
    assert nb["verdicts"]("C_58_x") == {"IDENTICAL": 171, "DIFFERENT": 29}
    assert nb["verdicts"]("C_none") == {} and nb["count"]("none") == 0 and nb["shas_of"]("none") == set()


def test_only_final_values_are_kept(nb, tmp_path):
    _put(tmp_path, "C_a", 1, replay_check={"verdict": "DIFFERENT"})
    _put(tmp_path, "C_a", 2, replay_check={"verdict": "IDENTICAL"})
    (tmp_path / "shards" / "C_a" / "C_a__armlinear__seed3.json").write_text("{half a file")
    assert nb["verdicts"]("C_a") == {"DIFFERENT": 1, "IDENTICAL": 1, "unreadable": 1}
    _put(tmp_path, "C_a", 1, replay_check={"verdict": "IDENTICAL"})                    # run again: read again
    _put(tmp_path, "C_a", 3, replay_check={"verdict": "IDENTICAL"})
    _put(tmp_path, "C_a", 4, replay_check={"verdict": "IDENTICAL"})
    assert nb["verdicts"]("C_a") == {"IDENTICAL": 4}
    os.remove(tmp_path / "shards" / "C_a" / "C_a__armlinear__seed4.json")              # moved away: no longer counted
    assert nb["verdicts"]("C_a") == {"IDENTICAL": 3}
    (tmp_path / "shards" / "a").mkdir()
    (tmp_path / "shards" / "a" / "a__armlinear__seed3.json").write_text("{half")
    with pytest.raises(AssertionError):
        nb["shas_of"]("a")


def test_files_are_read_side_by_side(nb):
    t = time.time()
    assert nb["in_parallel"](lambda x: (time.sleep(.05), x)[1], list(range(64)), "x") == list(range(64))
    assert time.time() - t < 1.6                                                       # one by one: 3.2 s


def test_warm_reads_a_linked_folder_once(nb, tmp_path):
    """The analyses open files through links in the artifact folder; a folder is read once, wherever its link leads."""
    seen, art = [], tmp_path / "art" / "predictions"
    nb["in_parallel"] = lambda fn, paths, what, workers=32: seen.append(([fn(p) for p in paths], len(paths), what))
    drive = tmp_path / "predictions" / "53_x"
    drive.mkdir(parents=True)
    art.mkdir(parents=True)
    for i in range(5):
        (drive / f"{i}.npz").write_bytes(b"x" * 10)
    os.symlink(drive, art / "53_x")
    nb["warm"]("predictions/53_x", str(tmp_path / "art"))
    nb["warm"]("predictions/53_x")
    assert [n for _, n, _ in seen] == [5]
    nb["warm"]("predictions/none", str(tmp_path / "art"))                              # nothing there: nothing to do
    assert sum(n for _, n, _ in seen) == 5
