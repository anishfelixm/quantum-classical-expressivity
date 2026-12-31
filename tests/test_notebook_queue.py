"""The notebook's queue (31 December 2026): cell 9 runs the jobs of QUEUE one after another, each through the same cells."""
import json
import os
import re

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SHA, OTHER = "a" * 40, "b" * 40


def _cells():
    nb = json.load(open(os.path.join(HERE, "..", "scripts", "b43_colab.ipynb")))
    return ["".join(c["source"]) for c in nb["cells"]]


def _settings(role, part, queue):
    c = _cells()[1]
    for name, v in (("EXPECTED_SHA", SHA), ("ROLE", role), ("PART", part)):
        c, k = re.subn(rf'(?m)^{name} = "[^"]*"', f'{name} = "{v}"', c, count=1)
        assert k == 1
    c, k = re.subn(r"(?m)^QUEUE = \[\]", f"QUEUE = {queue!r}", c, count=1)
    assert k == 1
    return c


def _session(queue, fail=None):
    """A session after 'Run all' reached cell 9: the real cells 1 and 9, and stand-ins that note what they were given."""
    done = []
    c1 = _settings("L47", "1/1", queue)
    stand_in = "# {0}. X\ndone.append(({0}, ROLE, PART, EXPECTED_SHA))\n"
    cells = ["", "print('typed by hand')", c1, "# 2. MOUNT\n"] + [stand_in.format(i) for i in range(3, 9)]
    cells[-1] += "assert ROLE != fail, 'this job failed'\n"
    g = {"In": cells + [_cells()[9]], "done": done, "fail": fail}
    exec(c1, g)
    return g, done


def test_jobs_run_in_order_through_every_cell():
    g, done = _session([("U47", "1/1"), ("K5L", "1/1", OTHER), ("L46", "2/2")])
    exec(_cells()[9], g)
    want = [("U47", "1/1", SHA), ("K5L", "1/1", OTHER), ("L46", "2/2", SHA)]                # its own SHA for one job only
    assert done == [(i, *w) for w in want for i in range(3, 9)]


def test_an_error_stops_the_queue():
    g, done = _session([("U47", "1/1"), ("K5L", "1/1"), ("L46", "2/2")], fail="K5L")
    with pytest.raises(AssertionError, match="this job failed"):
        exec(_cells()[9], g)
    assert {d[1] for d in done} == {"U47", "K5L"}


def test_an_empty_queue_does_nothing(capsys):
    g, done = _session([])
    exec(_cells()[9], g)
    assert done == [] and "QUEUE is empty" in capsys.readouterr().out


@pytest.mark.parametrize("bad", [[("U47",)], [("U99", "1/1")], [("U47", "1")], [("U47", "1/1", "abc")], ["U47"]])
def test_a_typing_error_shows_in_cell_1(bad):
    with pytest.raises(AssertionError):
        _session(bad)
