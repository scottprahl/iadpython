"""Every way that M_R, M_T, and M_U can be impossible has its own mark.

The same rows are used by ``tests/cli/test_iad_bad_measurements.sh`` in the ``iad`` repository.
"""

import numpy as np
import pytest

import iadpython as iad
from iadpython import iadcommand

HEADER = "IAD1 1.4 1 1 1 1 0.99 {}  100 20 12 5 0.97  100 20 0 5 0.97\n"

NO_SPHERES = {
    ("r t", ""): """
        *  0.3     0.2
        r  -0.1    0.2     # negative
        r  0.02    0.2     # less than the surface reflects
        N  0.02777 0       # rounded and as dark as possible, but not refused
        R  1.1     0       # more than all of the light
        t  0.3     -0.1    # negative
        T  0.3     1.1     # more than all of the light
        T  0.03    0.95    # more than a clear sample transmits
        *  0.0541  0.946   # clear and rounded up
        !  0.4     0.7     # too much light
        *  0.6     0.4001  # rounded up
        ?  nan     0.2
        ?  0.3     nan
        R  inf     0.2
        r  -inf    0.2
        t  -0.1    -0.1    # M_T is checked before M_R
        T  1.1     1.1
        T  -0.1    0.99
        R  1.1     0.2     # before the total light
        """,
    ("r t u", ""): """
        *  0.3     0.2     0.1
        u  0.3     0.2     -0.1    # negative
        U  0.3     0.2     1.1     # more than all of the light
        U  0.3     0.2     0.95    # more than a clear sample transmits
        U  0.3     0.2     0.25    # more than M_T
        U  0.3     0       0.3     # nothing was transmitted
        ?  0.3     0.2     nan
        U  0.02    0.2     0.3     # M_U is checked before the smallest M_R
        u  0.02    0.2     -0.1
        r  0.03    0.4     0.4     # less than both surfaces reflect
        """,
    # M_T does not include the unscattered light
    ("r t u", "-C 0"): """
        *  0.3     0.1     0.2
        U  0.3     0.1     0.95
        T  0.03    0.95    0.2
        """,
    ("r u", "-g 0.8"): """
        *  0.1     0.1
        !  0.6     0.6     # M_T is at least as large as M_U
        """,
    ("u", "-a 0.5"): """
        *  0.3
        u  -0.1
        U  0.95
        U  1.1
        """,
    # without a reflecting surface
    ("r t", "-n 1 -N 1"): """
        *  0       0.5
        *  0.1     0.9
        !  0.1     0.95
        """,
}
SPHERES = """
    r  -0.1    0.2     0.1
    r  0.02    0.2     0.1
    R  1.1     0.2     0.1
    t  0.3     -0.1    0.1
    T  0.3     1.1     0.1
    u  0.3     0.2     -0.1
    U  0.3     0.2     0.95
    U  0.3     0.2     1.1
    ?  nan     0.2     0.1
    ?  0.3     nan     0.1
    ?  0.3     0.2     nan
    t  -0.1    -0.1    0.1
    T  1.1     1.1     0.1
    """
# a white sample reads more than the standard if that is not white
WHITE = """
    R  1.05    0       0.99
    *  1.05    0       0.8
    R  1.07    0       0.8
    *  1.2     0       0.2
    R  1.3     0       0.2
    """
CASES = [(0, columns, options, rows) for (columns, options), rows in NO_SPHERES.items()]
CASES += [(1, "r t u", "", SPHERES), (2, "r t u", "", SPHERES), (1, "r t R", "", WHITE), (2, "r t R", "", WHITE)]


def run(monkeypatch, *args):
    """Run iadp and return its exit code."""
    monkeypatch.setattr("sys.argv", ["iadp", "-M", "0", "-V", "0", *map(str, args)])
    with pytest.raises(SystemExit) as done:
        iadcommand.main()
    return done.value.code or 0


@pytest.mark.parametrize("spheres, columns, options, rows", CASES)
def test_marks(monkeypatch, tmp_path, spheres, columns, options, rows):
    """A row that is refused has the right mark and only zeros for results."""
    cases = [line.split("#")[0].split() for line in rows.strip().splitlines()]
    data, out = tmp_path / "bad.rxt", tmp_path / "bad.txt"
    data.write_text(HEADER.format(spheres) + columns + "\n" + "\n".join(" ".join(case[1:]) for case in cases) + "\n")
    assert run(monkeypatch, *options.split(), "-o", out, data) == 0

    found = [line.split() for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [[row[-1], *case[1:]] for row, case in zip(found, cases)] == cases
    assert len(found) == len(cases)
    for row in found:
        if row[-1] != "*":
            assert not np.any([float(row[i]) for i in (2, 4, 5, 6, 7)]), row


@pytest.mark.parametrize("option", ["-r", "-t", "-u"])
@pytest.mark.parametrize("value", ["-0.1", "1.1", "nan"])
def test_command_line(monkeypatch, option, value):
    """Impossible values are refused on the command line."""
    assert run(monkeypatch, option, value) != 0


@pytest.mark.parametrize("value, mark", [("1.05", "*"), ("1.07", "R")])
def test_dark_standard(capsys, monkeypatch, value, mark):
    """M_R above 1 is possible on the command line too."""
    spheres = ["-S", "1", "-1", "100 20 12 5 0.97", "-2", "100 20 0 5 0.97", "-R", "0.8"]
    assert run(monkeypatch, *spheres, "-n", "1.4", "-t", "0", "-r", value) == 0
    assert capsys.readouterr().out.split()[-1] == mark


@pytest.mark.parametrize("name", ["r", "t", "u"])
@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan")])
def test_experiment(name, value):
    """The library refuses them too."""
    with pytest.raises(ValueError, match="between 0 and 1"):
        iad.Experiment(**{"r": 0.3, name: value}).invert_rt()
