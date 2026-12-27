"""Check the search and the answer for every combination of measurements and constraints.

The file `docs/search_cases.md` in the `iad` repository explains the table, and the same
cases are tested there in `tests/cli/test_iad_search_cases.sh`.
"""

import io
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch
from pathlib import Path

import numpy as np
import pytest

import iadpython as iad
from iadpython import iadcommand
from iadpython.search import combine_constraints

# the sample is 1 mm thick, so mu_a*d and mu_a are the same
TRUTH = {"a": 0.8, "b": 2.0, "g": 0.5, "A": 0.4, "F": 1.6, "j": 0.8}
AGREE = {"r": 0.11018, "t": 0.32195, "u": 0.12792}
DIFFER = {"r": 0.09780, "t": 0.16075, "u": 0.07759}  # a=0.7, b=2.5, g=0.3

# known:    a, b, g, A = mu_a, F = mu_s, j = mu_s'
# measured: r = M_R, t = M_T, u = M_U
# kind:     refuse = too little is known, assume = g=0 or b=infinity is assumed,
#           exact = one answer, two = another value of g also matches exactly,
#           over = more is known than needed
CASES = """
-         r         assume  A
a         r         assume  B
b         r         assume  A
A         r         assume  Bs
F         r         assume  Ba
j         r         assume  Ba
ab        r         exact   G
aj        r         exact   G
bj        r         exact   G
Aj        r         two     G
g         r         assume  A
ag        r         exact   B
bg        r         exact   A
gA        r         exact   Bs
gF        r         exact   Ba
abg       r         over    NOTHING
-         t         refuse  -
a         t         assume  B
b         t         assume  A
A         t         assume  Bs
F         t         assume  Ba
j         t         assume  Ba
ab        t         exact   G
aj        t         exact   G
bj        t         exact   G
Aj        t         exact   G
g         t         refuse  -
ag        t         exact   B
bg        t         exact   A
gA        t         exact   Bs
gF        t         exact   Ba
abg       t         over    NOTHING
-         u         refuse  -
a         u         assume  NOTHING
b         u         refuse  -
A         u         assume  NOTHING
F         u         assume  NOTHING
j         u         assume  NOTHING
ab        u         assume  NOTHING
aj        u         exact   NOTHING
bj        u         assume  NOTHING
Aj        u         exact   NOTHING
g         u         refuse  -
ag        u         exact   NOTHING
bg        u         refuse  -
gA        u         exact   NOTHING
gF        u         exact   NOTHING
abg       u         over    NOTHING
-         rt        assume  AB
a         rt        exact   BG
b         rt        exact   AG
A         rt        exact   BsG
F         rt        exact   BaG
j         rt        exact   BaG
ab        rt        over    G
aj        rt        over    G
bj        rt        over    G
Aj        rt        over    G
g         rt        exact   AB
ag        rt        over    B
bg        rt        over    A
gA        rt        over    Bs
gF        rt        over    Ba
abg       rt        over    NOTHING
-         ru        assume  A
a         ru        exact   G
b         ru        assume  A
A         ru        exact   G
F         ru        exact   G
j         ru        exact   G
ab        ru        over    G
aj        ru        over    NOTHING
bj        ru        over    G
Aj        ru        over    NOTHING
g         ru        exact   A
ag        ru        over    NOTHING
bg        ru        over    A
gA        ru        over    NOTHING
gF        ru        over    NOTHING
abg       ru        over    NOTHING
-         tu        assume  A
a         tu        exact   G
b         tu        assume  A
A         tu        exact   G
F         tu        exact   G
j         tu        exact   G
ab        tu        over    G
aj        tu        over    NOTHING
bj        tu        over    G
Aj        tu        over    NOTHING
g         tu        exact   A
ag        tu        over    NOTHING
bg        tu        over    A
gA        tu        over    NOTHING
gF        tu        over    NOTHING
abg       tu        over    NOTHING
-         rtu       exact   AG
a         rtu       over    G
b         rtu       over    AG
A         rtu       over    G
F         rtu       over    G
j         rtu       over    G
ab        rtu       over    G
aj        rtu       over    NOTHING
bj        rtu       over    G
Aj        rtu       over    NOTHING
g         rtu       over    A
ag        rtu       over    NOTHING
bg        rtu       over    A
gA        rtu       over    NOTHING
gF        rtu       over    NOTHING
abg       rtu       over    NOTHING
"""


def _cases():
    """Return the rows of the table as test parameters."""
    params = []
    for line in CASES.strip().splitlines():
        known, measured, kind, search = line.split()
        params.append(pytest.param(known.strip("-"), measured, kind, search, id=f"{known}-{measured}"))
    return params


def _experiment(known, measured, data):
    """Return an experiment after looking for its optical properties."""
    exp = iad.Experiment(sample=iad.Sample(n=1.4, d=1, quad_pts=8))
    for name in measured:
        setattr(exp, "m_" + name, data[name])
    for name in known:
        value = TRUTH[name]
        if name in "abg":
            setattr(exp, "default_" + name, value)
        else:
            mu, depth = {"A": ("mua", "ba"), "F": ("mus", "bs"), "j": ("musp", "bsp")}[name]
            setattr(exp, "default_" + mu, value)
            setattr(exp, "default_" + depth, value)
    exp.invert_rt()
    return exp


@pytest.mark.parametrize("known, measured, kind, search", _cases())
def test_search_case(known, measured, kind, search):
    """The search is the one in the table and `found` tells the truth."""
    for data in (AGREE, DIFFER):
        exp = _experiment(known, measured, data)
        if kind == "refuse":
            assert exp.request_error == "not enough"
            assert not exp.found
            assert np.isnan(exp.sample.a)
            continue

        assert exp.search == "find_" + search.lower()
        if data is AGREE:
            assert exp.found
        elif kind == "over":
            assert not exp.found
        if not exp.found:
            continue

        mu_a, mu_s, mu_sp = exp.coefficients()
        found = {"a": exp.sample.a, "b": exp.sample.b, "g": exp.sample.g, "A": mu_a, "F": mu_s, "j": mu_sp}
        for name in known:
            assert found[name] == pytest.approx(TRUTH[name], rel=0.02)
        m_r, m_t = exp.measured_rt()
        for name, fit in (("r", m_r), ("t", m_t)):
            if name in measured:
                assert fit == pytest.approx(data[name], abs=0.001)
        if data is AGREE and kind not in ("assume", "two"):
            for name in "abg":
                assert found[name] == pytest.approx(TRUTH[name], rel=0.02)


def test_constraints_are_not_changed():
    """A search must leave the constraints as they were."""
    exp = _experiment("A", "rtu", AGREE)
    assert exp.found
    assert exp.default_ba == TRUTH["A"]
    assert exp.default_a is None and exp.default_b is None and exp.default_g is None


@pytest.mark.parametrize(
    "constraints, agree",
    [
        ({"a": 0.8, "ba": 0.4, "bs": 1.6}, True),
        ({"a": 0.801, "ba": 0.4, "b": 2}, True),  # rounded
        ({"a": 0.5, "ba": 1, "bs": 2}, False),
        ({"b": 1, "bs": 2}, False),
        ({"b": 1, "ba": 2}, False),
        ({"a": 1, "ba": 1}, False),
        ({"a": 0, "bs": 1}, False),
        ({"bs": 2, "bsp": 1, "g": 0.5}, True),
        ({"bs": 2, "bsp": 1, "g": 0.9}, False),
        ({"bs": 1, "bsp": 3}, False),  # g < -1
        ({"b": np.inf, "ba": 1}, True),
        ({"b": 1, "bsp": 1.9}, True),
        ({"b": 1, "bsp": 2.1}, False),  # g < -1
    ],
)
def test_contradictions(constraints, agree):
    """Constraints that cannot all be right are noticed."""
    names = ("a", "b", "g", "ba", "bs", "bsp")
    _, result = combine_constraints({name: constraints.get(name) for name in names})
    assert result is agree


def test_missing_is_not_zero():
    """A transmission of zero must be matched, but a missing one says nothing."""
    exp = iad.Experiment(r=AGREE["r"], default_b=2, default_g=0.5, sample=iad.Sample(n=1.4))
    exp.invert_rt()
    assert exp.found
    exp = iad.Experiment(r=AGREE["r"], t=0, default_b=2, default_g=0.5, sample=iad.Sample(n=1.4))
    exp.invert_rt()
    assert not exp.found


def _main(*arguments):
    """Run the command line program and return the exit code and all that is printed."""
    out, err = io.StringIO(), io.StringIO()
    with patch.object(sys, "argv", ["iadp", *arguments]), redirect_stdout(out), redirect_stderr(err):
        with pytest.raises(SystemExit) as done:
            iadcommand.main()
    return done.value.code, out.getvalue() + err.getvalue()


def test_command_line_stops_when_options_contradict():
    """Every row would have the same problem."""
    code, text = _main(*"-M 0 -S 0 -r 0.1 -t 0.3 -a 0.5 -A 1 -F 2".split())
    assert code == 1
    assert "contradict each other" in text


def test_command_line_says_when_more_is_known_than_needed():
    """The answer is a compromise when the values are not consistent."""
    options = "-M 0 -S 0 -n 1.4 -r 0.11018 -t 0.32195 -g 0.5".split()
    assert "More is known than needed" not in _main(*options)[1]
    assert "More is known than needed" in _main(*options, "-b", "2")[1]


def test_only_contradictory_rows_are_marked():
    """Columns in a data file can be right for some rows and wrong for others."""
    header = "IAD1\n1.4\n1.0\n1.0\n1.0\n5.0\n0.96\n0\n" + 2 * "203.2\n25.4\n12.7\n1.0\n0.96\n"
    rows = "r t a b A\n0.11018 0.32195 0.8 2 0.4\n0.11018 0.32195 0.8 2 0.8\n0.11018 0.32195 0.8 2 0.4\n"
    with tempfile.TemporaryDirectory() as folder:
        name = Path(folder) / "columns.rxt"
        with name.open("w", encoding="utf-8") as file:
            file.write(header + rows)
        code, _ = _main("-V", "0", "-M", "0", str(name))
        assert code == 0
        with name.with_suffix(".txt").open(encoding="utf-8") as file:
            marks = [line.split()[-1] for line in file if line.strip() and line[0] != "#"]
    assert marks == ["*", "C", "*"]


def test_letters_for_columns():
    """`F` is the scattering coefficient, and `M` is another name for the number of spheres."""
    exp = iad.Experiment()
    data = np.array([[0.1, 1.6, 2.0]])
    iad.rxt.fill_in_data_variable(exp, data, "rFM")
    np.testing.assert_allclose(exp.default_mus, [1.6])
    np.testing.assert_allclose(exp.num_spheres, [2])
    iad.rxt.fill_in_data_variable(exp, data, "rMS")
    np.testing.assert_allclose(exp.num_spheres, [2])
    np.testing.assert_allclose(exp.default_mus, [1.6])


@pytest.mark.parametrize("mu_a, matches", [(0.4, True), (0.1, False)])
def test_lost_light_when_too_much_is_known(mu_a, matches):
    """The values disagree until the lost light is included, so the first fit cannot match."""
    lost = [0.02, 0.05, 0.03, 0.04, 0.03]
    sphere = {"d_sphere": 100, "d_sample": 20, "d_detector": 2, "r_wall": 0.95}

    def experiment(**kwargs):
        exp = iad.Experiment(sample=iad.Sample(n=1.4, d=1, quad_pts=8), num_spheres=1)
        for name, value in kwargs.items():
            setattr(exp, name, value)
        exp.r_sphere = iad.Sphere(d_third=13, **sphere)
        exp.t_sphere = iad.Sphere(d_third=0, refl=False, **sphere)
        return exp

    truth = experiment()
    truth.sample.a, truth.sample.b, truth.sample.g = 0.8, 2.0, 0.5
    truth.ur1_lost, truth.ut1_lost, truth.uru_lost, truth.utu_lost, truth.uru_t_lost = lost
    m_r, m_t = truth.measured_rt()

    exp = experiment(m_r=float(m_r), m_t=float(m_t), default_g=0.5)
    exp.default_mua = exp.default_ba = mu_a
    exp.mc_lost_path = "not used"
    with patch.object(exp, "_lost_light", return_value=lost):
        exp.invert_rt()
    assert exp.extra == 1
    assert exp.ur1_lost == pytest.approx(lost[0])
    assert exp.found is matches
    if matches:
        assert exp.sample.a == pytest.approx(0.8, abs=0.001)
        assert exp.sample.b == pytest.approx(2, abs=0.005)
