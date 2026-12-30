"""Test the errors in the optical properties that come from errors in M_R and M_T."""

import copy

import numpy as np
import pytest

import iadpython as iad
from iadpython import iadcommand

# the sample has a=0.8, b=2, d=1, and therefore mu_a=0.4 and mu_s=1.6
CASES = {
    "find_a from M_R": ("find_a", "r", {"b": 2, "g": 0.5}),
    "find_a from M_T": ("find_a", "t", {"b": 2, "g": 0.5}),
    "find_a from both": ("find_a", "rt", {"b": 2, "g": 0.5}),
    "find_b": ("find_b", "t", {"a": 0.8, "g": 0.5}),
    "find_ba": ("find_ba", "r", {"mus": 1.6, "g": 0.5}),
    "find_bs": ("find_bs", "r", {"mua": 0.4, "g": 0.5}),
    "find_bs from both": ("find_bs", "rt", {"mua": 0.4, "g": 0.5}),
    "find_g": ("find_g", "r", {"a": 0.8, "b": 2}),
    "find_g with mu_s' and mu_a": ("find_g", "r", {"musp": 0.8, "mua": 0.4}),
    "find_g with mu_s' and b": ("find_g", "r", {"musp": 0.8, "b": 2}),
    "find_g with mu_s' and M_U": ("find_g", "ru", {"musp": 0.8}),
    "find_g with mu_s' and a": ("find_g", "r", {"musp": 0.8, "a": 0.8}),
    "find_ab": ("find_ab", "rt", {"g": 0.5}),
    "find_ab with mu_s'": ("find_ba", "rt", {"g": 0.5, "musp": 0.8}),
    "find_ag": ("find_ag", "rt", {"b": 2}),
    "find_ag from M_U": ("find_ag", "rtu", {}),
    "find_bg": ("find_bg", "rt", {"a": 0.8}),
    "find_bag": ("find_bag", "rt", {"mus": 1.6}),
    "find_bag with mu_s'": ("find_bag", "rt", {"musp": 0.8}),
    "find_bsg": ("find_bsg", "rt", {"mua": 0.4}),
}


def _experiment(measured, known, b=2.0):
    """Return an experiment that measures a sample with known properties."""
    sample = iad.Sample(a=0.8, b=b, g=0.5, n=1.4, d=1, quad_pts=8)
    r, t, _, _ = sample.rt()
    values = {"r": float(r), "t": float(t), "u": float(sample.unscattered_rt()[1])}
    exp = iad.Experiment(sample=sample, **{name: values[name] for name in measured})
    for name, value in known.items():
        setattr(exp, "default_" + name, value)
    exp.tolerance = 1e-14
    return exp


def _properties(exp):
    exp.invert_rt()
    mu_a, _, mu_sp = exp.coefficients()
    return np.array([mu_a, mu_sp, exp.sample.g], dtype=float)


def _errors_from_new_searches(exp, size):
    """Repeat the search with each measurement a little too large and then too small."""
    total = 0
    for name in ("m_r", "m_t"):
        if getattr(exp, name) is not None:
            found = []
            for sign in (1, -1):
                changed = copy.deepcopy(exp)
                setattr(changed, name, getattr(exp, name) + sign * size)
                found.append(_properties(changed))
            total += ((found[0] - found[1]) / 2) ** 2
    return np.sqrt(total)


@pytest.mark.parametrize("search, measured, known", CASES.values(), ids=CASES)
def test_every_search(search, measured, known):
    """The errors match those from repeating the whole search."""
    exp = _experiment(measured, known)
    fresh = copy.deepcopy(exp)
    _properties(exp)
    assert exp.found and exp.search == search

    before = exp.sample.a, exp.sample.b, exp.sample.g, exp.default_b, exp.default_ba
    errors = exp.estimate_errors(1e-4)
    assert (exp.sample.a, exp.sample.b, exp.sample.g, exp.default_b, exp.default_ba) == before
    expected = _errors_from_new_searches(fresh, 1e-4)
    np.testing.assert_allclose(errors, expected, rtol=0.03, atol=2e-6)


def test_errors_are_proportional():
    """The size only scales the result."""
    exp = _experiment("rt", {"g": 0.5})
    exp.invert_rt()
    np.testing.assert_allclose(exp.estimate_errors(0.01), 10 * np.array(exp.estimate_errors(0.001)))


def test_thick_sample():
    """The transmission of a very thick sample is not used."""
    exp = _experiment("r", {"g": 0.5, "musp": 0.8}, b=np.inf)
    exp.m_t = 0
    fresh = copy.deepcopy(exp)
    _properties(exp)
    # changing M_T from zero is another kind of search
    fresh.m_t = None
    fresh.default_b = np.inf
    expected = _errors_from_new_searches(fresh, 1e-4)
    np.testing.assert_allclose(exp.estimate_errors(1e-4), expected, rtol=0.03, atol=1e-6)


def test_nothing_to_find():
    """Values that were given have no error."""
    exp = _experiment("rt", {"a": 0.8, "b": 2, "g": 0.5})
    exp.invert_rt()
    assert exp.found and exp.estimate_errors(0.01) == (0, 0, 0)


def test_errors_that_cannot_be_found():
    """The errors are not numbers when they would be misleading."""
    exp = _experiment("rt", {"g": 0.5})
    exp.invert_rt()
    assert np.all(np.isfinite(exp.estimate_errors(0.01)))
    assert np.all(np.isnan(exp.estimate_errors(0.5)))  # larger than the measurements

    exp.m_t = None  # one measurement is not enough for two unknowns
    assert np.all(np.isnan(exp.estimate_errors(0.01)))

    exp.found = False
    assert np.all(np.isnan(exp.estimate_errors(0.01)))

    exp.found = np.array([True, True])
    with pytest.raises(ValueError, match="single measurement"):
        exp.estimate_errors(0.01)


def test_almost_white():
    """A thick sample might not absorb anything if the error is large enough."""
    exp = iad.Experiment(r=0.995, default_b=np.inf, default_g=0)
    exp.invert_rt()
    assert exp.found
    assert np.all(np.isnan(exp.estimate_errors(0.01)))
    assert np.all(np.isfinite(exp.estimate_errors(0.001)))


def test_measurement_that_says_nothing(monkeypatch):
    """The errors are not numbers when the measurements do not depend on the unknown."""
    exp = _experiment("r", {"b": 2, "g": 0.5})
    exp.invert_rt()
    monkeypatch.setattr(exp, "measured_rt", lambda: (0.3, 0.3))
    assert np.all(np.isnan(exp.estimate_errors(0.01)))


def test_lost_light_is_found_again(monkeypatch):
    """Each sample has its own lost light, and the original is kept."""
    exp = _experiment("rt", {"g": 0.5})
    exp.invert_rt()
    without = exp.estimate_errors(0.01)
    photons = []

    def lost_light(a, b, g, n_photons):
        photons.append(n_photons)
        return 0.02 * a * b * (1 - g), 0, 0, 0, 0

    monkeypatch.setattr(exp, "_lost_light", lost_light)
    monkeypatch.setattr(exp, "_mc_iterations", 2)
    exp.n_photons = 1000
    exp.ur1_lost = 0.01
    with_losses = exp.estimate_errors(0.01)
    assert photons == [4000] * 3
    assert exp.ur1_lost == 0.01
    assert with_losses[1] > without[1]


def _command(monkeypatch, *options):
    monkeypatch.setattr("sys.argv", ["iadp", *options])
    with pytest.raises(SystemExit) as stop:
        iadcommand.main()
    return stop.value.code


def test_command_line(monkeypatch, capsys):
    """The errors follow the mark, and nothing else changes."""
    sample = ["-V", "1", "-r", "0.3", "-t", "0.3"]
    assert _command(monkeypatch, *sample) == 0
    without = capsys.readouterr().out.splitlines()
    assert _command(monkeypatch, *sample, "-U", "0.01") == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == len(without) == 4
    for old, new in zip(without, lines):
        assert new.startswith(old.rstrip()) and new.count("\t") == old.rstrip().count("\t") + 3 + old.startswith("#")
    assert [float(x) for x in lines[-1].split("\t")[-3:]] == [0.01834, 0.06236, 0]

    assert _command(monkeypatch, "-V", "0", "-r", "0.9", "-t", "0.9", "-U", "0.01") == 0
    assert capsys.readouterr().out.split()[-3:] == ["nan"] * 3


def test_command_line_file(monkeypatch, tmp_path):
    """Every row of a file has its own errors."""
    path = tmp_path / "x.rxt"
    header = "IAD1 1 1 1 0 1 0.99 0  100 20 12 5 0.97  100 20 0 5 0.97\n"
    path.write_text(header + "r t\n0.3 0.3\n0.3 0.005\n", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["iadp", "-U", "0.01", str(path)])
    with pytest.raises(SystemExit):
        iadcommand.main()
    rows = [line.split() for line in (tmp_path / "x.txt").read_text(encoding="utf-8").splitlines() if line[0] != "#"]
    assert [row[8] for row in rows] == ["*", "*"]
    assert float(rows[0][9]) == 0.01834
    assert rows[1][9:] == ["nan"] * 3


@pytest.mark.parametrize("size", ["0", "1", "-0.1", "x"])
def test_bad_size(size, monkeypatch, capsys):
    """The error must be between 0 and 1."""
    assert _command(monkeypatch, "-r", "0.3", "-U", size) != 0
    assert "-U" in capsys.readouterr().err


def test_forward_calculation_has_no_errors(monkeypatch, capsys):
    """Nothing is measured in a forward calculation."""
    assert _command(monkeypatch, "-z", "-a", "0.9", "-U", "0.01") == 1
    assert "nothing is measured" in capsys.readouterr().out


def test_chosen_search():
    """A search that was chosen by the user ignores mu_s', and so do its errors."""
    exp = _experiment("rt", {"b": 2, "musp": 0.8})
    exp.search_override = "find_ag"
    fresh = copy.deepcopy(exp)
    _properties(exp)
    assert exp.found and exp.search == "find_ag"
    np.testing.assert_allclose(exp.estimate_errors(1e-4), _errors_from_new_searches(fresh, 1e-4), rtol=0.03)
