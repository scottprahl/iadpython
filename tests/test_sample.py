"""Test the parts of a sample that are not used by the inverse calculation."""

import re

import numpy as np
import pytest
import iadpython


def test_arrays():
    """The basic properties can be saved in a list and restored."""
    values = [0.5, 2, 0.8, 3, 1.4]
    sample = iadpython.Sample()
    sample.init_from_array(values)
    assert sample.as_array() == values
    assert (sample.mu_a(), sample.mu_s()) == pytest.approx((1 / 3, 1 / 3))


@pytest.mark.parametrize("missing", ["a", "b", "d"])
def test_unknown_properties(missing):
    """Nothing can be calculated until everything is known."""
    sample = iadpython.Sample(a=0.5, b=2, g=0.8)
    setattr(sample, missing, None)
    assert sample.mu_a() is None and sample.mu_s() is None and sample.mu_sp() is None


def test_description():
    """Slides are described only if they absorb, and arrays by their range."""
    sample = iadpython.Sample(a=np.array([0.5, 0.2, 0.9]), b=None, g=0)
    text = str(sample)
    assert "0.200 to 0.900" in text and "None" in text and " OD" not in text
    sample.b_above, sample.b_below = 0.25, 0.75
    text = str(sample)
    assert re.search(r"top slide OD += 0\.250", text) and re.search(r"bottom slide OD += 0\.750", text)


def test_delta_m():
    """Arrays are scaled like single numbers."""
    albedo = np.array([0.0, 0.5, 1.0])
    scaled = iadpython.Sample(a=albedo, g=0.9, quad_pts=4).a_delta_M()
    assert scaled == pytest.approx([iadpython.Sample(a=a, g=0.9, quad_pts=4).a_delta_M() for a in albedo])


@pytest.mark.parametrize("names", [("a", "b"), ("a", "g"), ("b", "g")])
def test_different_lengths(names):
    """Arrays with different lengths are refused."""
    sample = iadpython.Sample(a=0.5, b=1, g=0)
    setattr(sample, names[0], np.array([0.1, 0.2]))
    setattr(sample, names[1], np.array([0.1, 0.2, 0.3]))
    with pytest.raises(RuntimeError, match=f"{names[0]} and {names[1]} arrays"):
        sample.rt()


@pytest.mark.parametrize("flip", [False, True])
def test_arrays_are_like_single_numbers(flip):
    """Each value in an array gives the same light as it does alone, even if the sample is turned over."""

    def sample(b):
        s = iadpython.Sample(a=0.9, b=b, g=0.5, n=1.4, n_above=1.5, n_below=1.6)
        s.nu_0 = 0.7
        s.flip_sample = flip
        return s

    b = np.array([0.5, 2.0])
    for i, column in enumerate(np.transpose(sample(b).rt())):
        assert column == pytest.approx(sample(b[i]).rt())


def test_unscattered_arrays():
    """Unscattered light is found for each thickness."""
    b = np.array([0.0, 0.5, 2.0])
    r, t = iadpython.Sample(b=b, n=1.4).unscattered_rt()
    for i, thickness in enumerate(b):
        assert (r[i], t[i]) == pytest.approx(iadpython.Sample(b=thickness, n=1.4).unscattered_rt())
    r, t = iadpython.Sample(b=b).unscattered_rt()
    assert np.array(t, dtype=float) == pytest.approx(np.exp(-b))


def _numbers(line):
    return [float(x) for x in re.findall(r"-?\d+\.\d+", line)]


@pytest.mark.parametrize("n", [1, 1.4])
def test_printed_matrix(n, capsys):
    """The table has the matrix, and the flux of each row and column."""
    sample = iadpython.Sample(a=1, b=0.5, g=0, n=n, quad_pts=8)
    matrix = sample.rt_matrices()[0]
    sample.wrmatrix(matrix, "reflection")
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "reflection"
    assert _numbers(lines[1]) == pytest.approx(sample.nu, abs=1e-5)
    rows = np.array([_numbers(line) for line in lines[3:11]])
    assert rows[:, 0] == pytest.approx(sample.nu, abs=1e-5)
    assert rows[:, 1:-1] == pytest.approx(matrix, abs=1e-5)
    assert rows[:, -1] == pytest.approx(matrix @ sample.twonuw, abs=1e-5)
    fluxes = _numbers(lines[12])
    assert fluxes[:-1] == pytest.approx(sample.twonuw @ matrix, abs=1e-5)
    assert fluxes[-1] == pytest.approx(sample.UX1_and_UXU(matrix, matrix)[2], abs=1e-5)


def test_printed_diagonal(capsys):
    """An array is printed as a diagonal matrix, and huge values as stars."""
    sample = iadpython.Sample(quad_pts=4)
    sample.update_quadrature()
    sample.wrarray(np.array([1, 2, 3, 1000]))
    lines = capsys.readouterr().out.splitlines()
    assert _numbers(lines[2])[1:-1] == [1, 0, 0, 0]
    assert "*****" in lines[5]


def test_printed_python_matrix(capsys):
    """This table can be pasted into a program."""
    matrix = np.arange(16).reshape(4, 4) / 8
    sample = iadpython.Sample(quad_pts=4)
    sample.prmatrix(matrix, "title")
    title, text = capsys.readouterr().out.split("\n", 1)
    assert title == "title"
    values = np.array(_numbers(text)).reshape(4, 4)
    assert values == pytest.approx(matrix)
    assert text.count("]") == 5 and text.count("[") == 5
    sample.prmatrix(matrix)
    assert capsys.readouterr().out == text
