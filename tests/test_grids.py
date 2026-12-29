"""Test grids of calculated values, and how they are drawn and reused."""

# pylint: disable=protected-access

import matplotlib.pyplot as plt
import numpy as np
import pytest
import iadpython
from iadpython.agrid import AGrid
from iadpython.cache import Cache
from iadpython.grid import Grid, _grid_context_is_stale, _grid_stale_context, matrix_as_string

FIXED = {"find_ab": "g", "find_ag": "b", "find_bg": "a"}


def _experiment(search="find_ab"):
    """Return an experiment with a known sample."""
    exp = iadpython.Experiment(r=0.3, t=0.2, sample=iadpython.Sample(a=0.8, b=2, g=0.5, quad_pts=4))
    exp.search = search
    return exp


def _coarse(search, **kwargs):
    """Return an adaptive grid with few points."""
    return AGrid(_experiment(search), search, min_depth=1, max_depth=1, **kwargs)


@pytest.mark.parametrize("search, fixed", FIXED.items())
def test_adaptive_grid(search, fixed):
    """One property is constant, and the values are those of a sample with these properties."""
    grid = _coarse(search)
    value = getattr(grid.exp.sample, fixed)
    assert grid.default == value and len(grid) > 0
    assert {row["abg".index(fixed)] for row in grid} == {value}
    a, b, g, *light = list(grid)[len(grid) // 2]
    assert light == pytest.approx(iadpython.Sample(a=a, b=b, g=g, quad_pts=4).rt())
    text = str(grid)
    assert f"search = {search}" in text and f"default = {value:.5f}" in text and f"entries = {len(grid)}" in text


@pytest.mark.parametrize("search, fixed", FIXED.items())
def test_square_grid_and_plot(search, fixed):
    """The background of the plot is all of the light that leaves the sample."""
    grid = _coarse(search)
    before = grid.exp.sample.as_array()
    values = dict(zip(("a", "b", "g", "r", "t"), grid.square_grid(3)))
    assert np.all(values[fixed] == grid.default)
    others = [values[name] for name in "abg" if name != fixed]
    assert all(len(np.unique(x)) == 3 for x in others)
    a, b, g, r, t = (values[name][1, 2] for name in "abgrt")
    assert (r, t) == pytest.approx(iadpython.Sample(a=a, b=b, g=g, quad_pts=4).rt()[:2])

    grid.plot()
    labels = {"a": "albedo [-]", "b": "optical thickness [-]", "g": "anisotropy [-]"}
    axes = plt.gca()
    assert {axes.get_xlabel(), axes.get_ylabel()} == {labels[name] for name in "abg" if name != fixed}
    assert len(axes.lines[0].get_xdata()) == len(grid)
    assert grid.exp.sample.as_array() == before


def test_empty_adaptive_grid():
    """A grid says what is missing."""
    grid = AGrid()
    assert "search  = None" in str(grid) and "default = None" in str(grid)
    with pytest.raises(ValueError, match="Search mode"):
        grid.build()
    with pytest.raises(ValueError, match="Unknown search mode: 'find_x'"):
        grid._set_mode("find_x")
    grid._set_mode("find_ab")
    with pytest.raises(ValueError, match="requires an experiment"):
        grid._default_for_search()
    with pytest.raises(ValueError, match="default must be set"):
        grid.build()
    grid.default = 0.0
    with pytest.raises(ValueError, match="Experiment must be set"):
        grid.build()
    with pytest.raises(RuntimeError, match="empty"):
        grid.min_abg(0.3, 0.2)
    with pytest.raises(RuntimeError, match="empty"):
        grid.plot()


def test_bad_modes():
    """Unknown names are refused everywhere."""
    grid = AGrid(_experiment())
    grid.search = grid.fixed_axis = "x"
    with pytest.raises(ValueError, match="Unsupported"):
        grid._default_for_search()
    with pytest.raises(ValueError, match="Bad fixed axis"):
        grid._make_args(0, 0)
    grid.default = 0
    with pytest.raises(ValueError, match="Unknown"):
        grid.square_grid(2)


def test_adaptive_grid_uses_the_search_of_the_experiment():
    """The search is only needed when it is different."""
    exp = _experiment("find_ag")
    grid = AGrid(min_depth=1, max_depth=1)
    grid.calc(exp)
    assert grid.search == "find_ag"
    assert not grid.is_stale(exp, grid.default)
    exp.search = "find_ab"
    assert grid.is_stale(exp, grid.default)


def test_values_without_an_experiment():
    """Reflection and transmission are not changed without an experiment."""
    grid = _coarse("find_ab")
    a, b, g, r, t, *_ = next(iter(grid))
    grid.exp = None
    assert grid._measured_val(a, b, g) == (r, t)


def test_few_candidates():
    """The best points may all have the same value."""
    grid = _coarse("find_ab")
    ranked = [(0.1, 0.5, 1.0, 0.5), (0.2, 0.5, 4.0, 0.5)]
    assert grid._candidate_axis_values(ranked, "b") == [1, 4]
    assert grid._enriched_axis_values(ranked, "b") == [1, 4, 2]
    assert grid._enriched_axis_values(ranked, "a") == [0.5]
    assert grid._local_cartesian_closure(0.3, 0.2, ranked) is None
    # the middle of 0 and the smallest number is one of them
    tiny = np.nextafter(0, 1)
    assert grid._enriched_axis_values([(0, 0.0, 1, 0), (0, tiny, 1, 0)], "a") == [0, tiny]


def test_cache():
    """The size is shown."""
    cache = Cache()
    cache.put(0.5, 1, 0, 0.1, 0.2, 0.3, 0.4)
    assert repr(cache) == "Cache(n=1)"


def test_grid_description():
    """The table has every value."""
    grid = Grid(N=3)
    assert "search  = None" in str(grid) and "default = None" in str(grid) and "[" not in str(grid)
    with pytest.raises(ValueError, match="calc"):
        grid.min_abg(0.3, 0.2)
    exp = _experiment()
    grid = Grid("find_ab", N=3)
    grid.calc(exp, 0.5)
    text = str(grid)
    assert "search = find_ab" in text and "default = 0.50000" in text
    assert all(f" {name} -" in text for name in ("a", "b", "g", "ur1", "ut1", "uru", "utu"))
    assert "%6.3f" % grid.ur1[1, 2] in text
    assert not grid.is_stale(exp, 0.5)
    grid.calc(exp)
    assert grid.default == 0.5


def test_best_point_in_a_corner():
    """There are fewer neighbors at the edge of a grid."""
    exp = _experiment()
    grid = Grid(N=3)
    grid.calc(exp, 0.5)
    for i, j in ((0, 0), (2, 0), (1, 1)):
        exp.sample.a, exp.sample.b, exp.sample.g = grid.a[i, j], grid.b[i, j], grid.g[i, j]
        found = grid.min_abg(grid.ur1[i, j], grid.ut1[i, j])
        assert iadpython.Sample(*found, quad_pts=4).rt()[:2] == pytest.approx((grid.ur1[i, j], grid.ut1[i, j]))


def test_matrix_as_string():
    """Each row of a matrix is on its own line."""
    assert matrix_as_string(None) == ""
    lines = matrix_as_string(np.array([[1, 2], [3, 4]]), "name").strip().splitlines()
    assert " name " in lines[0] and lines[2:4] == ["[ 1.000,  2.000, ], ", "[ 3.000,  4.000, ], "]


@pytest.mark.parametrize(
    "search, target, name",
    [
        ("find_ab", "sample", "b_above"),
        ("find_ab", "sample", "b_below"),
        ("find_ab", "sample", "quad_pts"),
        ("find_ab", "sample", "g"),
        ("find_ag", "sample", "b"),
        ("find_bg", "sample", "a"),
        ("find_bsg", "exp", "default_ba"),
        ("find_bag", "exp", "default_bs"),
    ],
)
def test_stale_grids(search, target, name):
    """A grid cannot be used again after something that it depends on has changed."""
    exp = _experiment(search)
    exp.default_ba = exp.default_bs = 0.1
    context = _grid_stale_context(exp, search, 0.5)
    assert not _grid_context_is_stale(context, exp, search, 0.5)
    assert _grid_context_is_stale(None, exp, search, 0.5)
    assert _grid_context_is_stale(context, exp, "find_g", 0.5)
    setattr(exp.sample if target == "sample" else exp, name, 8 if name == "quad_pts" else 0.25)
    assert _grid_context_is_stale(context, exp, search, 0.5)
