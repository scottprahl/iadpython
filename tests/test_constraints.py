"""Test what follows from known values, for combinations that the other tests of searches leave out."""

import numpy as np
import pytest
from iadpython import search


def _known(**kwargs):
    return {name: kwargs.get(name) for name in search.CONSTRAINT_NAMES}


@pytest.mark.parametrize(
    "given, a, b",
    [
        ({"ba": 1, "bs": 3}, 0.75, 4),
        ({"ba": 0, "bs": 0}, 0, 0),
        ({"a": 0.75, "ba": 1}, 0.75, 4),
        ({"a": 0.75, "bs": 3}, 0.75, 4),
    ],
)
def test_two_values(given, a, b):
    """Two values are enough to find the albedo and optical thickness."""
    known, ok = search.combine_constraints(_known(**given))
    assert ok and (known["a"], known["b"]) == (a, b)


@pytest.mark.parametrize("bsp, ok", [(0, True), (0.5, False)])
def test_no_scattering(bsp, ok):
    """Without scattering there is no reduced scattering."""
    assert search.combine_constraints(_known(ba=1, bs=0, bsp=bsp))[1] is ok


def test_same():
    """Values may be 1% different, but nothing is nearly infinite."""
    assert search.same(1, 1.005) and not search.same(1, 1.02)
    assert search.same(np.inf, np.inf) and not search.same(1, np.inf)


def _choose(constraints, **kwargs):
    names = ("has_r", "has_t", "has_u", "opaque", "r_is_specular", "t_is_unscattered", "b_measured")
    return search.choose(constraints, *(kwargs.get(name, False) for name in names))


def test_only_unscattered_light():
    """The transmission gives the thickness when nothing else could have been scattered."""
    name, known, extra = _choose(_known(), has_r=True, has_t=True, r_is_specular=True, t_is_unscattered=True)
    assert (name, known["a"], known["g"], extra) == ("find_b", 0, 0, 0)


def test_no_measurements():
    """There is nothing to search for without a measurement, even if everything is known."""
    assert _choose(_known(a=0.5, b=1, g=0))[0] is None
