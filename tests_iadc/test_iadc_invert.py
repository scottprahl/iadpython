# pylint: disable=protected-access
"""Check that `iadc.invert_rt()` handles everything that an `iadpython.Experiment` can describe.

Results are compared with `iad` and `iadp` for many more measurements by parity.py.
"""

import numpy as np
import pytest

import iadpython
from iadpython import iadc


def experiment(spheres=0, **known):
    """Return an experiment without any measurements."""
    sample = iadpython.Sample(a=None, b=None, g=None, d=2, n=1.4, n_above=1.5, n_below=1.5, quad_pts=8)
    exp = iadpython.Experiment(sample=sample, num_spheres=spheres)
    exp.d_beam = 5
    if spheres:
        port = {"d_third": 20, "d_detector": 5, "r_detector": 0.05, "r_wall": 0.97}
        exp.r_sphere = iadpython.Sphere(200, 20, r_std=0.98, **port)
        exp.t_sphere = iadpython.Sphere(200, 20, r_std=0.98, refl=False, **port)
        exp.r_sphere.baffle = exp.t_sphere.baffle = True
    for name, value in known.items():
        setattr(exp, "default_" + name, value)
    exp.scale_constraints()
    return exp


@pytest.mark.parametrize(
    "known",
    [{}, {"g": 0.8}, {"b": 3}, {"a": 0.9}, {"mua": 0.1}, {"mus": 1.5}, {"musp": 0.6}, {"mua": 0.1, "g": 0.5}],
)
def test_measurements_that_cannot_be_matched(known):
    """The error is made as small as possible in the same way, which needs the same definition of an error."""
    found = []
    for invert in (iadc.invert_rt, iadpython.Experiment.invert_rt):
        exp = experiment(**known)
        exp.m_r, exp.m_t = 0.06, 0.8
        invert(exp)
        assert not exp.found
        found.append(exp.measured_rt())
    assert found[0] == pytest.approx(found[1], abs=0.001)


@pytest.mark.parametrize("spheres", [0, 1, 2])
@pytest.mark.parametrize("direct_fraction", [0, 1])
@pytest.mark.parametrize("specular_fraction", [0, 1])
def test_round_trip(spheres, specular_fraction, direct_fraction):
    """Inverting calculated measurements returns the albedo and optical thickness."""
    exp = experiment(spheres)
    exp.sample.n_below = 1.4
    exp.fraction_of_rc_in_mr = specular_fraction
    exp.fraction_of_tc_in_mt = direct_fraction
    exp.max_mc_iterations = 0
    exp.sample.a, exp.sample.b, exp.sample.g = 0.9, 2.0, 0.0
    exp.m_r, exp.m_t = iadc._c_calculate_measured_rt(exp)
    exp.sample.a = exp.sample.b = exp.sample.g = None
    a, b, g = iadc.invert_rt(exp)
    assert exp.found
    assert a == pytest.approx(0.9, abs=0.002)
    assert b == pytest.approx(2.0, abs=0.02)
    assert g == 0


@pytest.mark.parametrize("m_r, m_t, error", [(0.9, 0.9, 38), (0.01, 0.6, 32), (0.03, 0.6, 40)])
def test_error_number(m_r, m_t, error):
    """The first two are refused, and the search fails for the last one."""
    exp = experiment()
    exp.sample.n_above = exp.sample.n_below = 1
    exp.m_r, exp.m_t = m_r, m_t
    a, _, _ = iadc.invert_rt(exp)
    assert (exp.error, exp.found) == (error, False)
    assert np.isnan(a) == (error != 40)


def test_arrays():
    """Measurements in arrays give arrays, and those that are impossible give nan."""
    exp = experiment(g=0.5)
    exp.m_r, exp.m_t = np.array([0.3, 0.2, 0.9]), np.array([0.2, 0.3, 0.9])
    a, b, g = iadc.invert_rt(exp)
    assert exp.found.tolist() == [True, True, False]
    assert np.isnan([a[2], b[2], g[2]]).all()
    for i in range(2):
        one = experiment(g=0.5)
        one.m_r, one.m_t = exp.m_r[i], exp.m_t[i]
        assert iadc.invert_rt(one) == pytest.approx((a[i], b[i], g[i]), rel=1e-3)
        assert one.found
        assert one.error == 0
        assert one.measured_rt() == pytest.approx((exp.m_r[i], exp.m_t[i]), abs=1e-3)


def test_data_file():
    """An experiment from a file has no optical properties until it is inverted."""
    exp = iadpython.read_rxt("tests/data/basic_A.rxt")
    exp.max_mc_iterations = 0
    a, b, _ = iadc.invert_rt(exp)
    assert len(a) == len(b) == len(exp.m_r)
    assert np.isfinite(a).all()


@pytest.mark.parametrize("known, error", [({"a": 0.5, "mua": 1, "mus": 3}, "disagree"), ({}, "not enough")])
def test_request_error(known, error):
    """Say why no search is possible."""
    exp = experiment(**known)
    exp.m_t = 0.2
    if known:
        exp.m_r = 0.3
    assert np.isnan(iadc.invert_rt(exp)).all()
    assert exp.request_error == error
    assert not exp.found


def test_search_override():
    """A search can be chosen instead of the usual one."""
    exp = experiment()
    exp.m_r, exp.m_t = 0.3, 0.2
    exp.search_override = "find_bg"
    exp.default_a = 0.9
    a, _, g = iadc.invert_rt(exp)
    assert a == 0.9
    assert g != 0


@pytest.mark.parametrize("wall", [0, 3])
def test_lost_light(wall):
    """The losses are kept in the experiment, so that Python calculates the same measurements from them."""
    exp = experiment(1, g=0.5)
    exp.m_r, exp.m_t = 0.3, 0.2
    exp.wall_length_r = exp.wall_length_t = wall
    exp.max_mc_iterations = 0
    ignored, _, _ = iadc.invert_rt(exp)
    exp.max_mc_iterations = 19
    a, _, _ = iadc.invert_rt(exp)
    assert exp.found
    assert ignored < a < 1  # the sample absorbs less if some of the light was lost
    assert exp.lost_light_settled
    assert exp.lost_light_error is None
    assert exp.ur1_lost > 0.001
    assert (exp.wall_effect is not None) == bool(wall)
    assert exp.measured_rt() == pytest.approx((0.3, 0.2), abs=0.001)


def test_lost_light_limit():
    """The limit can stop the calculation too soon, or before it starts."""
    exp = experiment(1, g=0.5)
    exp.m_r, exp.m_t = 0.3, 0.2
    exp.max_mc_iterations = 0
    iadc.invert_rt(exp)
    assert (exp.ur1_lost, exp.lost_light_settled) == (0, True)
    exp.max_mc_iterations = 1
    iadc.invert_rt(exp)
    assert exp.found
    assert not exp.lost_light_settled


@pytest.mark.parametrize("name, value", [("mua", 0.1), ("mus", 1.5), ("musp", 0.6)])
def test_known_coefficients_are_used(name, value):
    """A known coefficient is used without calling `scale_constraints()`, and the same way in both programs."""
    exp = experiment(g=0.5)
    exp.m_r = 0.3
    setattr(exp, "default_" + name, value)
    a, b, _ = iadc.invert_rt(exp)
    assert exp.found
    assert exp.default_ba is exp.default_bs is exp.default_bsp is None
    assert exp.invert_rt()[:2] == pytest.approx((a, b), rel=1e-3)
