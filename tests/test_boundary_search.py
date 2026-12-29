"""Searches must not get stuck on the edge of the allowed optical properties.

The first step of the search is 5% of the albedo.  With little absorption that passes
a=1, and stopping each step at a=1 used to trap the search there.  It then reported
no absorption and failed, or reported success with a poor fit.
"""

import itertools

import numpy as np
import pytest

import iadpython


def _experiment(num_spheres, a, b, g=0.0):
    """Return an experiment whose measurements match the given properties."""
    sample = iadpython.Sample(a=a, b=b, g=g, n=1.365, n_above=1.5875, n_below=1.5875, d=2, quad_pts=8)
    exp = iadpython.Experiment(sample=sample, num_spheres=num_spheres)
    if num_spheres:
        exp.r_sphere = iadpython.Sphere(203.2, 44.45, d_third=6.5, d_detector=1, r_wall=0.97, r_std=1)
        exp.t_sphere = iadpython.Sphere(203.2, 44.45, d_third=0, d_detector=1, r_wall=0.97, r_std=1, refl=False)
        exp.r_sphere.baffle = True
        exp.t_sphere.baffle = True
    exp.m_r, exp.m_t = exp.measured_rt()
    return exp


@pytest.mark.parametrize(
    "num_spheres,absorption,b", list(itertools.product((0, 1), (1e-2, 1e-3, 1e-4, 1e-5), (0.5, 3.0, 10.0)))
)
def test_small_absorption_is_recovered(num_spheres, absorption, b):
    """Any small absorption must be found, however close the albedo is to one."""
    exp = _experiment(num_spheres, 1 - absorption, b)
    a_fit, b_fit, _ = exp.invert_rt()
    assert exp.found
    # a thin sample absorbs less light, so its albedo is known less well
    assert 1 - a_fit == pytest.approx(absorption, abs=2e-5 / min(b, 1) + 0.02 * absorption)
    assert b_fit == pytest.approx(b, rel=2e-3)


def test_no_absorption_is_recovered():
    """A sample without absorption must stay on the boundary."""
    exp = _experiment(1, 1.0, 5.0)
    a_fit, b_fit, _ = exp.invert_rt()
    assert exp.found
    assert a_fit == pytest.approx(1, abs=2e-5)
    assert b_fit == pytest.approx(5, rel=2e-3)


def test_impossible_measurement_still_fails():
    """A restart must not turn measurements that nothing can match into a success."""
    exp = _experiment(1, 1.0, 10.0)
    exp.m_r = np.float64(exp.m_r + 0.05)
    exp.invert_rt()
    assert not exp.found
