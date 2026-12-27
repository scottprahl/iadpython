"""Tests for light that is not incident along the normal."""

import numpy as np
import pytest
import iadpython

# n, n_above, n_below, angle, a, b, g, UR1, UT1 from `iad -z -q 24 -i angle`
CASES = [
    (1.4, 1.5, 1.5, 40, 0.9, 1, 0.5, 0.1871, 0.5579),
    (1.4, 1.5, 1.0, 60, 0.5, 4, 0.0, 0.1441, 0.0115),
    (1.0, 1.0, 1.0, 40, 0.9, 1, 0.5, 0.1815, 0.6590),
    (1.6, 1.45, 1.45, 80, 0.99, 10, 0.9, 0.5383, 0.2279),
]


@pytest.mark.parametrize("n,n_above,n_below,angle,a,b,g,ur1,ut1", CASES)
def test_oblique_matches_iad(n, n_above, n_below, angle, a, b, g, ur1, ut1):
    """Total reflection and transmission agree with `iad`."""
    s = iadpython.Sample(a=a, b=b, g=g, n=n, n_above=n_above, n_below=n_below, quad_pts=24)
    s.nu_0 = np.cos(np.radians(angle))
    assert s.rt()[:2] == pytest.approx((ur1, ut1), abs=1e-4)


def test_angle_does_not_change_index():
    """Setting the angle leaves the index alone and allows only multiples of 12 points."""
    s = iadpython.Sample(a=0.5, b=1, n=1.4, quad_pts=8)
    s.nu_0 = 0.5
    assert (s.n, s.nu_0, s.quad_pts) == (1.4, 0.5, 12)
    s.quad_pts = 32
    assert s.quad_pts == 24


def test_conserves_light():
    """Nothing is lost when nothing absorbs."""
    s = iadpython.Sample(a=1, b=3, g=0.8, n=1.4, n_above=1.5, n_below=1.5, quad_pts=24)
    s.nu_0 = np.cos(np.radians(50))
    ur1, ut1, uru, utu = s.rt()
    assert ur1 + ut1 == pytest.approx(1, abs=1e-4)
    assert uru + utu == pytest.approx(1, abs=1e-4)


def test_optical_thickness_from_unscattered_light():
    """Unscattered light travels at the angle inside the sample."""
    s = iadpython.Sample(a=0.9, b=1, g=0.5, n=1.4, n_above=1.5, n_below=1.5, quad_pts=12)
    s.nu_0 = 0.5
    _, t_u = iadpython.specular_rt(1.5, 1.4, 1.5, 1, iadpython.cos_snell(1, 0.5, 1.4))
    assert iadpython.Experiment(sample=s, u=t_u).what_is_b() == pytest.approx(1)


def test_oblique_inversion():
    """The inverse calculation recovers the optical properties."""
    s = iadpython.Sample(a=0.9, b=1, g=0.5, d=1, n=1.4, quad_pts=12)
    s.nu_0 = np.cos(np.radians(40))
    ur1, ut1, _, _ = s.rt()
    exp = iadpython.Experiment(r=ur1, t=ut1, sample=s, default_g=0.5)
    a, b, _ = exp.invert_rt()
    assert (a, b) == pytest.approx((0.9, 1), rel=1e-3)
