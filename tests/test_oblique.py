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

# angle, slides as in `iad -G`, UR1 and UT1 from Monte Carlo (MC_RT in mc_lost.w) for
# a=0.8, b=1, g=0.5, n=1.4 with absorbing slides (n=1.6 and b=0.3)
SLIDE_CASES = [
    (0, "0", 0.1039, 0.5528),
    (0, "2", 0.0818, 0.2706),
    (0, "t", 0.0881, 0.3875),
    (0, "b", 0.0866, 0.3823),
    (0, "n", 0.0881, 0.3823),
    (0, "f", 0.0866, 0.3875),
    (20, "0", 0.1065, 0.5401),
    (20, "2", 0.0825, 0.2604),
    (20, "t", 0.0890, 0.3753),
    (20, "b", 0.0883, 0.3709),
    (20, "n", 0.0890, 0.3709),
    (20, "f", 0.0883, 0.3753),
    (40, "0", 0.1186, 0.5009),
    (40, "2", 0.0900, 0.2304),
    (40, "t", 0.0973, 0.3384),
    (40, "b", 0.0978, 0.3370),
    (40, "n", 0.0973, 0.3370),
    (40, "f", 0.0978, 0.3384),
    (60, "0", 0.1680, 0.4260),
    (60, "2", 0.1369, 0.1809),
    (60, "t", 0.1455, 0.2739),
    (60, "b", 0.1432, 0.2770),
    (60, "n", 0.1455, 0.2770),
    (60, "f", 0.1432, 0.2739),
    (75, "0", 0.3267, 0.3029),
    (75, "2", 0.2981, 0.1189),
    (75, "t", 0.3079, 0.1851),
    (75, "b", 0.2987, 0.1904),
    (75, "n", 0.3079, 0.1904),
    (75, "f", 0.2987, 0.1851),
]


def with_slides(angle, slides, quad_pts=24):
    """Return a sample with slides that absorb light."""
    s = iadpython.Sample(a=0.8, b=1, g=0.5, d=1, n=1.4, quad_pts=quad_pts)
    if slides in "2tn":
        s.n_above, s.d_above, s.b_above = 1.6, 1, 0.3
    if slides in "2bf":
        s.n_below, s.d_below, s.b_below = 1.6, 1, 0.3
    s.flip_sample = slides in "nf"
    s.nu_0 = np.cos(np.radians(angle))
    return s


@pytest.mark.parametrize("angle,slides,ur1,ut1", SLIDE_CASES)
def test_slides_match_monte_carlo(angle, slides, ur1, ut1):
    """Reflection and transmission are right whichever side the light enters."""
    assert with_slides(angle, slides).rt()[:2] == pytest.approx((ur1, ut1), abs=8e-4)


@pytest.mark.parametrize("num_spheres", [0, 1, 2])
@pytest.mark.parametrize("angle,slides", [case[:2] for case in SLIDE_CASES])
def test_slides_round_trip(angle, slides, num_spheres):
    """The inverse calculation recovers the optical properties."""
    exp = iadpython.Experiment(sample=with_slides(angle, slides, quad_pts=12), num_spheres=num_spheres, default_g=0.5)
    if num_spheres:
        exp.r_sphere = iadpython.Sphere(200, 25, 13, 0, 2, 0, r_std=0.98, r_wall=0.96)
        exp.t_sphere = iadpython.Sphere(200, 25, 13, 0, 2, 0, r_std=0.98, r_wall=0.96, refl=False)
    exp.m_r, exp.m_t = exp.measured_rt()
    a, b, _ = exp.invert_rt()
    assert (a, b) == pytest.approx((0.8, 1), rel=3e-3)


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
