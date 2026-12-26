# pylint: disable=protected-access
"""Check the C sphere formulas against the same power balance as tests/verify_spheres.py."""

import itertools
import os
import sys
import pytest
import iadpython

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
import sphere_reference as reference  # pylint: disable=wrong-import-position,wrong-import-order

iadc = pytest.importorskip("iadpython.iadc", exc_type=ImportError)

R_STD = 0.98
R_U, T_U = 0.04, 0.1
SAMPLES = ((0.10, 0.15, 0.80, 0.70), (0.30, 0.40, 0.40, 0.35), (0.70, 0.72, 0.12, 0.12))


def _sphere(refl, baffle, d_third, r_wall):
    sphere = iadpython.Sphere(
        100, 25, d_third=d_third, d_detector=6, r_detector=0.05, r_std=R_STD, r_wall=r_wall, refl=refl
    )
    sphere.baffle = baffle
    geometry = reference.Geometry(
        sphere.sample.a, sphere.third.a, sphere.detector.a, r_wall, r_detector=0.05, baffle=baffle
    )
    return sphere, geometry


def _c_measured(num_spheres, r_sphere, t_sphere, optics, f_u, f_wall):
    ur1, uru, ut1, utu = optics
    exp = iadpython.Experiment(
        sample=iadpython.Sample(a=0.5, b=1, g=0), num_spheres=num_spheres, r_sphere=r_sphere, t_sphere=t_sphere
    )
    exp.fraction_of_rc_in_mr = exp.fraction_of_tc_in_mt = f_u
    exp.f_r = f_wall
    return iadc._c_calculate_measured_rt_from_rt(exp, ur1, ut1, uru, utu, R_U, T_U)


@pytest.mark.parametrize("baffle", (True, False))
@pytest.mark.parametrize("d_third,f_u", ((0, 1), (12, 1), (12, 0)))
@pytest.mark.parametrize("f_wall", (0, 0.2))
def test_one_sphere(baffle, d_third, f_u, f_wall):
    """One-sphere M_R and M_T for each baffle and third port."""
    r_sphere, r_geometry = _sphere(True, baffle, 12, 0.95)
    t_sphere, t_geometry = _sphere(False, baffle, d_third, 0.92)
    for optics in SAMPLES:
        ur1, uru, ut1, _ = optics
        m_r, m_t = _c_measured(1, r_sphere, t_sphere, optics, f_u, f_wall)
        assert m_r == pytest.approx(reference.one_sphere_mr(r_geometry, R_STD, ur1, uru, R_U, f_u, f_wall), abs=1e-10)
        expected = reference.one_sphere_mt(t_geometry, R_STD, ut1, uru, T_U, f_u)
        assert m_t == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("r_baffle,t_baffle", list(itertools.product((True, False), repeat=2)))
@pytest.mark.parametrize("f_wall", (0, 0.2))
def test_two_spheres(r_baffle, t_baffle, f_wall):
    """Two-sphere M_R and M_T for each combination of baffles."""
    r_sphere, r_geometry = _sphere(True, r_baffle, 12, 0.95)
    t_sphere, t_geometry = _sphere(False, t_baffle, 8, 0.9)
    for optics in SAMPLES:
        ur1, uru, ut1, utu = optics
        expected = reference.two_sphere_rt(
            r_geometry, t_geometry, R_STD, ur1, ut1, uru, utu, f_wall=f_wall, r_u=R_U, t_u=T_U
        )
        # the gain with a baffle is approximate when the exit port holds the standard
        assert _c_measured(2, r_sphere, t_sphere, optics, 1, f_wall) == pytest.approx(expected, abs=1e-5)
