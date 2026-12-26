"""Check the integrating sphere formulas against an independent power balance.

``checks()`` is a physverify specification, so these all work::

    pytest tests/verify_spheres.py
    physverify run tests/verify_spheres.py
    physverify mutate tests/verify_spheres.py --target iadpython/double.py --function first_bounce

The expected values come from ``sphere_reference.py``, which does not use iadpython.
"""

from functools import partial
import itertools
import os
import random
import sys
import numpy as np
from physverify import Check, Result, check_exact
import iadpython

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sphere_reference as reference  # pylint: disable=wrong-import-position,wrong-import-order

R_STD = 0.98
# (ur1, uru, ut1, utu) from nearly transparent to strongly scattering
SAMPLES = ((0.05, 0.10, 0.30, 0.25), (0.10, 0.15, 0.80, 0.70), (0.30, 0.40, 0.40, 0.35), (0.70, 0.72, 0.10, 0.12))
# round-off, plus about 5e-6 because the gain formula rounds off light that the
# baffle sends to a third port that holds the standard, if only while calibrating
FLOOR = 1e-12
FILLED_PORT_FLOOR = 1e-5


def make_sphere(refl, baffle, d_third, r_wall=0.95):
    """Return a small sphere, for which every correction is large."""
    sphere = iadpython.Sphere(
        100, 25, d_third=d_third, d_detector=6, r_detector=0.05, r_std=R_STD, r_wall=r_wall, refl=refl
    )
    sphere.baffle = baffle
    return sphere


def geometry(sphere):
    """Describe a sphere to the reference."""
    return reference.Geometry(
        a_sample=sphere.sample.a,
        a_third=sphere.third.a,
        a_detector=sphere.detector.a,
        r_wall=sphere.r_wall,
        r_detector=sphere.detector.uru,
        baffle=sphere.baffle,
    )


def _exact(errors, floor=FLOOR):
    """Require every error to be round-off."""
    return check_exact(list(range(1, len(errors) + 1)), list(errors), floor=floor)


def one_sphere_reflectance(baffle):
    """M_R for light hitting the wall first, and unscattered light collected or not."""
    sphere = make_sphere(True, baffle, 12)
    errors = []
    for f_wall, f_u, r_u, (ur1, uru, _, _) in itertools.product((0, 0.2), (0, 0.6, 1), (0, 0.04), SAMPLES):
        expected = reference.one_sphere_mr(geometry(sphere), R_STD, ur1, uru, r_u, f_u, f_wall)
        errors.append(abs(sphere.MR(ur1, uru, R_u=r_u, f_u=f_u, f_w=f_wall) - expected))
    return _exact(errors)


def one_sphere_transmittance(baffle, d_third, f_u):
    """M_T with the third port covered by the wall, holding the standard, or open."""
    sphere = make_sphere(False, baffle, d_third)
    errors = []
    for t_u, (_, uru, ut1, _) in itertools.product((0, 0.1), SAMPLES):
        expected = reference.one_sphere_mt(geometry(sphere), R_STD, ut1, uru, t_u, f_u)
        errors.append(abs(sphere.MT(ut1, uru, T_u=t_u, f_u=f_u) - expected))
    return _exact(errors, FILLED_PORT_FLOOR if d_third > 0 else FLOOR)


def two_spheres(r_baffle, t_baffle):
    """M_R and M_T together, also when the two faces of the sample differ."""
    double = iadpython.DoubleSphere(make_sphere(True, r_baffle, 12), make_sphere(False, t_baffle, 8, r_wall=0.9))
    r_geometry, t_geometry = geometry(double.r_sphere), geometry(double.t_sphere)
    errors = []
    for f_wall, bottom, (ur1, uru, ut1, utu) in itertools.product((0, 0.2), (1, 0.7), SAMPLES):
        double.f_r = f_wall
        expected = reference.two_sphere_rt(
            r_geometry, t_geometry, R_STD, ur1, ut1, uru, utu, uru_bottom=bottom * uru, f_wall=f_wall
        )
        errors.extend(np.abs(np.subtract(double.measured_rt(ur1, uru, ut1, utu, bottom * uru), expected)))
    return _exact(errors)


def calibration_points(baffle):
    """The standard must read r_std, and an empty port must read M_R=0 and M_T=1."""
    sphere = make_sphere(True, baffle, 12)
    errors = []
    for f_wall in (0, 0.3):
        errors.append(abs(sphere.MR(R_STD, R_STD, f_w=f_wall) - R_STD))
        errors.append(abs(sphere.MR(0, 0, f_w=f_wall)))
    # an empty sample port gives M_T=1, because all of the light is unscattered
    for d_third in (0, 12):
        errors.append(abs(make_sphere(False, baffle, d_third).MT(1, 0, T_u=1, f_u=1) - 1))
    return _exact(errors)


def black_walls():
    """With black baffled walls, no light gets back to the sample from either sphere."""
    double = iadpython.DoubleSphere(make_sphere(True, True, 12, r_wall=0), make_sphere(False, True, 8, r_wall=0))
    return _exact([abs(double.gain_11(0.4, 0.5) - 1), abs(double.gain_22(0.4, 0.5) - 1)])


def reference_conserves_energy():
    """In the reference, all light must be absorbed by a surface or leave by a port."""
    errors = []
    for baffle in (True, False):
        go = geometry(make_sphere(True, baffle, 12)).destinations()
        errors.extend(np.abs(go.sum(axis=0) - 1))
    return _exact(errors)


def photons_through_one_sphere(baffle):
    """Follow single photons that leave a very large sample port."""
    sphere = iadpython.Sphere(100, 70, d_third=20, d_detector=40, r_detector=0.1, r_wall=0.5)
    sphere.baffle = baffle
    sphere.sample.uru = 0.4
    random.seed(20261226)
    detected = np.array([sphere.do_one_photon()[0] for _ in range(40000)])
    expected = sphere.detector.a * (1 - 0.1) * sphere.first_bounce(0.4) * sphere.gain(0.4, 0)
    error = abs(detected.mean() - expected)
    allowed = 4 * detected.std() / np.sqrt(len(detected)) + 0.01 * expected
    return Result("PASS" if error < allowed else "FAIL", f"difference {error} is allowed to be {allowed}")


def photons_through_two_spheres():
    """Follow single photons, which uses neither the formulas nor the power balance."""
    double = iadpython.DoubleSphere(make_sphere(True, True, 12, 0.8), make_sphere(False, True, 12, 0.8))
    double.ur1, double.ut1 = 0.3, 0.5
    double.uru, double.utu = 0.3, 0.5
    random.seed(20261226)
    counts = np.array([double.do_one_photon() for _ in range(40000)])
    absorbed = 1 - np.array([double.r_sphere.detector.uru, double.t_sphere.detector.uru])
    expected = absorbed * [double.two_sphere_r(0.3, 0.3, 0.5, 0.5), double.two_sphere_t(0.3, 0.3, 0.5, 0.5)]
    error = np.abs(counts.mean(axis=0) - expected)
    # the photons redistribute light blocked by the baffle slightly differently
    allowed = 4 * counts.std(axis=0) / np.sqrt(len(counts)) + 0.01 * expected
    status = "PASS" if np.all(error < allowed) else "FAIL"
    return Result(status, f"difference {error} is allowed to be {allowed}")


def checks():
    """Return every check, in the form that physverify expects."""
    onoff = {True: "baffle", False: "no baffle"}
    result = [
        Check("invariant", "reference conserves energy", reference_conserves_energy),
        Check("limit", "black walls", black_walls),
        Check("reference", "photons through two spheres", photons_through_two_spheres),
    ]
    for baffle, name in onoff.items():
        result.append(Check("reference", f"M_R {name}", lambda b=baffle: one_sphere_reflectance(b)))
        result.append(Check("reference", f"photons {name}", lambda b=baffle: photons_through_one_sphere(b)))
        result.append(Check("limit", f"calibration {name}", lambda b=baffle: calibration_points(b)))
        for d_third, f_u, port in ((0, 1, "covered"), (12, 1, "standard"), (12, 0, "open")):
            run = partial(one_sphere_transmittance, baffle, d_third, f_u)
            result.append(Check("reference", f"M_T {name}, third port {port}", run))
        for t_baffle, t_name in onoff.items():
            run = partial(two_spheres, baffle, t_baffle)
            result.append(Check("reference", f"two spheres, {name} and {t_name}", run))
    return result
