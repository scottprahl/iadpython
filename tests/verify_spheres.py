"""Check the integrating sphere formulas against an independent power balance.

``checks()`` is a physverify specification, so these all work::

    pytest tests/verify_spheres.py
    physverify run tests/verify_spheres.py
    physverify mutate tests/verify_spheres.py --target iadpython/double.py --function first_bounce

The expected values come from ``sphere_reference.py`` and ``sphere_ray_trace.py``, which do
not use iadpython.
"""

from functools import partial
import itertools
import random
import sys
from pathlib import Path
import numpy as np
from physverify import Check, Result, check_exact
from physverify.stochastic.directions import check_direction_sampler
import iadpython

sys.path.insert(0, str(Path(__file__).resolve().parent))
# pylint: disable=wrong-import-position,wrong-import-order,protected-access
import sphere_ray_trace as ray_trace
import sphere_reference as reference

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


def two_spheres(r_baffle, t_baffle, d_third, f_tu):
    """M_R and M_T together, also with unscattered light and when the two faces of the sample differ."""
    double = iadpython.DoubleSphere(make_sphere(True, r_baffle, 12), make_sphere(False, t_baffle, d_third, r_wall=0.9))
    r_geometry, t_geometry = geometry(double.r_sphere), geometry(double.t_sphere)
    errors = []
    cases = itertools.product((0, 0.2), (1, 0.7), ((0, 0, 1), (0.04, 0.1, 0.6)), SAMPLES)
    for f_wall, bottom, (r_u, t_u, f_ru), (ur1, uru, ut1, utu) in cases:
        double.f_r = f_wall
        light = {"r_u": r_u, "t_u": t_u, "f_ru": f_ru, "f_tu": f_tu}
        expected = reference.two_sphere_rt(
            r_geometry, t_geometry, R_STD, ur1, ut1, uru, utu, uru_bottom=bottom * uru, f_wall=f_wall, **light
        )
        actual = double.measured_rt(ur1, uru, ut1, utu, bottom * uru, R_u=r_u, T_u=t_u, f_ru=f_ru, f_tu=f_tu)
        errors.extend(np.abs(np.subtract(actual, expected)))
    return _exact(errors, FILLED_PORT_FLOOR if t_baffle and d_third > 0 else FLOOR)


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


def _photons_agree(detected, expected, tolerance=0.0, resolution=0.02):
    """Require the average of many photons to match, and the test to be precise enough to matter."""
    average = detected.mean(axis=1)
    stderr = detected.std(axis=1) / np.sqrt(detected.shape[1])
    allowed = 4 * stderr + tolerance * expected
    values = f"photons {average}, equations {expected}, allowed difference {allowed}"
    if np.any(np.abs(average - expected) > allowed):
        return Result("FAIL", values)
    if np.any(allowed > resolution * expected):
        return Result("INCONCLUSIVE", values)
    return Result("PASS", values)


def _detected_power(double, sample):
    """Light absorbed by each detector according to the equations."""
    absorbed = 1 - np.array([double.r_sphere.detector.uru, double.t_sphere.detector.uru])
    return absorbed * [double.two_sphere_r(*sample), double.two_sphere_t(*sample)]


def two_reflecting_detectors(baffles, f_wall=0.0):
    """Two different spheres with detectors that reflect, so light is detected more than once.

    The detectors are large so that fewer photons are needed.
    """
    r_sphere = iadpython.Sphere(60, 25, d_third=10, d_detector=30, r_detector=0.5, r_wall=0.9)
    t_sphere = iadpython.Sphere(90, 25, d_third=20, d_detector=40, r_detector=0.3, r_wall=0.85)
    r_sphere.baffle, t_sphere.baffle = baffles
    double = iadpython.DoubleSphere(r_sphere, t_sphere)
    double.f_r = f_wall
    return double


def photons_through_two_spheres(baffles, f_wall):
    """Follow many photons, which use neither the formulas nor the power balance."""
    double = two_reflecting_detectors(baffles, f_wall)
    sample = (0.2, 0.5, 0.6, 0.4)
    detected = double._follow_photons(600000, np.random.default_rng(20261226), sample)
    # a baffle sends slightly different amounts of light to the third port than in the equations
    return _photons_agree(detected, _detected_power(double, sample), 0.001 if any(baffles) else 0)


def single_photons_through_two_spheres():
    """The slow program that follows one photon at a time obeys the same rules."""
    double = two_reflecting_detectors((True, False))
    double.ur1, double.uru, double.ut1, double.utu = sample = (0.2, 0.5, 0.6, 0.4)
    random.seed(20261226)
    detected = np.array([double.do_one_photon() for _ in range(40000)]).T
    return _photons_agree(detected, _detected_power(double, sample), 0.001, resolution=0.08)


def rays_through_two_spheres():
    """Trace rays with real geometry, which does not assume that light spreads evenly."""
    double = two_reflecting_detectors((False, False))
    spheres = [
        ray_trace.RoundSphere(s.d, s.sample.d, s.detector.d, s.third.d, s.r_wall, s.detector.uru)
        for s in (double.r_sphere, double.t_sphere)
    ]
    sample = (0.2, 0.5, 0.6, 0.4)
    detected = ray_trace.trace(spheres, sample, 600000, np.random.default_rng(20261226))
    return _photons_agree(detected, _detected_power(double, sample))


def ray_directions():
    """Rays must leave a surface with a cosine distribution."""
    normal = np.array([0.6, 0, 0.8])
    return check_direction_sampler(
        lambda rng, n: ray_trace.lambertian(np.tile(normal, (n, 1)), rng), law="lambert", normal=normal
    )


def checks():
    """Return every check, in the form that physverify expects."""
    onoff = {True: "baffle", False: "no baffle"}
    result = [
        Check("invariant", "reference conserves energy", reference_conserves_energy),
        Check("limit", "black walls", black_walls),
        Check("reference", "one photon at a time through two spheres", single_photons_through_two_spheres),
        Check("reference", "rays through two spheres", rays_through_two_spheres),
        Check("invariant", "ray directions", ray_directions),
    ]
    for baffle, name in onoff.items():
        result.append(Check("reference", f"M_R {name}", lambda b=baffle: one_sphere_reflectance(b)))
        result.append(Check("reference", f"photons {name}", lambda b=baffle: photons_through_one_sphere(b)))
        result.append(Check("limit", f"calibration {name}", lambda b=baffle: calibration_points(b)))
        for d_third, f_u, port in ((0, 1, "covered"), (12, 1, "standard"), (12, 0, "open")):
            run = partial(one_sphere_transmittance, baffle, d_third, f_u)
            result.append(Check("reference", f"M_T {name}, third port {port}", run))
        for t_baffle, t_name in onoff.items():
            for d_third, f_tu, port in ((0, 1, "covered"), (8, 1, "standard"), (8, 0, "open")):
                run = partial(two_spheres, baffle, t_baffle, d_third, f_tu)
                result.append(Check("reference", f"two spheres, {name} and {t_name}, third port {port}", run))
            for f_wall in (0, 0.3):
                run = partial(photons_through_two_spheres, (baffle, t_baffle), f_wall)
                title = f"photons in two spheres, {name} and {t_name}, {f_wall:.0%} hits wall first"
                result.append(Check("reference", title, run))
    return result
