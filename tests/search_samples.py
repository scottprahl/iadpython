"""Samples and measurements for testing the searches.

Used by `test_one_parameter_searches.py` and `test_two_parameter_searches.py`.
"""

import numpy as np

import iadpython as iad

THICKNESS = 5

# spheres, index of slide above, index of slide below, angle in degrees, baffles
SETUPS = {
    "no_slides": (0, 1.0, 1.0, 0, True),
    "slides": (0, 1.5, 1.5, 0, True),
    "top_slide": (0, 1.5, 1.0, 0, True),
    "tilted": (0, 1.5, 1.5, 50, True),
    "one_sphere": (1, 1.5, 1.5, 0, True),
    "no_baffle": (1, 1.0, 1.0, 0, False),
    "two_spheres": (2, 1.5, 1.5, 0, True),
}

# albedo, optical thickness, anisotropy
SAMPLES = [
    (0.0, 0.03, 0.0),
    (0.0, 3.0, 0.0),
    (0.3, 0.03, -0.7),
    (0.3, 1.0, 0.0),
    (0.6, 1.0, 0.5),
    (0.9, 0.03, 0.8),
    (0.9, 0.3, 0.5),
    (0.9, 1.0, -0.7),
    (0.9, 10.0, 0.8),
    (0.99, 0.3, -0.7),
    (0.99, 3.0, 0.5),
    (0.99, 10.0, 0.95),
    (0.99, 40.0, 0.8),
    (0.999, 30.0, -0.7),
    (0.999, 100.0, 0.5),
    (0.999, 100.0, 0.95),
    (1.0, 0.3, 0.0),
    (1.0, 30.0, 0.5),
    (1.0, 100.0, 0.0),
    (1.0, 1000.0, 0.8),
]
FEW = SAMPLES[3::4]


def make_experiment(setup, a=None, b=None, g=None):
    """Return an experiment without measurements."""
    spheres, n_above, n_below, angle, baffle = SETUPS[setup]
    sample = iad.Sample(a=a, b=b, g=g, n=1.4, n_above=n_above, n_below=n_below, d=THICKNESS, quad_pts=8)
    if angle:
        sample.quad_pts = 12
        sample.nu_0 = float(np.cos(np.radians(angle)))
    exp = iad.Experiment(sample=sample, num_spheres=spheres)
    exp.method = "substitution"
    exp.max_mc_iterations = 0
    if spheres:
        exp.r_sphere = iad.Sphere(100, 20, d_third=12, d_detector=5, r_wall=0.97, r_std=0.98)
        exp.t_sphere = iad.Sphere(100, 20, d_third=0, d_detector=5, r_wall=0.97, r_std=1, refl=False)
        exp.r_sphere.baffle = exp.t_sphere.baffle = baffle
    return exp


def known_values(letters, a, b, g):
    """Return the constraints for the known values, where A = mu_a, F = mu_s, and j = mu_s'."""
    mu_a, mu_s, mu_sp = b * (1 - a), b * a, b * a * (1 - g)
    values = {
        "a": {"a": a},
        "b": {"b": b},
        "g": {"g": g},
        "A": {"mua": mu_a / THICKNESS, "ba": mu_a},
        "F": {"mus": mu_s / THICKNESS, "bs": mu_s},
        "j": {"musp": mu_sp / THICKNESS, "bsp": mu_sp},
    }
    return {name: value for letter in letters for name, value in values[letter].items()}
