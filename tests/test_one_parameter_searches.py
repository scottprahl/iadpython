"""Check every search for one unknown value with many samples.

Measurements are calculated for a known sample, and then the search must find a sample that
matches them.  Because the measurements are exact, there is always a match.

The same samples are tested in the `iad` repository by `tests/cli/test_iad_one_parameter.sh`.
"""

import numpy as np
import pytest

import iadpython as iad
from iadpython import iadcommand
from iadpython.iad import _search_everywhere

THICKNESS = 5

# known values for each search: A = mu_a, F = mu_s, j = mu_s'
SEARCHES = {
    "a": "bg",
    "b": "ag",
    "bs": "Ag",
    "ba": "Fg",
    "ba_musp": "jg",
    "g": "ab",
    "g_a_musp": "aj",
    "g_mua_musp": "Aj",
    "g_b_musp": "bj",
}

# Only one sample has these measurements, so the coefficients must be right too.
UNIQUE = {("a", "r"), ("a", "t"), ("b", "t"), ("bs", "t"), ("ba", "r"), ("ba", "t"), ("ba_musp", "r"), ("ba_musp", "t")}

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

# the error has a dip that is narrower than the first spacing of the trial values
NARROW = [
    ("one_sphere", "g_a_musp", "rt", (0.99806, 0.282, 0.646)),
    ("one_sphere", "g_b_musp", "t", (0.99833, 89.87, -0.207)),
    ("no_baffle", "g", "rt", (0.99970, 0.3869, -0.765)),
    ("no_baffle", "g", "rt", (0.99356, 0.06389, -0.778)),
    ("no_baffle", "g_mua_musp", "rt", (0.98824, 1.178, -0.361)),
    ("two_spheres", "g_b_musp", "rt", (0.7602, 13.0, -0.719)),
]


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


def known_values(search, a, b, g):
    """Return the constraints for a search."""
    mu_a, mu_s, mu_sp = b * (1 - a), b * a, b * a * (1 - g)
    values = {
        "a": {"a": a},
        "b": {"b": b},
        "g": {"g": g},
        "A": {"mua": mu_a / THICKNESS, "ba": mu_a},
        "F": {"mus": mu_s / THICKNESS, "bs": mu_s},
        "j": {"musp": mu_sp / THICKNESS, "bsp": mu_sp},
    }
    return {name: value for letter in SEARCHES[search] for name, value in values[letter].items()}


def check(setup, search, measured, truth):
    """Return a description of what is wrong, or None."""
    a, b, g = truth
    m_r, m_t = make_experiment(setup, a=a, b=b, g=g).measured_rt()
    if "t" in measured and m_t < 1e-6:
        return None

    exp = make_experiment(setup)
    exp.m_r = float(m_r) if "r" in measured else None
    exp.m_t = float(m_t) if "t" in measured else None
    for name, value in known_values(search, a, b, g).items():
        setattr(exp, "default_" + name, value)
    exp.invert_rt()

    where = f"a={a} b={b} g={g} M_R={m_r:.6f} M_T={m_t:.6f}: found a={exp.sample.a} b={exp.sample.b} g={exp.sample.g}"
    if not exp.found:
        return "no match for " + where

    # the search must leave the sample holding the answer
    fit_r, fit_t = exp.measured_rt()
    for letter, fit, value in (("r", fit_r, m_r), ("t", fit_t, m_t)):
        if letter in measured and abs(fit - value) > 0.0011 * max(value, 0.01):
            return f"M_{letter.upper()}={fit:.6f} is wrong for " + where

    if (search, measured) in UNIQUE:
        mu_a, _, mu_sp = exp.coefficients()
        true_a, true_sp = b * (1 - a) / THICKNESS, b * a * (1 - g) / THICKNESS
        if abs(mu_a - true_a) > 0.03 * true_a + 0.0005 or abs(mu_sp - true_sp) > 0.03 * true_sp + 0.0005:
            return f"mu_a={mu_a:.4f} and not {true_a:.4f}, mu_s'={mu_sp:.4f} and not {true_sp:.4f} for " + where
    return None


@pytest.mark.parametrize("measured", ["r", "t", "rt"])
@pytest.mark.parametrize("search", SEARCHES)
@pytest.mark.parametrize("setup", SETUPS)
def test_exact_measurements_are_matched(setup, search, measured):
    """Find a match for measurements that were calculated."""
    samples = SAMPLES if setup in ("no_slides", "slides") and measured != "rt" else FEW
    problems = [check(setup, search, measured, truth) for truth in samples]
    problems = [problem for problem in problems if problem]
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("setup, search, measured, truth", NARROW)
def test_narrow_dips_are_found(setup, search, measured, truth):
    """Repeat the search with half the spacing when nothing matches."""
    assert check(setup, search, measured, truth) is None


@pytest.mark.parametrize("m_r, mark", [("0.02777", "*"), ("0.0277", "r")])
def test_rounded_reflection_of_a_clear_sample(capsys, monkeypatch, m_r, mark):
    """Allow for rounding of the smallest possible reflection, which is 0.0277778 for a thick sample."""
    options = ["iadp", "-M", "0", "-V", "1", "-S", "0", "-r", m_r, "-n", "1.4", "-b", "10", "-g", "0"]
    monkeypatch.setattr("sys.argv", options)
    try:
        iadcommand.main()
    except SystemExit:
        pass
    assert capsys.readouterr().out.split()[-1] == mark


def test_search_does_not_stop_on_a_flat_error():
    """Find a dip that is far from the start, with a constant error on both sides."""
    result = _search_everywhere(lambda x: min(1.0, (x - 7.3) ** 2), range(-20, 21), 1e-6)
    assert result.x == pytest.approx(7.3, abs=1e-3)


def test_search_tries_other_dips():
    """The lowest trial value is not always next to the answer."""

    def error(x):
        """Return 0.01 near zero and 0 at 5.5."""
        return min(0.01 + x**2, 4 * (x - 5.5) ** 2)

    assert _search_everywhere(error, range(-10, 11), 1e-6).x == pytest.approx(5.5, abs=1e-3)


def test_search_from_the_end_prefers_large_values():
    """Choose the larger of two answers."""

    def error(x):
        """Return zero at -3.3 and 4.4."""
        return (x + 3.3) ** 2 * (x - 4.4) ** 2

    assert _search_everywhere(error, range(-10, 11), 1e-8, from_end=True).x == pytest.approx(4.4, abs=1e-3)


@pytest.mark.parametrize("answer", [-20, 20])
def test_search_includes_both_ends(answer):
    """Find an answer at the end of the range."""
    result = _search_everywhere(lambda x: abs(x - answer), range(-20, 21), 1e-6)
    assert result.x == answer
