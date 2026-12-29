"""Check every search for two unknown values with many samples.

Measurements are calculated for a known sample, and then the search must find a sample that
matches them.  Because the measurements are exact, there is always a match.

The same samples are tested in the `iad` repository by `tests/cli/test_iad_two_parameter.sh`.
"""

import pytest

from search_samples import FEW, SAMPLES, SETUPS, THICKNESS, known_values, make_experiment
import iadpython as iad
from iadpython import iadcommand

# known values for each search: A = mu_a, F = mu_s, j = mu_s'
SEARCHES = {
    "ab": "g",
    "ag": "b",
    "bg": "a",
    "bsg": "A",
    "bag": "F",
    "bag_musp": "j",
    "ag_from_mu": "",
}

# the simplex alone does not find a match for these
HARD = [
    ("slides", "ag", (0.99941, 5.863, -0.445)),
    ("top_slide", "ag", (0.96735, 14.86, 0.108)),
    ("one_sphere", "ag", (0.99275, 33.38, 0.547)),
    ("one_sphere", "bg", (0.0676, 0.7827, -0.742)),
    ("one_sphere", "bg", (0.999, 3.0, 0.95)),
    ("no_baffle", "bg", (0.49383, 5.523, -0.67)),
    ("one_sphere", "bag", (0.18445, 10.91, 0.541)),
    ("one_sphere", "bag", (0.99623, 0.08104, -0.579)),
    ("two_spheres", "bag", (0.34384, 0.1067, -0.025)),
    ("two_spheres", "bag", (0.87772, 6.891, -0.454)),
    ("slides", "bag_musp", (0.9, 0.3, 0.95)),
    ("slides", "bag_musp", (0.3, 3.0, -0.5)),
    ("one_sphere", "bag_musp", (0.99, 0.3, 0.95)),
    ("no_baffle", "bag_musp", (0.31297, 0.9508, -0.45)),
    ("slides", "bsg", (0.9, 0.3, -0.5)),
    ("slides", "bsg", (0.99, 30.0, -0.5)),
    ("top_slide", "bsg", (0.22642, 0.06224, -0.157)),
    ("tilted", "bsg", (0.89295, 0.04426, -0.753)),
    ("one_sphere", "bsg", (0.999, 0.3, 0.95)),
    ("no_baffle", "bsg", (0.99852, 0.5284, 0.968)),
    ("two_spheres", "bsg", (0.60035, 12.27, -0.422)),
    # the answer is one of the anisotropies that are tried, and the sign of its error is only rounding
    ("tilted", "bsg", (1.0, 1000.0, 0.8)),
]


def unscattered(exp):
    """Return the unscattered transmission."""
    s = exp.sample
    nu_inside = iad.cos_snell(1, s.nu_0, s.n)
    return float(iad.specular_rt(s.n_above, s.n, s.n_below, s.b, nu_inside, s.b_above, s.b_below)[1])


def check(setup, search, truth):
    """Return a description of what is wrong, or None."""
    a, b, g = truth
    exp = make_experiment(setup, a=a, b=b, g=g)
    m_r, m_t = (float(x) for x in exp.measured_rt())
    m_u = unscattered(exp)
    if m_t < 1e-6 or (search == "ag_from_mu" and m_u < 1e-6):
        return None

    exp = make_experiment(setup)
    exp.m_r, exp.m_t = m_r, m_t
    if search == "ag_from_mu":
        exp.m_u = m_u
    for name, value in known_values(SEARCHES[search], a, b, g).items():
        setattr(exp, "default_" + name, value)
    exp.invert_rt()

    s = exp.sample
    where = f"a={a} b={b} g={g} M_R={m_r:.6f} M_T={m_t:.6f}: found a={s.a} b={s.b} g={s.g}"
    if not exp.found:
        return "no match for " + where

    # the search must leave the sample holding the answer
    for name, fit, value in zip(("M_R", "M_T"), exp.measured_rt(), (m_r, m_t)):
        if abs(fit - value) > 0.0011 * max(value, 0.01):
            return f"{name}={fit:.6f} is wrong for " + where

    # known values must not change
    for name, value in known_values(SEARCHES[search], a, b, g).items():
        found = {"a": s.a, "b": s.b, "g": s.g, "ba": s.b * (1 - s.a), "bs": s.b * s.a, "bsp": s.b * s.a * (1 - s.g)}
        if name in found and found[name] != pytest.approx(value, rel=1e-6, abs=1e-9):
            return f"{name} changed from {value} to {found[name]} for " + where

    if search == "ab":
        # only one sample has these measurements
        mu_a, _, mu_sp = exp.coefficients()
        true_a, true_sp = b * (1 - a) / THICKNESS, b * a * (1 - g) / THICKNESS
        if abs(mu_a - true_a) > 0.03 * true_a + 0.0005 or abs(mu_sp - true_sp) > 0.03 * true_sp + 0.0005:
            return f"mu_a={mu_a:.4f} and not {true_a:.4f}, mu_s'={mu_sp:.4f} and not {true_sp:.4f} for " + where
    elif a > 0 and s.g < min(g, 0) - 0.02:
        return "backward scattering was found first for " + where
    return None


@pytest.mark.slow
@pytest.mark.parametrize("search", SEARCHES)
@pytest.mark.parametrize("setup", SETUPS)
def test_exact_measurements_are_matched(setup, search):
    """Find a match for measurements that were calculated."""
    samples = SAMPLES if setup == "slides" else FEW
    problems = [check(setup, search, truth) for truth in samples]
    problems = [problem for problem in problems if problem]
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("setup, search, truth", HARD)
def test_hard_samples_are_matched(setup, search, truth):
    """Search along g when the simplex does not find a match."""
    assert check(setup, search, truth) is None


def test_less_backward_scattering_is_preferred():
    """Both g=-0.917 with mu_a=0.705 and g=-0.763 with mu_a=0.436 match exactly."""
    exp = iad.Experiment(r=0.4, t=0.1, u=0.045884, sample=iad.Sample(n=1.5, quad_pts=8))
    exp.invert_rt()
    assert exp.found
    assert exp.sample.g == pytest.approx(-0.763, abs=0.002)
    assert exp.sample.mu_a() == pytest.approx(0.436, abs=0.002)


def test_impossible_measurements_are_not_matched():
    """The second search must not turn a failure into a success."""
    exp = iad.Experiment(r=0.9, t=0.05, default_b=0.5, sample=iad.Sample(n=1.4, quad_pts=8))
    exp.invert_rt()
    assert not exp.found


SPHERE = ["-S", "1", "-1", "100 20 12 5 0.97", "-2", "100 20 0 5 0.97"]


@pytest.mark.parametrize(
    "options, refused",
    [
        (["-S", "0", "-t", "0.0457", "-u", "0.04571"], False),  # only rounding
        (["-S", "0", "-t", "0.0457", "-u", "0.05"], True),
        (["-S", "0", "-t", "0.0457", "-u", "0.05", "-C", "0"], False),  # M_T does not include it
        ([*SPHERE, "-t", "0.0457", "-u", "0.05"], False),  # relative to a standard
    ],
)
def test_too_much_unscattered_light(capsys, monkeypatch, options, refused):
    """M_U is too large only if it is more than the part of M_T that is not scattered."""
    monkeypatch.setattr("sys.argv", ["iadp", "-M", "0", "-V", "1", "-r", "0.2", "-n", "1.4", *options])
    try:
        iadcommand.main()
    except SystemExit:
        pass
    assert (capsys.readouterr().out.split()[-1] == "U") == refused
