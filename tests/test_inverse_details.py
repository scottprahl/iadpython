"""Test the parts of the inverse calculation that other tests leave out.

These are mostly searches that the user chooses, the debugging output, and what happens when
a search fails.
"""

# pylint: disable=protected-access

import importlib
import re
import warnings

import numpy as np
import pytest
import scipy.optimize
import iadpython

iad = importlib.import_module("iadpython.iad")  # `iadpython.iad` is the package itself

A, B, G = 0.8, 2.0, 0.5
KNOWN = {
    "find_a": {"default_b": B, "default_g": G},
    "find_b": {"default_a": A, "default_g": G},
    "find_g": {"default_a": A, "default_b": B},
    "find_ab": {"default_g": G},
    "find_ag": {"default_b": B},
    "find_bg": {"default_a": A},
    "find_ba": {"default_bs": A * B, "default_g": G},
    "find_bs": {"default_ba": (1 - A) * B, "default_g": G},
    "find_bag": {"default_bs": A * B},
    "find_bsg": {"default_ba": (1 - A) * B},
}


def _spheres(exp, num_spheres):
    """Use spheres with this experiment."""
    exp.num_spheres = num_spheres
    exp.method = "substitution"
    exp.r_sphere = iadpython.Sphere(200, 20, d_third=10, d_detector=5, r_wall=0.97)
    exp.t_sphere = iadpython.Sphere(200, 20, d_third=10, d_detector=5, r_wall=0.97, refl=False)


def _experiment(search="find_ab", a=A, num_spheres=0, **kwargs):
    """Return an experiment for a known sample, with what is needed to find the rest."""
    exp = iadpython.Experiment(sample=iadpython.Sample(a=a, b=B, g=G, n=1.4, quad_pts=4))
    exp.verbosity = 0
    if num_spheres:
        _spheres(exp, num_spheres)
    exp.m_r, exp.m_t = (float(x) for x in exp.measured_rt())
    for name, value in {**KNOWN[search], **kwargs}.items():
        setattr(exp, name, value)
    return exp


def _numbers(line):
    return [float(x) for x in re.findall(r"-?\d+\.\d+(?:e-?\d+)?", line)]


@pytest.mark.parametrize("search", KNOWN)
def test_every_calculation(search, capsys):
    """Debugging does not change the answer, and the last lines agree with it."""
    exp = _experiment(search, debug_level=iad.DEBUG_EVERY_CALC | iad.DEBUG_SEARCH | iad.DEBUG_ITERATIONS)
    assert exp.invert_rt() == pytest.approx(_experiment(search).invert_rt())
    assert exp.found and exp.search == search
    errors = capsys.readouterr().err
    calls = [line for line in errors.splitlines() if line.startswith(f"calc {search}: ")]
    fits = [line for line in calls if float(line.split("delta=")[1]) < exp.tolerance]
    assert fits and [float(re.search(rf"{x}=([\d.]+)", fits[-1])[1]) for x in ("mr", "mt")] == pytest.approx(
        [exp.m_r, exp.m_t], rel=2e-3
    )
    assert "measured_rt corrections: ur1=" in errors
    assert "SEARCH: starting with 2 measurement(s)" in errors
    if search == "find_bag":  # `iad` does not print this either
        return
    using = next(line for line in errors.splitlines() if "SEARCH: Using" in line)
    for value in KNOWN[search].values():
        assert any(x == pytest.approx(value, abs=1e-3) for x in _numbers(using))


def test_every_constraint_is_listed(capsys):
    """All constraints and measurements are counted, even those that are not needed."""
    exp = _experiment("find_ab", debug_level=iad.DEBUG_SEARCH)
    _, _, exp.m_u = 0, 0, float(exp.sample.unscattered_rt()[1])
    exp.default_a, exp.default_b, exp.default_ba, exp.default_bs = A, B, (1 - A) * B, A * B
    exp.default_bsp = exp.default_bs * (1 - G)
    exp.num_measurements = 3
    exp.determine_search()
    errors = capsys.readouterr().err
    for name in ("albedo", "optical thickness", "anisotropy", "mua", "mus", "musp"):
        assert f"            {name} constrained\n" in errors
    assert "starting with 3 measurement(s)" in errors and "with 6 constraint(s)" in errors
    assert "more value(s) than needed" in errors
    assert exp.search == "find_nothing" and exp.extra > 0
    exp.invert_rt()
    assert "U_Find_Nothing()" in capsys.readouterr().err


@pytest.mark.parametrize(
    "search, text",
    [
        ("find_ab", "U_Find_AB() mu=1.00, g=    0.000 (default)"),
        ("find_ag", "U_Find_AG() mu=1.00,  b =  1.000 (default)"),
        ("find_bg", "U_Find_BG() (mu=1.0000)"),
        ("find_a", "U_Find_A() (mu=1.0000)"),
        ("find_b", "U_Find_B() (mu=1.0000)"),
        ("find_g", "U_Find_G() (mu=1.0000)"),
        ("find_bs", "U_Find_Bs() (mu=1.0000)"),
        ("find_bsg", "U_Find_BsG() (mu=1.0000)"),
        ("find_ba", "U_Find_Bs() (mu=1.0000)"),
    ],
)
def test_search_without_constraints(search, text, capsys):
    """Only known values are part of the description."""
    exp = iadpython.Experiment(r=0.3, t=0.2)
    exp.debug_level = iad.DEBUG_SEARCH
    exp.search = search
    exp._debug_search_using()
    assert capsys.readouterr().err == f"SEARCH: Using {text}\n"


def test_opaque_minimum():
    """The unscattered light gives the thickness of a sample that does not scatter."""
    exp = _experiment(m_u=0.05)
    b = exp.what_is_b()
    expected = iadpython.Sample(a=0, b=b, g=G, n=1.4, quad_pts=4).rt()
    assert exp._minimum_mr_mt() == pytest.approx(expected[:2], abs=1e-6)


@pytest.mark.parametrize("search, a", [("find_b_no_absorption", 1), ("find_b_no_scattering", 0)])
def test_chosen_search(search, a):
    """The user can say that the sample does not absorb or does not scatter."""
    exp = _experiment(a=a, search_override=search)
    assert exp.invert_rt() == pytest.approx((a, B, G), rel=1e-3)
    assert iad.SEARCH_CODE_TO_NAME[exp.search_code] == exp.search == search


@pytest.mark.parametrize("search, fixed", [("find_ab", G), ("find_ag", B), ("find_bg", A)])
def test_grid_messages(search, fixed, capsys):
    """The kind of grid and the reason for filling it are printed."""
    exp = _experiment(search, use_adaptive_grid=False, grid_n=5, debug_level=iad.DEBUG_GRID | iad.DEBUG_LOST_LIGHT)
    exp.invert_rt()
    errors = capsys.readouterr().err
    assert "Fill because NULL" in errors and "GRID: 25 AD evaluations to fill the grid" in errors
    text = errors[errors.index("GRID: Filling") : errors.index("GRID: Finding")]
    assert f"Filling {search[-2:].upper()} grid" in text
    assert fixed in _numbers(text)
    assert exp.found
    exp.invert_rt()
    assert "Filling" not in capsys.readouterr().err


def test_grid_can_be_changed():
    """A grid of another kind or size is replaced."""
    exp = _experiment()
    exp.invert_rt()
    assert isinstance(exp.grid, iadpython.AGrid)
    for n in (5, 7):
        exp.use_adaptive_grid, exp.grid_n = False, n
        assert exp.invert_rt() == pytest.approx((A, B, G), rel=2e-3)
        assert isinstance(exp.grid, iadpython.Grid) and exp.grid.N == n


@pytest.mark.parametrize(
    "search, name, reason",
    [
        ("find_ab", "n", "slab refractive index"),
        ("find_ab", "nu_0", "light angle"),
        ("find_ab", "n_above", "top slide index"),
        ("find_ab", "n_below", "bottom slide index"),
        ("find_ab", "g", "anisotropy"),
        ("find_ag", "b", "optical depth"),
    ],
)
def test_reasons_for_a_new_grid(search, name, reason):
    """The first thing that is different is the reason."""
    exp = _experiment(search)
    exp.search = search
    grid = iadpython.Grid(N=3)
    default = {"find_ab": G, "find_ag": B}[search]
    assert iad._grid_stale_debug_reason(None, exp, search, default) == "GRID: Fill because NULL"
    assert iad._grid_stale_debug_reason(grid, exp, search, default) == "GRID: Fill because not initialized"
    grid.calc(exp, default)
    setattr(exp.sample, "g", G)
    exp.sample.b = B
    assert iad._grid_stale_debug_reason(grid, exp, search, default) is None
    assert "search type" in iad._grid_stale_debug_reason(grid, exp, "find_bg", default)
    assert "search type" in iad._grid_stale_debug_reason(grid, exp, search, 0.1)
    setattr(exp.sample, name, 0.6 if name == "nu_0" else 1.3)
    assert iad._grid_stale_debug_reason(grid, exp, search, default) == f"GRID: Fill because {reason} changed"
    exp.num_measurements, exp.m_u = 3, 0.1
    assert "unscattered light" in iad._grid_stale_debug_reason(grid, exp, search, default)


@pytest.mark.parametrize("search", ["find_ab", "find_ag", "find_bg"])
def test_best_guesses(search, capsys):
    """The printed guesses and simplex are close to the answer."""
    exp = _experiment(search, debug_level=iad.DEBUG_BEST_GUESS | iad.DEBUG_GRID | iad.DEBUG_GRID_CALC)
    grid = iadpython.Grid(N=iad._LEGACY_DEBUG_GRID_SIZE)
    grid.search, grid.default = search, next(iter(KNOWN[search].values()))
    exp.search = search
    a, b, g = (np.full((grid.N, grid.N), x) for x in (A, B, G))
    steps = np.linspace(-0.05, 0.05, grid.N)
    names = search[-2:]
    arrays = {"a": a, "b": b, "g": g}
    arrays[names[0]] += steps[:, None]
    arrays[names[1]] += steps[None, :]
    grid.a, grid.b, grid.g = a, b, g
    here = np.array([iadpython.Sample(a=x[0], b=x[1], g=x[2], n=1.4, quad_pts=4).rt() for x in [(A, B, G)]])[0]
    slope = steps[:, None] + 0.5 * steps[None, :]
    grid.ur1, grid.ut1, grid.uru, grid.utu = (x + slope for x in here)
    grid.is_stale = lambda *_args, **_kwargs: False
    exp.grid = grid
    exp.invert_rt()
    assert exp.found
    errors = capsys.readouterr().err
    assert "BEST" in errors.upper() and len(errors.splitlines()) > 10


def test_guesses_at_the_edge():
    """A guess outside of the grid is never the best, and equal guesses still make a simplex."""
    exp = _experiment()
    exp.search = "find_ab"
    grid = iadpython.Grid(N=3)
    grid.calc(exp, G)
    for i, j in ((-1, 0), (0, -1), (3, 0), (0, 3)):
        assert iad._grid_guess(grid, exp, i, j)["distance"] == 999
    same = [{"a": A, "b": B, "g": G}] * 4
    assert iad._first_different_guess(same, "a") == 3
    assert iad._third_simplex_guess(same, 1, "b") == 3
    different = [{"a": x} for x in (1, 2, 3)]
    assert iad._first_different_guess(different, "a") == 1
    assert iad._first_different_guess(different, "a", {1}) == 2


@pytest.mark.parametrize(
    "center, step, lower, upper, expected",
    [(0.5, 0.1, 0, 1, 0.6), (0.95, 0.1, 0, 1, 0.85), (0.5, 2, 0, 1.5, 1.0), (0.8, 2, 0, 1, 0.4), (0, 1, 0, 0, 0)],
)
def test_simplex_stays_inside(center, step, lower, upper, expected):
    """A step goes the other way, or is smaller, when there is no room for it."""
    assert iad._simplex_bounded_vertex(center, step, lower, upper) == pytest.approx(expected)


@pytest.mark.parametrize("search, fixed", [("find_ab", 2), ("find_ag", 1), ("find_bg", 0)])
def test_simplex_shrinks(search, fixed):
    """Later steps are as big as the last change, within limits."""
    start = np.delete([A, B, G], fixed)
    first = iad._build_adaptive_simplex(search, (A, B, G), None)
    assert first[0] == pytest.approx(start) and first.shape == (3, 2)
    small = iad._build_adaptive_simplex(search, (A, B, G), np.zeros(2))
    large = iad._build_adaptive_simplex(search, (A, B, G), np.full(2, 1e9))
    assert large == pytest.approx(first)
    assert np.all(np.diag((small - start)[1:]) < np.diag((first - start)[1:]))
    for function in (iad._adaptive_simplex_steps, iad._build_adaptive_simplex):
        with pytest.raises(ValueError, match="find_a"):
            function("find_a", (A, B, G), None)
    with pytest.raises(ValueError, match="find_a"):
        iad._simplex_geometry("find_a", (A, B, G))


@pytest.mark.parametrize("search", ["find_bag", "find_bsg", "find_ag"])
def test_search_continues_from_an_answer(search):
    """A search can start at a known point."""
    exp = _experiment(search)
    exp.determine_search()
    exp.num_measurements = 2
    assert exp.invert_scalar_rt(hot_start=(A, B, G)) == pytest.approx((A, B, G), rel=1e-3)


@pytest.mark.parametrize("tolerance", [1e-6, 1e-17])
@pytest.mark.parametrize("search", ["find_ag", "find_bg", "find_bag", "find_bsg"])
def test_answer_along_g(search, tolerance):
    """The sample is found from a bad start, even if rounding keeps it from matching exactly."""
    exp = _experiment(search, tolerance=tolerance)
    exp.search = search
    exp.sample.a, exp.sample.b, exp.sample.g = {
        "find_ag": (0.1, B, -0.9),
        "find_bg": (A, 9, -0.9),
        "find_bag": (0.1, A * B / 0.1, -0.9),
        "find_bsg": (0.9, (1 - A) * B / 0.1, -0.9),
    }[search]
    result = iad._match_along_g(exp, scipy.optimize.OptimizeResult(fun=1.0))
    assert result.fun < 1e-6 and result.nfev > 10
    exp.sample.a, exp.sample.b, exp.sample.g = float(exp.sample.a), float(exp.sample.b), float(exp.sample.g)
    assert [float(x) for x in exp.measured_rt()] == pytest.approx([exp.m_r, exp.m_t], rel=1e-3)
    assert exp.sample.g >= 0


def test_one_measurement_along_g():
    """There is nothing to follow without both measurements."""
    exp = _experiment("find_ag", m_t=None)
    result = scipy.optimize.OptimizeResult(fun=1)
    assert iad._match_along_g(exp, result) is result


def test_description():
    """The description has the sample, spheres and measurements."""
    exp = _experiment()
    assert "No spheres used." in str(exp) and "Sphere--------" not in str(exp)
    _spheres(exp, 1)
    text = str(exp)
    assert "A single integrating sphere" in text
    assert "Reflectance Sphere--------" in text and "Transmission Sphere--------" in text
    assert f"Reflection               = {exp.m_r:.5f}" in text and "Unscattered Transmission = None" in text
    exp.num_spheres = 2
    assert "Double integrating spheres" in str(exp)
    exp.num_spheres = np.array([1, 2])
    exp.include_measurements = False
    assert "number of spheres range (1 to 2)" in str(exp) and "Measurements" not in str(exp)


def test_odd_values():
    """Values are checked before they are used."""
    exp = _experiment(m_r=np.array([0.1, 0.2]))
    with pytest.raises(ValueError, match="only for scalar"):
        exp.check_measurements()
    assert iad._as_scalar_float(np.array([[3.0]]), "x") == 3
    with pytest.raises(ValueError, match="x cannot be None"):
        iad._as_scalar_float(None, "x")
    with pytest.raises(ValueError, match="x must be scalar"):
        iad._as_scalar_float([1, 2], "x")
    exp.sample.d = None
    exp.default_mua = 1
    exp.scale_constraints()
    assert exp.default_ba is None


def test_more_light_than_possible():
    """A sample that transmits too much unscattered light is very thin."""
    assert _experiment(m_u=0.99).what_is_b() == 0.001


@pytest.mark.parametrize("known, value", [("default_mus", 5.0), ("default_musp", 2.5), ("default_mua", 1.25)])
def test_coefficients_of_a_thick_sample(known, value):
    """The scattering has to be known because the thickness says nothing."""
    exp = iadpython.Experiment(sample=iadpython.Sample(a=0.8, b=np.inf, g=0.5))
    setattr(exp, known, value)
    assert exp.coefficients() == pytest.approx((1.25, 5, 2.5))


@pytest.mark.parametrize("known", ["default_a", "default_b", "default_ba"])
def test_reduced_scattering(known):
    """The reduced scattering and one other value give the sample for every anisotropy."""
    exp = iadpython.Experiment(sample=iadpython.Sample())
    exp._hold_musp(0.2)
    assert exp.sample.b != B
    exp.default_bsp = A * B * (1 - G)
    exp._hold_musp(0.2)  # not enough is known
    assert exp.sample.b != B
    setattr(exp, known, {"default_a": A, "default_b": B, "default_ba": (1 - A) * B}[known])
    exp._hold_musp(G)
    assert (exp.sample.a, exp.sample.b) == pytest.approx((A, B))


def test_only_unscattered_measurements():
    """Several samples can be measured without a sphere."""
    b = np.array([0.5, 1.0])
    exp = iadpython.Experiment(u=np.exp(-b), default_a=A, default_g=G)
    found = exp.invert_rt()
    assert found[1] == pytest.approx(b)


def test_dots(capsys):
    """There is one dot for each row, and 50 on each line."""
    exp = _experiment(verbosity=2)
    for _ in range(51):
        exp.print_dot()
    assert capsys.readouterr().err.replace("\n", "|") == "." * 49 + "|.."
    exp.verbosity = 0
    exp.print_dot()
    assert capsys.readouterr().err == "" and exp.counter == 51


@pytest.mark.parametrize("lost", [0, 0.05])
@pytest.mark.parametrize("change", [None, "no third port", "no unscattered light", "port wall"])
def test_sphere_messages(lost, change, capsys):
    """The printed measurements and gains are those of the spheres."""
    exp = _experiment(num_spheres=1)
    exp.ur1_lost = exp.ut1_lost = exp.uru_lost = exp.utu_lost = lost
    if change == "no third port":
        exp.t_sphere = iadpython.Sphere(200, 20, d_detector=5, r_wall=0.97, refl=False)
    if change == "no unscattered light":
        exp.fraction_of_tc_in_mt = 0
    if change == "port wall":
        exp.wall_effect = iadpython.mc_lost.WallEffect(0.95, 0.9, empty_r=0.05, empty_t=0.05)
    exp.debug_level = iad.DEBUG_SPHERE_GAIN
    m_r, m_t = exp.measured_rt()
    reflection, transmission = capsys.readouterr().err.split("SPHERE: TRANSMISSION")

    def value(text, name):
        return float(re.search(rf"\b{name} = +(-?[\d.]+)", text)[1])

    assert value(reflection, "M_R") == pytest.approx(m_r, abs=1e-3)
    assert value(transmission, "M_T") == pytest.approx(m_t, abs=1e-3)
    for text in (reflection, transmission):
        assert ("M_no_lost" in text) == (lost > 0)
    if lost and change != "port wall":  # only the gain is without lost light
        for text, name in ((reflection, "M_R"), (transmission, "M_T")):
            ratio = value(text, "G_no_lost") / value(text, "G")
            assert value(text, "M_no_lost") == pytest.approx(value(text, name) * ratio, abs=2e-3)


def _with_losses(monkeypatch, losses, **kwargs):
    """Return an experiment that uses `losses(a, b, g)` in place of `mc_lost`."""
    exp = _experiment(num_spheres=1, mc_lost_path="none", **kwargs)
    monkeypatch.setattr(exp, "_find_wall_effect", lambda: None)
    monkeypatch.setattr(exp, "_lost_light", lambda a, b, g, n=None: losses(a, b, g))
    return exp


def test_lost_light_messages(monkeypatch, capsys):
    """Each pass prints the old and new losses."""
    debug = iad.DEBUG_MC | iad.DEBUG_ITERATIONS
    exp = _with_losses(monkeypatch, lambda *_: (0.01, 0.01, 0.02, 0.02, 0.02), n_photons=-10, debug_level=debug)
    exp.invert_rt()
    errors = capsys.readouterr().err
    assert exp.found and exp.lost_light_settled
    assert "MC iter 1:" in errors and "photons=-10 | ur1_lost 0.00000→0.01000" in errors
    assert "found!" in errors


def test_impossible_measurements(monkeypatch):
    """Lost light is not calculated when nothing fits without it."""
    exp = _with_losses(monkeypatch, None, m_r=0.7, m_t=None, default_a=0.5)
    exp.invert_rt()
    assert not exp.found and exp._mc_iterations == 0


@pytest.mark.parametrize("lost, reason", [(0.3, "unreachable")])
def test_too_much_lost_light(lost, reason, monkeypatch, capsys):
    """The last good answer is returned when the lost light cannot be right."""
    exp = _with_losses(monkeypatch, lambda *_: (lost,) * 5, a=0.99, debug_level=iad.DEBUG_ITERATIONS)
    exp.invert_rt()
    errors = capsys.readouterr().err
    assert "going back to take smaller steps" in errors and "AD did not converge" in errors
    assert not exp.found and exp.lost_light_error == reason
    assert (exp.sample.a, exp.sample.b) != (A, B)


def test_lost_light_of_a_thick_sample(monkeypatch):
    """Only the lost light has to settle when the coefficients are unknown."""
    exp = _with_losses(monkeypatch, lambda *_: (0.01, 0, 0.02, 0, 0), m_t=None, default_b=np.inf)
    exp.sample.d = None
    a, b, g = exp.invert_rt()
    assert exp.found and exp.lost_light_settled
    assert (b, g) == (np.inf, G) and 0 < a < 1
    exp._set_losses((0, 0, 0, 0, 0))
    assert exp.measured_rt()[0] > exp.m_r


@pytest.mark.parametrize("name", ["m_r", "m_t"])
def test_debugging_without_a_measurement(name, capsys):
    """A measurement that was not made is not part of the distance."""
    exp = _experiment(debug_level=iad.DEBUG_ITERATIONS | iad.DEBUG_SEARCH)
    setattr(exp, name, None)
    exp.default_b = B
    exp.invert_rt()
    errors = capsys.readouterr().err
    assert exp.found and "starting with 1 measurement(s)" in errors


@pytest.mark.parametrize("given", [{"a": 0.5}, {"b": 1.0}, {"g": 0.0}])
def test_measurements_of_another_sample(given):
    """A value may be changed for one calculation."""
    exp = _experiment(num_spheres=1)
    light = exp.sample.rt()
    found = exp.measured_rt_from_raw(*light, **given)
    assert (exp.sample.a, exp.sample.b, exp.sample.g) == (A, B, G)
    for name, value in given.items():
        setattr(exp.sample, name, value)
    assert exp.measured_rt_from_raw(*light) == found


def test_only_a_reflection_sphere():
    """The transmission needs no correction without its sphere."""
    exp = _experiment(num_spheres=1)
    m_r, m_t = exp.measured_rt()
    exp.t_sphere = None
    assert exp.measured_rt()[0] == m_r
    assert exp.measured_rt()[1] != m_t


def test_rows_with_quadrature_points():
    """The number of points is only rounded up for oblique light."""
    exp = _experiment(m_r=np.array([0.1, 0.2]), m_t=None)
    exp._row_quad_pts = np.array([4, 8])
    assert [exp.point_at(i).sample.quad_pts for i in (0, 1)] == [4, 8]
    exp.sample.nu_0 = 0.5
    assert exp.point_at(1).sample.quad_pts == 12


def test_light_that_cannot_enter():
    """A layer that reflects all of the light does not shift the beam."""
    exp = _experiment(num_spheres=1, wall_length_t=1.0)
    exp.sample.nu_0 = 0.5
    exp.sample.n = 0.8
    assert not exp.beam_hits_port_wall()
    exp.sample.n = 1.0
    exp.sample.d = 20
    assert exp.beam_hits_port_wall()


def test_unknown_search():
    """Nothing is found when there is nothing to look for."""
    exp = _experiment()
    exp.search = "unknown"
    exp._search_for_properties(None, None)
    assert not exp.found


def test_out_of_reach():
    """No sample transmits everything through glass."""
    exp = _experiment(m_t=0.99)
    before = (exp.sample.a, exp.sample.b)
    assert exp._out_of_reach()
    assert (exp.sample.a, exp.sample.b) == before


@pytest.fixture(autouse=True)
def fixture_no_warnings():
    """Fail if there is a numerical warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


def test_found_for_each_row():
    """Inverting arrays tells which rows were matched, and can be repeated with other measurements."""
    sample = iadpython.Sample(n=1.4, quad_pts=4)
    exp = iadpython.Experiment(r=np.array([0.3, 0.7, 0.2]), t=np.array([0.2, 0.6, 0.3]), sample=sample, default_g=G)
    a, _, _ = exp.invert_rt()
    assert len(a) == 3
    assert exp.found.dtype == bool
    assert exp.found.tolist() == [True, False, True]
    assert exp.point_at(0).found is False  # because this copy has not been inverted

    exp.m_r, exp.m_t = np.array([0.7, 0.3]), np.array([0.6, 0.2])
    exp.invert_rt()
    assert exp.found.tolist() == [False, True]

    exp.m_r, exp.m_t = 0.3, 0.2
    exp.invert_rt()
    assert exp.found is True


@pytest.mark.parametrize("name, value", [("mua", 0.1), ("mus", 1.5), ("musp", 0.6)])
def test_known_coefficients_are_used(name, value):
    """A known coefficient is used without calling `scale_constraints()`, and can be changed or removed."""
    sample = iadpython.Sample(d=2, n=1.4, quad_pts=4)
    exp = iadpython.Experiment(r=0.3, sample=sample, default_g=G)
    unknown = exp.invert_rt()

    for coefficient in (value, 1.2 * value):
        setattr(exp, "default_" + name, coefficient)
        exp.invert_rt()
        assert exp.found
        assert getattr(exp.sample, {"mua": "mu_a", "mus": "mu_s", "musp": "mu_sp"}[name])() == pytest.approx(
            coefficient
        )
        assert (exp.default_ba, exp.default_bs, exp.default_bsp) == (None, None, None)

    setattr(exp, "default_" + name, None)
    assert exp.invert_rt() == unknown
