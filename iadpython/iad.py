"""Class for doing inverse adding-doubling calculations for a sample.

Example::

    >>> import iadpython as iad

    >>> exp = iad.Experiment(0.5, 0.1, 0.01)
    >>> a, b, g = exp.invert_rt()
    >>> print("a = %7.3f" % a)
    >>> print("b = %7.3f" % b)
    >>> print("g = %7.3f" % g)

    >>> s = iad.Sample(n=1.4, n_above=1.5, n_below=1.5)
    >>> exp = iad.Experiment(0.5, 0.1, 0.01, sample=s)
    >>> a, b, g = exp.invert_rt()
    >>> print("a = %7.3f" % a)
    >>> print("b = %7.3f" % b)
    >>> print("g = %7.3f" % g)
"""

import sys
import copy
import contextlib
import itertools
import numpy as np
import scipy.optimize
import iadpython as iad
from iadpython.mc_lost import iad_lost_light, iad_wall_effect
from iadpython.search import CONSTRAINT_NAMES, choose, combine_constraints, same

G_BOUND_EPS = 1e-6
MC_LOST_TOLERANCE = 1e-4  # lost light has settled when it changes by less than this
# ---------------------------------------------------------------------------
# Adaptive simplex helpers for MC re-inversion (used by _invert_scalar_with_mc)
# ---------------------------------------------------------------------------

_SIMPLEX_A_STEP = 1e-3
_SIMPLEX_B_REL_STEP = 1e-2
_SIMPLEX_G_STEP = 1e-3
_SIMPLEX_ADAPTIVE_SCALE = 1.0
_SIMPLEX_A_MIN_STEP = 1e-5
_SIMPLEX_B_MIN_STEP = 1e-4
_SIMPLEX_G_MIN_STEP = 1e-5
_MINIMIZER_BOUNDARY_NUDGE = 1e-4
_NUMBER_OF_RESTARTS = 3
_CLOSE_MATCH = 1e-8
_BA_BS_TRIES = (0.001, 0.01, 0.1, 0.3, 1, 3, 10, 30, 100)  # starting values for mu_a*d or mu_s*d
_LOG_DEPTH_TRIES = np.arange(-20, 21) * np.log(2)  # every factor of two
_LOGIT_ALBEDO_TRIES = (-30, -10, -5, -3, -1.5, 0, 1.5, 3, 5, 7, 9, 12, 15, 20, 30)
_ALL_G_TRIES = (
    *(-0.99, -0.97, -0.93, -0.9, -0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0.0),
    *(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.93, 0.97, 0.99),
)
_ALONG_G_EXACT = 1e-6  # part of the tolerance
_ALONG_G_TRIES = (
    *(0.99, 0.97, 0.93, 0.88, 0.8, 0.7, 0.6, 0.45, 0.3, 0.15, 0.0),
    *(-0.15, -0.3, -0.45, -0.6, -0.75, -0.9, -0.97),
)
_G_TRIES = (-0.6, 0.0, 0.4, 0.7, 0.9, 0.97)
_FORWARD_G_TRIES = (0.0, 0.3, 0.6, 0.9)
_BACKWARD_G_TRIES = (-0.3, -0.6, -0.9, -0.97)


def _exp(x):
    """Return an optical depth from its logarithm without overflowing."""
    return float(np.exp(np.clip(x, -700, 23)))


def _nudge_bounded_start(search, a, b, g):
    """Move free bounded parameters just inside bounds before Nelder-Mead."""
    if search in ("find_ab", "find_ag"):
        a = float(np.clip(a, _MINIMIZER_BOUNDARY_NUDGE, 1.0 - _MINIMIZER_BOUNDARY_NUDGE))
    if search in ("find_ag", "find_bg"):
        g = float(
            np.clip(
                g,
                -1.0 + G_BOUND_EPS + _MINIMIZER_BOUNDARY_NUDGE,
                1.0 - G_BOUND_EPS - _MINIMIZER_BOUNDARY_NUDGE,
            )
        )
    return a, b, g


def _fold(x, bounds):
    """Reflect values that have passed a boundary back inside."""
    x = np.where(x > bounds.ub, 2 * bounds.ub - x, x)
    x = np.where(x < bounds.lb, 2 * bounds.lb - x, x)
    return np.minimum(x, bounds.ub)


def _minimize_with_restarts(fn, start, exp, bounds, initial_simplex=None):
    """Run a bounded 2-D Nelder-Mead search, and start again if it gets stuck.

    A step that passes a boundary is moved back onto it.  Once every point of the
    simplex is on the boundary (for example a=1), the search can never leave it.
    The restarts reflect such a step back inside, so this cannot happen, and use
    smaller steps and tolerances each time.  An answer on a boundary is accepted
    only when it is a close match, because the squared distance can be within the
    tolerance even when a search is stuck.

    This matches ``search_with_restarts`` in ``iad_find.w``.
    """
    options = None if initial_simplex is None else {"initial_simplex": initial_simplex}
    best = scipy.optimize.minimize(fn, start, args=(exp), bounds=bounds, method="Nelder-Mead", options=options)

    scale = 1.0
    for _ in range(_NUMBER_OF_RESTARTS):
        on_boundary = np.any(best.x <= bounds.lb) or np.any(best.x >= bounds.ub)
        if best.fun < (_CLOSE_MATCH if on_boundary else exp.tolerance):
            break
        step = 0.01 * scale * np.maximum(best.x, 1)
        options = {
            "initial_simplex": np.vstack([best.x, best.x + np.diag(step)]),
            "xatol": exp.tolerance * scale,
            "fatol": exp.tolerance * scale,
        }
        best = scipy.optimize.minimize(
            lambda x: fn(_fold(x, bounds), exp), best.x, method="Nelder-Mead", options=options
        )
        best.x = _fold(best.x, bounds)
        # leave the sample holding the best answer and not the last one tried
        fn(best.x, exp)
        scale /= 10

    return best


def _logistic(x):
    """Return the albedo for ln(a/(1-a))."""
    return 0.0 if x < -25 else 1.0 if x > 25 else float(1 / (1 + np.exp(-x)))


def _search_everywhere(fn, tries, tolerance, from_end=False):
    """Find the value with the smallest error, wherever it is.

    The error is calculated for every value in `tries`, and then each one that is lower than its
    neighbors is refined until there is a match.  If none matches, repeat once with half the spacing.
    A search from one starting point can jump over the answer for thick samples because the error
    hardly changes there.  There can also be several low points, and the lowest is not always next
    to the answer.

    This matches ``search_everywhere`` in ``iad_find.w``.

    Args:
        fn: function of one number that returns the error
        tries: increasing values that cover the whole range
        tolerance: stop when the error is smaller than this
        from_end: start with the largest value instead of the lowest error

    Returns:
        scipy result with the best value `x`, its error `fun`, and the number of evaluations `nfev`
    """
    tries = [float(x) for x in tries]
    errors = [fn(x) for x in tries]
    evaluations = len(tries)
    best = scipy.optimize.OptimizeResult(x=tries[0], fun=np.inf)

    def refine():
        """Look near each low value until one matches."""
        nonlocal evaluations
        last = len(tries) - 1
        low = [
            i
            for i in range(last + 1)
            if (i == 0 or errors[i] < errors[i - 1]) and (i == last or errors[i] <= errors[i + 1])
        ]
        for i in sorted(low, key=lambda i: -i if from_end else errors[i]):
            bounds = (tries[max(i - 1, 0)], tries[min(i + 1, last)])
            result = scipy.optimize.minimize_scalar(fn, bounds=bounds, method="bounded", options={"xatol": 1e-7})
            evaluations += result.nfev
            # the ends of the range are never tried by the bounded search
            for x, error in ((tries[i], errors[i]), (result.x, result.fun)):
                if error < best.fun:
                    best.x, best.fun = float(x), error
            if best.fun < tolerance:
                return

    refine()
    if best.fun >= tolerance:
        # a low point may be narrower than the spacing, so add a value halfway between each pair
        middle = [(x + y) / 2 for x, y in zip(tries, tries[1:])]
        evaluations += len(middle)
        pairs = sorted([*zip(tries, errors), *((x, fn(x)) for x in middle)])
        tries, errors = [x for x, _ in pairs], [error for _, error in pairs]
        refine()

    best.nfev = evaluations
    return best


class _AlongG:
    """Samples with the measured `M_T`, one for each anisotropy.

    Four searches vary `g` together with one other value.  The transmission always increases with
    `a`, and always decreases with `b`, `mu_a`, or `mu_s`.  So for each `g` it is easy to find the
    other value that has the right `M_T`, and then only the error in `M_R` is left.

    `other` is ln(a/(1-a)) when `a` is unknown, and otherwise the logarithm of an optical depth.
    """

    def __init__(self, exp):
        """Start in the middle of the range."""
        self.exp = exp
        self.limit = 30 if exp.search == "find_ag" else 13.86
        self.other = 0.0
        self.m_r = self.m_t = self.distance = np.nan
        self.evaluations = 0
        self.known = {}

    def error_in_mt(self, other):
        """Calculate a sample and return the error in `M_T`."""
        exp, s = self.exp, self.exp.sample
        if exp.search == "find_ag":
            s.a = _logistic(other)
        elif exp.search == "find_bg":
            s.b = _exp(other)
        elif exp.search == "find_bag":
            exp._set_sample_from_ba_bs(_exp(other), exp._scattering_depth(s.g))  # pylint: disable=protected-access
        else:
            exp._set_sample_from_ba_bs(exp.default_ba, _exp(other))  # pylint: disable=protected-access
        self.other = other
        self.m_r, self.m_t = (float(x) for x in exp.measured_rt())
        self.distance = exp.measurement_distance(self.m_r, self.m_t)
        self.evaluations += 1
        return self.m_t - exp.m_t

    def distance_at(self, g):
        """Find the sample with the right `M_T` for this `g` and return its total error."""
        self.exp.sample.g = float(g)
        middle, width = self.other, 0.5
        while True:
            lo, hi = max(middle - width, -self.limit), min(middle + width, self.limit)
            f_lo, f_hi = self.error_in_mt(lo), self.error_in_mt(hi)
            if (f_lo > 0) != (f_hi > 0):
                self.error_in_mt(scipy.optimize.brentq(self.error_in_mt, lo, hi, xtol=1e-9))
                break
            if lo == -self.limit and hi == self.limit:
                if abs(f_lo) < abs(f_hi):
                    self.error_in_mt(lo)
                break
            width *= 4
        return self.distance

    def distance_near(self, x):
        """Return the total error when both values are varied."""
        self.exp.sample.g = float(np.clip(np.tanh(x[1]), -1 + G_BOUND_EPS, 1 - G_BOUND_EPS))
        self.error_in_mt(float(np.clip(x[0], -self.limit, self.limit)))
        return self.distance

    def error_in_mr(self, g):
        """Return the error in `M_R`, or infinity if no sample has the right `M_T`."""
        # rounding can change the sign of a tiny error when it is calculated again
        if g not in self.known:
            self.distance_at(g)
            possible = abs(self.m_t - self.exp.m_t) <= np.sqrt(self.exp.tolerance) * self.exp.m_t
            self.known[g] = self.m_r - self.exp.m_r if possible else np.inf
        return self.known[g]


def _match_along_g(exp, result):
    """Look for a better sample by trying each anisotropy in turn.

    The simplex can get stuck when `g` is close to -1 or 1.  Often two samples match exactly, one
    that scatters forward and one that scatters backward, and the simplex finds whichever is closer
    to its first guess.  Samples that scatter backward are rare.  So when nothing matched, or the
    match scatters backward, start with strong forward scattering and stop at the next match.

    This matches ``match_along_g`` in ``iad_find.w``.
    """
    s = exp.sample
    if exp.m_r is None or exp.m_t is None:
        return result
    matched = result.fun < exp.tolerance
    if matched and s.g >= 0:
        return result

    best = [result.fun, s.a, s.b, s.g]
    along = _AlongG(exp)

    def save_if_better():
        """Keep this sample, but replace a match only with another match."""
        if along.distance < exp.tolerance or along.distance < best[0]:
            best[:] = along.distance, s.a, s.b, s.g

    g_tries = [g for g in _ALONG_G_TRIES if not matched or g > s.g]
    distances, others, last = [], [], np.inf
    for i, g in enumerate(g_tries):
        error = along.error_in_mr(g)
        distances.append(along.distance)
        others.append(along.other)
        # the sign of the error is only rounding when this anisotropy is the answer
        if along.distance < _ALONG_G_EXACT * exp.tolerance:
            save_if_better()
            break
        if np.isfinite(error) and np.isfinite(last) and (error > 0) != (last > 0):
            along.distance_at(scipy.optimize.brentq(along.error_in_mr, g_tries[i - 1], g, xtol=1e-7))
            save_if_better()
            if along.distance < exp.tolerance:
                break
            along.distance_at(g)
        last = error

    if best[0] >= exp.tolerance:
        # The error may touch zero, or change sign where M_T is barely possible.  In a sphere M_T can
        # even rise a little as the scattering of a clear sample increases.
        low = int(np.argmin(distances))
        start = np.array([others[low], np.arctanh(g_tries[low])])
        simplex = {"initial_simplex": np.vstack([start, start + np.diag([0.1, 0.1])])}
        near = scipy.optimize.minimize(along.distance_near, start, method="Nelder-Mead", options=simplex)
        along.distance_near(near.x)
        save_if_better()

    result.fun, s.a, s.b, s.g = best
    result.nfev = getattr(result, "nfev", 0) + along.evaluations
    return result


def _minimize_depth(fn, exp):
    """Find one optical depth, using its logarithm so that it is never negative."""
    best = _search_everywhere(lambda x: fn(_exp(x), exp), _LOG_DEPTH_TRIES, exp.tolerance)
    # leave the sample holding the best answer and not the last one tried
    fn(_exp(best.x), exp)
    return best


def _minimize_a(exp):
    """Find the albedo.

    Light that crosses a thick sample depends on how close the albedo is to one, and therefore
    the search uses ln(a/(1-a)).  The ends of the range are rounded to zero and one.
    """
    best = _search_everywhere(lambda x: afun(_logistic(x), exp), _LOGIT_ALBEDO_TRIES, exp.tolerance)
    afun(_logistic(best.x), exp)
    return best


def _minimize_g(exp):
    """Find the best anisotropy when everything else is known.

    Strong backscattering can transmit as much light as forward scattering, so there can be
    two minima.  Samples that mostly scatter backward are rare, so start with the
    largest anisotropy and stop at the first one that matches.

    When only `mu_s'` and `b` are known, the scattering cannot be more than `b`.  This limits
    the anisotropy.
    """
    limit = 1 - G_BOUND_EPS
    g_max = limit
    if exp.default_b is not None and exp.default_bsp is not None and exp.default_bs is None:
        g_max = 1 - exp.default_bsp / exp.default_b if exp.default_b > 0 else 0.0
        g_max = float(np.clip(g_max, -0.99, limit))
    g_try = (-limit, *(g for g in _ALL_G_TRIES if g < g_max), g_max)
    best = _search_everywhere(lambda x: gfun(np.tanh(x), exp), np.arctanh(g_try), exp.tolerance, from_end=True)
    # leave the sample holding the best answer and not the last one tried
    gfun(float(np.tanh(best.x)), exp)
    return best


def _simplex_bounded_vertex(center, step, lower, upper):
    """Offset one simplex vertex from *center* by *step*, respecting bounds."""
    pos_room = np.inf if not np.isfinite(upper) else upper - center
    neg_room = np.inf if not np.isfinite(lower) else center - lower
    if pos_room >= step:
        return center + step
    if neg_room >= step:
        return center - step
    if pos_room > neg_room and pos_room > 0:
        return center + 0.5 * pos_room
    if neg_room > 0:
        return center - 0.5 * neg_room
    return center


def _simplex_geometry(search, hot_start):
    """Return (x0, lower, upper) for the 2-D Nelder-Mead search."""
    a, b, g = _nudge_bounded_start(search, *hot_start)
    if search == "find_ab":
        return (
            np.array([a, b], dtype=float),
            np.array([0.0, 0.0], dtype=float),
            np.array([1.0, np.inf], dtype=float),
        )
    if search == "find_ag":
        return (
            np.array([a, g], dtype=float),
            np.array([0.0, -1.0 + G_BOUND_EPS], dtype=float),
            np.array([1.0, 1.0 - G_BOUND_EPS], dtype=float),
        )
    if search == "find_bg":
        return (
            np.array([b, g], dtype=float),
            np.array([0.0, -1.0 + G_BOUND_EPS], dtype=float),
            np.array([np.inf, 1.0 - G_BOUND_EPS], dtype=float),
        )
    raise ValueError(f"adaptive simplex not applicable to search={search!r}")


def _adaptive_simplex_steps(search, hot_start, previous_delta):
    """Return per-axis simplex step sizes, shrunk by the previous MC stage movement.

    On the first MC iteration *previous_delta* is None and the fixed defaults
    are returned.  On subsequent iterations each axis step is
    ``adaptive_scale * |Δparam|`` clamped to ``[min_step, fixed_step]``.
    """
    _a, b, _g = hot_start
    if search == "find_ab":
        fixed = np.array(
            [_SIMPLEX_A_STEP, max(_SIMPLEX_B_MIN_STEP, _SIMPLEX_B_REL_STEP * max(abs(b), 1.0))], dtype=float
        )
        minimum = np.array([_SIMPLEX_A_MIN_STEP, _SIMPLEX_B_MIN_STEP], dtype=float)
    elif search == "find_ag":
        fixed = np.array([_SIMPLEX_A_STEP, _SIMPLEX_G_STEP], dtype=float)
        minimum = np.array([_SIMPLEX_A_MIN_STEP, _SIMPLEX_G_MIN_STEP], dtype=float)
    elif search == "find_bg":
        fixed = np.array(
            [max(_SIMPLEX_B_MIN_STEP, _SIMPLEX_B_REL_STEP * max(abs(b), 1.0)), _SIMPLEX_G_STEP], dtype=float
        )
        minimum = np.array([_SIMPLEX_B_MIN_STEP, _SIMPLEX_G_MIN_STEP], dtype=float)
    else:
        raise ValueError(f"adaptive simplex not applicable to search={search!r}")

    if previous_delta is None or not np.all(np.isfinite(previous_delta)):
        return fixed

    adaptive = _SIMPLEX_ADAPTIVE_SCALE * np.abs(previous_delta)
    return np.clip(adaptive, minimum, fixed)


def _build_adaptive_simplex(search, hot_start, previous_delta):
    """Build an N+1 × N initial simplex for a 2-D Nelder-Mead hot-start.

    The simplex is centered on *hot_start* with step sizes derived from the
    previous MC iteration's parameter change (or fixed defaults on the first
    iteration when *previous_delta* is None).
    """
    steps = _adaptive_simplex_steps(search, hot_start, previous_delta)
    x0, lower, upper = _simplex_geometry(search, hot_start)
    simplex = np.tile(x0, (len(x0) + 1, 1))
    for axis, (x0_ax, step, lo, hi) in enumerate(zip(x0, steps, lower, upper)):
        simplex[axis + 1, axis] = _simplex_bounded_vertex(x0_ax, step, lo, hi)
    return simplex


DEBUG_A_LITTLE = 1
DEBUG_GRID = 2
DEBUG_ITERATIONS = 4
DEBUG_LOST_LIGHT = 8
DEBUG_BEST_GUESS = 16
DEBUG_SEARCH = 32
DEBUG_GRID_CALC = 64
DEBUG_SPHERE_GAIN = 128
DEBUG_EVERY_CALC = 256
DEBUG_MC = 512
DEBUG_ANY = 0xFFFFFFFF
_LEGACY_DEBUG_GRID_SIZE = 101

_GRID_FILL_NAMES = {
    "find_ab": "AB",
    "find_ag": "AG",
    "find_bg": "BG",
}

_SEARCH_DEBUG_NAMES = {
    "find_a": "FIND_A",
    "find_b": "FIND_B",
    "find_ab": "FIND_AB",
    "find_ag": "FIND_AG",
    "auto": "FIND_AUTO",
    "find_bg": "FIND_BG",
    "find_bag": "FIND_BaG",
    "find_bsg": "FIND_BsG",
    "find_ba": "FIND_Ba",
    "find_bs": "FIND_Bs",
    "find_g": "FIND_G",
    "find_b_no_absorption": "FIND_B_WITH_NO_ABSORPTION",
    "find_b_no_scattering": "FIND_B_WITH_NO_SCATTERING",
    "find_nothing": "FIND_NOTHING",
}

# what each search changes to match the measurements, where ba = mu_a * d and bs = mu_s * d
SEARCH_UNKNOWNS = {
    "find_a": ("a",),
    "find_b": ("b",),
    "find_b_no_absorption": ("b",),
    "find_b_no_scattering": ("b",),
    "find_g": ("g",),
    "find_ba": ("ba",),
    "find_bs": ("bs",),
    "find_ab": ("ba", "bs"),
    "find_ag": ("a", "g"),
    "find_bg": ("b", "g"),
    "find_bag": ("ba", "g"),
    "find_bsg": ("bs", "g"),
}

SEARCH_CODE_TO_NAME = {
    0: "find_a",
    1: "find_b",
    2: "find_ab",
    3: "find_ag",
    4: "auto",
    5: "find_bg",
    6: "find_bag",
    7: "find_bsg",
    8: "find_ba",
    9: "find_bs",
    10: "find_g",
    11: "find_b_no_absorption",
    12: "find_b_no_scattering",
}


def _point_value(value, index=None):
    """Return a scalar value for one row of array-valued input."""
    if value is None or np.isscalar(value) or np.ndim(value) == 0:
        return value
    return value[index]


def _as_scalar_float(value, label):
    """Return a Python float from a scalar-like value."""
    if value is None:
        raise ValueError(f"{label} cannot be None")

    arr = np.asarray(value)
    if arr.ndim == 0:
        return float(arr)
    if arr.size == 1:
        return float(arr.reshape(()))
    raise ValueError(f"{label} must be scalar, got shape {arr.shape}")


def _grid_stale_debug_reason(grid, exp, search, default):
    """Return CWEB-style DEBUG_GRID reason text when a grid is stale."""
    if grid is None:
        return "GRID: Fill because NULL"

    context = getattr(grid, "_stale_context", None)
    if getattr(grid, "default", None) is None or context is None:
        return "GRID: Fill because not initialized"

    if context["search"] != search:
        return "GRID: Fill because search type changed"

    if getattr(exp, "num_measurements", 0) == 3 and exp.m_u != context["m_u"]:
        return "GRID: Fill because unscattered light changed"

    sample = exp.sample
    if sample.n != context["slab_index"]:
        return "GRID: Fill because slab refractive index changed"
    if sample.nu_0 != context["slab_cos_angle"]:
        return "GRID: Fill because light angle changed"
    if sample.n_above != context["top_slide_index"]:
        return "GRID: Fill because top slide index changed"
    if sample.n_below != context["bottom_slide_index"]:
        return "GRID: Fill because bottom slide index changed"

    if search == "find_ab" and sample.g != context["fixed_g"]:
        return "GRID: Fill because anisotropy changed"
    if search == "find_ag" and sample.b != context["fixed_b"]:
        return "GRID: Fill because optical depth changed"
    if context["default"] != default:
        return "GRID: Fill because search type changed"

    return None


def _print_grid_fill_debug(search, default):
    """Emit CWEB-style DEBUG_GRID fill text for the current search."""
    name = _GRID_FILL_NAMES[search]

    if search == "find_ab":
        print(f"GRID: Filling AB grid (g={float(default):.5f})", file=sys.stderr)
        return

    print(f"GRID: Filling {name} grid", file=sys.stderr)
    if search == "find_ag":
        print("GRID: a        = %9.7f to %9.7f " % (0.0, 1.0), file=sys.stderr)
        print("GRID: b        = %9.5f " % float(default), file=sys.stderr)
        print("GRID: g  range = %9.6f to %9.6f " % (-0.999999, 0.999999), file=sys.stderr)
    else:
        print("GRID: a        = %9.7f " % float(default), file=sys.stderr)
        print("GRID: b  range = %9.5f to %9.3f " % (np.exp(-8), np.exp(10)), file=sys.stderr)
        print("GRID: g  range = %9.6f to %9.6f " % (-0.999999, 0.999999), file=sys.stderr)


def _distance_for_abg(exp, a, b, g):
    """Return a CWEB-style corrected distance for one `(a, b, g)` guess."""
    original = (exp.sample.a, exp.sample.b, exp.sample.g)
    try:
        exp.sample.a = a
        exp.sample.b = b
        exp.sample.g = g
        ur1, ut1, uru, utu = exp.sample.rt()
        _m_r, _m_t, distance = exp.measurement_distance_from_raw(
            ur1,
            ut1,
            uru,
            utu,
            include_lost=True,
            a=a,
            b=b,
            g=g,
            debug_sphere=False,
        )
        return float(distance)
    finally:
        exp.sample.a, exp.sample.b, exp.sample.g = original


def _grid_guess(grid, exp, i, j):
    """Return one CWEB `Grid_ABG` candidate."""
    if i < 0 or i >= grid.N or j < 0 or j >= grid.N:
        return {"a": 0.5, "b": 0.5, "g": 0.5, "distance": 999.0}

    _m_r, _m_t, distance = exp.measurement_distance_from_raw(
        grid.ur1[i, j],
        grid.ut1[i, j],
        grid.uru[i, j],
        grid.utu[i, j],
        include_lost=True,
        a=grid.a[i, j],
        b=grid.b[i, j],
        g=grid.g[i, j],
        debug_sphere=False,
    )
    return {
        "a": float(grid.a[i, j]),
        "b": float(grid.b[i, j]),
        "g": float(grid.g[i, j]),
        "distance": float(distance),
    }


def _nearest_grid_index(grid, exp):
    """Return the nearest grid index using CWEB's corrected distance."""
    distances = np.zeros((grid.N, grid.N))
    for i in range(grid.N):
        for j in range(grid.N):
            distances[i, j] = _grid_guess(grid, exp, i, j)["distance"]
    flat_index = int(distances.argmin())
    return flat_index // distances.shape[1], flat_index % distances.shape[1]


def _ranked_grid_guesses(grid, exp, initial_abg):
    """Return sorted CWEB-style best-guess candidates."""
    a0, b0, g0 = initial_abg
    guesses = [
        {
            "a": float(a0),
            "b": float(b0),
            "g": float(g0),
            "distance": _distance_for_abg(exp, a0, b0, g0),
        }
    ]
    i_best, j_best = _nearest_grid_index(grid, exp)
    for di, dj in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)]:
        guesses.append(_grid_guess(grid, exp, i_best + di, j_best + dj))
    return sorted(guesses, key=lambda guess: guess["distance"])


def _first_different_guess(guesses, axis, skip=None):
    """Return the first top guess whose axis differs from the best guess."""
    if skip is None:
        skip = set()
    for index in range(1, min(7, len(guesses))):
        if index in skip:
            continue
        if guesses[0][axis] != guesses[index][axis]:
            return index
    return min(7, len(guesses) - 1)


def _third_simplex_guess(guesses, second_index, axis):
    """Return the third CWEB simplex guess index for the secondary axis."""
    for index in range(1, min(7, len(guesses))):
        if index == second_index:
            continue
        if guesses[0][axis] != guesses[index][axis] or guesses[second_index][axis] != guesses[index][axis]:
            return index
    return min(7, len(guesses) - 1)


def _simplex_debug_guesses(search, guesses):
    """Return the three guesses CWEB prints as simplex start nodes."""
    if search == "find_ab":
        second = _first_different_guess(guesses, "a")
        third = _third_simplex_guess(guesses, second, "b")
    elif search == "find_ag":
        second = _first_different_guess(guesses, "a")
        third = _third_simplex_guess(guesses, second, "g")
    else:
        second = _first_different_guess(guesses, "b")
        third = _third_simplex_guess(guesses, second, "g")
    return [guesses[0], guesses[second], guesses[third]]


def _print_best_guess_debug(search, guesses):
    """Emit CWEB-style `-x 16` best grid point output."""
    print("BEST: GRID GUESSES", file=sys.stderr)
    print("BEST:  k      albedo          b          g   distance", file=sys.stderr)
    for index, guess in enumerate(guesses[:7]):
        print(
            "BEST:%3d  %10.5f %10.5f %10.5f %10.5f" % (index, guess["a"], guess["b"], guess["g"], guess["distance"]),
            file=sys.stderr,
        )

    print("-----------------------------------------------------", file=sys.stderr)
    for index, guess in enumerate(_simplex_debug_guesses(search, guesses), start=1):
        print(
            "BEST: <%d> %10.5f %10.5f %10.5f %10.5f" % (index, guess["a"], guess["b"], guess["g"], guess["distance"]),
            file=sys.stderr,
        )
    print(file=sys.stderr)


def _print_grid_calc_fill_header():
    """Emit CWEB DEBUG_GRID_CALC grid-fill header."""
    print("+   i   j       a         b          g     |     M_R        grid  |     M_T        grid", file=sys.stderr)


def _grid_calc_distance(grid, exp, i, j):
    """Return a corrected grid distance and print its CWEB debug row."""
    fit_r, fit_t, distance = exp.measurement_distance_from_raw(
        grid.ur1[i, j],
        grid.ut1[i, j],
        grid.uru[i, j],
        grid.utu[i, j],
        include_lost=True,
        a=grid.a[i, j],
        b=grid.b[i, j],
        g=grid.g[i, j],
        debug_sphere=False,
    )
    print(
        "g %3d %3d %10.5f %10.4f %10.5f | %10.5f %10.5f | %10.5f %10.5f |%10.3f"
        % (
            i,
            j,
            grid.a[i, j],
            grid.b[i, j],
            grid.g[i, j],
            exp._debug_measurement_value(exp.m_r),  # pylint: disable=protected-access
            fit_r,
            exp._debug_measurement_value(exp.m_t),  # pylint: disable=protected-access
            fit_t,
            distance,
        ),
        file=sys.stderr,
    )
    return float(distance)


def _debug_grid_calc_min_abg(grid, exp):
    """Find the nearest grid point while emitting CWEB `-x 64` rows."""
    print(
        "+   i   j       a         b          g     |     M_R        grid   |     M_T        grid   |  distance",
        file=sys.stderr,
    )
    distances = np.zeros((grid.N, grid.N))
    for i in range(grid.N):
        for j in range(grid.N):
            distances[i, j] = _grid_calc_distance(grid, exp, i, j)

    flat_index = int(distances.argmin())
    i_best = flat_index // distances.shape[1]
    j_best = flat_index % distances.shape[1]

    best_dist = float("inf")
    a_best = grid.a[i_best, j_best]
    b_best = grid.b[i_best, j_best]
    g_best = grid.g[i_best, j_best]
    for di, dj in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)]:
        ni = i_best + di
        nj = j_best + dj
        if 0 <= ni < grid.N and 0 <= nj < grid.N:
            distance = _grid_calc_distance(grid, exp, ni, nj)
            if distance < best_dist:
                best_dist = distance
                a_best = grid.a[ni, nj]
                b_best = grid.b[ni, nj]
                g_best = grid.g[ni, nj]

    return a_best, b_best, g_best


class Experiment:
    """Container class for details of an experiment."""

    def __init__(
        self,
        r=None,
        t=None,
        u=None,
        sample=None,
        r_sphere=None,
        t_sphere=None,
        num_spheres=0,
        default_a=None,
        default_b=None,
        default_g=None,
    ):
        """Object initialization."""
        if sample is None:
            self.sample = iad.Sample()
        else:
            self.sample = sample

        self.r_sphere = r_sphere
        self.t_sphere = t_sphere
        self.num_spheres = num_spheres

        self.m_r = r
        self.m_t = t
        self.m_u = u
        self.lambda0 = None

        self.d_beam = 1

        self.fraction_of_rc_in_mr = 1
        self.fraction_of_tc_in_mt = 1
        self.f_r = 0.0

        self.ur1_lost = 0
        self.uru_lost = 0
        self.uru_t_lost = None  # URU lost by the transmission sphere, None means same as uru_lost
        self.ut1_lost = 0
        self.utu_lost = 0

        self.wall_length_r = 0.0  # length of the wall of the sample port in the reflection sphere [mm]
        self.wall_length_t = 0.0  # the same for the transmission sphere
        self.wall_reflectance = None  # reflectance of both port walls, None means same as the sphere wall
        self.wall_effect = None  # effect of the port walls on the calibration, found with the lost light

        self.default_a = default_a
        self.default_b = default_b
        self.default_g = default_g
        self.default_ba = None
        self.default_bs = None
        self.default_mua = None
        self.default_mus = None
        self.default_bsp = None  # reduced scattering coefficient times thickness
        self.default_musp = None
        self.request_error = None  # "disagree" or "not enough" if no search is possible
        self.constraints_from_file = False  # True if some are columns in a data file
        self.extra = 0  # number of values beyond those needed to find a, b, and g
        self._known = None  # everything that is known or assumed during a search

        self.search = "unknown"
        self.tolerance = 1e-6  # largest squared relative error
        self.MC_tolerance = 0.01
        self.final_distance = 1
        self.iterations = 1
        self.found = False
        self.error = 1
        self.num_measurements = 0
        self.grid = None
        self.method = "unknown"
        self.debug_level = 0
        self.verbosity = 2
        self.max_mc_iterations = 19
        self.n_photons = 100000
        self._mc_lost_seed = 12345678
        self.mc_lost_path = None  # path to mc_lost binary; None disables MC iteration
        self.t_slide = 0.0  # physical thickness of cover glass slides [mm]
        self._mc_iterations = 0  # number of MC iterations used in last invert_rt() call
        self._lost_history = None  # what the last pass found
        self._lost_cautious = False  # only take small steps
        self.lost_light_error = None  # "unreachable" or "not converged" if lost light is why a fit failed
        self.lost_light_settled = True  # False if max_mc_iterations stopped the lost-light calculation
        self.use_adaptive_grid = None  # None = auto-select by search mode
        self.adaptive_grid_tol = 0.05
        self.adaptive_grid_max_depth = 4
        self.adaptive_grid_min_depth = 2
        self.grid_n = 21  # N for Grid when not using AGrid
        self.counter = 0
        self.include_measurements = True
        self.search_override = None
        self.search_code = 4
        self.first_pass_abg = None
        self._grid_evals = 0
        self._optimizer_evals = 0
        self._last_invert_status_valid = False
        self._debug_search_reported = False

    @property
    def flip_sample(self):
        """True if the sample is turned over to measure transmission."""
        return self.sample.flip_sample

    @flip_sample.setter
    def flip_sample(self, value):
        """Tell the sample too, because it calculates the transmission."""
        self.sample.flip_sample = bool(value)

    def __str__(self):
        """Return basic details as a string for printing."""
        s = "---------------- Sample ---------------\n"
        s += self.sample.__str__()
        s += "\n--------------- Spheres ---------------\n"
        if not np.isscalar(self.num_spheres):
            s += "number of spheres range (%s)\n" % iad.stringify("%d", self.num_spheres)
        elif self.num_spheres == 0:
            s += "No spheres used.\n"
        elif self.num_spheres == 1:
            s += "A single integrating sphere was used.\n"
        else:
            s += "Double integrating spheres were used.\n"
        if self.r_sphere is not None:
            s += "Reflectance Sphere--------\n"
            s += self.r_sphere.__str__()
        if self.t_sphere is not None:
            s += "Transmission Sphere--------\n"
            s += self.t_sphere.__str__()

        if self.include_measurements:
            s += "\n------------- Measurements ------------\n"
            s += "   Reflection               = "
            s += iad.stringify("%.5f", self.m_r) + "\n"
            s += "   Transmission             = "
            s += iad.stringify("%.5f", self.m_t) + "\n"
            s += "   Unscattered Transmission = "
            s += iad.stringify("%.5f", self.m_u) + "\n"
        return s

    def largest_m_r(self):
        """Return the reading for a sample that reflects all of the light, or 1 if that is larger.

        A sphere is brighter with this sample than with a standard that is not perfectly white.  A white wall
        around the sample port makes this difference larger.
        """
        if not self.num_spheres:
            return 1.0
        losses, wall_effect = self._get_losses(), self.wall_effect
        original = (self.sample.a, self.sample.b, self.sample.g, self.debug_level)
        try:
            self.debug_level = 0
            self.sample.a, self.sample.b, self.sample.g = 0.0, np.inf, 0.0
            m_r, _ = self.measured_rt_from_raw(1.0, 0.0, 1.0, 0.0, include_lost=False, debug_sphere=False)
            limit = max(1.0, float(m_r))
            if not self.has_port_walls() or self.mc_lost_path is None:
                return limit
            try:
                white = self._wall_effect_for(1.0)
                self._find_wall_effect()
            except FileNotFoundError:
                return limit

            # light reflected by the surface of the sample does not hit the wall
            s = self.sample
            nu_inside = iad.cos_snell(1, s.nu_0, s.n)
            r_u, _ = iad.specular_rt(s.n_above, s.n, s.n_below, s.b, nu_inside, s.b_above, s.b_below)
            self._set_losses((0.0, 0.0, 0.0, 0.0, 0.0))
            ur1 = r_u + (1 - r_u) * white.standard_direct
            m_r, _ = self.measured_rt_from_raw(ur1, 0.0, white.standard_diffuse, 0.0, debug_sphere=False)
            return max(limit, float(m_r))
        finally:
            self._set_losses(losses)
            self.wall_effect = wall_effect
            self.sample.a, self.sample.b, self.sample.g, self.debug_level = original

    def check_measurements(self):
        """Make sure measurements are sane."""
        between = " Must be between 0 and 1."
        largest = 1 + self.tolerance**0.5  # a white sample can be rounded up
        if (
            not (self.m_r is None or np.isscalar(self.m_r))
            or not (self.m_t is None or np.isscalar(self.m_t))
            or not (self.m_u is None or np.isscalar(self.m_u))
        ):
            raise ValueError("invert_scalar_rt() is only for scalar m_r, m_t, m_u")

        if self.m_r is not None:
            largest_m_r = self.largest_m_r() if self.m_r > 1 else 1.0
            if not 0 <= self.m_r <= largest_m_r * largest:
                raise ValueError("Invalid refl. %.4f Must be between 0 and %.4g." % (self.m_r, largest_m_r))

        if self.m_t is not None:
            if not 0 <= self.m_t <= largest:
                raise ValueError("Invalid trans. %.4f" % self.m_t + between)

        if self.m_u is not None:
            if not 0 <= self.m_u <= largest:
                raise ValueError("Invalid unscattered trans. %.4f." % self.m_u + between)

        if self.num_spheres:
            for sphere in (self.r_sphere, self.t_sphere):
                if sphere is not None and not sphere.reflectances_are_possible():
                    raise ValueError("Invalid reflectance of a sphere wall, detector, or standard." + between)

    def useful_measurements(self):
        """Count the number of useful measurements."""
        self.num_measurements = 0
        if self.m_r is not None:
            self.num_measurements += 1
        if self.m_t is not None:
            self.num_measurements += 1
        if self.m_u is not None:
            self.num_measurements += 1

    def coefficients(self):
        """Return mu_a, mu_s, and mu_s' in 1/mm.

        Only the albedo of an infinitely thick sample can be measured.  A known
        absorption or scattering coefficient is then used to find the other one.
        """
        s = self.sample
        if s.b is not None and np.isscalar(s.b) and np.isinf(s.b) and 0 < s.a < 1:
            mu_s = self.default_mus
            if mu_s is None and self.default_musp is not None:
                mu_s = self.default_musp / (1 - s.g)
            if mu_s is None and self.default_mua is not None:
                mu_s = self.default_mua * s.a / (1 - s.a)
            if mu_s is not None:
                return mu_s * (1 - s.a) / s.a, mu_s, mu_s * (1 - s.g)
        return s.mu_a(), s.mu_s(), s.mu_sp()

    def _constraints(self):
        """Return the constraints as a dictionary."""
        return {name: getattr(self, "default_" + name) for name in CONSTRAINT_NAMES}

    def known_values(self):
        """Return what the last search used, or the constraints if there was none."""
        return self._constraints() if self._known is None else dict(self._known)

    @contextlib.contextmanager
    def _using(self, known):
        """Use everything in `known` as constraints, and restore the originals afterwards."""
        asked = self._constraints()
        try:
            for name, value in known.items():
                setattr(self, "default_" + name, value)
            yield
        finally:
            for name, value in asked.items():
                setattr(self, "default_" + name, value)

    def everything_matches(self):
        """Return True if the sample matches the unscattered transmission and all constraints.

        A search looks only at `M_R` and `M_T`.  This checks the rest.
        """
        s = self.sample
        if self.m_u:
            nu_inside = iad.cos_snell(1, s.nu_0, s.n)
            _, t_u = iad.specular_rt(s.n_above, s.n, s.n_below, s.b, nu_inside, s.b_above, s.b_below)
            if self._scaled_l2_component(t_u, self.m_u) > self.tolerance:
                return False

        b_a = (1 - s.a) * s.b
        b_s = s.a * s.b
        found = {"a": s.a, "b": s.b, "g": s.g}
        if not np.isinf(s.b):
            found.update({"ba": b_a, "bs": b_s, "bsp": b_s * (1 - s.g)})
        asked = self._constraints()
        return all(asked[name] is None or same(asked[name], value) for name, value in found.items())

    @staticmethod
    def _debug_measurement_value(value):
        """Return CWEB's zero-filled scalar measurement value."""
        return 0.0 if value is None else float(value)

    def _debug_search_counts(self):
        """Return CWEB DEBUG_SEARCH measurement and constraint counts."""
        independent = 0
        if self._debug_measurement_value(self.m_r) > 0:
            independent += 1
        if self._debug_measurement_value(self.m_t) > 0:
            independent += 1
        if self._debug_measurement_value(self.m_u) > 0:
            independent += 1

        constraints = 0
        for value in self._constraints().values():
            if value is not None:
                constraints += 1
        return independent, constraints

    def _minimum_mr_mt(self):
        """Return CWEB-style minimum measured R/T estimate for DEBUG_SEARCH."""
        original_abg = (self.sample.a, self.sample.b, self.sample.g)
        original_debug = self.debug_level
        self.debug_level = 0
        try:
            self.sample.a = 0.0
            if self.default_b is not None:
                self.sample.b = self.default_b
            elif self._debug_measurement_value(self.m_u) > 0:
                self.sample.b = self.what_is_b()
            else:
                self.sample.b = np.inf
            self.sample.g = 0.0 if self.default_g is None else self.default_g
            ur1, ut1, uru, utu = self.sample.rt()
            return self.measured_rt_from_raw(ur1, ut1, uru, utu, include_lost=False)
        finally:
            self.debug_level = original_debug
            self.sample.a, self.sample.b, self.sample.g = original_abg

    def _estimate_rt(self):
        """Return CWEB `Estimate_RT` values for the search trace."""
        m_r = self._debug_measurement_value(self.m_r)
        m_t = self._debug_measurement_value(self.m_t)
        m_u = self._debug_measurement_value(self.m_u)
        rc, tc = self._minimum_mr_mt()

        if self.fraction_of_rc_in_mr:
            rt = m_r
            rd = rt - self.fraction_of_rc_in_mr * rc
            if rd < 0:
                rd = 0.0
                rc = rt
        else:
            rd = m_r
            rt = rd + rc

        if m_u > 0:
            tc = m_u
        td = m_t - self.fraction_of_tc_in_mt * tc
        tt = td + tc
        return rt, tt, rd, rc, td, tc

    def _debug_search_decision(self, estimate):
        """Explain why a search was chosen."""
        if not (self.debug_level & DEBUG_SEARCH) or self._debug_search_reported:
            return

        independent, constraints = self._debug_search_counts()
        rt, tt, rd, rc, td, tc = estimate
        print(f"SEARCH: starting with {independent:d} measurement(s)", file=sys.stderr)
        print(f"SEARCH:      and with {constraints:d} constraint(s)", file=sys.stderr)
        if self.default_a is not None:
            print("            albedo constrained", file=sys.stderr)
        if self.default_b is not None:
            print("            optical thickness constrained", file=sys.stderr)
        if self.default_g is not None:
            print("            anisotropy constrained", file=sys.stderr)
        if self.default_ba is not None:
            print("            mua constrained", file=sys.stderr)
        if self.default_bs is not None:
            print("            mus constrained", file=sys.stderr)
        if self.default_bsp is not None:
            print("            musp constrained", file=sys.stderr)
        print(
            "SEARCH: m_r = %8.5f m_t = %8.5f m_u = %8.5f"
            % (
                self._debug_measurement_value(self.m_r),
                self._debug_measurement_value(self.m_t),
                self._debug_measurement_value(self.m_u),
            ),
            file=sys.stderr,
        )
        print("SEARCH:  rt = %8.5f  rd = %8.5f  ru = %8.5f" % (rt, rd, rc), file=sys.stderr)
        print("SEARCH:  tt = %8.5f  td = %8.5f  tu = %8.5f" % (tt, td, tc), file=sys.stderr)

        for name in ("a", "b", "g"):
            if self._known[name] is not None:
                print(f"SEARCH: using {name} = {self._known[name]:8.5f}", file=sys.stderr)
        if self.extra > 0:
            print(f"SEARCH: {self.extra} more value(s) than needed", file=sys.stderr)
        search_name = _SEARCH_DEBUG_NAMES.get(self.search, self.search.upper())
        print(f"SEARCH: final choice for search = {search_name}", file=sys.stderr)
        self._debug_search_reported = True

    def reset_debug_search_reported(self):
        """Reset the CWEB DEBUG_SEARCH final search marker."""
        self._debug_search_reported = False

    def _debug_search_using(self):
        """Emit the CWEB DEBUG_SEARCH line for the selected inverse routine."""
        if not self.debug_level & DEBUG_SEARCH:
            return

        mu = float(self.sample.nu_0)
        if self.search == "find_ab":
            if self.default_g is not None:
                suffix = "  %7.3f (constrained g)" % float(self.default_g)
            else:
                suffix = "  %7.3f (default)" % 0.0
            print(f"SEARCH: Using U_Find_AB() mu={mu:4.2f}, g={suffix}", file=sys.stderr)
        elif self.search == "find_ag":
            if self.default_b is not None:
                suffix = " b = %6.3f (known)" % float(self.default_b)
            else:
                suffix = " b = %6.3f (default)" % 1.0
            print(f"SEARCH: Using U_Find_AG() mu={mu:4.2f}, {suffix}", file=sys.stderr)
        elif self.search == "find_bg":
            message = "SEARCH: Using U_Find_BG() (mu=%6.4f)" % mu
            if self.default_a is not None:
                message += "  default_a = %8.5f" % float(self.default_a)
            print(message, file=sys.stderr)
        elif self.search == "find_a":
            message = "SEARCH: Using U_Find_A() (mu=%6.4f)" % mu
            if self.default_b is not None:
                message += "  default_b = %8.5f" % float(self.default_b)
            if self.default_g is not None:
                message += "  default_g = %8.5f" % float(self.default_g)
            print(message, file=sys.stderr)
        elif self.search in ("find_b", "find_b_no_absorption", "find_b_no_scattering"):
            message = "SEARCH: Using U_Find_B() (mu=%6.4f)" % mu
            if self.default_a is not None:
                message += "  default_a = %8.5f" % float(self.default_a)
            if self.default_g is not None:
                message += "  default_g = %8.5f" % float(self.default_g)
            print(message, file=sys.stderr)
        elif self.search == "find_g":
            message = "SEARCH: Using U_Find_G() (mu=%6.4f)" % mu
            if self.default_a is not None:
                message += "  default_a = %8.5f" % float(self.default_a)
            if self.default_b is not None:
                message += "  default_b = %8.5f" % float(self.default_b)
            print(message, file=sys.stderr)
        elif self.search == "find_bs":
            message = "SEARCH: Using U_Find_Bs() (mu=%6.4f)" % mu
            if self.default_ba is not None:
                message += "  default_ba = %8.5f" % float(self.default_ba)
            if self.default_g is not None:
                message += "  default_g = %8.5f" % float(self.default_g)
            print(message, file=sys.stderr)
        elif self.search == "find_ba":
            message = "SEARCH: Using U_Find_Bs() (mu=%6.4f)" % mu
            if self.default_bs is not None:
                message += "  default_bs = %8.5f" % float(self.default_bs)
            if self.default_g is not None:
                message += "  default_g = %8.5f" % float(self.default_g)
            print(message, file=sys.stderr)
        elif self.search == "find_bsg":
            message = "SEARCH: Using U_Find_BsG() (mu=%6.4f)" % mu
            if self.default_ba is not None:
                message += "  default_ba = %8.5f" % float(self.default_ba)
            print(message, file=sys.stderr)
        elif self.search == "find_nothing":
            print("SEARCH: Using U_Find_Nothing()", file=sys.stderr)

    def determine_search(self):
        """Determine type of search to do.

        The constraints are combined first.  The unscattered transmission then gives the
        optical thickness, and so does a sample that transmits nothing.  What is left
        determines the search.  If nothing can be found, then `search` is "unknown" and
        `request_error` tells why.
        """
        self.request_error = None
        self.extra = 0
        self._known = self._constraints()
        if self.search_override not in (None, "auto"):
            self.search = self.search_override
            self.search_code = next(code for code, name in SEARCH_CODE_TO_NAME.items() if name == self.search)
            return

        self.search = "unknown"
        self.search_code = -1
        if self.num_measurements == 0:
            return

        known, agree = combine_constraints(self._known)
        if not agree:
            self.request_error = "disagree"
            return

        has_r = self.m_r is not None
        has_t = self.m_t is not None
        has_u = bool(self.m_u)  # zero is too small to say what the optical thickness is
        opaque = has_t and self.m_t == 0

        b_measured = known["b"] is None and (has_u or (opaque and has_r))
        if b_measured:
            known["b"] = float(self.what_is_b()) if has_u else np.inf
            known, _ = combine_constraints(known)

        with self._using(known):
            estimate = self._estimate_rt()
        search, self._known, self.extra = choose(
            known, has_r, has_t, has_u, opaque, estimate[2] == 0, estimate[4] == 0, b_measured
        )
        if search is None:
            self.request_error = "not enough"
            return

        self.search = search
        self.search_code = next((code for code, name in SEARCH_CODE_TO_NAME.items() if name == search), 4)
        self._debug_search_decision(estimate)

    def _debug(self, mask, message):
        """Emit debug output matching the enabled bitmask."""
        if self.debug_level & mask:
            print(message, file=sys.stderr)

    def _debug_search_header(self):
        """Emit the CWEB-style inverse-search header for ``-x 4``."""
        if not self.debug_level & DEBUG_ITERATIONS:
            return
        distance_name = "scaled L2 distance"
        print("---------------- Beginning New Search -----------------", file=sys.stderr)
        print(
            "                a         b          g   |"
            "     M_R        calc   |     M_T        calc   | "
            f"{distance_name}",
            file=sys.stderr,
        )

    def _debug_iteration_row(self, m_r_calc=None, m_t_calc=None, distance=None):
        """Emit one CWEB-style objective row for ``-x 4``."""
        if not self.debug_level & DEBUG_ITERATIONS:
            return

        if m_r_calc is None or m_t_calc is None or distance is None:
            m_r_calc, m_t_calc = self.measured_rt()
            distance = 0.0
            if self.m_r is not None:
                distance += abs(float(m_r_calc) - float(self.m_r))
            if self.m_t is not None:
                distance += abs(float(m_t_calc) - float(self.m_t))

        measured_r = 0.0 if self.m_r is None else float(self.m_r)
        measured_t = 0.0 if self.m_t is None else float(self.m_t)
        print(
            f"        {float(self.sample.a):10.5f} {float(self.sample.b):10.4f}"
            f" {float(self.sample.g):10.5f} |"
            f" {measured_r:10.5f} {float(m_r_calc):10.5f} |"
            f" {measured_t:10.5f} {float(m_t_calc):10.5f} |"
            f"{float(distance):10.3f}",
            file=sys.stderr,
        )

    def _debug_lost_light_header(self):
        """Emit the CWEB-style lost-light table header for ``-x 8``."""
        print(
            "#      | Meas      M_R  | Meas      M_T  |  calc   calc   calc  |"
            "  Lost   Lost   Lost   Lost  | MC    AD  Error",
            file=sys.stderr,
        )
        print(
            "# wave |  M_R      fit  |  M_T      fit  |  mu_a   mu_s'   g    |  "
            " UR1    URU    UT1    UTU  |  #    #   Type",
            file=sys.stderr,
        )
        print(
            "#  nm  |  ---      ---  |  ---      ---  |  1/mm   1/mm    ---  |"
            "   ---    ---    ---    ---  | ---  ---  ---",
            file=sys.stderr,
        )
        print("#" + "-" * 113, file=sys.stderr)

    def _debug_lost_light_row(self, line=0):
        """Emit one CWEB-style lost-light result row for ``-x 8``."""
        if not self.debug_level & DEBUG_LOST_LIGHT:
            return

        m_r_fit, m_t_fit = self.measured_rt()
        wavelength = self.lambda0
        label = f"{float(wavelength):6.1f}" if wavelength not in (None, 0) else f"{int(line):6d}"
        mu_a, _, mu_sp = self.coefficients()
        mu_a = min(float(mu_a), 199.9999)
        mu_sp = min(float(mu_sp), 999.9999)
        m_r = 0.0 if self.m_r is None else float(self.m_r)
        m_t = 0.0 if self.m_t is None else float(self.m_t)
        status = "*" if self.found else "+"
        print(
            f"{label}   {m_r:6.4f} {float(m_r_fit): 6.4f} | "
            f"{m_t:6.4f} {float(m_t_fit): 6.4f} | "
            f"{mu_a:6.3f} {mu_sp:6.3f} {float(self.sample.g):6.3f} |"
            f" {self.ur1_lost:6.4f} {self.uru_lost:6.4f} "
            f"{self.ut1_lost:6.4f} {self.utu_lost:6.4f} | "
            f"{self._mc_iterations:2d}  {self.iterations:3d}    {status} ",
            file=sys.stderr,
        )

    def _set_sample_from_ba_bs(self, ba, bs):
        """Set `(a, b)` from absorption/scattering optical depths."""
        ba = max(float(ba), 0.0)
        bs = max(float(bs), 0.0)
        total = ba + bs
        self.sample.b = total
        self.sample.a = 0.0 if np.isclose(total, 0.0) else bs / total

    def _scattering_depth(self, g):
        """Return `mu_s * d`, which depends on the anisotropy when only `mu_s'` is known."""
        if self.default_bs is None and self.default_bsp is not None:
            return self.default_bsp / (1 - g)
        return self.default_bs

    def _hold_musp(self, g):
        """Set `a` and `b` for this anisotropy when `mu_s'` and one other value are known."""
        if self.default_bs is not None or self.default_bsp is None:
            return
        s = self.sample
        b_s = self._scattering_depth(g)
        if self.default_a is not None and self.default_b is None:
            s.a = self.default_a
            s.b = b_s / s.a if s.a > 0 else np.inf
        elif self.default_b is not None and self.default_a is None and not np.isinf(self.default_b):
            s.b = self.default_b
            s.a = b_s / s.b if b_s < s.b else 1.0
        elif self.default_ba is not None and self.default_a is None and self.default_b is None:
            self._set_sample_from_ba_bs(self.default_ba, b_s)

    @contextlib.contextmanager
    def scaled_constraints(self):
        """Use `scale_constraints()` temporarily, so that nothing is left behind if a coefficient changes."""
        original = self.default_ba, self.default_bs, self.default_bsp
        try:
            self.scale_constraints()
            yield
        finally:
            self.default_ba, self.default_bs, self.default_bsp = original

    def scale_constraints(self):
        """Find the products of the known coefficients and the thickness of the sample.

        This is not needed before `invert_rt()`, which does it for each measurement.
        """
        d = self.sample.d
        if d is None:
            return
        if self.default_mua is not None:
            self.default_ba = self.default_mua * d
        if self.default_mus is not None:
            self.default_bs = self.default_mus * d
        if self.default_musp is not None:
            self.default_bsp = self.default_musp * d

    def point_at(self, index=None):
        """Return a scalar experiment for one row of vector-valued input."""
        point = copy.deepcopy(self)

        exp_attrs = [
            "lambda0",
            "m_r",
            "m_t",
            "m_u",
            "d_beam",
            "fraction_of_rc_in_mr",
            "fraction_of_tc_in_mt",
            "default_a",
            "default_b",
            "default_g",
            "default_mua",
            "default_mus",
            "default_ba",
            "default_bs",
            "default_musp",
            "default_bsp",
            "num_spheres",
            "rstd_r",
            "tolerance",
            "f_r",
            "max_mc_iterations",
            "wall_length_r",
            "wall_length_t",
            "wall_reflectance",
        ]
        for attr in exp_attrs:
            setattr(point, attr, _point_value(getattr(self, attr, None), index))

        sample_attrs = [
            "a",
            "b",
            "g",
            "d",
            "n",
            "n_above",
            "n_below",
            "d_above",
            "d_below",
            "b_above",
            "b_below",
        ]
        for attr in sample_attrs:
            setattr(point.sample, attr, _point_value(getattr(self.sample, attr), index))

        for sphere_name in ["r_sphere", "t_sphere"]:
            sphere = getattr(point, sphere_name)
            source = getattr(self, sphere_name)
            if sphere is None or source is None:
                continue
            sphere.set_unchecked(_point_value(source.r_wall, index), _point_value(source.r_std, index))

        row_nu_0 = getattr(self, "_row_nu_0", None)
        if row_nu_0 is not None:
            point.sample.nu_0 = _point_value(row_nu_0, index)

        row_quad_pts = getattr(self, "_row_quad_pts", None)
        if row_quad_pts is not None:
            quad_pts = int(_point_value(row_quad_pts, index))
            if point.sample.nu_0 != 1:
                quad_pts = 12 * ((quad_pts + 11) // 12)  # round up for oblique light
            point.sample.quad_pts = quad_pts

        row_baffles = getattr(self, "_row_baffles", None)
        if row_baffles is not None:
            baffles = _point_value(row_baffles, index)
            point.r_sphere.baffle = baffles in (1, 3)
            point.t_sphere.baffle = baffles in (2, 3)

        # a slide without a thickness is not there
        if point.sample.d_above == 0:
            point.sample.n_above = 1
        if point.sample.d_below == 0:
            point.sample.n_below = 1

        if not np.isscalar(point.found):
            point.found = False  # this row has not been inverted
        point.grid = None
        point.include_measurements = False
        point.first_pass_abg = None
        point.reset_debug_search_reported()
        return point

    def _debug_single_sphere_reflection(self, ur1, uru, ru, m_r, include_lost):
        """Emit CWEB DEBUG_SPHERE_GAIN output for a reflectance sphere."""
        sphere = self.r_sphere
        ur1 = _as_scalar_float(ur1, "UR1")
        uru = _as_scalar_float(uru, "URU")
        ru = _as_scalar_float(ru, "Ru")
        m_r = _as_scalar_float(m_r, "M_R")
        ur1_lost = self.ur1_lost if include_lost else 0.0
        uru_lost = self.uru_lost if include_lost else 0.0
        ur1_calc = max(ur1 - ru - ur1_lost, 0.0)
        uru_calc = max(uru - uru_lost, 0.0)

        std_direct, std_diffuse, empty = sphere.r_std, sphere.r_std, 0.0
        if include_lost and self.wall_effect is not None:
            std_direct, std_diffuse, empty = self.wall_effect[:3]

        gain_0 = _as_scalar_float(sphere.gain(empty, 0.0), "G_0")
        gain = _as_scalar_float(sphere.gain(uru_calc, 0.0), "G")
        gain_cal = _as_scalar_float(sphere.gain(std_diffuse, 0.0), "G_cal")
        p_w = sphere.first_bounce_from_wall() * self.f_r * sphere.r_wall
        p_cal = gain_cal * (sphere.first_bounce(std_diffuse) * std_direct * (1 - self.f_r) + p_w)
        p_0 = gain_0 * p_w
        p_ss = sphere.first_bounce(uru_calc) * ur1_calc * (1 - self.f_r) + p_w
        p_su = sphere.r_wall * (1 - self.f_r) * self.fraction_of_rc_in_mr * ru
        p = gain * (p_ss + p_su)

        show_no_lost = include_lost and self.uru_lost > 0
        if show_no_lost:
            gain_none = _as_scalar_float(sphere.gain(uru, 0.0), "G_no_lost")
            p_none = gain_none * (p_ss + p_su)
            m_none = sphere.r_std * (p_none - p_0) / (p_cal - p_0)

        print("SPHERE: REFLECTION", file=sys.stderr)
        print("SPHERE:       baffle = %d" % int(bool(sphere.baffle)), file=sys.stderr)
        print("SPHERE:       R_u collected = %5.1f%%" % (self.fraction_of_rc_in_mr * 100), file=sys.stderr)
        print("SPHERE:       hits sphere wall first = %5.1f%%" % (self.f_r * 100), file=sys.stderr)
        print("SPHERE:       UR1 = %7.3f   UR1_calc = %7.3f" % (ur1, ur1_calc), file=sys.stderr)
        print("SPHERE:       URU = %7.3f   URU_calc = %7.3f" % (uru, uru_calc), file=sys.stderr)
        print("SPHERE:       R_u = %7.3f" % ru, file=sys.stderr)
        print("SPHERE:       G_0 = %7.3f        P_0 = %7.3f" % (gain_0, p_0), file=sys.stderr)
        print("SPHERE:         G = %7.3f          P = %7.3f" % (gain, p), file=sys.stderr)
        if show_no_lost:
            print("SPHERE: G_no_lost = %7.3f  P_no_lost = %7.3f" % (gain_none, p_none), file=sys.stderr)
        print("SPHERE:     G_cal = %7.3f      P_cal = %7.3f" % (gain_cal, p_cal), file=sys.stderr)
        if show_no_lost:
            print("SPHERE: M_no_lost = %7.3f" % m_none, file=sys.stderr)
        print("SPHERE:       M_R = %7.3f" % m_r, file=sys.stderr)

    def _debug_single_sphere_transmission(self, ur1, ut1, uru, ru, tu, m_t, include_lost):
        """Emit CWEB DEBUG_SPHERE_GAIN output for a transmission sphere."""
        sphere = self.t_sphere
        ur1 = _as_scalar_float(ur1, "UR1")
        ut1 = _as_scalar_float(ut1, "UT1")
        uru = _as_scalar_float(uru, "URU")
        ru = _as_scalar_float(ru, "Ru")
        tu = _as_scalar_float(tu, "Tu")
        m_t = _as_scalar_float(m_t, "M_T")
        ur1_lost = self.ur1_lost if include_lost else 0.0
        uru_lost = self._uru_t_lost() if include_lost else 0.0
        ut1_lost = self.ut1_lost if include_lost else 0.0
        ur1_calc = max(ur1 - ru - ur1_lost, 0.0)
        uru_calc = max(uru - uru_lost, 0.0)
        ut1_calc = max(ut1 - tu - ut1_lost, 0.0)

        if sphere.third.a == 0:
            r_cal = sphere.r_wall
            r_third = sphere.r_wall
        elif self.fraction_of_tc_in_mt > 0:
            r_cal = sphere.r_std
            r_third = sphere.r_std
        else:
            r_cal = sphere.r_std
            r_third = 0.0

        r_first = sphere.first_bounce(uru_calc, r_third)

        gain = _as_scalar_float(sphere.gain(uru_calc, r_third), "G")
        empty = self.wall_effect.empty_t if include_lost and self.wall_effect is not None else 0.0
        gain_cal = _as_scalar_float(sphere.gain(empty, r_cal), "G_cal")
        p_su = r_third * tu * self.fraction_of_tc_in_mt
        p_ss = r_first * ut1_calc
        p_cal = r_cal * gain_cal

        show_no_lost = include_lost and uru_lost > 0
        if show_no_lost:
            gain_none = _as_scalar_float(sphere.gain(uru, 0.0), "G_no_lost")
            p_none = p_ss + p_su
            m_none = (p_su + p_ss) * gain_none / p_cal

        print("SPHERE: TRANSMISSION", file=sys.stderr)
        print("SPHERE:       baffle = %d" % int(bool(sphere.baffle)), file=sys.stderr)
        print("SPHERE:       T_u collected = %5.1f%%" % (self.fraction_of_tc_in_mt * 100), file=sys.stderr)
        print("SPHERE:       UR1 = %7.3f   UR1_calc = %7.3f" % (ur1, ur1_calc), file=sys.stderr)
        print("SPHERE:       URU = %7.3f   URU_calc = %7.3f" % (uru, uru_calc), file=sys.stderr)
        print("SPHERE:       UT1 = %7.3f   UT1_calc = %7.3f" % (ut1, ut1_calc), file=sys.stderr)
        print("SPHERE:       T_u = %7.3f" % tu, file=sys.stderr)
        print("SPHERE:         G = %7.3f          P = %7.3f" % (gain, p_su + p_ss), file=sys.stderr)
        if show_no_lost:
            print("SPHERE: G_no_lost = %7.3f  P_no_lost = %7.3f" % (gain_none, p_none), file=sys.stderr)
        print("SPHERE:     G_cal = %7.3f      P_cal = %7.3f" % (gain_cal, p_cal), file=sys.stderr)
        print("SPHERE:   r_third = %7.3f      r_cal = %7.3f" % (r_third, r_cal), file=sys.stderr)
        print("SPHERE:   r_first = %7.3f" % r_first, file=sys.stderr)
        print("SPHERE:       Psu = %7.3f        Pss = %7.3f" % (p_su, p_ss), file=sys.stderr)
        if show_no_lost:
            print("SPHERE: M_no_lost = %7.3f" % m_none, file=sys.stderr)
        print("SPHERE:       M_T = %7.3f" % m_t, file=sys.stderr)
        print(file=sys.stderr)

    def measured_rt_from_raw(self, ur1, ut1, uru, utu, include_lost=True, a=None, b=None, g=None, debug_sphere=True):
        """Convert raw RT values into the measured `M_R/M_T` for this experiment."""
        s = self.sample
        original = None

        if a is not None or b is not None or g is not None:
            original = (s.a, s.b, s.g)
            if a is not None:
                s.a = a
            if b is not None:
                s.b = b
            if g is not None:
                s.g = g

        try:
            nu_inside = iad.cos_snell(1, s.nu_0, s.n)
            r_u, t_u = iad.specular_rt(s.n_above, s.n, s.n_below, s.b, nu_inside, s.b_above, s.b_below)

            if self.num_spheres == 0 or not include_lost:
                ur1_actual = ur1
                ut1_actual = ut1
                uru_actual = uru
                uru_t_actual = uru
                utu_actual = utu
            else:
                ur1_actual = ur1 - self.ur1_lost
                ut1_actual = ut1 - self.ut1_lost
                uru_actual = uru - self.uru_lost
                uru_t_actual = uru - self._uru_t_lost()
                utu_actual = utu - self.utu_lost

            if self.debug_level & DEBUG_EVERY_CALC:
                print(
                    "measured_rt corrections: "
                    f"ur1={ur1:.5f}->{ur1_actual:.5f} "
                    f"ut1={ut1:.5f}->{ut1_actual:.5f} "
                    f"uru={uru:.5f}->{uru_actual:.5f} "
                    f"utu={utu:.5f}->{utu_actual:.5f}",
                    file=sys.stderr,
                )

            wall_effect = self.wall_effect if include_lost else None

            m_r = ur1_actual - (1.0 - self.fraction_of_rc_in_mr) * r_u
            m_t = ut1_actual - (1.0 - self.fraction_of_tc_in_mt) * t_u

            if self.num_spheres == 2:
                if self.r_sphere is None or self.t_sphere is None:
                    raise ValueError("Double sphere mode requires both reflection and transmission spheres.")

                lost_ur1 = self.ur1_lost if include_lost else 0.0
                lost_ut1 = self.ut1_lost if include_lost else 0.0
                uru_calc = max(uru_actual, 0.0)
                utu_calc = max(utu_actual, 0.0)
                ur1_calc = max(ur1 - r_u - lost_ur1, 0.0) + r_u
                ut1_calc = max(ut1 - t_u - lost_ut1, 0.0) + t_u

                d_spheres = iad.DoubleSphere(self.r_sphere, self.t_sphere)
                d_spheres.f_r = self.f_r
                m_r, m_t = d_spheres.measured_rt(
                    ur1_calc,
                    uru_calc,
                    ut1_calc,
                    utu_calc,
                    uru_t=max(uru_t_actual, 0.0),
                    R_u=r_u,
                    T_u=t_u,
                    f_ru=self.fraction_of_rc_in_mr,
                    f_tu=self.fraction_of_tc_in_mt,
                    wall_effect=wall_effect,
                )
                return m_r, m_t

            if self.num_spheres == 1:
                if self.method in ("comparison", 1):
                    # the sample and the standard are in ports with the same wall
                    if wall_effect is not None and wall_effect.standard_direct > 0:
                        m_r = m_r * self.r_sphere.r_std / wall_effect.standard_direct
                    return m_r, m_t

                if self.r_sphere is not None:
                    f_u = self.fraction_of_rc_in_mr
                    m_r = self.r_sphere.MR(
                        ur1_actual, uru_actual, R_u=r_u, f_u=f_u, f_w=self.f_r, wall_effect=wall_effect
                    )
                    if debug_sphere and self.debug_level & DEBUG_SPHERE_GAIN:
                        self._debug_single_sphere_reflection(ur1, uru, r_u, m_r, include_lost)

                if self.t_sphere is not None:
                    f_u = self.fraction_of_tc_in_mt
                    m_t = self.t_sphere.MT(ut1_actual, uru_t_actual, T_u=t_u, f_u=f_u, wall_effect=wall_effect)
                    if debug_sphere and self.debug_level & DEBUG_SPHERE_GAIN:
                        self._debug_single_sphere_transmission(ur1, ut1, uru, r_u, t_u, m_t, include_lost)

            return m_r, m_t
        finally:
            if original is not None:
                s.a, s.b, s.g = original

    @staticmethod
    def _scaled_l2_component(calculated, measured):
        """Return one scaled squared residual for measured-space values."""
        measured = _as_scalar_float(measured, "measured value")
        scale = max(abs(measured), 0.01)
        residual = _as_scalar_float(calculated, "calculated value") - measured
        return (residual / scale) ** 2

    def measurement_distance(self, m_r, m_t):
        """Return scaled L2 distance between calculated and measured `M_R/M_T`.

        Every measurement counts.  When there are more measurements than unknowns, the
        search finds the best compromise.
        """
        delta = 0.0
        if self.m_r is not None:
            delta += self._scaled_l2_component(m_r, _as_scalar_float(self.m_r, "measured M_R"))
        if self.m_t is not None:
            delta += self._scaled_l2_component(m_t, _as_scalar_float(self.m_t, "measured M_T"))
        return delta

    def _debug_no_sphere_rt_from_raw(self, ur1, ut1, include_lost):
        """Return direct `M_R/M_T` with optional lost-light terms."""
        s = self.sample
        nu_inside = iad.cos_snell(1, s.nu_0, s.n)
        r_u, t_u = iad.specular_rt(s.n_above, s.n, s.n_below, s.b, nu_inside, s.b_above, s.b_below)
        ur1_lost = self.ur1_lost if include_lost else 0.0
        ut1_lost = self.ut1_lost if include_lost else 0.0
        m_r = ur1 - (1.0 - self.fraction_of_rc_in_mr) * r_u - ur1_lost
        m_t = ut1 - (1.0 - self.fraction_of_tc_in_mt) * t_u - ut1_lost
        return max(m_r, 0.0), max(m_t, 0.0)

    def _debug_sphere_rt_from_raw(self, ur1, ut1, uru, utu, include_lost):
        """Return sphere-corrected `M_R/M_T` without printing nested debug rows."""
        debug_level = self.debug_level
        self.debug_level &= ~(DEBUG_EVERY_CALC | DEBUG_SPHERE_GAIN)
        try:
            return self.measured_rt_from_raw(ur1, ut1, uru, utu, include_lost=include_lost)
        finally:
            self.debug_level = debug_level

    def debug_a_little_summary(self):
        """Emit the compact CWEB `DEBUG_A_LITTLE` final summary."""
        ur1, ut1, uru, utu = self.sample.rt()
        mr_no_corr, mt_no_corr = self._debug_no_sphere_rt_from_raw(ur1, ut1, include_lost=False)
        mr_mc, mt_mc = self._debug_no_sphere_rt_from_raw(ur1, ut1, include_lost=True)
        mr_sphere, mt_sphere = self._debug_sphere_rt_from_raw(ur1, ut1, uru, utu, include_lost=False)
        mr_sphere_mc, mt_sphere_mc = self._debug_sphere_rt_from_raw(ur1, ut1, uru, utu, include_lost=True)

        measured_r = 0.0 if self.m_r is None else float(self.m_r)
        measured_t = 0.0 if self.m_t is None else float(self.m_t)
        mu_a, mu_s, mu_sp = (0.0 if x is None else float(x) for x in self.coefficients())

        print(
            f"AD iterations= {int(self.iterations):3d}   MC iterations={int(self._mc_iterations):3d}"
            f"            a={float(self.sample.a):6.4f}, b={float(self.sample.b):.4f},"
            f" g={float(self.sample.g):.4f}, mu_a={mu_a:6.4f}, mu_s={mu_s:6.4f}, mus'={mu_sp:6.4f}",
            file=sys.stderr,
        )
        print(
            f"    M_R loss           {float(self.ur1_lost):8.5f}  M_T loss           {float(self.ut1_lost):8.5f}",
            end="",
            file=sys.stderr,
        )
        if self._mc_iterations == 0:
            print(" (none yet)", file=sys.stderr)
        else:
            print(file=sys.stderr)
        print(
            f"    M_R no corrections {float(mr_no_corr):8.5f}  M_T no corrections {float(mt_no_corr):8.5f}",
            file=sys.stderr,
        )
        print(
            f"    M_R + sphere       {float(mr_sphere):8.5f}  M_T + sphere       {float(mt_sphere):8.5f}",
            file=sys.stderr,
        )
        print(f"    M_R + mc           {float(mr_mc):8.5f}  M_T + mc           {float(mt_mc):8.5f}", file=sys.stderr)
        print(
            f"    M_R + sphere + mc  {float(mr_sphere_mc):8.5f}  M_T + sphere + mc  {float(mt_sphere_mc):8.5f}",
            file=sys.stderr,
        )
        print(f"    M_R measured       {measured_r:8.5f}  M_T measured       {measured_t:8.5f}", file=sys.stderr)
        print(f"Final distance {float(self.final_distance):8.5f}\n", file=sys.stderr)

    def measurement_distance_from_raw(
        self, ur1, ut1, uru, utu, include_lost=True, a=None, b=None, g=None, debug_sphere=True
    ):
        """Return corrected `M_R/M_T` and scaled L2 distance to the measurements."""
        m_r, m_t = self.measured_rt_from_raw(
            ur1,
            ut1,
            uru,
            utu,
            include_lost=include_lost,
            a=a,
            b=b,
            g=g,
            debug_sphere=debug_sphere,
        )

        delta = self.measurement_distance(m_r, m_t)
        return m_r, m_t, delta

    def invert_scalar_rt(self, hot_start=None, initial_simplex=None):
        """Find a, b, and g for a single experimental measurement.

        This routine assumes that `m_r`, `m_t`, and `m_u` are scalars.

        Args:
            hot_start: optional (a, b, g) tuple to use as the optimizer
                starting point for two-parameter searches, bypassing the grid
                lookup.  Pass the previous inversion result here when
                re-inverting after a lost-light update so the grid is not
                rebuilt and the previous solution seeds the optimizer.
            initial_simplex: optional (N+1) × N numpy array passed directly to
                SciPy's Nelder-Mead ``options['initial_simplex']``.  Only used
                for find_ab / find_ag / find_bg searches.  When None, the
                default SciPy simplex is used.

        Returns:
            - `a` is the single scattering albedo of the slab
            - `b` is the optical thickness of the slab
            - `g` is the anisotropy of single scattering
        """
        with self.scaled_constraints():
            return self._invert_with_constraints(hot_start, initial_simplex)

    def _invert_with_constraints(self, hot_start, initial_simplex):
        """Choose a search and do it, after the known coefficients have been scaled."""
        self.check_measurements()
        self.useful_measurements()
        self.determine_search()

        if self.m_r is None and self.m_t is None and self.m_u is None:
            return None, None, None

        if self.request_error is not None:
            self.found = False
            self._last_invert_status_valid = True
            self.sample.a, self.sample.b, self.sample.g = np.nan, np.nan, np.nan
            return np.nan, np.nan, np.nan

        with self._using(self._known):
            self._search_for_properties(hot_start, initial_simplex)

        if self.search_override in (None, "auto") and self.found:
            self.found = self.everything_matches()

        return self.sample.a, self.sample.b, self.sample.g

    def _search_for_properties(self, hot_start, initial_simplex):
        """Do the search with all known and assumed values in the constraints."""
        self.sample.rt_evals = 0
        self._last_invert_status_valid = False

        # assign default values
        self.sample.a = 0 if self.default_a is None else self.default_a
        self.sample.b = self.what_is_b() if self.default_b is None else self.default_b
        self.sample.g = 0 if self.default_g is None else self.default_g

        self._debug_search_using()

        if self.debug_level & DEBUG_SPHERE_GAIN and not self.debug_level & DEBUG_ITERATIONS:
            self.measured_rt()
            self.measured_rt()

        self._debug_search_header()
        self._debug_iteration_row()

        result = None
        if self.search == "find_a":
            result = _minimize_a(self)

        if self.search == "find_b":
            result = _minimize_depth(bfun, self)

        if self.search == "find_g":
            result = _minimize_g(self)

        if self.search in ["find_ab", "find_ag", "find_bg"]:
            debug_best_guess = bool(self.debug_level & DEBUG_BEST_GUESS)
            debug_grid_calc = bool(self.debug_level & DEBUG_GRID_CALC)
            debug_sphere_gain = bool(self.debug_level & DEBUG_SPHERE_GAIN)
            use_legacy_debug_grid = debug_best_guess or debug_grid_calc or debug_sphere_gain

            if hot_start is not None and not use_legacy_debug_grid:
                # Bypass the grid: use the caller-supplied starting point
                # directly.  The grid is not rebuilt; the raw-RT cache is
                # still valid because lost-light values do not affect it.
                a, b, g = hot_start
                self._grid_evals = 0
            else:
                if hot_start is not None:
                    self.sample.a, self.sample.b, self.sample.g = hot_start

                # Determine grid type for this search mode.
                # use_adaptive_grid=True : always AGrid with user-tunable tol/depth.
                # use_adaptive_grid=False: always Grid(N=grid_n).
                # use_adaptive_grid=None (default): auto-select.
                agrid_tol = self.adaptive_grid_tol
                agrid_max_depth = self.adaptive_grid_max_depth
                agrid_min_depth = getattr(self, "adaptive_grid_min_depth", 2)
                grid_n = _LEGACY_DEBUG_GRID_SIZE if use_legacy_debug_grid else self.grid_n
                if use_legacy_debug_grid:
                    want_agrid = False
                elif self.use_adaptive_grid is None:
                    want_agrid = True
                elif self.use_adaptive_grid:
                    want_agrid = True
                    agrid_tol = self.adaptive_grid_tol
                    agrid_max_depth = self.adaptive_grid_max_depth
                    agrid_min_depth = getattr(self, "adaptive_grid_min_depth", 2)
                else:
                    want_agrid = False

                # Replace grid if type changed
                if want_agrid and not isinstance(self.grid, iad.AGrid):
                    self.grid = None
                if not want_agrid and isinstance(self.grid, iad.AGrid):
                    self.grid = None
                if not want_agrid and isinstance(self.grid, iad.Grid) and getattr(self.grid, "N", None) != grid_n:
                    self.grid = None
                grid_was_none = self.grid is None
                if self.grid is None:
                    if want_agrid:
                        self.grid = iad.AGrid(tol=agrid_tol, max_depth=agrid_max_depth, min_depth=agrid_min_depth)
                    else:
                        self.grid = iad.Grid(N=grid_n)

                # the grids are two-dimensional, so one value is held constant
                grid_constant = None
                if self.search == "find_ag":
                    grid_constant = self.sample.b
                if self.search == "find_bg":
                    grid_constant = self.sample.a
                if self.search == "find_ab":
                    grid_constant = self.sample.g

                initial_abg = (self.sample.a, self.sample.b, self.sample.g)
                stale_reason = None
                if self.debug_level & DEBUG_GRID:
                    if grid_was_none:
                        stale_reason = "GRID: Fill because NULL"
                    else:
                        stale_reason = _grid_stale_debug_reason(self.grid, self, self.search, grid_constant)

                if isinstance(self.grid, iad.AGrid):
                    if self.grid.is_stale(self, grid_constant, search=self.search):
                        if stale_reason is not None:
                            print(stale_reason, file=sys.stderr)
                        if self.debug_level & DEBUG_GRID:
                            _print_grid_fill_debug(self.search, grid_constant)
                        self.grid.calc(self, default=grid_constant, search=self.search)
                        if self.debug_level & DEBUG_LOST_LIGHT:
                            print(f"GRID: {self.sample.rt_evals} AD evaluations to fill the grid", file=sys.stderr)
                    else:
                        self.grid.exp = self
                else:
                    if self.grid.is_stale(self, grid_constant, search=self.search):
                        if stale_reason is not None:
                            print(stale_reason, file=sys.stderr)
                        if self.debug_level & DEBUG_GRID:
                            _print_grid_fill_debug(self.search, grid_constant)
                        if debug_grid_calc:
                            _print_grid_calc_fill_header()
                        self.grid.calc(self, grid_constant)
                        if self.debug_level & DEBUG_LOST_LIGHT:
                            print(f"GRID: {self.sample.rt_evals} AD evaluations to fill the grid", file=sys.stderr)

                if self.debug_level & DEBUG_GRID:
                    print("GRID: Finding best grid points", file=sys.stderr)
                best_guesses = None
                if self.debug_level & DEBUG_BEST_GUESS:
                    best_guesses = _ranked_grid_guesses(self.grid, self, initial_abg)
                    _print_best_guess_debug(self.search, best_guesses)
                if debug_grid_calc and isinstance(self.grid, iad.Grid):
                    a, b, g = _debug_grid_calc_min_abg(self.grid, self)
                else:
                    a, b, g = self.grid.min_abg(self.m_r, self.m_t, exp=self)
                self._grid_evals = self.sample.rt_evals
                if best_guesses is not None:
                    a = best_guesses[0]["a"]
                    b = best_guesses[0]["b"]
                    g = best_guesses[0]["g"]

            a, b, g = _nudge_bounded_start(self.search, a, b, g)

        if self.search == "find_ab":
            x = scipy.optimize.Bounds(np.array([0, 0]), np.array([1, np.inf]))
            result = _minimize_with_restarts(abfun, [a, b], self, x, initial_simplex)

        if self.search == "find_ag":
            x = scipy.optimize.Bounds(
                np.array([0, -1 + G_BOUND_EPS]),
                np.array([1, 1 - G_BOUND_EPS]),
            )
            result = _minimize_with_restarts(agfun, [a, g], self, x, initial_simplex)
            self.sample.a, self.sample.g = (float(x) for x in result.x)  # and not the last one tried

        if self.search == "find_bg":
            x = scipy.optimize.Bounds(
                np.array([0, -1 + G_BOUND_EPS]),
                np.array([np.inf, 1 - G_BOUND_EPS]),
            )
            result = _minimize_with_restarts(bgfun, [b, g], self, x, initial_simplex)
            self.sample.b, self.sample.g = (float(x) for x in result.x)  # and not the last one tried

        if self.search in ("find_ba", "find_bs"):
            result = _minimize_depth(bafun if self.search == "find_ba" else bsfun, self)

        if self.search in ("find_bag", "find_bsg"):
            fn = bagfun if self.search == "find_bag" else bsgfun
            bounds = scipy.optimize.Bounds(np.array([0, -1 + G_BOUND_EPS]), np.array([np.inf, 1 - G_BOUND_EPS]))
            tries = (_G_TRIES,)
            if self.default_bs is None and self.search == "find_bag":
                # two samples often match exactly, and those that scatter backward are rare
                tries = (_FORWARD_G_TRIES, _BACKWARD_G_TRIES)
            for g_tries in tries:
                if hot_start is None:
                    start = min(itertools.product(_BA_BS_TRIES, g_tries), key=lambda x: fn(x, self))
                else:
                    a, b, g = hot_start
                    start = (b * (1 - a) if self.search == "find_bag" else b * a, g)
                again = _minimize_with_restarts(fn, list(start), self, bounds)
                if result is None or again.fun < result.fun:
                    result = again
                if result.fun < self.tolerance:
                    break
            fn(result.x, self)

        if self.search == "find_nothing":
            self.final_distance = self.measurement_distance(*self.measured_rt())
            result = scipy.optimize.OptimizeResult(fun=self.final_distance, nfev=1)

        if self.search == "find_b_no_absorption":
            self.sample.a = 1.0
            result = _minimize_depth(bfun, self)

        if self.search == "find_b_no_scattering":
            self.sample.a = 0.0
            result = _minimize_depth(bfun, self)

        if self.search in ("find_ag", "find_bg", "find_bag", "find_bsg"):
            result = _match_along_g(self, result)

        self._optimizer_evals = self.sample.rt_evals - self._grid_evals

        if result is not None:
            self.iterations = getattr(result, "nfev", 0)
            self.final_distance = float(getattr(result, "fun", np.nan))
            self.found = bool(np.isfinite(self.final_distance) and self.final_distance < self.tolerance)
            self._last_invert_status_valid = True
            if self.debug_level & DEBUG_ITERATIONS:
                print(f"Final amoeba/brent result after {self.iterations} iterations", file=sys.stderr)
                self._debug_iteration_row()
            if self.debug_level & DEBUG_A_LITTLE:
                self.debug_a_little_summary()

    def print_dot(self):
        """Print a character for each data point during analysis."""
        if self.verbosity == 0 or self.debug_level:
            return
        self.counter += 1
        if self.counter % 50 == 0:
            print(file=sys.stderr)
        print(".", end="", file=sys.stderr)
        sys.stderr.flush()

    def has_port_walls(self):
        """Return True if the wall of a sample port has any length.  There are no ports without spheres."""
        return self.num_spheres > 0 and (self.wall_length_r > 0 or self.wall_length_t > 0)

    def beam_hits_port_wall(self):
        """Return True if a tilted beam hits the wall of a sample port.

        The beam is centered on the port where it hits the sample.  At the other end of a port with length
        L, the center has moved by L tan(theta).  Transmitted light has also moved sideways in the
        sample and the slides before it gets to the second port.
        """
        s = self.sample
        sine = np.sqrt(1 - s.nu_0**2)
        if not self.has_port_walls() or sine < 1e-9:
            return False
        if s.nu_0 < 1e-9:
            return True
        slope = sine / s.nu_0
        slop = 1 + 1e-9

        if self.wall_length_r > 0:
            if self.d_beam / 2 + self.wall_length_r * slope > slop * self.r_sphere.sample.d / 2:
                return True
        if self.wall_length_t <= 0:
            return False

        shift = 0
        slides = [(n, d) for n, d in ((s.n_above, s.d_above), (s.n_below, s.d_below)) if n != 1]
        for n, d in [(s.n, s.d), *slides]:
            if n > sine:  # otherwise nothing is transmitted
                shift += (d or 0) * sine / np.sqrt(n**2 - sine**2)
        return self.d_beam / 2 + shift + self.wall_length_t * slope > slop * self.t_sphere.sample.d / 2

    def _port_diameters(self):
        """Return the sample port diameters of the reflection and transmission spheres."""
        ports = [float(x.sample.d) for x in (self.r_sphere, self.t_sphere) if x is not None]
        return ports[0], ports[-1]

    def _port_walls(self):
        """Return the arguments that describe the port walls to `iad_lost_light()`."""
        reflectances = [self.wall_reflectance] * 2
        if self.wall_reflectance is None:
            walls = [x.r_wall for x in (self.r_sphere, self.t_sphere) if x is not None]
            reflectances = walls[0], walls[-1]
        return {
            "wall_lengths": (float(self.wall_length_r), float(self.wall_length_t)),
            "wall_reflectances": tuple(float(x) for x in reflectances),
            "num_spheres": int(self.num_spheres),
        }

    def _wall_effect_for(self, r_std):
        """Return what the port walls do to the calibration with a standard that has this reflectance."""
        return iad_wall_effect(
            float(r_std),
            self._port_diameters(),
            float(self.d_beam),
            seed=int(self._mc_lost_seed),
            binary_path=self.mc_lost_path,
            **self._port_walls(),
        )

    def _find_wall_effect(self):
        """Find what the port walls do to the calibration, or None if there are no walls."""
        self.wall_effect = None
        if self.has_port_walls():
            self.wall_effect = self._wall_effect_for(1 if self.r_sphere is None else self.r_sphere.r_std)

    def _lost_light(self, a, b, g, n_photons=None):
        """Return the light lost by a sample with these optical properties.

        Returns:
            (ur1_lost, ut1_lost, uru_lost, utu_lost, uru_t_lost) as in `iad_lost_light()`
        """
        s = self.sample
        walls = self._port_walls() if self.has_port_walls() else {}
        thickness = [float(self.t_slide if x is None else x) for x in (s.d_above, s.d_below)]
        return iad_lost_light(
            a=float(a),
            b=float(b),
            g=float(g),
            n_sample=float(s.n),
            n_slides=(float(s.n_above), float(s.n_below)),
            d_ports=self._port_diameters(),
            d_beam=float(self.d_beam),
            t_sample=float(s.d),
            t_slides=thickness,
            b_slides=(float(s.b_above or 0), float(s.b_below or 0)),
            cos_angle=float(s.nu_0),
            flip_sample=self.flip_sample,
            comparison=self.method in ("comparison", 1),
            n_photons=int(self.n_photons if n_photons is None else n_photons),
            seed=int(self._mc_lost_seed),
            binary_path=self.mc_lost_path,
            **walls,
        )

    def _update_lost_light(self, a, b, g, n_photons_override=None):
        """Improve the stored lost light once, as `MC_Update_Lost()` does in CWEB.

        The losses depend on the optical properties and the optical properties depend on
        the losses.  The first step replaces the losses with those found by `mc_lost`.
        Afterwards the last two passes show how much of a change comes back, and
        therefore how far away the answer is.  All the losses share one factor.

        Args:
            a: albedo from the most recent invert_scalar_rt() call
            b: optical thickness from the most recent invert_scalar_rt() call
            g: anisotropy from the most recent invert_scalar_rt() call
            n_photons_override: if given, use this photon count instead of self.n_photons

        Returns:
            Tuple of the largest difference between the losses that were stored and those
            just found, and then the differences for UR1, UT1, URU, and UTU.
        """
        n_photons = self.n_photons if n_photons_override is None else n_photons_override
        self._find_wall_effect()
        found = np.array(self._lost_light(a, b, g, n_photons))
        lost = np.array([self.ur1_lost, self.ut1_lost, self.uru_lost, self.utu_lost, self._uru_t_lost()], dtype=float)
        change = found - lost

        last = self._lost_history
        factor = 1.0
        if last is not None:
            factor = last["factor"]
            curve = change - last["change"]
            if n_photons == last["n_photons"] and np.any(curve != 0):
                factor = np.clip(-np.dot(lost - last["lost"], curve) / np.dot(curve, curve), 0.3, 3.0)
        if self._lost_cautious:
            factor = 0.3
        self._lost_history = {"factor": factor, "lost": lost, "change": change, "n_photons": n_photons}

        if self.debug_level & DEBUG_MC:
            names = ("ur1_lost", "ut1_lost", "uru_lost", "utu_lost", "uru_t_lost")
            print(
                f"  MC iter {self._mc_iterations + 1}: a={a:.5f} b={b:.5f} g={g:.5f} photons={n_photons} | "
                + "  ".join(f"{name} {x:.5f}→{y:.5f}" for name, x, y in zip(names, lost, found)),
                file=sys.stderr,
            )

        lost = lost + factor * change
        if not self.has_port_walls():  # a wall can make a loss negative because it reflects light too
            lost = np.maximum(lost, 0)
        self._set_losses(lost.tolist())
        return float(np.max(np.abs(change))), *change[:4].tolist()

    def _uru_t_lost(self):
        """Return the diffuse reflected light lost by the transmission sphere."""
        return self.uru_lost if self.uru_t_lost is None else self.uru_t_lost

    def _get_losses(self):
        """Return all of the lost light so that it can be restored."""
        return self.ur1_lost, self.ut1_lost, self.uru_lost, self.utu_lost, self.uru_t_lost

    def _set_losses(self, losses):
        """Restore lost light saved by `_get_losses()`."""
        self.ur1_lost, self.ut1_lost, self.uru_lost, self.utu_lost, self.uru_t_lost = losses

    def _out_of_reach(self):
        """Return True if no sample could give these measurements with the current lost light.

        A sample that absorbs nothing is as bright as possible.  Find the thickness that
        gives the measured M_T.  The measurements are out of reach if that sample reflects
        less than the measured M_R, and a thicker one would be needed to reflect more.
        """
        m_r = 0.0 if self.m_r is None else float(self.m_r)
        m_t = 0.0 if self.m_t is None else float(self.m_t)
        original = (self.sample.a, self.sample.b, self.debug_level)

        def bright(b):
            self.sample.a, self.sample.b = 1.0, b
            return [float(x) for x in self.measured_rt()]

        try:
            self.debug_level = 0
            if m_t > bright(1e-6)[1]:
                return True
            low, high = 1e-6, 1e4
            for _ in range(40):
                middle = np.sqrt(low * high)
                if bright(middle)[1] > m_t:
                    low = middle
                else:
                    high = middle
            b = np.sqrt(low * high)
            thinner, here, thicker = [bright(b * x)[0] for x in (0.9, 1.0, 1.1)]
            return m_r > here and thicker > here > thinner
        finally:
            self.sample.a, self.sample.b, self.debug_level = original

    def _current_optical_coefficients(self):
        """Return the current `(mu_a, mu_s')` implied by the sample state."""
        mu_a, _, mu_sp = self.coefficients()
        return mu_a, mu_sp

    def _photons_wanted(self, lost_change, n_photons):
        """Return photons for the next pass, which is never fewer than in the last one."""
        if self.n_photons < 0:  # time in milliseconds
            return self.n_photons
        if lost_change > 0.01:
            wanted = max(self.n_photons // 10, 10_000)
        elif lost_change > 0.001:
            wanted = self.n_photons
        else:
            wanted = min(self.n_photons * 5, 10_000_000)
        return max(wanted, n_photons)

    def _invert_scalar_with_mc(self):
        """Run invert_scalar_rt() and include lost light when spheres are used.

        This follows `iad_main.w`:
          1. Invert without any lost light
          2. Use `mc_lost` to improve the lost light
          3. Invert again
          4. Repeat until the losses, `mu_a`, and `mu_s'` stop changing

        If the measurements cannot be matched after a large step, then go back to the last
        fit that worked and use small steps.  If that fails too, then return the last fit
        that worked with `found` set to False and the reason in `lost_light_error`.

        `lost_light_settled` is False if the limit on iterations was reached first.

        Returns:
            (a, b, g) — optical properties of the slab
        """
        self._mc_iterations = 0
        self._lost_history = None
        self._lost_cautious = False
        self.lost_light_error = None
        self.lost_light_settled = True
        a, b, g = self.invert_scalar_rt()
        self.first_pass_abg = (a, b, g)

        if self.num_spheres > 0 and self.debug_level & DEBUG_LOST_LIGHT:
            self._debug_lost_light_header()
            self._debug_lost_light_row()

        if self.mc_lost_path is None or self.num_spheres == 0:
            return a, b, g

        # When more is known than needed, the values often disagree until the lost light is included.
        # The first fit does not have to work then, and neither do the later ones.
        too_much_known = self.extra > 0 and self.request_error is None
        if self._last_invert_status_valid and not self.found and not too_much_known:
            return a, b, g

        previous_delta = None  # per-axis |Δparam| from the last MC stage; None on first pass
        good = (a, b, g), self._get_losses(), self.found, self.final_distance
        lost_change = 1.0
        n_photons = 0
        no_absorption = 0  # passes in a row
        tolerance = 1e-3 if self.n_photons < 0 else MC_LOST_TOLERANCE

        while self._mc_iterations < self.max_mc_iterations:
            last_mu_a, last_mu_sp = self._current_optical_coefficients()
            if self.debug_level & (DEBUG_ITERATIONS | DEBUG_A_LITTLE):
                print(
                    f"\n------------- Monte Carlo Iteration {self._mc_iterations + 1} -----------------",
                    file=sys.stderr,
                )
            n_photons = self._photons_wanted(lost_change, n_photons)
            lost_change = max(abs(x) for x in self._update_lost_light(a, b, g, n_photons_override=n_photons))
            still_changing = lost_change > tolerance

            # Build an adaptive initial simplex centered on the current solution.
            # Step sizes shrink proportionally to the previous iteration's parameter
            # movement, falling back to fixed defaults on the first MC stage.
            # Only applies to 2-D Nelder-Mead searches (find_ab / find_ag / find_bg).
            axes = {"find_ab": [0, 1], "find_ag": [0, 2], "find_bg": [1, 2]}.get(self.search)
            simplex = None if axes is None else _build_adaptive_simplex(self.search, (a, b, g), previous_delta)
            self._debug(DEBUG_GRID_CALC, "warm-starting from previous (a,b,g) after lost-light update")
            self._mc_iterations += 1
            new = self.invert_scalar_rt(hot_start=(a, b, g), initial_simplex=simplex)
            if axes is not None:
                # Record the per-axis movement for the next iteration's simplex sizing.
                previous_delta = np.array([abs(new[i] - (a, b, g)[i]) for i in axes], dtype=float)
            a, b, g = new
            mu_a, mu_sp = self._current_optical_coefficients()
            self._debug_lost_light_row()

            failed = self._last_invert_status_valid and not self.found and not too_much_known
            if not failed:
                good = (a, b, g), self._get_losses(), self.found, self.final_distance

            # nothing is left to make up for more lost light when there is no absorption
            spent = still_changing and mu_a is not None and mu_a < 1e-6 and (self.found or not too_much_known)
            no_absorption = no_absorption + 1 if spent else 0
            hopeless = no_absorption >= 2 and self._out_of_reach()

            if failed or hopeless:
                if not self._lost_cautious:
                    self._debug(DEBUG_ITERATIONS, "going back to take smaller steps")
                    self._lost_cautious = True
                    no_absorption = 0
                    (a, b, g), losses, self.found, self.final_distance = good
                    self.sample.a, self.sample.b, self.sample.g = a, b, g
                    self._set_losses(losses)
                    continue

                self._debug(DEBUG_ITERATIONS, "AD did not converge, stopping MC loop")
                self.lost_light_error = "unreachable" if hopeless or self._out_of_reach() else "not converged"
                self.found = False
                a, b, g = good[0]
                self.sample.a, self.sample.b, self.sample.g = a, b, g
                break

            if None not in (mu_a, mu_sp, last_mu_a, last_mu_sp):
                if abs(last_mu_a - mu_a) > self.MC_tolerance:
                    self._debug(DEBUG_ITERATIONS, "Repeat MC because mua is still changing")
                    continue

                if abs(last_mu_sp - mu_sp) > self.MC_tolerance:
                    self._debug(DEBUG_ITERATIONS, "Repeat MC because musp is still changing")
                    continue

            if still_changing:
                self._debug(DEBUG_ITERATIONS, "Repeat MC because the lost light is still changing")
                continue

            self._debug(DEBUG_ITERATIONS, "found!")
            break
        else:  # stopped by the limit, unless that is zero because lost light is ignored
            self.lost_light_settled = self._mc_iterations == 0

        return a, b, g

    def invert_rt(self):
        """Find a, b, and g for experimental measurements.

        This method works if `m_r`, `m_t`, and `m_u` are scalars or arrays.
        If they are arrays, then `found` becomes an array that says which rows
        were matched.  The sample does not change.

        When mc_lost_path is set and num_spheres > 0, an outer MC iteration
        loop refines the lost-light fractions before returning.

        Returns:
            - `a` is the single scattering albedo of the slab
            - `b` is the optical thickness of the slab
            - `g` is the anisotropy of single scattering
        """
        if self.m_r is None and self.m_t is None and self.m_u is None:
            return self._invert_scalar_with_mc()

        # any scalar measurement indicates a single data point
        if np.isscalar(self.m_r) or np.isscalar(self.m_t) or np.isscalar(self.m_u):
            return self._invert_scalar_with_mc()

        # figure out the number of points that we need to invert
        if self.m_r is not None:
            N = len(self.m_r)
        elif self.m_t is not None:
            N = len(self.m_t)
        else:
            N = len(self.m_u)

        a = np.zeros(N)
        b = np.zeros(N)
        g = np.zeros(N)
        found = np.zeros(N, dtype=bool)

        for i in range(N):
            x = self.point_at(i)
            a[i], b[i], g[i] = x._invert_scalar_with_mc()  # pylint: disable=protected-access
            found[i] = x.found
            self.print_dot()

        self.found = found
        print(file=sys.stderr)
        return a, b, g

    def estimate_errors(self, size):
        """Find how far mu_a, mu_s', and g move when `m_r` and `m_t` are each wrong by `size`.

        Use this after `invert_rt()` for a single measurement.  The errors in `m_r` and `m_t`
        are assumed to be independent and so they are added in quadrature.  The error in
        `m_u` is ignored.

        Nothing is searched again.  Each unknown is moved a little from the answer to find
        how the measurements and the properties respond.  Values that were given, or
        assumed, do not move and therefore have no error.  If the search included lost light, then
        it is found again for each sample because half of the error can come from this.

        This only works for small errors.  The errors are `nan` when the measurements
        were not matched or when a measurement is smaller than its error.

        Args:
            size: the error in `m_r` and in `m_t`

        Returns:
            (mu_a_error, mu_sp_error, g_error) with the first two in 1/mm
        """
        if not np.isscalar(self.found):
            raise ValueError("estimate_errors() needs a single measurement, see point_at()")
        unavailable = (np.nan, np.nan, np.nan)
        if not self.found:
            return unavailable

        unknowns = SEARCH_UNKNOWNS.get(self.search, ())
        if not unknowns:
            return 0.0, 0.0, 0.0

        s = self.sample
        thick = bool(np.isinf(s.b))
        measured = np.array([self.m_r if self.m_r is not None else 0, self.m_t if self.m_t is not None else 0], float)
        used = np.array([self.m_r is not None, self.m_t is not None and not thick])
        if used.sum() < len(unknowns) or np.any(measured[used] < size):
            return unavailable
        if thick and (1 - measured[0] < size or unknowns[0] not in ("a", "g")):
            return unavailable

        n_photons = 4 * self.n_photons if self._mc_iterations > 0 else 0
        original = s.a, s.b, s.g, self.debug_level, self._get_losses()
        try:
            self.debug_level = 0
            with self.scaled_constraints():
                here = self._sample_response(n_photons)
                slopes = []
                for name in unknowns:
                    s.a, s.b, s.g = original[:3]
                    step = self._move_unknown(name, n_photons != 0)
                    slopes.append((self._sample_response(n_photons) - here) / step)
        finally:
            s.a, s.b, s.g, self.debug_level = original[:4]
            self._set_losses(original[4])

        slopes = np.array(slopes)
        with np.errstate(all="ignore"):
            if len(unknowns) == 2:
                (r1, t1), (r2, t2) = slopes[:, :2]
                follows = np.array([[t2, -r2], [-t1, r1]]) / (r1 * t2 - t1 * r2)
            else:  # the search minimizes the sum of these weights times the squared differences
                follows = np.where(used, slopes[:, :2] / np.maximum(measured, 0.01) ** 2, 0)
                follows = follows / np.sum(follows * slopes[:, :2])
            errors = size * np.sqrt(np.sum((slopes[:, 2:].T @ follows) ** 2, axis=1))
        if not np.all(np.isfinite(errors)):
            return unavailable
        return tuple(errors.tolist())

    def _move_unknown(self, name, noisy):
        """Move one unknown away from its limit and return the size of the step.

        The step cannot be tiny because the calculated values jump by about 1e-5 wherever the
        number of doublings changes.  It is larger with lost light because of the noise.
        """
        s = self.sample
        ba, bs = (0, 0) if np.isinf(s.b) else ((1 - s.a) * s.b, s.a * s.b)
        fraction, smallest = (0.05, 2e-3) if noisy else (0.01, 3e-4)
        size = {"a": 1 - s.a if s.a > 0.5 else s.a, "b": s.b, "g": 1 - abs(s.g), "ba": 2 * ba, "bs": bs}[name]
        step = max(fraction * size, smallest)
        if (name == "a" and s.a > 0.5) or (name == "g" and s.g > 0):
            step = -step

        if name == "a":
            s.a += step
        elif name == "b":
            s.b += step
        elif name == "ba":
            self._set_sample_from_ba_bs(ba + step, bs)
        elif name == "bs":
            self._set_sample_from_ba_bs(ba, bs + step)
        else:
            s.g += step
            if self.default_bs is None and self.default_bsp is not None:
                # the scattering follows the anisotropy, as it did in the search
                if self.search == "find_bag":
                    self._set_sample_from_ba_bs(ba, self._scattering_depth(s.g))
                elif self.search == "find_g":
                    b_fixed = self.default_a is None and self.default_ba is None
                    with self._using({"b": s.b} if b_fixed else {}):
                        self._hold_musp(s.g)
        return step

    def _sample_response(self, n_photons):
        """Return M_R, M_T, mu_a, mu_s', and g for the current sample."""
        s = self.sample
        if n_photons != 0:
            self._set_losses(self._lost_light(s.a, s.b, s.g, n_photons))
        m_r, m_t = self.measured_rt()
        mu_a, _, mu_sp = self.coefficients()
        return np.array([m_r, m_t, mu_a, mu_sp, s.g], dtype=float)

    def what_is_b(self):
        """Find optical thickness using unscattered transmission."""
        s = self.sample
        t_u = self.m_u or 0

        # both reflections are for light that is already inside the sample
        mu = iad.cos_snell(1.0, s.nu_0, s.n)
        r1, t1 = iad.absorbing_glass_RT(s.n, s.n_above, 1.0, mu, s.b_above)
        r2, t2 = iad.absorbing_glass_RT(s.n, s.n_below, 1.0, mu, s.b_below)

        if t_u <= 0:
            return np.inf

        if t_u >= t1 * t2 / (1 - r1 * r2):
            return 0.001

        tt = t1 * t2

        if r1 == 0 or r2 == 0:
            ratio = tt / t_u
        else:
            ratio = (tt + np.sqrt(tt**2 + 4 * t_u**2 * r1 * r2)) / (2 * t_u)

        return mu * np.log(ratio)

    def measured_rt(self):
        r"""Calculate measured reflection and transmission.

        The total reflection and transmission of the sample are found first.  Then any lost
        light and any unscattered light that is not collected are removed.  What happens
        next depends on the number of integrating spheres:

        - With no spheres, or with one sphere and the comparison (dual-beam) method, no
          sphere correction is needed.  (A port wall still changes the light from the
          reflectance standard.)
        - With one sphere, `Sphere.MR()` and `Sphere.MT()` include the light that bounces
          in the sphere.
        - With two spheres, `DoubleSphere.measured_rt()` also includes the light
          that passes back and forth through the sample.

        The measured reflection is relative to the reflectance standard

        .. math:: M_R = r_{std} \frac{R_{sample}-R_{open}}{R_{std}-R_{open}}

        where each :math:`R` is the power on the detector with the sample, nothing, or the
        standard in the sample port.  The measured transmission is relative to an empty port

        .. math:: M_T = \frac{T_{sample}}{T_{open}}

        so that a sample port with nothing in it has :math:`M_T=1`.

        Returns:
            [float, float]: measured reflection and transmission
        """
        ur1, ut1, uru, utu = self.sample.rt()
        return self.measured_rt_from_raw(ur1, ut1, uru, utu, include_lost=True)


def afun(x, *args):
    """Vary the albedo."""
    exp = args[0]
    exp.sample.a = x
    m_r, m_t = exp.measured_rt()

    result = exp.measurement_distance(m_r, m_t)
    exp._debug_iteration_row(m_r, m_t, result)  # pylint: disable=protected-access
    if exp.debug_level & DEBUG_EVERY_CALC:
        print(f"calc find_a: a={x:.7f} mr={m_r:.7f} mt={m_t:.7f} delta={result:.7g}", file=sys.stderr)
    return result


def bfun(x, *args):
    """Vary the optical thickness."""
    exp = args[0]
    exp.sample.b = x
    m_r, m_t = exp.measured_rt()

    result = exp.measurement_distance(m_r, m_t)
    exp._debug_iteration_row(m_r, m_t, result)  # pylint: disable=protected-access
    if exp.debug_level & DEBUG_EVERY_CALC:
        print(f"calc find_b: b={x:.7f} mr={m_r:.7f} mt={m_t:.7f} delta={result:.7g}", file=sys.stderr)
    return result


def gfun(x, *args):
    """Vary the anisotropy."""
    exp = args[0]
    exp.sample.g = x
    exp._hold_musp(x)  # pylint: disable=protected-access
    m_r, m_t = exp.measured_rt()

    result = exp.measurement_distance(m_r, m_t)
    exp._debug_iteration_row(m_r, m_t, result)  # pylint: disable=protected-access
    if exp.debug_level & DEBUG_EVERY_CALC:
        print(f"calc find_g: g={x:.7f} mr={m_r:.7f} mt={m_t:.7f} delta={result:.7g}", file=sys.stderr)
    return result


def abfun(x, *args):
    """Vary the albedo and the optical thickness."""
    exp = args[0]
    exp.sample.a = x[0]
    exp.sample.b = x[1]
    m_r, m_t = exp.measured_rt()
    delta = exp.measurement_distance(m_r, m_t)
    exp._debug_iteration_row(m_r, m_t, delta)  # pylint: disable=protected-access
    if exp.debug_level & DEBUG_EVERY_CALC:
        print(
            f"calc find_ab: a={exp.sample.a:.7f} b={exp.sample.b:.7f} " f"mr={m_r:.7f} mt={m_t:.7f} delta={delta:.7g}",
            file=sys.stderr,
        )
    return delta


def bgfun(x, *args):
    """Vary the optical thickness and the anisotropy."""
    exp = args[0]
    exp.sample.b = x[0]
    exp.sample.g = x[1]
    m_r, m_t = exp.measured_rt()
    delta = exp.measurement_distance(m_r, m_t)
    exp._debug_iteration_row(m_r, m_t, delta)  # pylint: disable=protected-access
    if exp.debug_level & DEBUG_EVERY_CALC:
        print(
            f"calc find_bg: b={exp.sample.b:.7f} g={exp.sample.g:.7f} " f"mr={m_r:.7f} mt={m_t:.7f} delta={delta:.7g}",
            file=sys.stderr,
        )
    return delta


def agfun(x, *args):
    """Vary the albedo and the anisotropy."""
    exp = args[0]
    exp.sample.a = x[0]
    exp.sample.g = x[1]
    m_r, m_t = exp.measured_rt()
    delta = exp.measurement_distance(m_r, m_t)
    exp._debug_iteration_row(m_r, m_t, delta)  # pylint: disable=protected-access
    if exp.debug_level & DEBUG_EVERY_CALC:
        print(
            f"calc find_ag: a={exp.sample.a:.7f} g={exp.sample.g:.7f} " f"mr={m_r:.7f} mt={m_t:.7f} delta={delta:.7g}",
            file=sys.stderr,
        )
    return delta


def bafun(x, *args):
    """Vary the absorption optical depth with the scattering optical depth fixed."""
    exp = args[0]
    ba = float(np.atleast_1d(x)[0])
    exp._set_sample_from_ba_bs(ba, exp.default_bs)  # pylint: disable=protected-access
    m_r, m_t = exp.measured_rt()
    delta = exp.measurement_distance(m_r, m_t)
    exp._debug_iteration_row(m_r, m_t, delta)  # pylint: disable=protected-access
    if exp.debug_level & DEBUG_EVERY_CALC:
        print(
            f"calc find_ba: ba={ba:.7f} a={exp.sample.a:.7f} b={exp.sample.b:.7f} "
            f"mr={m_r:.7f} mt={m_t:.7f} delta={delta:.7g}",
            file=sys.stderr,
        )
    return delta


def bsfun(x, *args):
    """Vary the scattering optical depth with the absorption optical depth fixed."""
    exp = args[0]
    bs = float(np.atleast_1d(x)[0])
    exp._set_sample_from_ba_bs(exp.default_ba, bs)  # pylint: disable=protected-access
    m_r, m_t = exp.measured_rt()
    delta = exp.measurement_distance(m_r, m_t)
    exp._debug_iteration_row(m_r, m_t, delta)  # pylint: disable=protected-access
    if exp.debug_level & DEBUG_EVERY_CALC:
        print(
            f"calc find_bs: bs={bs:.7f} a={exp.sample.a:.7f} b={exp.sample.b:.7f} "
            f"mr={m_r:.7f} mt={m_t:.7f} delta={delta:.7g}",
            file=sys.stderr,
        )
    return delta


def bagfun(x, *args):
    """Vary the absorption optical depth and the anisotropy with the scattering fixed."""
    exp = args[0]
    ba = float(np.atleast_1d(x)[0])
    g = float(np.atleast_1d(x)[1])
    exp._set_sample_from_ba_bs(ba, exp._scattering_depth(g))  # pylint: disable=protected-access
    exp.sample.g = g
    m_r, m_t = exp.measured_rt()
    delta = exp.measurement_distance(m_r, m_t)
    exp._debug_iteration_row(m_r, m_t, delta)  # pylint: disable=protected-access
    if exp.debug_level & DEBUG_EVERY_CALC:
        print(
            f"calc find_bag: ba={ba:.7f} g={g:.7f} a={exp.sample.a:.7f} b={exp.sample.b:.7f} "
            f"mr={m_r:.7f} mt={m_t:.7f} delta={delta:.7g}",
            file=sys.stderr,
        )
    return delta


def bsgfun(x, *args):
    """Vary the scattering optical depth and the anisotropy with the absorption fixed."""
    exp = args[0]
    bs = float(np.atleast_1d(x)[0])
    g = float(np.atleast_1d(x)[1])
    exp._set_sample_from_ba_bs(exp.default_ba, bs)  # pylint: disable=protected-access
    exp.sample.g = g
    m_r, m_t = exp.measured_rt()
    delta = exp.measurement_distance(m_r, m_t)
    exp._debug_iteration_row(m_r, m_t, delta)  # pylint: disable=protected-access
    if exp.debug_level & DEBUG_EVERY_CALC:
        print(
            f"calc find_bsg: bs={bs:.7f} g={g:.7f} a={exp.sample.a:.7f} b={exp.sample.b:.7f} "
            f"mr={m_r:.7f} mt={m_t:.7f} delta={delta:.7g}",
            file=sys.stderr,
        )
    return delta
