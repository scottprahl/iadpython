"""
Choose which optical properties to look for.

A sample has three unknowns: `a`, `b`, and `g`.  Every measurement and every
constraint removes one of them.  There are many combinations, but what matters is
only which of the unknowns are already fixed.

This matches `determine_search()` in `iad_pub.w`.  The file `docs/search_cases.md`
in the `iad` repository has a table with every case.
"""

import numpy as np

MAX_ABS_G = 0.999999

CONSTRAINT_NAMES = ("a", "b", "g", "ba", "bs", "bsp")


def same(x, y):
    """Return True when two values agree within one percent.

    Constraints are typed by people and are rounded.
    """
    if x == y:
        return True
    if np.isinf(x) or np.isinf(y):
        return False
    return abs(x - y) <= 0.01 * max(abs(x), abs(y)) + 1e-9


def _limit(x, lo, hi):
    """Force a value to be within a range."""
    return min(max(x, lo), hi)


def combine_constraints(constraints):
    """Work out everything that follows from the constraints.

    Two values are used to find `a` and `b`, and all the others are then checks.
    The absorption and scattering coefficients say nothing about an infinitely thick
    sample.

    Args:
        constraints: dictionary with values for "a", "b", "g", "ba" (mu_a * d),
            "bs" (mu_s * d), and "bsp" (mu_s' * d).  Unknown values are None.

    Returns:
        a dictionary with more known values, and True if nothing is contradictory
    """
    a, b, g, ba, bs, bsp = (constraints[name] for name in CONSTRAINT_NAMES)
    ok = True

    if b is not None and np.isinf(b):
        return dict(constraints), True

    if bsp is not None and g is not None and bs is None:
        bs = bsp / max(1 - g, 1 - MAX_ABS_G)

    if ba is not None and bs is not None:
        if b is None:
            b = ba + bs
        if a is None:
            a = bs / (ba + bs) if ba + bs > 0 else 0.0
    elif a is not None and ba is not None and b is None:
        if a < 1:
            b = ba / (1 - a)
        else:
            ok = ba == 0
    elif a is not None and bs is not None and b is None:
        if a > 0:
            b = bs / a
        else:
            ok = bs == 0
    elif b is not None and ba is not None and a is None:
        ok = ba <= b or same(ba, b)
        a = _limit(1 - ba / b, 0, 1) if b > 0 else 0.0
    elif b is not None and bs is not None and a is None:
        ok = bs <= b or same(bs, b)
        a = _limit(bs / b, 0, 1) if b > 0 else 0.0

    if a is not None and b is not None:
        ok = ok and (ba is None or same(ba, (1 - a) * b))
        ok = ok and (bs is None or same(bs, a * b))
        ba = (1 - a) * b
        bs = a * b

    if bsp is not None and b is not None and bs is None:
        ok = ok and bsp <= 2.02 * b  # even when g=-1

    if bsp is not None and bs is not None:
        if g is not None:
            ok = ok and same(bsp, bs * (1 - g))
        elif bs > 0:
            g = 1 - bsp / bs
            ok = ok and g >= -1.01
            g = _limit(g, -MAX_ABS_G, MAX_ABS_G)
        else:
            ok = ok and bsp == 0

    return dict(zip(CONSTRAINT_NAMES, (a, b, g, ba, bs, bsp))), bool(ok)


def _assume_isotropic(known):
    """Assume that g is zero, and then mu_s and mu_s' are the same."""
    return combine_constraints({**known, "g": 0.0})[0]


def choose(constraints, has_r, has_t, has_u, opaque, r_is_specular, t_is_unscattered, b_measured):
    """Choose the search, and make assumptions when too little is known.

    A reflectance that is only specular says nothing about scattering, nor does a
    transmittance that contains only unscattered light.  Such a measurement still has to be
    matched, but is not counted when deciding how many unknowns can be found.

    Args:
        constraints: dictionary returned by `combine_constraints()` that includes `b` if it
            was found from a measurement
        has_r: True if `M_R` was measured
        has_t: True if `M_T` was measured
        has_u: True if `M_U` was measured
        opaque: True if `M_T` was measured and is zero
        r_is_specular: True if `M_R` has no scattered light
        t_is_unscattered: True if `M_T` has no scattered light
        b_measured: True if a measurement was used to find `b`

    Returns:
        name of the search or None if too little is known, a dictionary with everything
        that is known or assumed, and the number of values that are not needed
    """
    known = dict(constraints)

    measurements = 0
    if has_r and not (r_is_specular and (has_t or has_u)):
        measurements += 1
    if has_t and not opaque and not (t_is_unscattered and (has_r or has_u)):
        measurements += 1

    # nothing is known about the albedo and there is only specular reflection
    no_scattering = (
        has_r
        and r_is_specular
        and ((has_t and not opaque) or has_u)
        and all(known[name] is None for name in ("a", "ba", "bs", "bsp"))
        and (known["b"] is None or has_u or measurements == 0)
    )
    if no_scattering:
        known["a"] = 0.0
        if measurements == 0 and has_t and known["b"] is None:
            measurements = 1

    # mu_s depends on g when only mu_s' is known
    only_musp = (
        known["bsp"] is not None
        and known["g"] is None
        and known["bs"] is None
        and not (known["b"] is not None and np.isinf(known["b"]))
    )

    if known["g"] is None and known["a"] == 0:
        known = _assume_isotropic(known)

    if known["a"] is not None and known["b"] is not None:
        unknowns = 0
    elif any(known[name] is not None for name in ("a", "b", "ba", "bs")):
        unknowns = 0 if only_musp else 1
    else:
        unknowns = 1 if only_musp else 2

    if known["g"] is None:
        if unknowns + 1 > measurements:
            known = _assume_isotropic(known)
        else:
            unknowns += 1

    if unknowns > measurements:
        if measurements == 0 or not has_r or unknowns != 2:
            return None, known, 0
        known["b"] = np.inf
        unknowns = 1

    if not (has_r or has_t or has_u):
        return None, known, 0

    extra = has_r + has_t + has_u - unknowns - b_measured - no_scattering

    is_known = {name: value is not None for name, value in known.items()}
    if is_known["a"] and is_known["b"]:
        search = "find_nothing" if is_known["g"] else "find_g"
    elif only_musp and not is_known["g"]:
        search = "find_g" if unknowns == 1 else "find_bag"
    elif is_known["b"]:
        search = "find_a" if is_known["g"] else "find_ag"
    elif is_known["a"]:
        search = "find_b" if is_known["g"] else "find_bg"
    elif is_known["ba"]:
        search = "find_bs" if is_known["g"] else "find_bsg"
    elif is_known["bs"]:
        search = "find_ba" if is_known["g"] else "find_bag"
    else:
        search = "find_ab"
    return search, known, int(extra)
