"""Module for generating the starting layer for adding-doubling.

Two types of starting methods are possible: IGI and Diamond.

Example::

    >>> import iadpython as iad
    >>> s = iad.Sample(a=0.9, b=10, g=0.9, n=1.5)
    >>> r, t = iad.thinnest_layer(s)
    >>> print(r)
    >>> print(t)
"""

import numpy as np
import scipy.linalg
import iadpython as iad

__all__ = (
    "zero_layer",
    "starting_thickness",
    "igi",
    "diamond",
    "thinnest_layer",
    "boundary_layer",
    "boundary_matrices",
    "unscattered_rt",
)


def zero_layer(sample):
    """Create R and T matrices for a layer with zero thickness.

    The quadrature normalization is included so R+T=1.
    """
    if sample.twonuw is None:
        sample.update_quadrature()
    t = np.diagflat(1 / sample.twonuw)
    r = np.zeros_like(t)
    return r, t


def starting_thickness(sample):
    """Find the best starting thickness to start the doubling process.

    The criterion is based on an assessment of (1) the round-off error,
    (2) the angular initialization error, and (3) the thickness
    initialization error.  Wiscombe concluded that an optimal
    starting thickness depends on the smallest quadrature angle, and
    recommends that when either the infinitesimal generator or diamond
    initialization method is used, the initial thickness is optimal
    when type 2 and 3 errors are comparable, or when d ≈ µ.

    Note that round-off is important when the starting thickness is less than
    1e-4 for diamond initialization and less than 1e-8 for infinitesimal
    generator initialization, assuming about 14 significant digits of accuracy.

    Since the final thickness is determined by repeated doubling, the
    starting thickness is found by dividing by 2 until the starting thickness is
    less than the smallest quadrature angle.  Also, we make checks for a layer with
    zero thickness and one that is infinitely thick.
    """
    if sample.nu is None:
        sample.update_quadrature()

    if sample.b <= 0:
        return 0.0

    if sample.b == np.inf:
        return sample.nu[0] / 2.0

    dd = sample.b_delta_M()
    while dd > sample.nu[0]:
        dd /= 2

    return dd


def igi(sample):
    r"""Infinitesimal Generator Initialization.

    This generates the starting matrix with the infinitesimal generator method.
    The accuracy is O(d) and assumes that the average irradiance upwards is
    equal to that traveling downwards at the top, and the average radiance upwards
    equals that moving upwards from the bottom.

    Ultimately, the formulas for the reflection and transmission matrices are

    .. math:: R_{ij} = a d/(4\nu_i\nu_j) hpm_{ij}

    and

    .. math:: T_{ij} = a d/(4\nu_i\nu_j) hpp_{ij} + \delta_{ij}(1-d/\nu_i)/(2\nu_i w_i)
    """
    if sample.nu is None:
        sample.update_quadrature()

    if sample.b_thinnest is None:
        sample.b_thinnest = starting_thickness(sample)

    n = sample.quad_pts
    d = sample.b_thinnest

    if sample.hp is None:
        sample.hp, sample.hm = iad.hg_legendre(sample)

    temp = sample.a_delta_M() * d / 4 / sample.nu
    R = temp * (sample.hm / sample.nu).T
    T = temp * (sample.hp / sample.nu).T
    T += (1 - d / sample.nu) / sample.twonuw * np.identity(n)

    return R, T


def diamond(sample):
    """Diamond initialization.

    The diamond method uses the same `r_hat` and `t_hat` as the infinitesimal
    generator method.  Division by `2*nu_j*w_j` is not needed until the
    final values for `R` and `T` are formed.
    """
    if sample.nu is None:
        sample.update_quadrature()

    if sample.b_thinnest is None:
        sample.b_thinnest = starting_thickness(sample)

    n = sample.quad_pts
    d = sample.b_thinnest
    II = np.identity(n)

    if sample.hp is None:
        sample.hp, sample.hm = iad.hg_legendre(sample)

    w = sample.twonuw / sample.nu / 2
    temp = sample.a_delta_M() * d * w / 4
    r_hat = temp * (sample.hm / sample.nu).T
    t_hat = d / (2 * sample.nu) * II - temp * (sample.hp / sample.nu).T

    C = np.linalg.solve((II + t_hat).T, r_hat.T)
    G = 0.5 * (II + t_hat - C.T @ r_hat).T
    lu, piv = scipy.linalg.lu_factor(G)

    D = 1 / sample.twonuw * (C * sample.twonuw).T
    R = scipy.linalg.lu_solve((lu, piv), D).T / sample.twonuw
    T = scipy.linalg.lu_solve((lu, piv), II).T / sample.twonuw
    T -= II.T / sample.twonuw
    return R, T


def thinnest_layer(sample):
    """Reflection and transmission matrices for a thin layer.

    The optimal method for calculating a thin layer depends on the
    thinness of the layer and the quadrature angles.  This chooses
    the best method using Wiscombe's criteria.
    """
    if sample.b <= 0:
        return zero_layer(sample)

    sample.b_thinnest = starting_thickness(sample)

    if sample.b_thinnest < 1e-4 or sample.b_thinnest < 0.09 * sample.nu[0]:
        return igi(sample)

    return diamond(sample)


def _boundary(sample, n_i, n_g, n_t, b):
    """Find matrix for R and T for air/glass/slab interface.

    The resulting matrix is a diagonal matrix that is represented as an
    array.

    The reflection matrix is the same entering or exiting the slab. The
    transmission matrices should differ by a factor of
    (n_slab/n_outside)**4, due to the n**2 law of radiance, but there is some
    inconsistency in the program, and if I use this principle then regular
    calculations for R and T don't work and the fluence calculations still
    don't work.  So I punted and took all that code out.
    """
    if n_i == 1.0:
        nu = iad.cos_snell(n_t, sample.nu, n_i)
    else:
        nu = sample.nu

    r, t = iad.absorbing_glass_RT(n_i, n_g, n_t, nu, b)
    r *= sample.twonuw
    return r, t


def boundary_layer(s, top=True):
    """Create reflection and transmission arrays for a boundary.

    If `top` is True, then the arrays returned are for the top surface and the
    labels are as expected, i.e., `T01` is the transmission for light passing
    from the air to the slab.  Otherwise, the calculations are made for the bottom
    surface, where light moving downward passes from the slab to the air.  Then
    `T01` is `T23` and `T10` is `T32`, where 0 is the air/top-slide surface, 1 is
    the top-slide/slab surface, 2 is the slab/bottom-slide surface, and 3 is the
    bottom-slide/air surface.

    Args:
        s: slab
        top: True if this is the top slide

    Returns:
        R01: reflection array for light moving downward
        R10: reflection array for light moving upward
        T01: transmission array for light moving downward
        T10: transmission array for light moving upward
    """
    if s.nu is None:
        s.update_quadrature()

    if top:
        R01, T01 = _boundary(s, 1.0, s.n_above, s.n, s.b_above)
        R10, T10 = _boundary(s, s.n, s.n_above, 1.0, s.b_above)
    else:
        R10, T10 = _boundary(s, 1.0, s.n_below, s.n, s.b_below)
        R01, T01 = _boundary(s, s.n, s.n_below, 1.0, s.b_below)
    return R01, R10, T01, T10


def boundary_matrices(s, top=True):
    """Create reflection and transmission matrices for a boundary.

    These can be treated like any other layer in the adding-doubling
    formalism.

    Args:
        s: slab
        top: True if this is the top boundary

    Returns:
        R01: reflection matrix for light moving downward
        R10: reflection matrix for light moving upward
        T01: transmission matrix for light moving downward
        T10: transmission matrix for light moving upward
    """
    R01, R10, T01, T10 = boundary_layer(s, top=top)
    rr01 = np.diagflat(R01 / s.twonuw**2)
    rr10 = np.diagflat(R10 / s.twonuw**2)
    tt01 = np.diagflat(T01 / s.twonuw)
    tt10 = np.diagflat(T10 / s.twonuw)

    return rr01, rr10, tt01, tt10


def unscattered_rt(s):
    """Unscattered reflection and transmission matrices for a slide-slab-slide sandwich.

    The matrices are diagonal because unscattered light does not change direction.
    There is one element for each quadrature angle in the slab, and each is divided
    by 2*nu*w.

    Args:
        s: slab

    Returns:
        R01: reflection matrix for light from above
        R10: reflection matrix for light from below
        T01: transmission matrix for light from above
        T10: transmission matrix for light from below
    """
    r01, t01 = iad.specular_rt(s.n_above, s.n, s.n_below, s.b, s.nu, s.b_above, s.b_below)
    r10, t10 = iad.specular_rt(s.n_below, s.n, s.n_above, s.b, s.nu, s.b_below, s.b_above)

    rr01 = np.diagflat(r01) / s.twonuw
    rr10 = np.diagflat(r10) / s.twonuw
    tt01 = np.diagflat(t01) / s.twonuw
    tt10 = np.diagflat(t10) / s.twonuw

    return rr01, rr10, tt01, tt10


def unscattered(s):
    """Unscattered reflection and transmission for a slide-slab-slide sandwich.

    This finds the total unscattered reflection and transmission for light incident
    from the air at an angle whose cosine is `s.nu_0` ('ur1' and 'ut1'), together
    with their companions 'uru' and 'utu' for diffuse irradiance.

    The diffuse unscattered quantities are calculated using the quadrature
    angles previously set up.  Consequently, these estimates are not exact.  In
    fact, if there are four quadrature points, then only two will actually be used
    to figure out the diffuse reflection and transmission (assuming mismatched
    boundaries).

    This algorithm is pretty simple.  Since the quadrature angles are all
    chosen assuming points inside the medium, I must calculate the
    corresponding angle for light entering from the outside.  If the
    cosine of this angle is greater than zero, then the angle does not
    correspond to a direction in which light is totally internally
    reflected.  For this ray, I find the unscattered light that would be reflected
    or transmitted from the slab.  I multiply this by the quadrature angle
    and weight 'twonuw[i]' to get the total diffuse reflectance and
    transmittance.

    Oh, yes.  The mysterious multiplication by a factor of 'n_slab*n_slab'
    is required to account for the n**2 law of radiance.

    Args:
        s: slab

    Returns:
        ur1, ut1, uru, utu: unscattered reflection and transmission
    """
    if s.nu is None:
        s.update_quadrature()

    uru = 0
    utu = 0

    for nu, weight in zip(s.nu, s.twonuw):
        if iad.cos_snell(s.n, nu, 1.0) > 0:  # otherwise this light never gets out
            r, t = iad.specular_rt(s.n_above, s.n, s.n_below, s.b, nu, s.b_above, s.b_below)
            uru += weight * r
            utu += weight * t

    nu_inside = iad.cos_snell(1.0, s.nu_0, s.n)
    ur1, ut1 = iad.specular_rt(s.n_above, s.n, s.n_below, s.b, nu_inside, s.b_above, s.b_below)

    uru *= s.n**2
    utu *= s.n**2
    return ur1, ut1, uru, utu
