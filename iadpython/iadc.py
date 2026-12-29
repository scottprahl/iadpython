"""
Module for direct and inverse adding-doubling calculations.

Example:
        >>> import iadpython as iad

        >>> a = 0.9
        >>> b = 10
        >>> g = 0.9
        >>> n_top = 1.5
        >>> n_bot = 1.5
        >>> ur1, ut1, uru, utu = iad.rt(n_top, n_bot, a, b, g)
        >>> print("total reflected   light for normal incidence %.5f" % UR1)
        >>> print("total transmitted light for normal incidence %.5f" % UT1)
        >>> print("total reflected   light for diffuse incidence %.5f" % URU)
        >>> print("total transmitted light for diffuse incidence %.5f" % UTU)
"""

import os
import ctypes
import ctypes.util
import warnings
import numpy as np

from iadpython.iad import SEARCH_CODE_TO_NAME
from iadpython.mc_lost import WallEffect, compiled_package, iad_repository

__all__ = (
    "basic_rt",
    "basic_rt_unscattered",
    "basic_rt_cone",
    "basic_rt_oblique",
    "basic_rt_inverse",
    "rt",
    "rt_unscattered",
    "rt_cone",
    "rt_oblique",
    "rt_inverse",
    "invert_rt",
)

_UNKNOWN = 0
_COMPARISON = 1
_SUBSTITUTION = 2
_MC_NONE = 0
_MC_USE_EXISTING = 1
_UNINITIALIZED = -99
_HENYEY_GREENSTEIN = 1
_REFLECTION_SPHERE = 1
_TRANSMISSION_SPHERE = 0
_TOO_MANY_ITERATIONS = 1
_SEARCH_STALLED = 40
_LOST_LIGHT_FAILED = 41
_LOST_LIGHT_OUT_OF_REACH = 47
_CONSTRAINTS_DISAGREE = 48
_NOT_ENOUGH_KNOWN = 49
_QUADRATURE_POINTS = 16  # must be a multiple of 4


def _libiad_candidates():
    """Yield candidate shared-library paths in preference order."""
    override = os.environ.get("IADPYTHON_LIBIAD")
    if override:
        yield override

    repo = iad_repository()
    for directory in (repo, repo / "src"):
        for name in ("libiad.dylib", "libiad.so", "libiad.dll"):
            if (directory / name).exists():
                yield str(directory / name)

    package = compiled_package()
    if package is not None and package.libiad():
        yield package.libiad()

    for name in ("iad", "libiad"):
        found = ctypes.util.find_library(name)
        if found:
            yield found


def _load_libiad():
    """Return the path to libiad and the loaded library."""
    path = next(iter(_libiad_candidates()), None)
    if path is None:
        raise ImportError(
            "Unable to find the libiad library (libiad.dylib, libiad.so, or libiad.dll).  "
            "Get https://github.com/scottprahl/iad and run 'make lib' in it.  Put it next to the "
            "iadpython repository, set IAD_REPO to its location, or set IADPYTHON_LIBIAD to the library."
        )
    try:
        library = ctypes.CDLL(path)
    except OSError as error:
        raise ImportError(f"Unable to load the libiad library {path}: {error}") from error

    try:
        version = ctypes.c_char_p.in_dll(library, "VersionShort").value.decode()
    except ValueError:
        version = "3 or earlier"
    if version.split("-")[0] != "4":
        raise ImportError(f"iadpython needs libiad version 4, but {path} is version {version}")
    return path, library


libiad_path, libiad = _load_libiad()


class ADSlabType(ctypes.Structure):
    """ctypes mirror of the C `struct AD_slab_type`."""

    _fields_ = (
        ("a", ctypes.c_double),
        ("b", ctypes.c_double),
        ("g", ctypes.c_double),
        ("phase_function", ctypes.c_int),
        ("n_slab", ctypes.c_double),
        ("n_top_slide", ctypes.c_double),
        ("n_bottom_slide", ctypes.c_double),
        ("b_top_slide", ctypes.c_double),
        ("b_bottom_slide", ctypes.c_double),
        ("cos_angle", ctypes.c_double),
    )


class ADMethodType(ctypes.Structure):
    """ctypes mirror of the C `struct AD_method_type`."""

    _fields_ = (
        ("quad_pts", ctypes.c_int),
        ("a_calc", ctypes.c_double),
        ("b_calc", ctypes.c_double),
        ("g_calc", ctypes.c_double),
        ("b_thinnest", ctypes.c_double),
    )


class LostType(ctypes.Structure):
    """ctypes mirror of the C `struct lost_type`."""

    _fields_ = (
        ("direct", ctypes.c_double),
        ("diffuse", ctypes.c_double),
    )


class PortWallType(ctypes.Structure):
    """ctypes mirror of the C `struct port_wall_type`."""

    _fields_ = (
        ("length", ctypes.c_double),
        ("reflectance", ctypes.c_double),
    )


class WallEffectType(ctypes.Structure):
    """ctypes mirror of the C `struct wall_effect_type`."""

    _fields_ = (
        ("known", ctypes.c_int),
        ("standard_direct", ctypes.c_double),
        ("standard_diffuse", ctypes.c_double),
        ("empty_r", ctypes.c_double),
        ("empty_t", ctypes.c_double),
        ("joined_r", ctypes.c_double),
        ("joined_t", ctypes.c_double),
        ("joined_through", ctypes.c_double),
    )


class MeasureType(ctypes.Structure):
    """ctypes mirror of the C `struct measure_type`."""

    _fields_ = (
        ("slab_index", ctypes.c_double),
        ("slab_thickness", ctypes.c_double),
        ("slab_top_slide_index", ctypes.c_double),
        ("slab_top_slide_b", ctypes.c_double),
        ("slab_top_slide_thickness", ctypes.c_double),
        ("slab_bottom_slide_index", ctypes.c_double),
        ("slab_bottom_slide_b", ctypes.c_double),
        ("slab_bottom_slide_thickness", ctypes.c_double),
        ("slab_cos_angle", ctypes.c_double),
        ("num_spheres", ctypes.c_int),
        ("num_measures", ctypes.c_int),
        ("method", ctypes.c_int),
        ("flip_sample", ctypes.c_int),
        ("baffle_r", ctypes.c_int),
        ("baffle_t", ctypes.c_int),
        ("d_beam", ctypes.c_double),
        ("fraction_of_ru_in_mr", ctypes.c_double),
        ("fraction_of_tu_in_mt", ctypes.c_double),
        ("m_r", ctypes.c_double),
        ("m_t", ctypes.c_double),
        ("m_u", ctypes.c_double),
        ("lambda_", ctypes.c_double),
        ("as_r", ctypes.c_double),
        ("ad_r", ctypes.c_double),
        ("at_r", ctypes.c_double),
        ("aw_r", ctypes.c_double),
        ("rd_r", ctypes.c_double),
        ("rw_r", ctypes.c_double),
        ("rstd_r", ctypes.c_double),
        ("f_r", ctypes.c_double),
        ("as_t", ctypes.c_double),
        ("ad_t", ctypes.c_double),
        ("at_t", ctypes.c_double),
        ("aw_t", ctypes.c_double),
        ("rd_t", ctypes.c_double),
        ("rw_t", ctypes.c_double),
        ("rstd_t", ctypes.c_double),
        ("lost_r", LostType),
        ("lost_t", LostType),
        ("utu_lost", ctypes.c_double),
        ("d_sphere_r", ctypes.c_double),
        ("d_sphere_t", ctypes.c_double),
        ("given", ctypes.c_int),
        ("wall_r", PortWallType),
        ("wall_t", PortWallType),
        ("effect", WallEffectType),
    )


class InvertType(ctypes.Structure):
    """ctypes mirror of the C `struct invert_type`."""

    _fields_ = (
        ("a", ctypes.c_double),
        ("b", ctypes.c_double),
        ("g", ctypes.c_double),
        ("found", ctypes.c_int),
        ("search", ctypes.c_int),
        ("metric", ctypes.c_int),
        ("tolerance", ctypes.c_double),
        ("MC_tolerance", ctypes.c_double),
        ("final_distance", ctypes.c_double),
        ("error", ctypes.c_int),
        ("slab", ADSlabType),
        ("method", ADMethodType),
        ("AD_iterations", ctypes.c_int),
        ("MC_iterations", ctypes.c_int),
        ("default_a", ctypes.c_double),
        ("default_b", ctypes.c_double),
        ("default_g", ctypes.c_double),
        ("default_ba", ctypes.c_double),
        ("default_bs", ctypes.c_double),
        ("default_mua", ctypes.c_double),
        ("default_mus", ctypes.c_double),
        ("mc_simplex_a_step", ctypes.c_double),
        ("mc_simplex_b_step", ctypes.c_double),
        ("mc_simplex_g_step", ctypes.c_double),
        ("default_bsp", ctypes.c_double),
        ("default_musp", ctypes.c_double),
        ("auto_search", ctypes.c_int),
        ("extra", ctypes.c_int),
    )


def _check_structures(library, path):
    """Raise ImportError unless libiad is new enough and has structures of the same size as those above.

    A library with different structures would give wrong answers instead of an error.  An older one
    can have the same structures, but it does not have the function that corrects for lost light.
    """
    expected = [ctypes.sizeof(x) for x in (ADSlabType, ADMethodType, MeasureType, InvertType)]
    try:
        found = list((ctypes.c_int * 4).in_dll(library, "Struct_Sizes"))
    except ValueError:
        found = None
    if found != expected or not hasattr(library, "Correct_For_Lost_Light"):
        raise ImportError(
            f"The library {path} does not match this version of iadpython.  Update "
            "https://github.com/scottprahl/iad, run 'make lib' in it, and remove old copies of libiad."
        )


_check_structures(libiad, libiad_path)


libiad.ez_RT.argtypes = (
    ctypes.c_int,  # n quadrature points
    ctypes.c_double,  # slab index of refraction
    ctypes.c_double,  # top slide index of refraction
    ctypes.c_double,  # bottom slide index of refraction
    ctypes.c_double,  # albedo mus/(mus+mua)
    ctypes.c_double,  # optical thickness d*(mua+mus)
    ctypes.c_double,  # scattering anisotropy g
    ctypes.POINTER(ctypes.c_double),  # UR1
    ctypes.POINTER(ctypes.c_double),  # UT1
    ctypes.POINTER(ctypes.c_double),  # URU
    ctypes.POINTER(ctypes.c_double),  # UTU
)


def basic_rt(n, nslab, ntop, nbot, a, b, g):
    """
    Calculate the total reflection and transmission for a turbid slab.

    `n` is the number of quadrature angles (more angles give better accuracy but slow
    the calculation by `n**3`, `n` must be a multiple of 4, typically 16 is good for forward
    calculations and 4 is appropriate for inverse calculations).

    The semi-infinite slab may be bounded by glass slides.
    The top glass slides have an index of refraction `ntop` and the bottom slide has
    an index `nbot`.  If there are no glass slides, set `ntop` and `nbottom` to 1.

    All input parameters must be scalars.

    Args:
        n: number of points in quadrature (multiple of 4)
        nslab: index of refraction of the slab
        ntop: index of refraction of the top slide
        nbot: index of refraction of the bottom slide
        a: single scattering albedo of the slab
        b: optical thickness of the slab
        g: anisotropy of single scattering
    Returns:
        - `UR1` is the total reflection for normally incident collimated light.
        - `UT1` is the total transmission for normally incident collimated light.
        - `URU` is the total reflection for diffuse incident light.
        - `UTU` is the total transmission for diffuse incident light.
    """
    ur1 = ctypes.c_double()
    ut1 = ctypes.c_double()
    uru = ctypes.c_double()
    utu = ctypes.c_double()
    libiad.ez_RT(n, nslab, ntop, nbot, a, b, g, ur1, ut1, uru, utu)
    return ur1.value, ut1.value, uru.value, utu.value


libiad.ez_RT_unscattered.argtypes = (
    ctypes.c_int,  # n quadrature points
    ctypes.c_double,  # slab index of refraction
    ctypes.c_double,  # top slide index of refraction
    ctypes.c_double,  # bottom slide index of refraction
    ctypes.c_double,  # albedo mus/(mus+mua)
    ctypes.c_double,  # optical thickness d*(mua+mus)
    ctypes.c_double,  # scattering anisotropy g
    ctypes.POINTER(ctypes.c_double),  # UR1
    ctypes.POINTER(ctypes.c_double),  # UT1
    ctypes.POINTER(ctypes.c_double),  # URU
    ctypes.POINTER(ctypes.c_double),  # UTU
)


def basic_rt_unscattered(n, nslab, ntop, nbot, a, b, g):
    """
    Calculate the unscattered reflection and transmission for a turbid slab.

    `n` is the number of quadrature angles (more angles give better accuracy but slow
    the calculation by `n**3`, `n` must be a multiple of 4, typically 16 is good for forward
    calculations and 4 is appropriate for inverse calculations).

    The semi-infinite slab may be bounded by glass slides.
    The top glass slides have an index of refraction `ntop` and the bottom slide has
    an index `nbot`.  If there are no glass slides, set `ntop` and `nbottom` to 1.

    All input parameters must be scalars.

    Args:
        n: number of points in quadrature (multiple of 4)
        nslab: index of refraction of the slab
        ntop: index of refraction of the top slide
        nbot: index of refraction of the bottom slide
        a: single scattering albedo of the slab
        b: optical thickness of the slab
        g: anisotropy of single scattering
    Returns:
        - `UR1` is the total reflection for normally incident collimated light.
        - `UT1` is the total transmission for normally incident collimated light.
        - `URU` is the total reflection for diffuse incident light.
        - `UTU` is the total transmission for diffuse incident light.
    """
    ur1 = ctypes.c_double()
    ut1 = ctypes.c_double()
    uru = ctypes.c_double()
    utu = ctypes.c_double()
    libiad.ez_RT_unscattered(n, nslab, ntop, nbot, a, b, g, ur1, ut1, uru, utu)
    return ur1.value, ut1.value, uru.value, utu.value


libiad.ez_RT_Cone.argtypes = (
    ctypes.c_int,  # n quadrature points
    ctypes.c_double,  # slab index of refraction
    ctypes.c_double,  # top slide index of refraction
    ctypes.c_double,  # bottom slide index of refraction
    ctypes.c_double,  # albedo mus/(mus+mua)
    ctypes.c_double,  # optical thickness d*(mua+mus)
    ctypes.c_double,  # scattering anisotropy g
    ctypes.c_double,  # cosine of cone angle
    ctypes.POINTER(ctypes.c_double),  # UR1
    ctypes.POINTER(ctypes.c_double),  # UT1
    ctypes.POINTER(ctypes.c_double),  # URU
    ctypes.POINTER(ctypes.c_double),  # UTU
)


def basic_rt_cone(n, nslab, ntop, nbot, a, b, g, cos_cone_angle):
    """
    Calculate reflection and transmission for a turbid slab exiting within a cone.

    This routine assumes normally incident or uniformly diffuse incident light
    and returns the total reflected or transmitted light that exits within a cone.
    The cosine of the cone angle is given by `cos_cone_angle`.

    `n` is the number of quadrature angles (more angles give better accuracy but slow
    the calculation by `n**3`, `n` must be a multiple of 4, typically 16 is good for forward
    calculations and 4 is appropriate for inverse calculations).

    The semi-infinite slab may be bounded by glass slides.
    The top glass slides have an index of refraction `ntop` and the bottom slide has
    an index `nbot`.  If there are no glass slides, set `ntop` and `nbottom` to 1.

    All input parameters must be scalars.

    Args:
        n: number of points in quadrature (multiple of 4)
        nslab: index of refraction of the slab
        ntop: index of refraction of the top slide
        nbot: index of refraction of the bottom slide
        a: single scattering albedo of the slab
        b: optical thickness of the slab
        g: anisotropy of single scattering
        cos_cone_angle: cosine of cone of exiting light
    Returns:
        - `UR1` is the reflection within cone for normally incident collimated light.
        - `UT1` is the transmission within cone for normally incident collimated light.
        - `URU` is the reflection within cone for diffuse incident light.
        - `UTU` is the transmission within cone for diffuse incident light.
    """
    ur1 = ctypes.c_double()
    ut1 = ctypes.c_double()
    uru = ctypes.c_double()
    utu = ctypes.c_double()
    libiad.ez_RT_Cone(n, nslab, ntop, nbot, a, b, g, cos_cone_angle, ur1, ut1, uru, utu)
    return ur1.value, ut1.value, uru.value, utu.value


libiad.ez_RT_Oblique.argtypes = (
    ctypes.c_int,  # n quadrature points
    ctypes.c_double,  # slab index of refraction
    ctypes.c_double,  # top slide index of refraction
    ctypes.c_double,  # bottom slide index of refraction
    ctypes.c_double,  # albedo mus/(mus+mua)
    ctypes.c_double,  # optical thickness d*(mua+mus)
    ctypes.c_double,  # scattering anisotropy g
    ctypes.c_double,  # cosine of oblique angle
    ctypes.POINTER(ctypes.c_double),  # UR1
    ctypes.POINTER(ctypes.c_double),  # UT1
    ctypes.POINTER(ctypes.c_double),  # URU
    ctypes.POINTER(ctypes.c_double),  # UTU
)


def basic_rt_oblique(n, nslab, ntop, nbot, a, b, g, cos_oblique):
    """
    Calculate reflection and transmission for light incident at a oblique angle.

    This returns the total R and T for light incident at an oblique angle or
    incident within a cone.  The cosine of the oblique angle (or the cone) is
    `cos_oblique`.

    n is the number of quadrature angles (more angles give better accuracy but slow
    the calculation by n**3, n must be a multiple of 4, typically 16 is good for forward
    calculations and 4 is appropriate for inverse calculations).

    The semi-infinite slab may be bounded by glass slides.
    The top glass slides have an index of refraction `ntop` and the bottom slide has
    an index `nbot`.  If there are no glass slides, set `ntop` and `nbottom` to 1.

    All input parameters must be scalars.

    Args:
        n: number of points in quadrature (multiple of 4)
        nslab: index of refraction of the slab
        ntop: index of refraction of the top slide
        nbot: index of refraction of the bottom slide
        a: single scattering albedo of the slab
        b: optical thickness of the slab
        g: anisotropy of single scattering
        cos_oblique: cosine of cone of incident light
    Returns:
        - `URx` is the total reflection for obliquely incident collimated light.
        - `UTx` is the total transmission for obliquely incident collimated light.
        - `URU` is the total reflection for diffuse light incident within a cone.
        - `UTU` is the total transmission for diffuse light incident within a cone.
    """
    ur1 = ctypes.c_double()
    ut1 = ctypes.c_double()
    uru = ctypes.c_double()
    utu = ctypes.c_double()
    libiad.ez_RT_Oblique(n, nslab, ntop, nbot, a, b, g, cos_oblique, ur1, ut1, uru, utu)
    return ur1.value, ut1.value, uru.value, utu.value


libiad.ez_Inverse_RT.argtypes = (
    ctypes.c_double,  # slab index of refraction
    ctypes.c_double,  # slide index of refraction
    ctypes.c_double,  # UR1
    ctypes.c_double,  # UT1
    ctypes.c_double,  # unscattered transmission
    ctypes.POINTER(ctypes.c_double),  # a
    ctypes.POINTER(ctypes.c_double),  # b
    ctypes.POINTER(ctypes.c_double),  # g
    ctypes.POINTER(ctypes.c_int),  # error
)


def basic_rt_inverse(nslab, nslide, ur1, ut1, tc):
    """
    Calculate optical properties given reflection and transmission values.

    Finds the optical properties `[a,b,g]` for a slab
    with total reflectance `ur1`, total transmission `ut1`, unscattered transmission `Tc`.
    The index of refraction of the slab is `nslab`, the index of refraction of the
    top and bottom slides is `nslide`.

    The semi-infinite slab may be bounded by glass slides.
    The top glass slides have an index of refraction `ntop` and the bottom slide has
    an index `nbot`.  If there are no glass slides, set `ntop` and `nbottom` to 1.

    All input parameters must be scalars.

    Args:
        nslab: index of refraction of the slab
        nslide: index of refraction of the slides
        ur1: is total reflection for normally incident collimated light.
        ut1: is total transmission for normally incident collimated light.
        tc: unscattered transmission through sample
    Returns:
        - `a` is the single scattering albedo of the slab
        - `b` is the optical thickness of the slab
        - `g` is the anisotropy of single scattering
        - `error` is 0, or the reason that no sample was found.  The other values mean nothing then.
    """
    a = ctypes.c_double()
    b = ctypes.c_double()
    g = ctypes.c_double()
    error = ctypes.c_int()
    libiad.ez_Inverse_RT(nslab, nslide, ur1, ut1, tc, a, b, g, error)
    return a.value, b.value, g.value, error.value


libiad.Initialize_Measure.argtypes = (ctypes.POINTER(MeasureType),)
libiad.Initialize_Measure.restype = None

libiad.Initialize_Result.argtypes = (MeasureType, ctypes.POINTER(InvertType), ctypes.c_int)
libiad.Initialize_Result.restype = None

libiad.Inverse_RT.argtypes = (MeasureType, ctypes.POINTER(InvertType))
libiad.Inverse_RT.restype = None

libiad.Correct_For_Lost_Light.argtypes = (
    ctypes.POINTER(MeasureType),
    ctypes.POINTER(InvertType),
    ctypes.c_long,
    ctypes.c_int,
    ctypes.c_void_p,  # a function that shows the progress, or None
)
libiad.Correct_For_Lost_Light.restype = ctypes.c_int

libiad.Set_Calc_State.argtypes = (MeasureType, InvertType)
libiad.Set_Calc_State.restype = None

libiad.Get_Calc_State.argtypes = (ctypes.POINTER(MeasureType), ctypes.POINTER(InvertType))
libiad.Get_Calc_State.restype = None

libiad.Calculate_MR_MT.argtypes = (
    MeasureType,
    InvertType,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
)
libiad.Calculate_MR_MT.restype = None

libiad.Calculate_Distance_With_Corrections.argtypes = (
    ctypes.c_double,
    ctypes.c_double,
    ctypes.c_double,
    ctypes.c_double,
    ctypes.c_double,
    ctypes.c_double,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
)
libiad.Calculate_Distance_With_Corrections.restype = None

libiad.MC_Lost.argtypes = (
    MeasureType,
    InvertType,
    ctypes.c_long,  # number of photons
    ctypes.POINTER(ctypes.c_double),  # UR1
    ctypes.POINTER(ctypes.c_double),  # UT1
    ctypes.POINTER(ctypes.c_double),  # URU
    ctypes.POINTER(ctypes.c_double),  # UTU
    ctypes.POINTER(LostType),  # lost when light hits the top
    ctypes.POINTER(LostType),  # lost when light hits the bottom
    ctypes.POINTER(ctypes.c_double),  # lost diffuse transmission
)
libiad.MC_Lost.restype = None

libiad.MC_Wall_Effect.argtypes = (ctypes.POINTER(MeasureType),)
libiad.MC_Wall_Effect.restype = None

libiad.Gain.argtypes = (ctypes.c_int, MeasureType, ctypes.c_double, ctypes.c_double)
libiad.Gain.restype = ctypes.c_double


def _init_measure():
    """Return a C measurement structure populated with library defaults."""
    measure = MeasureType()
    libiad.Initialize_Measure(ctypes.byref(measure))
    return measure


def _c_method(method):
    """Translate Python method names to the C enum values."""
    if method in ("comparison", _COMPARISON):
        return _COMPARISON
    if method in ("substitution", _SUBSTITUTION):
        return _SUBSTITUTION
    return _UNKNOWN


def _apply_sphere_to_measure(measure, sphere, reflection):
    """Copy a Python `Sphere` into the corresponding C measurement fields."""
    if sphere is None:
        return

    prefix = "r" if reflection else "t"
    setattr(measure, f"d_sphere_{prefix}", float(sphere.d))
    setattr(measure, f"as_{prefix}", float(sphere.sample.a))
    setattr(measure, f"at_{prefix}", float(sphere.third.a))
    setattr(measure, f"ad_{prefix}", float(sphere.detector.a))
    setattr(measure, f"aw_{prefix}", float(sphere.a_wall))
    setattr(measure, f"rd_{prefix}", float(sphere.detector.uru))
    setattr(measure, f"rw_{prefix}", float(sphere.r_wall))
    setattr(measure, f"rstd_{prefix}", float(sphere.r_std))
    setattr(measure, f"baffle_{prefix}", int(bool(sphere.baffle)))


def _set_port_wall(wall, length, reflectance):
    """Describe the wall of a sample port.  It is like the inside of the sphere if reflectance is None."""
    wall.length = float(length)
    wall.reflectance = float(_UNINITIALIZED if reflectance is None else reflectance)


def _measure_from_experiment(experiment):
    """Create a C measurement struct from a Python `iadpython.Experiment`."""
    sample = experiment.sample
    measure = _init_measure()

    measure.slab_index = float(sample.n)
    measure.slab_thickness = float(sample.d)
    measure.slab_top_slide_index = float(sample.n_above)
    measure.slab_top_slide_b = float(sample.b_above)
    measure.slab_top_slide_thickness = float(sample.d_above)
    measure.slab_bottom_slide_index = float(sample.n_below)
    measure.slab_bottom_slide_b = float(sample.b_below)
    measure.slab_bottom_slide_thickness = float(sample.d_below)
    measure.slab_cos_angle = float(sample.nu_0)

    measure.num_spheres = int(experiment.num_spheres or 0)
    measure.num_measures = sum(value is not None for value in (experiment.m_r, experiment.m_t, experiment.m_u))
    measure.method = _c_method(experiment.method)
    measure.flip_sample = int(bool(experiment.flip_sample))

    measure.d_beam = float(experiment.d_beam)
    measure.fraction_of_ru_in_mr = float(experiment.fraction_of_rc_in_mr)
    measure.fraction_of_tu_in_mt = float(experiment.fraction_of_tc_in_mt)

    measure.m_r = 0.0 if experiment.m_r is None else float(experiment.m_r)
    measure.m_t = 0.0 if experiment.m_t is None else float(experiment.m_t)
    measure.m_u = 0.0 if experiment.m_u is None else float(experiment.m_u)
    measure.given = sum(
        bit for bit, value in ((1, experiment.m_r), (2, experiment.m_t), (4, experiment.m_u)) if value is not None
    )
    measure.lambda_ = 0.0 if experiment.lambda0 is None else float(experiment.lambda0)
    measure.f_r = float(experiment.f_r)

    _apply_sphere_to_measure(measure, experiment.r_sphere, reflection=True)
    _apply_sphere_to_measure(measure, experiment.t_sphere, reflection=False)

    if measure.num_spheres > 0:
        measure.lost_r.direct = float(experiment.ur1_lost)
        measure.lost_t.direct = float(experiment.ut1_lost)
        # this is the same on both sides of the sample unless the losses came from mc_lost
        uru_t_lost = experiment.uru_lost if experiment.uru_t_lost is None else experiment.uru_t_lost
        measure.lost_r.diffuse = float(experiment.uru_lost)
        measure.lost_t.diffuse = float(uru_t_lost)
        measure.utu_lost = float(experiment.utu_lost)

    _set_port_wall(measure.wall_r, experiment.wall_length_r, experiment.wall_reflectance)
    _set_port_wall(measure.wall_t, experiment.wall_length_t, experiment.wall_reflectance)
    if experiment.wall_effect is not None:
        measure.effect = WallEffectType(1, *(float(x) for x in experiment.wall_effect))

    return measure


def _result_from_experiment(experiment, measure):
    """Create a C inversion/result struct from a Python `iadpython.Experiment`."""
    sample = experiment.sample
    result = InvertType()
    libiad.Initialize_Result(measure, ctypes.byref(result), 1)

    # these are None before a search
    for name in "abg":
        if getattr(sample, name) is not None:
            setattr(result.slab, name, float(getattr(sample, name)))
    result.slab.phase_function = _HENYEY_GREENSTEIN
    result.slab.n_slab = float(sample.n)
    result.slab.n_top_slide = float(sample.n_above)
    result.slab.n_bottom_slide = float(sample.n_below)
    result.slab.b_top_slide = float(sample.b_above)
    result.slab.b_bottom_slide = float(sample.b_below)
    result.slab.cos_angle = float(sample.nu_0)

    result.tolerance = float(experiment.tolerance)
    result.MC_tolerance = float(experiment.MC_tolerance)
    result.method.quad_pts = int(sample.quad_pts)
    if sample.b_thinnest is not None:
        result.method.b_thinnest = float(sample.b_thinnest)

    for attr in (
        "default_a",
        "default_b",
        "default_g",
        "default_ba",
        "default_bs",
        "default_mua",
        "default_mus",
        "default_bsp",
        "default_musp",
    ):
        value = getattr(experiment, attr)
        if value is not None:
            setattr(result, attr, float(value))
        else:
            setattr(result, attr, float(_UNINITIALIZED))

    if experiment.search_override not in (None, "auto"):
        result.search = next(code for code, name in SEARCH_CODE_TO_NAME.items() if name == experiment.search_override)

    return result


def _c_gain(sphere, sample_uru=None, third_uru=None):
    """Developer-facing single-sphere gain calculation through libiad."""
    measure = _init_measure()
    _apply_sphere_to_measure(measure, sphere, reflection=bool(sphere.refl))

    if sample_uru is None:
        sample_uru = sphere.sample.uru
    if third_uru is None:
        third_uru = sphere.third.uru

    sphere_kind = _REFLECTION_SPHERE if sphere.refl else _TRANSMISSION_SPHERE
    return libiad.Gain(sphere_kind, measure, float(sample_uru), float(third_uru))


def _c_calculate_measured_rt(experiment, include_mc=False, include_spheres=True):
    """Developer-facing direct measured `M_R/M_T` calculation through libiad."""
    measure = _measure_from_experiment(experiment)
    result = _result_from_experiment(experiment, measure)

    measured_r = ctypes.c_double()
    measured_t = ctypes.c_double()
    include_mc_flag = _MC_USE_EXISTING if include_mc else _MC_NONE
    libiad.Calculate_MR_MT(
        measure,
        result,
        include_mc_flag,
        int(bool(include_spheres)),
        ctypes.byref(measured_r),
        ctypes.byref(measured_t),
    )
    return measured_r.value, measured_t.value


def _c_calculate_measured_rt_from_rt(experiment, ur1, ut1, uru, utu, ru, tu):
    """Developer-facing one-sphere normalization using explicit RT inputs."""
    measure = _measure_from_experiment(experiment)
    result = _result_from_experiment(experiment, measure)

    old_measure = MeasureType()
    old_result = InvertType()
    measured_r = ctypes.c_double()
    measured_t = ctypes.c_double()
    deviation = ctypes.c_double()

    libiad.Get_Calc_State(ctypes.byref(old_measure), ctypes.byref(old_result))
    try:
        libiad.Set_Calc_State(measure, result)
        libiad.Calculate_Distance_With_Corrections(
            float(ur1),
            float(ut1),
            float(ru),
            float(tu),
            float(uru),
            float(utu),
            ctypes.byref(measured_r),
            ctypes.byref(measured_t),
            ctypes.byref(deviation),
        )
    finally:
        libiad.Set_Calc_State(old_measure, old_result)

    return measured_r.value, measured_t.value


def _c_invert_experiment(experiment):
    """Developer-facing inverse calculation through libiad."""
    measure = _measure_from_experiment(experiment)
    result = _result_from_experiment(experiment, measure)
    libiad.Inverse_RT(measure, ctypes.byref(result))
    return result.a, result.b, result.g, result.error


def _invert_point(experiment):
    """Find a, b, and g for a single measurement, as `iad` does, and store everything in `experiment`."""
    measure = _measure_from_experiment(experiment)
    result = _result_from_experiment(experiment, measure)
    libiad.Inverse_RT(measure, ctypes.byref(result))
    unsettled = libiad.Correct_For_Lost_Light(
        ctypes.byref(measure),
        ctypes.byref(result),
        int(experiment.n_photons),
        int(experiment.max_mc_iterations),
        None,
    )

    error = result.error
    if not result.found and error == 0:
        error = _SEARCH_STALLED
    has_answer = error in (0, _TOO_MANY_ITERATIONS, _SEARCH_STALLED, _LOST_LIGHT_FAILED, _LOST_LIGHT_OUT_OF_REACH)

    sample = experiment.sample
    sample.a, sample.b, sample.g = (result.slab.a, result.slab.b, result.slab.g) if has_answer else (np.nan,) * 3
    experiment.error = error
    experiment.found = bool(result.found)
    experiment.final_distance = result.final_distance
    experiment.iterations = result.AD_iterations
    experiment.extra = result.extra
    experiment.request_error = {_CONSTRAINTS_DISAGREE: "disagree", _NOT_ENOUGH_KNOWN: "not enough"}.get(error)
    experiment.lost_light_error = {
        _LOST_LIGHT_FAILED: "not converged",
        _LOST_LIGHT_OUT_OF_REACH: "unreachable",
    }.get(error)
    experiment.lost_light_settled = not unsettled
    experiment._mc_iterations = result.MC_iterations  # pylint: disable=protected-access
    if measure.num_spheres > 0:
        experiment.ur1_lost, experiment.uru_lost = measure.lost_r.direct, measure.lost_r.diffuse
        experiment.ut1_lost, experiment.uru_t_lost = measure.lost_t.direct, measure.lost_t.diffuse
        experiment.utu_lost = measure.utu_lost
        effect = measure.effect
        experiment.wall_effect = None
        if effect.known and experiment.has_port_walls():
            experiment.wall_effect = WallEffect(*(getattr(effect, name) for name in WallEffect._fields))
    return sample.a, sample.b, sample.g


def invert_rt(experiment):
    """Find a, b, and g with the C library, and with the same results as the `iad` program.

    This is a faster version of `iadpython.Experiment.invert_rt()`.  All the constraints and options of
    the experiment are used.  Light lost at the edges of the sample is included whenever there are spheres,
    even if `mc_lost_path` is None, because the library does not need the `mc_lost` program.  Use
    `max_mc_iterations = 0` to ignore it.

    The sample, the lost light, `found`, and the reasons for a failure are stored in the experiment when
    there is one measurement.  `error` is the number that `libiad` uses, or 0 if there was none.

    Args:
        experiment: an `iadpython.Experiment` with measurements that are numbers or arrays

    Returns:
        - `a` is the single scattering albedo of the slab
        - `b` is the optical thickness of the slab
        - `g` is the anisotropy of single scattering

        These are nan if the measurements are impossible, or if the constraints disagree.
    """
    measured = [x for x in (experiment.m_r, experiment.m_t, experiment.m_u) if x is not None]
    if not measured or any(np.isscalar(x) for x in measured):
        return _invert_point(experiment)
    points = [_invert_point(experiment.point_at(i)) for i in range(len(measured[0]))]
    return tuple(np.array(points, dtype=float).reshape(-1, 3).T)


def _for_each(function, *args):
    """Call a function of scalars once for each element of the arrays in args.

    Args:
        function: function that returns a tuple of numbers
        *args: scalars, or arrays that must all have the same length

    Returns:
        the tuple from function, with arrays instead of numbers if there were any in args
    """
    lengths = {len(x) for x in args if not np.isscalar(x)}
    if not lengths:
        return function(*args)
    if len(lengths) > 1:
        raise RuntimeError(f"{function.__name__.replace('basic_', '')}: arrays must be same length")

    rows = [function(*(x if np.isscalar(x) else x[i] for x in args)) for i in range(lengths.pop())]
    return tuple(np.array(rows, dtype=float).T)


def rt(nslab, nslide, a, b, g):
    """
    Calculate the total reflection and transmission for a turbid slab.

    This routine should be the primary entry point because the optical properties
    can be either scalars or arrays.

    Args:
        nslab: index of refraction of the slab
        nslide: index of refraction of the slides
        a: single scattering albedo of the slab
        b: optical thickness of the slab
        g: anisotropy of single scattering
    Returns:
        - `UR1` is the total reflection for normally incident collimated light.
        - `UT1` is the total transmission for normally incident collimated light.
        - `URU` is the total reflection for diffuse incident light.
        - `UTU` is the total transmission for diffuse incident light.
    """
    return _for_each(basic_rt, _QUADRATURE_POINTS, nslab, nslide, nslide, a, b, g)


def rt_unscattered(nslab, nslide, a, b, g):
    """
    Calculate the unscattered reflection and transmission for a turbid slab.

    This routine should be the primary entry point because the optical properties
    can be either scalars or arrays.

    Args:
        nslab: index of refraction of the slab
        nslide: index of refraction of the slides
        a: single scattering albedo of the slab
        b: optical thickness of the slab
        g: anisotropy of single scattering
    Returns:
        - `UR1` is the unscattered reflection for normally incident collimated light.
        - `UT1` is the unscattered transmission for normally incident collimated light.
        - `URU` is the unscattered reflection for diffuse incident light.
        - `UTU` is the unscattered transmission for diffuse incident light.
    """
    return _for_each(basic_rt_unscattered, _QUADRATURE_POINTS, nslab, nslide, nslide, a, b, g)


def rt_cone(nslab, nslide, a, b, g, cos_cone):
    """
    Calculate reflection and transmission for a turbid slab exiting within a cone.

    This routine should be the primary entry point because the optical properties
    can be either scalars or arrays.

    Args:
        n: number of points in quadrature (multiple of 4)
        nslab: index of refraction of the slab
        nslide: index of refraction of the top and bottom slides
        a: single scattering albedo of the slab
        b: optical thickness of the slab
        g: anisotropy of single scattering
        cos_cone: cosine of cone of exiting light
    Returns:
        - `UR1` is the reflection within cone for normally incident collimated light.
        - `UT1` is the transmission within cone for normally incident collimated light.
        - `URU` is the reflection within cone for diffuse incident light.
        - `UTU` is the transmission within cone for diffuse incident light.
    """
    return _for_each(basic_rt_cone, _QUADRATURE_POINTS, nslab, nslide, nslide, a, b, g, cos_cone)


def rt_oblique(nslab, nslide, a, b, g, cos_oblique):
    """
    Calculate reflection and transmission for light incident at a oblique angle.

    This routine should be the primary entry point because the optical properties
    can be either scalars or arrays.

    All input parameters must be scalars.

    Args:
        nslab: index of refraction of the slab
        nslide: index of refraction of the top and bottom slides
        a: single scattering albedo of the slab
        b: optical thickness of the slab
        g: anisotropy of single scattering
        cos_oblique: cosine of cone of incident light
    Returns:
        - `URx` is the total reflection for obliquely incident collimated light.
        - `UTx` is the total transmission for obliquely incident collimated light.
        - `URU` is the total reflection for diffuse light incident within a cone.
        - `UTU` is the total transmission for diffuse light incident within a cone.
    """
    return _for_each(basic_rt_oblique, _QUADRATURE_POINTS, nslab, nslide, nslide, a, b, g, cos_oblique)


def rt_inverse(nslab, nslide, ur1, ut1, t_unscattered):
    """
    Calculate [a,b,g] for a slab.

    This routine should be the primary entry point because the reflection
    and transmission can be either scalars or arrays.

    All input parameters must be scalars.

    Args:
        nslab: index of refraction of the slab
        nslide: index of refraction of the slides
        ur1: is total reflection for normally incident collimated light.
        ut1: is total transmission for normally incident collimated light.
        t_unscattered: unscattered transmission through sample
    Returns:
        - `a` is the single scattering albedo of the slab
        - `b` is the optical thickness of the slab
        - `g` is the anisotropy of single scattering
        - `error` is 0, or the reason that no sample was found.  The other values mean nothing then.
    """
    return _for_each(basic_rt_inverse, nslab, nslide, ur1, ut1, t_unscattered)


class CSample:
    """Class for samples."""

    def __init__(self):
        """Initialize class."""
        self.sample_index = 1.4
        self.top_slide_index = 1.5
        self.bot_slide_index = 1.5
        self.sample_thickness = 1  # mm
        self.top_slide_thickness = 1  # mm
        self.bot_slide_thickness = 1  # mm

    def as_array(self):
        """Representation class as an array."""
        return [
            self.sample_index,
            self.top_slide_index,
            self.bot_slide_index,
            self.sample_thickness,
            self.top_slide_thickness,
            self.bot_slide_thickness,
        ]

    def init_from_array(self, a):
        """Initialize with an array."""
        self.sample_index = a[0]
        self.top_slide_index = a[1]
        self.bot_slide_index = a[2]
        self.sample_thickness = a[3]
        self.top_slide_thickness = a[4]
        self.bot_slide_thickness = a[5]

    def as_c_array(self):
        """Represent class as C array."""
        pyarr = self.as_array()
        return (ctypes.c_double * len(pyarr))(*pyarr)

    def __str__(self):
        """Represent class as string."""
        s = ""
        s += "sample index           = %.3f\n" % self.sample_index
        s += "top slide index        = %.3f\n" % self.top_slide_index
        s += "bottom slide index     = %.3f\n" % self.bot_slide_index

        s += "sample thickness       = %.1f mm\n" % self.sample_thickness
        s += "top slide thickness    = %.1f mm\n" % self.top_slide_thickness
        s += "bottom slide thickness = %.1f mm" % self.bot_slide_thickness
        return s


class CSphere:
    """Class for spheres.

    The sample port is a short cylinder if `port_wall_length` is not zero.  The wall of the port is like the inside
    of the sphere unless `port_wall_refl` is given.  Neither one is part of the arrays.
    """

    def __init__(self):
        """Initialize class."""
        self.d_sphere = 8.0 * 25.4
        self.d_sample = 1.0 * 25.4
        self.d_empty = 1.0 * 25.4
        self.d_detector = 0.5 * 25.4
        self.refl_wall = 0.98
        self.refl_detector = 0.05
        self.port_wall_length = 0.0  # mm
        self.port_wall_refl = None

    def init_from_array(self, a):
        """Initialize with an array."""
        self.d_sphere = a[0]
        self.d_sample = a[1]
        self.d_empty = a[2]
        self.d_detector = a[3]
        self.refl_wall = a[4]
        self.refl_detector = a[5]

    def as_array(self):
        """Representation class as an array."""
        return [
            self.d_sphere,
            self.d_sample,
            self.d_empty,
            self.d_detector,
            self.refl_wall,
            self.refl_detector,
        ]

    def as_c_array(self):
        """Represent class as C array."""
        pyarr = self.as_array()
        return (ctypes.c_double * len(pyarr))(*pyarr)

    def __str__(self):
        """Represent class as string."""
        s = ""
        s += "sphere diameter        = %.1f mm\n" % self.d_sphere
        s += "sample port diameter   = %.1f mm\n" % self.d_sample
        s += "empty port diameter = %.1f mm\n" % self.d_empty
        s += "detector port diameter = %.1f mm\n" % self.d_detector
        s += "wall reflectivity      = %.3f\n" % self.refl_wall
        s += "detector reflectivity  = %.3f" % self.refl_detector
        if self.port_wall_length > 0:
            s += "\nport wall length       = %.1f mm" % self.port_wall_length
            s += "\nport wall reflectivity = %.3f" % (
                self.refl_wall if self.port_wall_refl is None else self.port_wall_refl
            )
        return s


class CIllumination:
    """Class for illumination."""

    def __init__(self):
        """Initialize class."""
        self.beam_diameter = 5  # mm
        self.specular_reflection_excluded = 0
        self.direct_transmission_excluded = 0
        self.diffuse_illumination = 0
        self.num_spheres = 0
        self.lambda0 = 632.8  # nm      (unused, tracks wavelength)

    def init_from_array(self, a):
        """Initialize with an array."""
        self.beam_diameter = a[0]
        self.specular_reflection_excluded = a[1]
        self.direct_transmission_excluded = a[2]
        self.diffuse_illumination = a[3]
        self.lambda0 = a[4]
        self.num_spheres = a[5]

    def as_array(self):
        """Representation class as an array."""
        return [
            self.beam_diameter,
            self.specular_reflection_excluded,
            self.direct_transmission_excluded,
            self.diffuse_illumination,
            self.lambda0,
            self.num_spheres,
        ]

    def as_c_array(self):
        """Represent class as C array."""
        pyarr = self.as_array()
        return (ctypes.c_double * len(pyarr))(*pyarr)

    def __str__(self):
        """Represent class as string."""
        s = ""
        s += "diameter of beam       = %.1f mm\n" % self.beam_diameter
        s += "wavelength             = %.1f nm\n" % self.lambda0
        s += "exclude specular refl? = %s\n" % (bool(self.specular_reflection_excluded))
        s += "exclude direct trans?  = %s\n" % (bool(self.direct_transmission_excluded))
        s += "illumination diffuse?  = %s\n" % (bool(self.diffuse_illumination))
        s += "number of spheres      = %.0f" % self.num_spheres
        return s


class CAnalysis:
    """Class for analysis."""

    def __init__(self):
        """Initialize class."""
        self.quadrature_points = 8
        self.monte_carlo_runs = 0
        self.num_photons = 10000

    def init_from_array(self, a):
        """Initialize with an array."""
        self.quadrature_points = a[0]
        self.monte_carlo_runs = a[1]
        self.num_photons = a[2]

    def as_array(self):
        """Representation class as an array."""
        return [self.quadrature_points, self.monte_carlo_runs, self.num_photons]

    def as_c_array(self):
        """Represent class as C array."""
        pyarr = self.as_array()
        return (ctypes.c_double * len(pyarr))(*pyarr)

    def __str__(self):
        """Represent class as string."""
        s = ""
        s += "quadrature points      = %.0f\n" % self.quadrature_points
        s += "monte carlo runs       = %.0f\n" % self.monte_carlo_runs
        s += "number of photons      = %.0f" % self.num_photons
        return s


class CMeasurement:
    """Class for a measurement."""

    def __init__(self):
        """Initialize class."""
        self.standard_reflectance = 0.98
        self.reflectance = 0.5
        self.transmittance = 0.1
        self.unscattered_transmittance = 0

    def init_from_array(self, a):
        """Initialize with an array."""
        self.standard_reflectance = a[0]
        self.reflectance = a[1]
        self.transmittance = a[2]
        self.unscattered_transmittance = a[3]

    def as_array(self):
        """Representation class as an array."""
        return [
            self.standard_reflectance,
            self.reflectance,
            self.transmittance,
            self.unscattered_transmittance,
        ]

    def as_c_array(self):
        """Represent class as C array."""
        pyarr = self.as_array()
        return (ctypes.c_double * len(pyarr))(*pyarr)

    def __str__(self):
        """Represent class as string."""
        s = ""
        s += "standard reflectance   = %8.5f\n" % self.standard_reflectance
        s += "reflectance            = %8.5f\n" % self.reflectance
        s += "transmittance          = %8.5f\n" % self.transmittance
        s += "unscattered trans      = %8.5f\n" % self.unscattered_transmittance
        return s


def _indent(s):
    return "    " + s.replace("\n", "\n    ")


class Experiment:
    """Class for experiments."""

    def __init__(self):
        """Initialize class."""
        self.illumination = CIllumination()
        self.sample = CSample()
        self.r_sphere = CSphere()
        self.t_sphere = CSphere()
        self.analysis = CAnalysis()
        self.measurement = CMeasurement()

    def __str__(self):
        """Represent class as string."""
        s = "e.sample.\n"
        s += _indent(self.sample.__str__())
        s += "\n\ne.illumination.\n"
        s += _indent(self.illumination.__str__())
        s += "\n\ne.r_sphere.\n"
        s += _indent(self.r_sphere.__str__())
        s += "\n\ne.t_sphere.\n"
        s += _indent(self.t_sphere.__str__())
        s += "\n\ne.analysis.\n"
        s += _indent(self.analysis.__str__())
        s += "\n\ne.measurement.\n"
        s += _indent(self.measurement.__str__())
        return s

    def _as_measure(self):
        """Return the C measurement structure for this experiment."""
        if self.illumination.diffuse_illumination:
            raise NotImplementedError("Diffuse illumination is not supported by libiad.")

        m = _init_measure()
        m.slab_index = self.sample.sample_index
        m.slab_top_slide_index = self.sample.top_slide_index
        m.slab_bottom_slide_index = self.sample.bot_slide_index
        m.slab_thickness = self.sample.sample_thickness
        m.slab_top_slide_thickness = self.sample.top_slide_thickness
        m.slab_bottom_slide_thickness = self.sample.bot_slide_thickness

        m.d_beam = self.illumination.beam_diameter
        m.lambda_ = self.illumination.lambda0
        m.num_spheres = int(self.illumination.num_spheres)
        m.fraction_of_ru_in_mr = 0.0 if self.illumination.specular_reflection_excluded else 1.0
        m.fraction_of_tu_in_mt = 0.0 if self.illumination.direct_transmission_excluded else 1.0

        for side, sphere in (("r", self.r_sphere), ("t", self.t_sphere)):
            sample, empty, detector = (
                (1.0 - (1.0 - (d / sphere.d_sphere) ** 2) ** 0.5) / 2.0
                for d in (sphere.d_sample, sphere.d_empty, sphere.d_detector)
            )
            setattr(m, f"d_sphere_{side}", sphere.d_sphere)
            setattr(m, f"as_{side}", sample)
            setattr(m, f"at_{side}", empty)
            setattr(m, f"ad_{side}", detector)
            setattr(m, f"aw_{side}", 1.0 - sample - empty - detector)
            setattr(m, f"rw_{side}", sphere.refl_wall)
            setattr(m, f"rd_{side}", sphere.refl_detector)
            _set_port_wall(getattr(m, f"wall_{side}"), sphere.port_wall_length, sphere.port_wall_refl)

        m.rstd_r = self.measurement.standard_reflectance
        m.m_r = self.measurement.reflectance
        m.m_t = self.measurement.transmittance
        m.m_u = self.measurement.unscattered_transmittance
        m.num_measures = 1 + (m.m_t != 0) + (m.m_u != 0)
        return m

    def invert(self):
        """Calculate optical properties that match experiment.

        The walls of the sample ports are part of the lost light, and so they are ignored unless
        `analysis.monte_carlo_runs` is at least one.

        Returns:
            list with the albedo, optical thickness, and anisotropy

        Raises:
            RuntimeError: if libiad cannot find optical properties
        """
        m = self._as_measure()
        r = InvertType()
        libiad.Initialize_Result(m, r, 1)
        r.method.quad_pts = int(self.analysis.quadrature_points)
        libiad.Inverse_RT(m, r)

        # light can only be lost through the ports of a sphere
        runs = int(self.analysis.monte_carlo_runs) if m.num_spheres > 0 else 0
        if m.wall_r.length > 0 or m.wall_t.length > 0:
            if runs == 0:
                warnings.warn("the port walls are ignored because lost light is not calculated", stacklevel=2)
        libiad.Correct_For_Lost_Light(m, r, int(self.analysis.num_photons), runs, None)

        if r.error != 0 or not r.found:
            raise RuntimeError(f"libiad could not match the measurements (error {r.error or _SEARCH_STALLED})")
        return [r.a, r.b, r.g]
