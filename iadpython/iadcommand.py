#!/usr/bin/env python3
"""Command-line support for iadpython."""

import re
import copy
import shlex
import sys
import datetime
from enum import Enum
import argparse
from contextlib import redirect_stdout
import time
from pathlib import Path
import numpy as np
import iadpython

# Global COUNTER to mimic static behavior in C
COUNTER = 0
ANY_ERROR = False


class SlidePosition(Enum):
    """All the combinations of glass and sample."""

    NO_SLIDES = 0
    ONE_SLIDE_ON_TOP = 1
    TWO_IDENTICAL_SLIDES = 2
    ONE_SLIDE_ON_BOTTOM = 3
    ONE_SLIDE_NEAR_SPHERE = 4
    ONE_SLIDE_NOT_NEAR_SPHERE = 5


class LightCondition(Enum):
    """Options for interpreting illumination."""

    MR_IS_ONLY_RD = 1
    MT_IS_ONLY_TD = 2
    NO_UNSCATTERED_LIGHT = 3


class InputError(Enum):
    """Possible input errors."""

    NO_ERROR = 0
    TOO_MANY_ITERATIONS = 1
    MR_TOO_BIG = 2
    MR_TOO_SMALL = 3
    MT_TOO_BIG = 4
    MT_TOO_SMALL = 5
    MU_TOO_BIG = 6
    MU_TOO_SMALL = 7
    TOO_MUCH_LIGHT = 8
    BAD_PORTS = 9
    LOST_LIGHT_FAILED = 10
    LOST_LIGHT_OUT_OF_REACH = 11
    CONSTRAINTS_DISAGREE = 12
    NOT_ENOUGH_KNOWN = 13
    BAD_SPHERE = 14
    NOT_A_NUMBER = 15


def print_error_legend():
    """Explain the characters at the end of the rows."""
    print("----------------- Sorry, but ... errors encountered ---------------", file=sys.stderr)
    print("   *  ==> Success          ", file=sys.stderr)
    print("  0-9 ==> Monte Carlo Iteration", file=sys.stderr)
    print("   R  ==> M_R is too big   ", file=sys.stderr)
    print("   r  ==> M_R is too small", file=sys.stderr)
    print("   T  ==> M_T is too big   ", file=sys.stderr)
    print("   t  ==> M_T is too small", file=sys.stderr)
    print("   U  ==> M_U is too big   ", file=sys.stderr)
    print("   u  ==> M_U is too small", file=sys.stderr)
    print("   !  ==> M_R + M_T > 1    ", file=sys.stderr)
    print("   P  ==> Beam does not fit through a port or hits its wall, or sample ports differ", file=sys.stderr)
    print("   m  ==> Lost-light correction failed", file=sys.stderr)
    print("   L  ==> Lost light puts data out of reach", file=sys.stderr)
    print("   C  ==> Constraints disagree", file=sys.stderr)
    print("   N  ==> Not enough is known", file=sys.stderr)
    print("   ?  ==> Sphere is wrong or M_R, M_T, or M_U is nan", file=sys.stderr)
    print("   +  ==> Did not converge\n", file=sys.stderr)


def what_char(err):
    """Return the appropriate character for the analysis of the current data point."""
    if err == InputError.NO_ERROR:
        return "*"
    if err == InputError.TOO_MANY_ITERATIONS:
        return "+"
    if err == InputError.MR_TOO_BIG:
        return "R"
    if err == InputError.MR_TOO_SMALL:
        return "r"
    if err == InputError.MT_TOO_BIG:
        return "T"
    if err == InputError.MT_TOO_SMALL:
        return "t"
    if err == InputError.MU_TOO_BIG:
        return "U"
    if err == InputError.MU_TOO_SMALL:
        return "u"
    if err == InputError.TOO_MUCH_LIGHT:
        return "!"
    if err == InputError.BAD_PORTS:
        return "P"
    if err == InputError.LOST_LIGHT_FAILED:
        return "m"
    if err == InputError.LOST_LIGHT_OUT_OF_REACH:
        return "L"
    if err == InputError.CONSTRAINTS_DISAGREE:
        return "C"
    if err == InputError.NOT_ENOUGH_KNOWN:
        return "N"
    return "?"


def print_dot(start_time, err, verbosity):
    """Print a character for each data point during analysis."""
    global COUNTER  # pylint: disable=global-statement
    global ANY_ERROR  # pylint: disable=global-statement
    COUNTER += 1

    if err != InputError.NO_ERROR:
        ANY_ERROR = True

    if verbosity == 0:
        return

    print(what_char(err), end="", file=sys.stderr)
    if COUNTER % 50 == 0:
        rate = (time.time() - start_time) / COUNTER
        print(f"  {COUNTER:3d} done ({rate:.2f} s/pt)", file=sys.stderr)
    elif COUNTER % 10 == 0:
        print(" ", end="", file=sys.stderr)

    sys.stderr.flush()


def validator_01(value):
    """Convert text to a number and check that it is between 0 and 1."""
    try:
        fvalue = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Commandline: {value} is not a valid number") from exc
    if not 0 <= fvalue <= 1:
        raise argparse.ArgumentTypeError(f"Commandline: {value} is not between 0 and 1")
    return fvalue


def validator_11(value):
    """Convert text to a number and check that it is between -1 and 1."""
    try:
        fvalue = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{value} is not a valid number") from exc
    if not -1 <= fvalue <= 1:
        raise argparse.ArgumentTypeError(f"Commandline: {value} is not between -1 and 1")
    if fvalue == -1:
        return -0.999999
    if fvalue == 1:
        return 0.999999
    return fvalue


def validator_positive(value):
    """Convert text to a number and check that it is not negative."""
    try:
        fvalue = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Commandline: {value} is not a valid number") from exc
    if fvalue < 0 or np.isnan(fvalue):
        raise argparse.ArgumentTypeError(f"{value} is not positive")
    return fvalue


def validator_uncertainty(value):
    """Validate the error in M_R and M_T."""
    fvalue = float(value)
    if not 0 < fvalue < 1:
        raise argparse.ArgumentTypeError(f"Commandline: {value} must be more than 0 and less than 1")
    return fvalue


def validator_mc_iterations(value):
    """Convert text to a number of Monte Carlo iterations and check that it is between 0 and 50."""
    try:
        ivalue = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Commandline: {value} is not a valid integer") from exc
    if not 0 <= ivalue <= 50:
        raise argparse.ArgumentTypeError(f"Commandline: {value} must be between 0 and 50")
    return ivalue


def validator_search_code(value):
    """Convert text to a number and check that it is a valid CWEB search code."""
    try:
        ivalue = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Commandline: {value} is not a valid integer") from exc
    if ivalue not in iadpython.SEARCH_CODE_TO_NAME:
        raise argparse.ArgumentTypeError(f"Commandline: {value} must be between 0 and 12")
    return ivalue


def validator_wave_limits(value):
    """Parse a quoted wavelength-limit string like '500 600'."""
    parts = str(value).replace(",", " ").split()
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("Commandline: -l expects two wavelength limits")
    try:
        wave_min = float(parts[0])
        wave_max = float(parts[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Commandline: wavelength limits must be numeric") from exc
    if wave_min > wave_max:
        raise argparse.ArgumentTypeError("Commandline: wavelength limits must be in ascending order")
    return (wave_min, wave_max)


def validator_sphere_params(value):
    """Parse a quoted sphere-parameter string like '200 25 13 13 0.95'."""
    parts = str(value).replace(",", " ").split()
    if len(parts) != 5:
        raise argparse.ArgumentTypeError(
            "Commandline: sphere parameters need 5 numbers: SPHERE_D SAMPLE_D ENTRANCE_D DETECTOR_D WALL_R"
        )
    try:
        return [float(part) for part in parts]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Commandline: sphere parameters must be numeric") from exc


def validator_scattering_constraint(value):
    """Accept a constant mus or a CWEB-style power-law scattering constraint."""
    text = str(value).strip()
    if text[:1].lower() != "p":
        return validator_positive(text)

    parts = text.split()
    if len(parts) != 4 or parts[0].lower() != "p":
        raise argparse.ArgumentTypeError("Commandline: bad -F option. Use '-F 1.0' or \"-F 'P 500 1.0 -1.3'\"")
    try:
        lambda0 = float(parts[1])
        mus0 = float(parts[2])
        gamma = float(parts[3])
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Commandline: bad numeric value in -F power law") from exc
    if lambda0 <= 0 or mus0 < 0:
        raise argparse.ArgumentTypeError("Commandline: bad -F option. lambda0 must be positive and mus0 non-negative")
    return ("power", lambda0, mus0, gamma)


# Argument specifications
arg_specs = [
    {
        "flags": ["-1"],
        "dest": "r_sphere",
        "metavar": "'SPHERE_D SAMPLE_D ENTRANCE_D DETECTOR_D WALL_R'",
        "type": validator_sphere_params,
        "help": "Reflection sphere parameters (quoted, 5 numbers)",
    },
    {
        "flags": ["-2"],
        "dest": "t_sphere",
        "metavar": "'SPHERE_D SAMPLE_D ENTRANCE_D DETECTOR_D WALL_R'",
        "type": validator_sphere_params,
        "help": "Transmission sphere parameters (quoted, 5 numbers)",
    },
    {
        "flags": ["-a", "--albedo"],
        "dest": "albedo",
        "type": validator_01,
        "help": "Use this albedo",
    },
    {
        "flags": ["-A", "--mua"],
        "dest": "mua",
        "type": validator_positive,
        "help": "Use this absorption coefficient",
    },
    {
        "flags": ["-b"],
        "dest": "b",
        "type": validator_positive,
        "help": "Use this optical thickness",
    },
    {
        "flags": ["-B", "--diameter"],
        "dest": "diameter",
        "type": validator_positive,
        "help": "Beam diameter",
    },
    {
        "flags": ["-c"],
        "dest": "f_r",
        "type": validator_01,
        "help": "Fraction of unscattered refl in MR",
    },
    {
        "flags": ["-C"],
        "dest": "f_t",
        "type": validator_01,
        "help": "Fraction of unscattered trans in MT",
    },
    {
        "flags": ["-d"],
        "dest": "thickness",
        "type": validator_positive,
        "help": "Thickness of sample",
    },
    {
        "flags": ["-D"],
        "dest": "slide_thickness",
        "type": validator_positive,
        "help": "Thickness of slide",
    },
    {
        "flags": ["-e"],
        "dest": "error",
        "type": validator_positive,
        "help": "Largest squared relative error (default 0.000001)",
    },
    {
        "flags": ["-E"],
        "dest": "E",
        "type": validator_positive,
        "help": "Optical depth (=mua*D) for slides",
    },
    {
        "flags": ["-f"],
        "dest": "f_wall",
        "type": validator_01,
        "help": "Fraction 0.0-1.0 of light to hit sphere wall first",
    },
    {
        "flags": ["-F", "--mus"],
        "dest": "mus",
        "type": validator_scattering_constraint,
        "help": "Use this scattering coefficient",
    },
    {"flags": ["-g"], "type": validator_11, "help": "Scattering anisotropy"},
    {
        "flags": ["-G"],
        "type": str,
        "choices": ["0", "2", "t", "b", "n", "f"],
        "help": "Type of boundary ",
    },
    {"flags": ["-H"], "type": int, "choices": [0, 1, 2, 3], "help": "Sphere baffle configuration"},
    {"flags": ["-i"], "type": float, "help": "Light incident at this angle in degrees"},
    {
        "flags": ["-j"],
        "dest": "musp",
        "type": validator_positive,
        "help": "Use this reduced scattering coefficient, even if g changes",
    },
    {"flags": ["-J"], "action": "store_true", "help": "Generate grid after inverse calculation"},
    {
        "flags": ["-K"],
        "type": validator_01,
        "help": "Reflectance of the port walls (default: same as the sphere wall)",
    },
    {"flags": ["-l"], "type": validator_wave_limits, "help": "Wavelength limits"},
    {"flags": ["-L"], "type": float, "help": "Specify the wavelength lambda"},
    {"flags": ["-M"], "type": validator_mc_iterations, "help": "Number of Monte Carlo iterations"},
    {
        "flags": ["-n", "--nslab"],
        "dest": "nslab",
        "type": validator_positive,
        "help": "Index of refraction of slab",
    },
    {
        "flags": ["-N", "--nslide"],
        "dest": "nslide",
        "type": validator_positive,
        "help": "Index of refraction of slides",
    },
    {"flags": ["-o"], "dest": "out_fname", "type": str, "help": "Filename for output"},
    {"flags": ["-p"], "type": int, "help": "# of Monte Carlo photons (negative means milliseconds)"},
    {
        "flags": ["-q"],
        "type": int,
        "help": "Number of quadrature points (default=8, or 12 with -i)",
    },
    {"flags": ["-r"], "type": validator_positive, "help": "Total reflection measurement"},
    {
        "flags": ["-R"],
        "type": validator_01,
        "help": "Actual reflectance for 100%% measurement (only for M_R)",
    },
    {"flags": ["-s"], "type": validator_search_code, "help": "Search override"},
    {
        "flags": ["-S"],
        "type": int,
        "choices": [0, 1, 2],
        "help": "Number of spheres used",
    },
    {"flags": ["-t"], "type": validator_01, "help": "Total transmission measurement"},
    {
        "flags": ["-T"],
        "type": validator_01,
        "help": "Reflectance of the standard in the exit port (only for M_T, unused if it is closed)",
    },
    {
        "flags": ["-u"],
        "type": validator_01,
        "help": "Unscattered transmission measurement",
    },
    {
        "flags": ["-U"],
        "type": validator_uncertainty,
        "help": "Add the errors in mu_a, mu_s', and g that come from this error in M_R and M_T",
    },
    {
        "flags": ["-v", "--version"],
        "dest": "v",
        "action": "store_true",
        "help": "short version",
    },
    {"flags": ["-V"], "type": int, "choices": [0, 1, 2], "default": 2, "help": "verbosity level"},
    {
        "flags": ["--verbosity"],
        "dest": "V",
        "type": int,
        "choices": [0, 1, 2],
        "help": argparse.SUPPRESS,
    },
    {"flags": ["-w"], "type": validator_01, "help": "Reflection sphere wall reflectivity (and M_T with one sphere)"},
    {"flags": ["-W"], "type": validator_01, "help": "Transmission sphere wall reflectivity"},
    {"flags": ["-x"], "type": int, "help": "Set debugging level"},
    {"flags": ["-X"], "action": "store_true", "help": "Dual beam configuration"},
    {
        "flags": ["-y"],
        "type": validator_positive,
        "help": "Length of the wall of the sample port in the reflection sphere",
    },
    {
        "flags": ["-Y"],
        "type": validator_positive,
        "help": "Length of the wall of the sample port in the transmission sphere",
    },
    {"flags": ["-z"], "action": "store_true", "help": "Do forward calculation"},
    {
        "flags": ["filename"],
        "nargs": "*",
        "type": str,
        "default": [],
        "help": "Input filename(s)",
    },
]


def print_version(verbosity):
    """Print version information using the CWEB `-v/-V` convention."""
    if verbosity == 0:
        print(f"iadp {iadpython.__version__}", end="")
        return

    s = ""
    s += "iadp " + iadpython.__version__ + "\n"
    s += "Copyright " + iadpython.__copyright__ + ", " + iadpython.__author__ + "\n"
    s += "\nForward and inverse adding-doubling radiative transport calculations.\n"
    s += "Extensive documentation is at <https://iadpython.readthedocs.io>\n"
    print(s, end="")


def example_text():
    """Return a string with some command-line examples."""
    s = "Examples:\n"
    s += "  iadp file.rxt              Results will be put in file.txt\n"
    s += "  iadp file                  Same as above\n"
    s += "  iadp -c 0.9 file.rxt       Assume M_R includes 90% of unscattered reflectance\n"
    s += "  iadp -C 0.8 file.rxt       Assume M_T includes 80% of unscattered transmittance\n"
    s += "  iadp -e 0.0001 file.rxt    Better convergence to R & T values\n"
    s += "  iadp -f 1.0 file.rxt       All light hits reflectance sphere wall first\n"
    s += "  iadp -l '500 600' file.rxt Only do wavelengths between 500 and 600\n"
    s += "  iadp -o out file.rxt       Calculated values in out\n"
    s += "  iadp -r 0.3                R_total=0.3, b=inf, find albedo\n"
    s += "  iadp -r 0.3 -t 0.4         R_total=0.3, T_total=0.4, find a,b\n"
    s += "  iadp -r 0.3 -t 0.4 -u 0.1  also T_unscattered=0.1, find a,b,g\n"
    s += "  iadp -r 0.3 -t 0.4 -n 1.5  R_total=0.3, T_total=0.4, n=1.5, find a,b\n"
    s += "  iadp -r 0.3 -A 0.6 -d 2    R_total=0.3, mu_a=0.6/mm, 2mm thick, find mu_s\n"
    s += "  iadp -r 0.3 -t 0 -A 0.6    Same, but nothing is transmitted\n"
    s += "  iadp -p 1000 file.rxt      Only 1000 photons\n"
    s += "  iadp -p -100 file.rxt      Allow only 100ms per iteration\n"
    s += "  iadp -q 4 file.rxt         Four quadrature points\n"
    s += "  iadp -M 0 file.rxt         No MC    (iad)\n"
    s += "  iadp -M 1 file.rxt         MC once  (iad -> MC -> iad)\n"
    s += "  iadp -M 2 file.rxt         MC twice (iad -> MC -> iad -> MC -> iad)\n"
    s += "  iadp -M 0 -q 4 file.rxt    Fast and crude conversion\n"
    s += "  iadp -G t file.rxt         One top slide with properties from file.rxt\n"
    s += "  iadp -G b -N 1.5 -D 1 file Use 1 bottom slide with n=1.5 and thickness=1\n"
    s += "  iadp -x   1 file.rxt       Show sphere and MC effects\n"
    s += "  iadp -x   2 file.rxt       Show grid decisions\n"
    s += "  iadp -x   4 file.rxt       Show iterations\n"
    s += "  iadp -x   8 file.rxt       Show lost light effects\n"
    s += "  iadp -x  16 file.rxt       Show best grid points\n"
    s += "  iadp -x  32 file.rxt       Show decisions for type of search\n"
    s += "  iadp -x  64 file.rxt       Show all grid calculations\n"
    s += "  iadp -x 128 file.rxt       Show sphere calculations\n"
    s += "  iadp -x 511 file.rxt       Show all debugging output\n"
    s += "  iadp -X -i 8 file.rxt      Dual beam spectrometer with 8 degree incidence\n"
    s += "\n"
    s += "  iadp -z -a 0.9 -b 1 -i 45  Forward calc assuming 45 degree incidence\n"
    return s


def build_parser():
    """Create the command-line parser."""
    parser = argparse.ArgumentParser(
        description="iad command line program",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=example_text(),
    )
    for spec in arg_specs:
        flags = spec["flags"]
        other_args = {k: v for k, v in spec.items() if k != "flags"}
        parser.add_argument(*flags, **other_args)
    return parser


def _input_filenames(args):
    """Return positional input filenames, preserving old string-style args."""
    filenames = args.filename
    if filenames is None:
        return []
    if isinstance(filenames, str):
        return [filenames]
    return list(filenames)


def _resolve_input_filename(filename):
    """Return an input file to process, or None when the argument should be ignored."""
    if Path(filename).is_file():
        if Path(filename).suffix.lower() in ("", ".rxt"):
            return filename
        return None

    candidate = filename + ".rxt"
    if Path(candidate).is_file():
        return candidate

    return None


def _command_line_for_file(args, filename):
    """Return the original command line rewritten for a single input file."""
    raw_filenames = set(_input_filenames(args))
    command = Path(sys.argv[0]).name or "iadp"
    tokens = [token for token in sys.argv[1:] if token not in raw_filenames]
    tokens.append(filename)
    return shlex.join([command, *tokens])


def _resolve_scattering_constraint(constraint, wavelength):
    """Resolve a constant or power-law scattering constraint."""
    if not (isinstance(constraint, tuple) and constraint and constraint[0] == "power"):
        return constraint

    if wavelength is None:
        raise argparse.ArgumentTypeError(
            "Commandline: power-law scattering (-F 'P ...') requires wavelength data or -L"
        )

    _, lambda0, mus0, gamma = constraint
    resolved = mus0 * np.power(np.asarray(wavelength, dtype=float) / lambda0, gamma)
    if np.ndim(resolved) == 0:
        return float(resolved)
    return resolved


def _slice_if_matching_length(value, mask):
    """Slice arrays that align with a wavelength mask; leave scalars unchanged."""
    if value is None or np.isscalar(value) or np.ndim(value) == 0:
        return value
    arr = np.asarray(value)
    if arr.shape[0] != mask.shape[0]:
        return value
    return arr[mask]


def _filter_experiment_by_wavelength(exp, limits):
    """Return a wavelength-filtered copy of an experiment."""
    if limits is None or exp.lambda0 is None or np.isscalar(exp.lambda0):
        return exp

    wave_min, wave_max = limits
    mask = (np.asarray(exp.lambda0) >= wave_min) & (np.asarray(exp.lambda0) <= wave_max)
    if not np.any(mask):
        raise argparse.ArgumentTypeError(f"Commandline: no wavelengths fall within {wave_min:g} to {wave_max:g}")

    filtered = copy.deepcopy(exp)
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
        "tolerance",
        "f_r",
        "max_mc_iterations",
        "wall_length_r",
        "wall_length_t",
        "wall_reflectance",
    ]
    for attr in exp_attrs:
        setattr(filtered, attr, _slice_if_matching_length(getattr(filtered, attr), mask))
    if getattr(filtered, "_row_nu_0", None) is not None:
        filtered._row_nu_0 = _slice_if_matching_length(filtered._row_nu_0, mask)  # pylint: disable=protected-access
    if getattr(filtered, "_row_quad_pts", None) is not None:
        # pylint: disable-next=protected-access
        filtered._row_quad_pts = _slice_if_matching_length(filtered._row_quad_pts, mask)
    if getattr(filtered, "_row_baffles", None) is not None:
        # pylint: disable-next=protected-access
        filtered._row_baffles = _slice_if_matching_length(filtered._row_baffles, mask)

    sample_attrs = ["d", "n", "n_above", "n_below", "d_above", "d_below", "b_above", "b_below"]
    for attr in sample_attrs:
        setattr(filtered.sample, attr, _slice_if_matching_length(getattr(filtered.sample, attr), mask))

    for sphere_name in ["r_sphere", "t_sphere"]:
        sphere = getattr(filtered, sphere_name)
        if sphere is None:
            continue
        sphere.set_unchecked(
            _slice_if_matching_length(sphere.r_wall, mask), _slice_if_matching_length(sphere.r_std, mask)
        )

    return filtered


def _discover_mc_lost_binary():
    """Return the `mc_lost` binary from the C version of iad, if there is one."""
    return iadpython.mc_lost.find_mc_lost()


def _uses_sphere(exp):
    """Return True when an experiment has any sphere-corrected rows."""
    num_spheres = getattr(exp, "num_spheres", 0)
    if np.isscalar(num_spheres):
        return num_spheres > 0
    return bool(np.any(np.asarray(num_spheres) > 0))


def _configure_mc_lost(exp):
    """Attach the MC lost-light binary when the experiment can use it."""
    if not _uses_sphere(exp):
        return
    if np.all(np.asarray(exp.max_mc_iterations) <= 0):
        # port walls still change the largest possible M_R
        if np.any(np.asarray(exp.wall_length_r) > 0) or np.any(np.asarray(exp.wall_length_t) > 0):
            exp.mc_lost_path = _discover_mc_lost_binary()
        return

    exp.mc_lost_path = _discover_mc_lost_binary()
    if exp.mc_lost_path is None:
        raise RuntimeError(
            "mc_lost binary not found. Build it with: cd iad && make mc_lost.  "
            "Use -M 0 to ignore light lost out the sides."
        )


def _point_value(value, index=None):
    """Return a scalar value for a single row."""
    if value is None or np.isscalar(value) or np.ndim(value) == 0:
        return value
    if index is None:
        arr = np.asarray(value)
        if arr.size == 1:
            return arr.reshape(-1)[0]
        return value
    return value[index]


def add_sample_constraints(exp, args):
    """Apply command-line constraints to the sample."""
    if args.thickness is not None:
        exp.sample.d = args.thickness

    if args.slide_thickness is not None:
        exp.sample.d_above = args.slide_thickness
        exp.sample.d_below = args.slide_thickness

    if args.E is not None:
        exp.sample.b_above = args.E
        exp.sample.b_below = args.E

    if args.nslab is not None:
        exp.sample.n = args.nslab

    if args.nslide is not None:
        exp.sample.n_above = args.nslide
        exp.sample.n_below = args.nslide
        # the file describes no slides, but there are some
        if args.slide_thickness is None and "D" not in _input_column_labels(exp):
            exp.sample.d_above = exp.sample.d_above or 1
            exp.sample.d_below = exp.sample.d_below or 1

    if args.G is not None:
        # slides not removed keep the index from the file or from -N
        if args.G in "nf":
            exp.flip_sample = True
        if args.G in "0bf":
            exp.sample.n_above, exp.sample.d_above, exp.sample.b_above = 1, 0, 0
        if args.G in "0tn":
            exp.sample.n_below, exp.sample.d_below, exp.sample.b_below = 1, 0, 0

    if args.i is not None:
        if args.i < 0 or args.i >= 90:
            raise argparse.ArgumentTypeError("Commandline: Bad argument to -i, must be at least 0 and less than 90")
        exp.sample.nu_0 = np.cos(np.radians(args.i))
        exp._row_nu_0 = None  # pylint: disable=protected-access

    if args.q is None:
        exp.sample.quad_pts = 8  # becomes 12 for oblique incidence
    else:
        if args.q % 4:
            raise argparse.ArgumentTypeError("Commandline: Number of quadrature points must be a multiple of 4")
        if exp.sample.nu_0 != 1 and args.q % 12:
            raise argparse.ArgumentTypeError("Commandline: Quadrature must be 12, 24, 36,... for oblique incidence")
        exp.sample.quad_pts = args.q
        exp._row_quad_pts = None  # pylint: disable=protected-access


def add_experiment_constraints(exp, args):
    """Apply command-line constraints to the experiment."""

    def cli_sphere_to_object(values, refl):
        """Convert `-1`/`-2` CLI sphere values to a Sphere object."""
        sphere_d, sample_d, entrance_d, detector_d, wall_r = values
        if not 0 <= wall_r <= 1:
            raise argparse.ArgumentTypeError(f"Commandline: sphere wall reflectance {wall_r:g} is not between 0 and 1")
        sphere = iadpython.Sphere(
            sphere_d,
            sample_d,
            d_third=entrance_d,
            d_detector=detector_d,
            r_std=1.0,
            r_wall=wall_r,
            refl=refl,
        )
        sphere.baffle = True
        return sphere

    if args.S is not None:
        exp.num_spheres = args.S

    if args.r_sphere is not None:
        exp.r_sphere = cli_sphere_to_object(args.r_sphere, refl=True)
        exp.t_sphere = cli_sphere_to_object(args.r_sphere, refl=False)
        if args.S is None:
            exp.num_spheres = 1

    if args.t_sphere is not None:
        exp.t_sphere = cli_sphere_to_object(args.t_sphere, refl=False)
        if args.S is None:
            exp.num_spheres = 2

    if getattr(args, "w", None) is not None and (args.r_sphere is not None or args.t_sphere is not None):
        raise argparse.ArgumentTypeError("Commandline: -w cannot be used with -1 or -2, which include it. omit.")

    if getattr(args, "W", None) is not None and (args.r_sphere is not None or args.t_sphere is not None):
        raise argparse.ArgumentTypeError("Commandline: -W cannot be used with -1 or -2, which include it. omit.")

    if args.diameter is not None:
        exp.d_beam = args.diameter

    if args.r is not None:
        if args.r > 1 and np.all(np.asarray(exp.num_spheres) == 0):
            raise argparse.ArgumentTypeError(f"Commandline: -r {args.r:g} is not between 0 and 1")
        exp.m_r = args.r

    if args.t is not None:
        exp.m_t = args.t

    if args.u is not None:
        exp.m_u = args.u

    rstd_r = getattr(args, "R", None)
    rstd_t = getattr(args, "T", None)
    if rstd_r is not None:
        if exp.r_sphere is not None:
            exp.r_sphere.r_std = rstd_r

    if rstd_t is not None:
        if exp.t_sphere is not None:
            exp.t_sphere.r_std = rstd_t

    if getattr(args, "w", None) is not None and exp.r_sphere is not None:
        exp.r_sphere.r_wall = args.w
        # both measurements when one sphere is used at a time
        if np.ndim(exp.num_spheres) > 0:
            exp.t_sphere.set_unchecked(r_wall=np.where(exp.num_spheres == 1, args.w, exp.t_sphere.r_wall))
        elif exp.num_spheres == 1:
            exp.t_sphere.r_wall = args.w

    if getattr(args, "W", None) is not None and exp.t_sphere is not None:
        exp.t_sphere.r_wall = args.W

    if getattr(args, "y", None) is not None:
        exp.wall_length_r = args.y

    if getattr(args, "Y", None) is not None:
        exp.wall_length_t = args.Y

    if getattr(args, "K", None) is not None:
        exp.wall_reflectance = args.K

    if getattr(args, "H", None) is not None:
        r_baffle = args.H in (1, 3)
        t_baffle = args.H in (2, 3)
        exp._row_baffles = None  # pylint: disable=protected-access
        if exp.r_sphere is not None:
            exp.r_sphere.baffle = r_baffle
        if exp.t_sphere is not None:
            exp.t_sphere.baffle = t_baffle

    if getattr(args, "L", None) is not None:
        exp.lambda0 = args.L


def add_analysis_constraints(exp, args):
    """Apply command-line constraints to the analysis."""
    # constraints on analysis
    if args.albedo is not None:
        exp.default_a = args.albedo

    if args.b is not None:
        exp.default_b = args.b

    if args.g is not None:
        exp.default_g = args.g

    if args.mua is not None:
        exp.default_mua = args.mua

    if args.mus is not None:
        exp.default_mus = _resolve_scattering_constraint(args.mus, exp.lambda0)

    if getattr(args, "musp", None) is not None:
        exp.default_musp = args.musp

    exp.scale_constraints()

    if args.f_r is not None:
        exp.fraction_of_rc_in_mr = args.f_r

    if args.f_t is not None:
        exp.fraction_of_tc_in_mt = args.f_t

    if getattr(args, "f_wall", None) is not None:
        exp.f_r = args.f_wall

    if getattr(args, "error", None) is not None:
        exp.tolerance = args.error

    if args.M is not None:
        exp.max_mc_iterations = args.M

    if args.p is not None:
        exp.n_photons = args.p

    if getattr(args, "x", None) is not None:
        exp.debug_level = args.x

    if getattr(args, "s", None) is not None:
        exp.search_override = iadpython.SEARCH_CODE_TO_NAME[args.s]

    exp.verbosity = getattr(args, "V", 2)

    if getattr(args, "X", False):
        exp.method = "comparison"


def forward_calculation(exp):
    """Do a forward calculation."""
    mu_s = exp.default_mus
    if mu_s is None and exp.default_musp is not None:
        mu_s = exp.default_musp / max(1.0 - (exp.default_g or 0), 1e-6)

    # set albedo
    if exp.default_a is None:
        if mu_s is None:
            exp.sample.a = 0
        elif exp.default_mua is None:
            exp.sample.a = 1
        else:
            exp.sample.a = mu_s / (exp.default_mua + mu_s)
    else:
        exp.sample.a = exp.default_a

    # set optical thickness
    if exp.default_b is None:
        if exp.sample.d is None:
            exp.sample.b = float("inf")
        elif exp.sample.a == 0:
            if exp.default_mua is None:
                exp.sample.b = float("inf")
            else:
                exp.sample.b = exp.default_mua * exp.sample.d
        elif mu_s is None:
            exp.sample.b = float("inf")
        else:
            exp.sample.b = mu_s / exp.sample.a * exp.sample.d
    else:
        exp.sample.b = exp.default_b

    # set scattering anisotropy
    if exp.default_g is None:
        exp.sample.g = 0
    else:
        exp.sample.g = exp.default_g

    print(exp.sample)

    num_spheres = int(exp.num_spheres) if np.isscalar(exp.num_spheres) else 0
    if num_spheres > 0:
        if exp.max_mc_iterations > 0 and exp.beam_hits_port_wall():
            raise argparse.ArgumentTypeError("Commandline: the tilted beam hits the wall of a sample port")
        print()
        print("Sphere properties (%d sphere%s)" % (num_spheres, "" if num_spheres == 1 else "s"))
        if exp.r_sphere is not None:
            _print_forward_sphere_block(exp, "Reflection sphere", reflection=True)
        if num_spheres == 2 and exp.t_sphere is not None:
            _print_forward_sphere_block(exp, "Transmission sphere", reflection=False)

    ur1, ut1, uru, utu = exp.sample.rt()
    ru, tu = exp.sample.unscattered_rt()
    print("Calculated quantities")
    print("   R total         = %.3f" % ur1)
    print("   R scattered     = %.3f" % (ur1 - ru))
    print("   R unscattered   = %.3f" % ru)
    print("   T total         = %.3f" % ut1)
    print("   T scattered     = %.3f" % (ut1 - tu))
    print("   T unscattered   = %.3f" % tu)

    if num_spheres > 0:
        _populate_grid_lost_light(exp)
        m_r, m_t = exp.measured_rt_from_raw(ur1, ut1, uru, utu, include_lost=True, debug_sphere=False)
        print("   M_R (sphere)    = %.4f" % m_r)
        print("   M_T (sphere)    = %.4f" % m_t)
    sys.exit(0)


def _print_forward_sphere_block(exp, title, reflection):
    """Print sphere properties for the -z forward calculation output."""
    sphere = exp.r_sphere if reflection else exp.t_sphere
    baffle_text = "has a baffle" if bool(getattr(sphere, "baffle", False)) else "has no baffle"
    third_label = "entrance port diameter" if reflection else "  third port diameter"
    print("   %s %s between sample and detector" % (title, baffle_text))
    print("                      sphere diameter = %7.1f mm" % float(sphere.d))
    print("                 sample port diameter = %7.1f mm" % float(sphere.sample.d))
    print("               %s = %7.1f mm" % (third_label, float(sphere.third.d)))
    print("               detector port diameter = %7.1f mm" % float(sphere.detector.d))
    print("                 detector reflectance = %7.1f %%" % (float(sphere.detector.uru) * 100))
    print("                     wall reflectance = %7.1f %%" % (float(sphere.r_wall) * 100))
    if exp.has_port_walls():
        length = exp.wall_length_r if reflection else exp.wall_length_t
        reflectance = sphere.r_wall if exp.wall_reflectance is None else exp.wall_reflectance
        print("                     port wall length = %7.1f mm" % float(length))
        print("                port wall reflectance = %7.1f %%" % (float(reflectance) * 100))
    print("                 calibration standard = %7.1f %%" % (float(sphere.r_std) * 100))


def _header_scalar(value, default=0.0):
    """Return a scalar value suitable for one-line output headers."""
    if value is None:
        return default
    array = np.asarray(value)
    if array.ndim == 0:
        return array.item()
    return array.flat[0].item()


def _input_column_labels(exp):
    """Return compact `.rxt` input column labels, when available."""
    return getattr(exp, "input_column_labels", "") or ""


def _format_header_value(exp, label, fmt, value):
    """Format a header value or mark it as row-varying like CWEB iad."""
    if label and label in _input_column_labels(exp):
        return " (varies with input row)"
    return fmt % _header_scalar(value)


def _method_phrase(exp):
    """Return the CWEB wording for the measurement method."""
    method = getattr(exp, "method", "unknown")
    if method in ("substitution", 2):
        return " using the substitution (single-beam) method."
    if method in ("comparison", 1):
        return " using the comparison (dual-beam) method."
    return " using an unknown method."


def _sphere_attr(sphere, dotted_attr, default=0.0):
    """Return a possibly nested sphere attribute for header printing."""
    if sphere is None:
        return default
    value = sphere
    for attr in dotted_attr.split("."):
        value = getattr(value, attr)
    return value


def _print_sphere_header(exp, sphere_name, title, third_label):
    """Print one integrating-sphere block in the legacy output header."""
    sphere = getattr(exp, sphere_name)
    baffle = bool(_sphere_attr(sphere, "baffle", default=False))
    baffle_text = "has a baffle" if baffle else "has no baffle"
    if getattr(exp, "_row_baffles", None) is not None:
        baffle_text = "may have a baffle (varies with input row)"
    ignored = " (ignored since no spheres used)" if int(_header_scalar(exp.num_spheres)) == 0 else ""
    if "varies" not in baffle_text:
        baffle_text += " between sample and detector"
    print(f"# {title} sphere {baffle_text}{ignored}")
    print(f"#                      sphere diameter = {_header_scalar(_sphere_attr(sphere, 'd')):7.1f} mm")
    print(f"#                 sample port diameter = {_header_scalar(_sphere_attr(sphere, 'sample.d')):7.1f} mm")
    third_port_d = _header_scalar(_sphere_attr(sphere, "third.d"))
    if third_label == "entrance port diameter":
        print(f"#               entrance port diameter = {third_port_d:7.1f} mm")
    else:
        print(f"#                  third port diameter = {third_port_d:7.1f} mm")
    print(f"#               detector port diameter = {_header_scalar(_sphere_attr(sphere, 'detector.d')):7.1f} mm")
    detector_reflectance = _header_scalar(_sphere_attr(sphere, "detector.uru")) * 100
    wall_reflectance = _format_header_value(exp, "w", "%7.1f %%", _sphere_attr(sphere, "r_wall") * 100)
    print(f"#                 detector reflectance = {detector_reflectance:7.1f} %")
    print(f"#                     wall reflectance = {wall_reflectance}")
    has_column = any(label in _input_column_labels(exp) for label in "yY")
    if has_column or exp.wall_length_r > 0 or exp.wall_length_t > 0:
        label, attr = ("y", "wall_length_r") if sphere_name == "r_sphere" else ("Y", "wall_length_t")
        length = _format_header_value(exp, label, "%7.1f mm", getattr(exp, attr))
        reflectance = wall_reflectance
        if exp.wall_reflectance is not None:
            reflectance = _format_header_value(exp, "K", "%7.1f %%", np.asarray(exp.wall_reflectance) * 100)
        print(f"#                     port wall length = {length}")
        print(f"#                port wall reflectance = {reflectance}")
    if sphere_name == "r_sphere":
        standard = _format_header_value(exp, "R", "%7.1f %%", _sphere_attr(sphere, "r_std") * 100)
    else:
        standard = "%7.1f %%" % (_header_scalar(_sphere_attr(sphere, "r_std")) * 100)
    print(f"#                 calibration standard = {standard}")
    print("#")


def _fixed_input_description(exp):
    """Return the CWEB wording for fixed-column input files."""
    params = int(_header_scalar(getattr(exp, "num_measures", 0)))
    descriptions = {
        -1: "No M_R or M_T -- forward calculation",
        1: "Just M_R was measured",
        2: "M_R and M_T were measured",
        3: "M_R, M_T, and M_U were measured",
        4: "M_R, M_T, M_U, and r_w were measured",
        5: "M_R, M_T, M_U, r_w, and t_w were measured",
        6: "M_R, M_T, M_U, r_w, t_w, and r_std were measured",
        7: "M_R, M_T, M_U, r_w, t_w, r_std and t_std were measured",
    }
    return descriptions.get(params, "Something went wrong ... measures should be 1 to 7!")


def _print_input_description(exp):
    """Print the legacy input-column and measurement-method line."""
    labels = _input_column_labels(exp)
    if labels:
        label_text = "".join(f" {label} " for label in labels)
        print(f"# {len(labels)} input columns with LABELS:{label_text}{_method_phrase(exp)}")
    else:
        print(f"# {_fixed_input_description(exp)}{_method_phrase(exp)}")


def _print_sphere_correction_description(exp):
    """Print the legacy sphere-correction and incidence-angle line."""
    num_spheres = int(_header_scalar(exp.num_spheres))
    method = getattr(exp, "method", "unknown")
    if num_spheres == 0:
        description = "No sphere corrections were used"
    elif num_spheres == 1 and method in ("comparison", 1):
        description = "No sphere corrections were needed"
    elif num_spheres == 1:
        description = "Single sphere corrections were used"
    else:
        description = "Double sphere corrections were used"

    nu_0 = float(_header_scalar(getattr(exp.sample, "nu_0", 1.0), default=1.0))
    angle = int(np.degrees(np.arccos(np.clip(nu_0, -1.0, 1.0))))
    print(f"# {description} and light was incident at {angle} degrees from the normal.")


def _print_search_description(exp):
    """Print the active inverse-search description for the legacy header."""
    search = getattr(exp, "search_override", None)
    if search in (None, "auto"):
        search = getattr(exp, "search", "unknown")

    if search == "find_ab":
        print("# The inverse routine varied the albedo and optical depth.")
        print("# ")
        default_g = _header_scalar(exp.default_g, default=0.0)
        print(f"# Default single scattering anisotropy = {default_g:7.3f} ")
    elif search == "find_ag":
        print("# The inverse routine varied the albedo and anisotropy.")
        print("# ")
        if exp.default_b is not None:
            print(f"#                     Default (mu_t*d) = {_header_scalar(exp.default_b):7.3g}")
        else:
            print("# ")
    elif search == "find_a":
        print("# The inverse routine varied only the albedo.")
        print("# ")
        default_g = _header_scalar(exp.default_g, default=0.0)
        default_b = _header_scalar(exp.default_b, default=np.inf)
        print(f"# Default single scattering anisotropy is {default_g:7.3f}  and (mu_t*d) = {default_b:7.3g}")
    elif search in ("find_b", "find_b_no_absorption", "find_b_no_scattering"):
        print("# The inverse routine varied only the optical depth.")
        print("# ")
        default_g = _header_scalar(exp.default_g, default=0.0)
        if exp.default_a is not None:
            default_a = _header_scalar(exp.default_a)
            print(f"# Default single scattering anisotropy is {default_g:7.3f} and default albedo = {default_a:7.3g}")
        else:
            print(f"# Default single scattering anisotropy is {default_g:7.3f} ")
    elif search == "find_ba":
        print("# The inverse routine varied only the absorption.")
        print("# ")
        print(f"#                     Default (mu_s*d) = {_header_scalar(exp.default_bs, default=0.0):7.3g}")
    elif search == "find_bs":
        print("# The inverse routine varied only the scattering.")
        print("# ")
        print(f"#                     Default (mu_a*d) = {_header_scalar(exp.default_ba, default=0.0):7.3g}")
    else:
        print("# The inverse routine adapted to the input data.")
        print("# ")
        print("# ")


def _version_string():
    """Return version string for the file header.

    During development (version contains 'dev'), append the current date and time
    so that successive runs can be distinguished.  For release versions, use the
    plain version number, as `iad` does.
    """
    ver = iadpython.__version__
    if "dev" in ver:
        stamp = datetime.datetime.now().strftime("%H:%M on %-d %b %Y")
        return f"{ver} ({stamp})"
    return ver


def print_file_header(exp, command_line=None):
    """Print the CWEB-style metadata header for result files."""
    command_line = command_line or " ".join(sys.argv)
    print(f"# Inverse Adding-Doubling iadp {_version_string()} ")
    print(f"# {command_line} ")
    print(f"#                        Beam diameter = {_format_header_value(exp, 'B', '%7.1f mm', exp.d_beam)}")
    print(f"#                     Sample thickness = {_format_header_value(exp, 'd', '%7.3f mm', exp.sample.d)}")
    print(f"#                  Top slide thickness = {_format_header_value(exp, 'D', '%7.3f mm', exp.sample.d_above)}")
    print(f"#               Bottom slide thickness = {_format_header_value(exp, 'D', '%7.3f mm', exp.sample.d_below)}")
    print(f"#           Sample index of refraction = {_format_header_value(exp, 'n', '%7.4f mm', exp.sample.n)}")
    print(f"#        Top slide index of refraction = {_format_header_value(exp, 'N', '%7.4f mm', exp.sample.n_above)}")
    print(f"#     Bottom slide index of refraction = {_format_header_value(exp, 'N', '%7.4f mm', exp.sample.n_below)}")
    print("# ")
    print(
        "#  Percentage unscattered refl. in M_R = "
        f"{_format_header_value(exp, 'c', '%7.1f %%', exp.fraction_of_rc_in_mr * 100)}"
    )
    print(
        "# Percentage unscattered trans. in M_T = "
        f"{_format_header_value(exp, 'C', '%7.1f %%', exp.fraction_of_tc_in_mt * 100)}"
    )
    print("# ")
    _print_sphere_header(exp, "r_sphere", "Reflection", "entrance port diameter")
    _print_sphere_header(exp, "t_sphere", "Transmission", "third port diameter")
    _print_input_description(exp)
    _print_sphere_correction_description(exp)
    _print_search_description(exp)
    print(f"#                 AD quadrature points = {_format_header_value(exp, 'q', '%3d', exp.sample.quad_pts)}")
    print(f"#             AD tolerance for success = {_format_header_value(exp, 'e', '%9.7f', exp.tolerance)}")
    print(f"#      MC tolerance for mu_a and mu_s' = {float(_header_scalar(exp.MC_tolerance)):9.5f} 1/mm")
    photons = int(_header_scalar(exp.n_photons)) if np.any(np.asarray(exp.max_mc_iterations) > 0) else 0
    print(f"#  Photons used to estimate lost light =   {photons:d}")
    print("#")


def print_results_header(debug_lost_light=False, uncertainty=None):
    """Print the header for results to stdout."""
    errors = uncertainty is not None and not debug_lost_light
    print(
        "#     \tMeasured \t   M_R   \tMeasured \t   M_T   \tEstimated\tEstimated\tEstimated",
        end="",
    )
    if debug_lost_light:
        print(
            "\t  Lost   \t  Lost   \t  Lost   \t  Lost   \t   MC    \t   IAD   \t  Error  ",
            end="",
        )
    if errors:
        print("\t   \t  Error  \t  Error  \t  Error  ", end="")
    print()

    print(
        "##wave\t   M_R   \t   fit   \t   M_T   \t   fit   \t  mu_a   \t  mu_s'  \t    g    ",
        end="",
    )
    if debug_lost_light:
        print(
            "\t   UR1   \t   URU   \t   UT1   \t   UTU   \t    #    \t    #    \t  State  ",
            end="",
        )
    if errors:
        print("\t   \t  mu_a   \t  mu_s'  \t    g    ", end="")
    print()

    print(
        "# [nm]\t  [---]  \t  [---]  \t  [---]  \t  [---]  \t  1/mm   \t  1/mm   \t  [---]  ",
        end="",
    )
    if debug_lost_light:
        print(
            "\t  [---]  \t  [---]  \t  [---]  \t  [---]  \t  [---]  \t  [---]  \t  [---]  ",
            end="",
        )
    if errors:
        print("\t   \t  1/mm   \t  1/mm   \t  [---]  ", end="")
    print()


def print_debug_data_point(exp):
    """Emit the CWEB-style data-point banner used by debug modes."""
    if not getattr(exp, "debug_level", 0):
        return

    print("\n-------------------NEXT DATA POINT---------------------", file=sys.stderr)
    if exp.lambda0 not in (None, 0):
        print(f"lambda={float(exp.lambda0):6.1f} ", end="", file=sys.stderr)
    m_r = 0.0 if exp.m_r is None else float(exp.m_r)
    m_t = 0.0 if exp.m_t is None else float(exp.m_t)
    print(f"MR={m_r:8.5f} MT={m_t:8.5f}\n", file=sys.stderr)


def _minimum_mr_mt(exp):
    """Return the CWEB minimum possible `M_R/M_T` estimate for a point."""
    original_abg = (exp.sample.a, exp.sample.b, exp.sample.g)
    original_debug = exp.debug_level
    try:
        exp.sample.a = 0.0
        known = exp.known_values()
        if known["b"] is not None:
            exp.sample.b = known["b"]
        elif exp.m_u is not None and exp.m_u > 0:
            exp.sample.b = exp.what_is_b()
        else:
            exp.sample.b = np.inf
        exp.sample.g = 0.0 if known["g"] is None else known["g"]
        exp.debug_level &= ~iadpython.DEBUG_EVERY_CALC
        ur1, ut1, uru, utu = exp.sample.rt()
        return exp.measured_rt_from_raw(ur1, ut1, uru, utu, include_lost=False, debug_sphere=False)
    finally:
        exp.sample.a, exp.sample.b, exp.sample.g = original_abg
        exp.debug_level = original_debug


def _sphere_is_bad(exp):
    """Return True when the description of a sphere is impossible."""
    spheres = (exp.r_sphere, exp.t_sphere) if exp.num_spheres else ()
    return any(sphere is not None and not sphere.is_possible() for sphere in spheres)


def _ports_are_bad(exp):
    """Return True when the beam or the ports are impossible, as in CWEB `measure_OK()`."""
    if exp.num_spheres == 0 or exp.r_sphere is None or exp.t_sphere is None:
        return False
    beam = exp.d_beam
    entrance = exp.r_sphere.third.d
    leave = exp.t_sphere.third.d
    if beam <= 0 or beam >= exp.r_sphere.sample.d or beam >= exp.t_sphere.sample.d:
        return True
    if beam > entrance * (1 + 1e-9):
        return True
    # if the exit port holds the standard, then there is only a warning
    if exp.fraction_of_tc_in_mt == 0 and 0 < leave * (1 + 1e-9) < beam:
        return True
    if exp.beam_hits_port_wall():
        return True
    return exp.num_spheres == 2 and not np.isclose(exp.r_sphere.sample.d, exp.t_sphere.sample.d, rtol=1e-6, atol=0)


def _exceeds(value, limit, tolerance):
    """Return True when value is larger than limit by more than the error allowed in a fit.

    Measurements are rounded, and those of a clear or white sample are exactly at a limit.
    """
    return value > limit + max(limit, 0.01) * tolerance**0.5


def _clear_sample_limits(exp):
    """Return the largest possible `M_T` and `M_U` when there are fewer than two spheres."""
    original = (exp.sample.a, exp.sample.b, exp.sample.g, exp.debug_level)
    try:
        exp.debug_level &= ~iadpython.DEBUG_EVERY_CALC
        exp.sample.a, exp.sample.b, exp.sample.g = 0.0, 0.0, 0.0
        nu_inside = iadpython.cos_snell(1, exp.sample.nu_0, exp.sample.n)
        r_u, t_u = iadpython.specular_rt(
            exp.sample.n_above,
            exp.sample.n,
            exp.sample.n_below,
            0,
            nu_inside,
            exp.sample.b_above,
            exp.sample.b_below,
        )
        if exp.num_spheres == 2:
            return None, t_u
        # all of the transmitted light is unscattered, or all of it is scattered
        unscattered = exp.measured_rt_from_raw(r_u, t_u, 1.0, 0.0, include_lost=False, debug_sphere=False)[1]
        exp.sample.b = np.inf
        scattered = exp.measured_rt_from_raw(r_u, t_u, 1.0, 0.0, include_lost=False, debug_sphere=False)[1]
        return max(float(unscattered), float(scattered)), t_u
    finally:
        exp.sample.a, exp.sample.b, exp.sample.g, exp.debug_level = original


def _input_error(exp):
    """Return why a row cannot be inverted, with the same tests in the same order as CWEB `measure_OK()`."""
    # pylint: disable=too-many-return-statements
    m_r = 0.0 if exp.m_r is None else float(exp.m_r)
    m_t = 0.0 if exp.m_t is None else float(exp.m_t)
    m_u = 0.0 if exp.m_u is None else float(exp.m_u)

    if np.isnan([m_r, m_t, m_u]).any():
        return InputError.NOT_A_NUMBER

    max_mt, max_mu = _clear_sample_limits(exp)
    if m_t < 0:
        return InputError.MT_TOO_SMALL
    if _exceeds(m_t, 1, exp.tolerance) or (max_mt is not None and _exceeds(m_t, max_mt, exp.tolerance)):
        return InputError.MT_TOO_BIG

    if m_r < 0:
        return InputError.MR_TOO_SMALL
    if m_r > 1 and _exceeds(m_r, exp.largest_m_r(), exp.tolerance):
        return InputError.MR_TOO_BIG

    if m_u < 0:
        return InputError.MU_TOO_SMALL
    if _exceeds(m_u, max_mu, exp.tolerance):
        return InputError.MU_TOO_BIG
    # M_T measured with a sphere may be smaller because it is relative to a standard
    if exp.num_spheres == 0 and exp.m_t is not None and _exceeds(exp.fraction_of_tc_in_mt * m_u, m_t, exp.tolerance):
        return InputError.MU_TOO_BIG

    if exp.m_r is not None and _exceeds(float(_minimum_mr_mt(exp)[0]), m_r, exp.tolerance):
        return InputError.MR_TOO_SMALL

    # readings with a sphere are relative to a standard and may add up to more than one
    if exp.num_spheres == 0 and _exceeds(m_r + (m_u if exp.m_t is None else m_t), 1, exp.tolerance):
        return InputError.TOO_MUCH_LIGHT

    if _sphere_is_bad(exp):
        return InputError.BAD_SPHERE
    if _ports_are_bad(exp):
        return InputError.BAD_PORTS
    return InputError.NO_ERROR


def _cannot_be_inverted(exp):
    """Return True when a row should be reported without searching."""
    return _input_error(exp) != InputError.NO_ERROR


def _search_error(exp):
    """Return why the search failed, or NO_ERROR if it did not."""
    if getattr(exp, "found", False):
        return InputError.NO_ERROR
    if exp.request_error == "disagree":
        return InputError.CONSTRAINTS_DISAGREE
    if exp.request_error is not None:
        return InputError.NOT_ENOUGH_KNOWN
    reason = getattr(exp, "lost_light_error", None)
    if reason == "unreachable":
        return InputError.LOST_LIGHT_OUT_OF_REACH
    if reason is not None:
        return InputError.LOST_LIGHT_FAILED
    return InputError.TOO_MANY_ITERATIONS


def _print_long_error(err):
    """Emit CWEB-style long search status text."""
    if err == InputError.TOO_MANY_ITERATIONS:
        print("Failed Search, too many iterations", file=sys.stderr)
    if err == InputError.MR_TOO_BIG:
        print("Failed Search, M_R is too big", file=sys.stderr)
    if err == InputError.MR_TOO_SMALL:
        print("Failed Search, M_R is too small", file=sys.stderr)
    if err == InputError.MT_TOO_BIG:
        print("Failed Search, M_T is too big", file=sys.stderr)
    if err == InputError.MT_TOO_SMALL:
        print("Failed Search, M_T is too small", file=sys.stderr)
    if err == InputError.MU_TOO_BIG:
        print("Failed Search, M_U is too big", file=sys.stderr)
    if err == InputError.MU_TOO_SMALL:
        print("Failed Search, M_U is too small", file=sys.stderr)
    if err == InputError.TOO_MUCH_LIGHT:
        print("Failed Search, M_R + M_T exceeds 1", file=sys.stderr)
        print("    M_U is used if M_T was not measured", file=sys.stderr)
    if err == InputError.NOT_A_NUMBER:
        print("Failed Search, a measurement is not a number", file=sys.stderr)
    if err == InputError.BAD_PORTS:
        print(
            "Failed Search, beam does not fit through a port or hits its wall, or sample ports differ", file=sys.stderr
        )
    if err == InputError.LOST_LIGHT_FAILED:
        print("Failed Search, nothing fits after correcting for lost light", file=sys.stderr)
    if err == InputError.LOST_LIGHT_OUT_OF_REACH:
        print("Failed Search, lost light puts the measurements out of reach", file=sys.stderr)
    if err == InputError.CONSTRAINTS_DISAGREE:
        print("Failed Search, the constraints contradict each other", file=sys.stderr)
    if err == InputError.NOT_ENOUGH_KNOWN:
        print("Failed Search, too little is known", file=sys.stderr)
    if err == InputError.BAD_SPHERE:
        print(
            "Failed Search, a sphere has a port that is too big or a reflectance not between 0 and 1", file=sys.stderr
        )
    if err == InputError.NO_ERROR:
        print("Successful Search", file=sys.stderr)
    print(file=sys.stderr)


def print_debug_search_status(exp):
    """Emit a CWEB-style long search status for debug modes."""
    err = _result_input_error(exp)
    _print_long_error(err)


def _result_input_error(exp):
    """Return and store the one-character result status for an inversion."""
    err = _input_error(exp)
    if err == InputError.NO_ERROR:
        err = _search_error(exp)
    exp.error = err.value
    return err


def _row_count(exp):
    """Return the number of scalar inversions represented by an experiment."""
    for value in [exp.lambda0, exp.m_r, exp.m_t, exp.m_u]:
        if value is not None and not np.isscalar(value) and np.ndim(value) > 0:
            return len(value)
    return 1


def _point_experiment(exp, index=None):
    """Create a scalar experiment for a single row of input data."""
    point = copy.deepcopy(exp)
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
        "tolerance",
        "f_r",
        "max_mc_iterations",
        "wall_length_r",
        "wall_length_t",
        "wall_reflectance",
    ]
    for attr in exp_attrs:
        setattr(point, attr, _point_value(getattr(exp, attr), index))

    sample_attrs = ["d", "n", "n_above", "n_below", "d_above", "d_below", "b_above", "b_below"]
    for attr in sample_attrs:
        setattr(point.sample, attr, _point_value(getattr(exp.sample, attr), index))

    for sphere_name in ["r_sphere", "t_sphere"]:
        sphere = getattr(point, sphere_name)
        source = getattr(exp, sphere_name)
        if sphere is None or source is None:
            continue
        sphere.set_unchecked(_point_value(source.r_wall, index), _point_value(source.r_std, index))

    row_nu_0 = getattr(exp, "_row_nu_0", None)
    if row_nu_0 is not None:
        point.sample.nu_0 = _point_value(row_nu_0, index)

    row_quad_pts = getattr(exp, "_row_quad_pts", None)
    if row_quad_pts is not None:
        quad_pts = int(_point_value(row_quad_pts, index))
        if point.sample.nu_0 != 1:
            quad_pts = 12 * ((quad_pts + 11) // 12)  # round up for oblique light
        point.sample.quad_pts = quad_pts

    row_baffles = getattr(exp, "_row_baffles", None)
    if row_baffles is not None:
        baffles = _point_value(row_baffles, index)
        point.r_sphere.baffle = baffles in (1, 3)
        point.t_sphere.baffle = baffles in (2, 3)

    # a slide without a thickness is not there
    if point.sample.d_above == 0:
        point.sample.n_above = 1
    if point.sample.d_below == 0:
        point.sample.n_below = 1

    constraints = [getattr(exp, "default_" + name) for name in ("a", "b", "g", "mua", "mus", "musp")]
    point.constraints_from_file = any(np.ndim(value) > 0 for value in constraints + [exp.sample.d])
    point.grid = exp.grid
    point.include_measurements = False
    return point


def _grid_filename(args):
    """Return the output filename for `-J` grid generation."""
    filenames = _input_filenames(args)
    if filenames:
        return str(Path(filenames[0]).with_suffix(".grid"))
    if args.out_fname:
        return str(Path(args.out_fname).with_suffix(".grid"))
    return "iad.grid"


def _populate_grid_lost_light(exp):
    """Find the lost light for a scalar grid point."""
    losses = (0, 0, 0, 0, 0)
    exp.wall_effect = None
    if exp.max_mc_iterations > 0 and exp.num_spheres > 0 and exp.mc_lost_path is not None:
        s = exp.sample
        exp._find_wall_effect()  # pylint: disable=protected-access
        losses = exp._lost_light(s.a, s.b, s.g)  # pylint: disable=protected-access
    exp.ur1_lost, exp.ut1_lost, exp.uru_lost, exp.utu_lost, exp.uru_t_lost = losses


def _write_grid_file(exp, args):
    """Write a CWEB-style `.grid` file for a scalar experiment."""
    grid_name = _grid_filename(args)
    aa = [0, 0.8, 0.9, 0.95, 0.98, 0.99, 1.0]
    bb = [0, 0.2, 0.5, 1.0, 3.0, 10.0, 100]
    g_value = exp.default_g if exp.default_g is not None else exp.sample.g

    with Path(grid_name).open("w", encoding="utf-8") as grid:
        print(f"# g={g_value:6.4f}", file=grid)
        print("#    a'          b'          g           M_R         M_T", file=grid)
        for aprime in aa:
            for bprime in bb:
                point = copy.deepcopy(exp)
                point.ur1_lost = 0
                point.ut1_lost = 0
                point.uru_lost = 0
                point.utu_lost = 0
                point.sample.g = g_value
                point.sample.a = aprime / max(1 - g_value + aprime * g_value, 1e-12)
                point.sample.b = bprime / max(1 - point.sample.a * g_value, 1e-12)
                _populate_grid_lost_light(point)
                m_r, m_t = point.measured_rt()
                print(
                    f"{aprime:10.5f}, {bprime:10.5f}, {g_value:10.5f}, {m_r:10.5f}, {m_t:10.5f}",
                    file=grid,
                )


def print_result_row(exp, line=0, debug_lost_light=False, err=None, uncertainty=None):
    """Print one scalar result row.

    The errors follow the mark so that programs that read the other columns still work.
    """
    if err is None:
        err = _result_input_error(exp)
    if _cannot_be_inverted(exp) or exp.request_error is not None:
        m_r_fit, m_t_fit = 0.0, 0.0
    else:
        original_debug = getattr(exp, "debug_level", 0)
        try:
            exp.debug_level = 0
            m_r_fit, m_t_fit = exp.measured_rt()
        finally:
            exp.debug_level = original_debug
    wavelength = exp.lambda0
    mu_a, _, mu_sp = exp.coefficients()
    mu_a = min(float(mu_a), 199.9999)
    mu_sp = min(float(mu_sp), 999.9999)
    m_r = 0.0 if exp.m_r is None else float(exp.m_r)
    m_t = 0.0 if exp.m_t is None else float(exp.m_t)

    if wavelength not in (None, 0):
        print(f"{float(wavelength):6.1f}", end="\t")
    else:
        print(f"{line:6d}", end="\t")

    print(f"{m_r: 9.4f}\t{m_r_fit: 9.4f}\t{m_t: 9.4f}\t{m_t_fit: 9.4f}\t", end="")
    print(f"{mu_a: 9.4f}\t{mu_sp: 9.4f}\t{float(exp.sample.g): 9.4f}", end="")

    if debug_lost_light:
        print(
            f"\t{exp.ur1_lost: 8.4f}\t{exp.uru_lost: 8.4f}\t{exp.ut1_lost: 8.4f}\t{exp.utu_lost: 8.4f}"
            f"\t{exp._mc_iterations: 3d}\t{exp.iterations: 3d}\t  {what_char(err)}",  # pylint: disable=protected-access
            end="",
        )
    else:
        print(f"\t {what_char(err)} ", end="")
        if uncertainty is not None:
            errors = exp.estimate_errors(uncertainty) if err == InputError.NO_ERROR else [np.nan] * 3
            print("".join(f"\t{x: 9.5f}" for x in errors), end="")
    print()


def _warn_exit_port(exp, forward=False):
    """Warn if the exit port does not suit the unscattered light.

    If the light is lost (`-C 0`), then all of it must fit through an open port.  If it is
    collected, then the standard in the port is assumed to reflect the entire beam.

    Args:
        exp: experiment for a single measurement
        forward: True if `M_T` will be calculated instead of read

    Returns:
        True if there was a reason to print a warning
    """
    if exp.t_sphere is None or not exp.num_spheres or exp.method in ("comparison", 1):
        return False
    if not forward and exp.num_spheres != 2 and not exp.m_t:
        return False

    d_exit = exp.t_sphere.third.d
    is_open = exp.fraction_of_tc_in_mt == 0
    is_narrow = 0 < d_exit * (1 + 1e-9) < exp.d_beam
    if is_open and d_exit == 0:
        lines = (
            "Warning: -C 0 means unscattered light leaves through the exit port,",
            "    but the exit port of the transmission sphere is closed (0 mm).",
            "    This light is discarded.  Use -C 1 if the port was closed, or",
            "    give the diameter of the exit port if it was open.",
        )
    elif is_open and is_narrow:
        lines = (
            "Warning: -C 0 means unscattered light leaves through the exit port,",
            f"    but the beam ({exp.d_beam:.1f} mm) is wider than the exit port ({d_exit:.1f} mm).",
            "    Some of this light would stay in the sphere.  Check the diameters",
            "    of the beam and the exit port.",
        )
    elif is_narrow:
        lines = (
            f"Warning: the beam ({exp.d_beam:.1f} mm) is wider than the exit port ({d_exit:.1f} mm).",
            "    All the unscattered light is assumed to be reflected by the standard in",
            "    the exit port (r_std), but some of it hits the wall around the port (r_w).",
        )
    else:
        return False

    if exp.verbosity > 0:
        print("\n".join(lines), file=sys.stderr)
    return True


def _warn_port_wall(exp):
    """Warn if the walls of the sample ports are ignored, and return True if they are."""
    if not (exp.wall_length_r > 0 or exp.wall_length_t > 0):
        return False
    if exp.num_spheres > 0 and exp.max_mc_iterations > 0:
        return False
    if exp.verbosity > 0:
        reason = "-M 0 turns off lost light" if exp.num_spheres > 0 else "no spheres are used"
        print(f"Warning: the port walls (-y and -Y) are ignored because {reason}.", file=sys.stderr)
    return True


def _invert_point(point):
    """Find the optical properties for one measurement, or set them to zero."""
    a, b, g = 0.0, 0.0, 0.0
    if not _cannot_be_inverted(point):
        a, b, g = point.invert_rt()
        if point.request_error is not None:
            a, b, g = 0.0, 0.0, 0.0
        if point.request_error == "disagree" and not point.constraints_from_file:
            raise argparse.ArgumentTypeError(
                "Commandline: the values for a, b, g, mu_a, mu_s, or mu_s' contradict each other"
            )
    point.sample.a, point.sample.b, point.sample.g = a, b, g


def _is_unsettled(exp):
    """Return True for a row marked `*` that has lost light that was still changing."""
    return bool(exp.found) and not exp.lost_light_settled


def _warn_unsettled(unsettled, rows, verbosity):
    """Say how many rows were stopped by `-M` while the lost light was still changing."""
    if unsettled and verbosity > 0:
        print(
            f"\nWarning: lost light was still changing in {unsettled} of {rows} rows when the limit on\n"
            "    iterations (-M) was reached.  These rows may be wrong although marked '*'.",
            file=sys.stderr,
        )


def _warn_extra(exp):
    """Say when more is known than needed, and return True if it was."""
    if exp.extra <= 0 or exp.verbosity <= 0:
        return False
    print("More is known than needed to find a, b, and g.  The errors in M_R and M_T are", file=sys.stderr)
    print("    minimized together, and '*' means that everything given is matched.", file=sys.stderr)
    return True


def invert_file(exp, args):
    """Process an entire .rxt file."""
    # determine the output file name
    if args.out_fname is None:
        filename = _input_filenames(args)[0]
        if Path(filename).suffix == ".rxt":
            args.out_fname = str(Path(filename).with_suffix(".txt"))
        else:
            args.out_fname = filename + ".txt"

    exp = _filter_experiment_by_wavelength(exp, getattr(args, "l", None))
    n_rows = _row_count(exp)
    debug_lost_light = bool(exp.debug_level & iadpython.DEBUG_LOST_LIGHT)
    uncertainty = getattr(args, "U", None)
    last_point = None
    warned = False
    warned_wall = False
    warned_extra = args.z
    unsettled = 0
    start_time = time.time()
    global COUNTER  # pylint: disable=global-statement
    COUNTER = 0

    with Path(args.out_fname).open("w", encoding="utf-8") as output_stream, redirect_stdout(output_stream):
        if exp.verbosity > 0:
            print_file_header(exp, command_line=getattr(args, "command_line", None))
            print_results_header(debug_lost_light, uncertainty)

        for i in range(n_rows):
            point = _point_experiment(exp, i)
            warned = warned or _warn_exit_port(point)
            warned_wall = warned_wall or _warn_port_wall(point)
            print_debug_data_point(point)
            _invert_point(point)
            exp.grid = point.grid
            warned_extra = warned_extra or _warn_extra(point)
            err = _result_input_error(point)
            print_result_row(point, line=i + 1, debug_lost_light=debug_lost_light, err=err, uncertainty=uncertainty)
            if point.debug_level:
                print_debug_search_status(point)
            else:
                print_dot(start_time, err, point.verbosity)
            last_point = point
            unsettled += _is_unsettled(point)

        if getattr(args, "J", False) and last_point is not None:
            _write_grid_file(last_point, args)
    _warn_unsettled(unsettled, n_rows, exp.verbosity)


def _join_negative_numbers(arguments):
    """Join options like `-p -300` to get `-p-300`.

    `argparse` thinks that -300 is an option because -1 and -2 are options.
    """
    joined = []
    for argument in arguments:
        if re.fullmatch(r"-\d*\.?\d+(e[-+]?\d+)?", argument) and argument not in ("-1", "-2") and joined:
            if re.fullmatch(r"-[A-Za-z]", joined[-1]):
                joined[-1] += argument
                continue
        joined.append(argument)
    return joined


def main():
    """Main command-line interface."""
    global ANY_ERROR  # pylint: disable=global-statement
    ANY_ERROR = False
    parser = build_parser()

    try:
        args = parser.parse_args(_join_negative_numbers(sys.argv[1:]))
        filenames = _input_filenames(args)

        if args.v:
            print_version(args.V)
            sys.exit(0)

        if args.z and args.U is not None:
            raise argparse.ArgumentTypeError("Commandline: -U cannot be used with -z because nothing is measured")

        # If there is a file, then read it, otherwise create a blank experiment
        if filenames:
            resolved_filenames = []
            for filename in filenames:
                resolved = _resolve_input_filename(filename)
                if resolved is not None:
                    resolved_filenames.append(resolved)
                    continue

                # Path("") is the current directory
                if filename and Path(filename).exists() and Path(filename).suffix != ".rxt":
                    continue

                raise argparse.ArgumentTypeError(f"Commandline: could not find {filename} or {filename}.rxt")

            if not resolved_filenames:
                sys.exit(0)

            if args.out_fname is not None and len(resolved_filenames) > 1:
                raise argparse.ArgumentTypeError("Commandline: -o cannot be used with multiple input files")

            multiple_input_files = len(resolved_filenames) > 1
            for i, filename in enumerate(resolved_filenames):
                command_line = _command_line_for_file(args, filename)
                if multiple_input_files:
                    if i > 0:
                        print(file=sys.stderr)
                    print(command_line, file=sys.stderr)

                file_args = copy.copy(args)
                file_args.filename = [filename]
                if multiple_input_files:
                    file_args.command_line = command_line
                exp = iadpython.read_rxt(filename)

                # update the search to include the command-line constraints
                add_sample_constraints(exp, file_args)
                add_experiment_constraints(exp, file_args)
                add_analysis_constraints(exp, file_args)

                _configure_mc_lost(exp)

                if getattr(exp, "method", "unknown") in ("comparison", 1):
                    if np.isscalar(exp.num_spheres) and exp.num_spheres == 2:
                        raise argparse.ArgumentTypeError(
                            "Commandline: Dual beam (-X) cannot be used with double integrating spheres."
                        )
                    if np.any(getattr(exp, "f_r", 0.0)):
                        raise argparse.ArgumentTypeError(
                            "Commandline: Dual beam (-X) cannot be used when -f is non-zero."
                        )

                if file_args.z:
                    point = _point_experiment(exp, 0)
                    _warn_exit_port(point, forward=True)
                    _warn_port_wall(point)
                    forward_calculation(exp)

                invert_file(exp, file_args)

            if ANY_ERROR and args.V > 1:
                print("\n", file=sys.stderr)
                print_error_legend()
            sys.exit(0)

        exp = iadpython.Experiment()

        # update the search to include the command-line constraints
        add_sample_constraints(exp, args)
        add_experiment_constraints(exp, args)
        add_analysis_constraints(exp, args)

        # follow iad behavior: sphere measurements default to substitution mode
        if np.isscalar(exp.num_spheres) and exp.num_spheres > 0 and getattr(exp, "method", "unknown") == "unknown":
            exp.method = "substitution"

        _configure_mc_lost(exp)

        if getattr(exp, "method", "unknown") in ("comparison", 1):
            if np.isscalar(exp.num_spheres) and exp.num_spheres == 2:
                raise argparse.ArgumentTypeError(
                    "Commandline: Dual beam (-X) cannot be used with double integrating spheres."
                )
            if np.any(getattr(exp, "f_r", 0.0)):
                raise argparse.ArgumentTypeError("Commandline: Dual beam (-X) cannot be used when -f is non-zero.")

        if args.z:
            _warn_exit_port(exp, forward=True)
            _warn_port_wall(exp)
            forward_calculation(exp)

        if (exp.m_r is None) and (exp.m_t is None) and (exp.m_u is None):
            raise argparse.ArgumentTypeError("Commandline: One measurement needed or use '-z' for forward calc.")

        both = exp.num_spheres == 2
        if exp.num_spheres > 0:
            for number, sphere, value in ((1, exp.r_sphere, exp.m_r), (2, exp.t_sphere, exp.m_t)):
                if sphere is None and (both or value is not None):
                    raise argparse.ArgumentTypeError(
                        f"Commandline: -S {exp.num_spheres} needs a description of the sphere, use -{number}"
                    )

        point = _point_experiment(_filter_experiment_by_wavelength(exp, getattr(args, "l", None)))
        _warn_exit_port(point)
        _warn_port_wall(point)
        print_debug_data_point(point)
        _invert_point(point)
        _warn_extra(point)
        debug_lost_light = bool(point.debug_level & iadpython.DEBUG_LOST_LIGHT)
        if point.verbosity > 0:
            print_results_header(debug_lost_light, args.U)
        err = _result_input_error(point)
        print_result_row(point, debug_lost_light=debug_lost_light, err=err, uncertainty=args.U)
        _warn_unsettled(_is_unsettled(point), 1, point.verbosity)
        if point.debug_level:
            print_debug_search_status(point)
        if getattr(args, "J", False):
            _write_grid_file(point, args)
        sys.exit(0)

    except (argparse.ArgumentTypeError, OSError, ValueError, RuntimeError, TypeError) as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
