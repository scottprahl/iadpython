# pylint: disable=invalid-name

"""
Wrapper for the mc_lost Monte Carlo binary that estimates lost light fractions.

The binary is part of the C version of iad, https://github.com/scottprahl/iad, and must be
built before use::

    cd iad && make mc_lost

It is found if that repository is next to the iadpython repository, if the environment
variable ``IAD_REPO`` gives its location, if the package ``iadpython-clib`` with the compiled
C code is installed, or if ``mc_lost`` is on the ``PATH``.

The ``mc_lost`` program simulates photon transport through a slab and integrating
sphere ports using Monte Carlo to determine how much light escapes without being
collected (lost light).  The four returned quantities are fractions of the
incident power:

- ``ur1_lost`` — lost collimated-incidence reflected light
- ``ut1_lost`` — lost collimated-incidence transmitted light
- ``uru_lost`` — lost diffuse-incidence reflected light  (0 when method != 'substitution')
- ``utu_lost`` — lost diffuse-incidence transmitted light (0 when method != 'substitution')

Typical usage::

    import iadpython

    lost = iadpython.mc_lost.run_mc_lost(
        a=0.5, b=1.0, g=0.0,
        n_sample=1.4, n_slide=1.0,
        d_port_r=10.0, d_port_t=10.0,
        d_beam=5.0, t_sample=1.0,
        n_photons=100_000,
        binary_path="/path/to/iad/mc_lost",
    )
    ur1_lost, ut1_lost, uru_lost, utu_lost = lost
"""

import functools
import importlib
import os
import pathlib
import shlex
import shutil
import subprocess
from typing import NamedTuple

import numpy as np

_PHOTON_SEED_MULTIPLIER = 1812433253
_PHOTON_SEED_MODULUS = 2**32


class WallEffect(NamedTuple):
    """What the port walls do to the measurements used for calibration.

    The wall of a sphere has some thickness, and so the sample port is a short cylinder.  From inside the
    sphere, the cylinder and whatever is behind it look like a flat surface with these reflectances.
    """

    standard_direct: float  # standard illuminated by the beam
    standard_diffuse: float  # standard illuminated by diffuse light
    empty_r: float = 0.0  # empty port of the reflection sphere
    empty_t: float = 0.0  # empty port of the transmission sphere
    joined_r: float = 0.0  # both ports empty and facing each other, seen from the reflection sphere
    joined_t: float = 0.0  # the same from the transmission sphere
    joined_through: float = 1.0  # diffuse light that passes through both ports


def iad_repository():
    """Return the directory that should have the C version of iad.

    This is the environment variable ``IAD_REPO`` or else the directory ``iad`` next to the
    iadpython repository.  It may not exist.
    """
    override = os.environ.get("IAD_REPO")
    if override:
        return pathlib.Path(override).resolve()
    return pathlib.Path(__file__).resolve().parents[2] / "iad"


def compiled_package():
    """Return the ``iadpython_clib`` package, or None if it is not installed.

    It has compiled copies of ``libiad`` and ``mc_lost``.  Use ``make clib`` in the C version of iad
    to create it.
    """
    try:
        return importlib.import_module("iadpython_clib")
    except ImportError:
        return None


def find_mc_lost():
    """Return the path to the ``mc_lost`` binary, or None if it cannot be found."""
    repo = iad_repository()
    for candidate in (repo / "mc_lost", repo / "src" / "mc_lost"):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    package = compiled_package()
    binary = None if package is None else package.mc_lost()
    return binary or shutil.which("mc_lost")


def advance_photon_seed(seed, photon_count):
    """Return the C mc_lost photon seed after ``photon_count`` launched photons."""
    return (pow(_PHOTON_SEED_MULTIPLIER, max(0, int(photon_count)), _PHOTON_SEED_MODULUS) * int(seed)) % (
        _PHOTON_SEED_MODULUS
    )


def run_mc_lost(
    a,
    b,
    g,
    *,
    n_sample=1.0,
    n_slide=1.0,
    d_port_r,
    d_port_t,
    d_beam=5.0,
    t_sample=1.0,
    t_slide=0.0,
    n_photons=100_000,
    seed=12345678,
    method="substitution",
    binary_path="mc_lost",
):
    """Call the mc_lost binary and return the four lost-light fractions.

    The binary must be built first::

        cd iad && make mc_lost

    Parameters
    ----------
    a : float
        Single-scattering albedo [0, 1].
    b : float
        Optical thickness (> 0).
    g : float
        Scattering anisotropy [-1, 1].
    n_sample : float
        Index of refraction of the slab (default 1.0).
    n_slide : float
        Index of refraction of the cover glass slides (default 1.0, i.e., no slide).
        The binary applies the same index to both the top and bottom slides.
    d_port_r : float
        Diameter of the reflection-sphere sample port in mm.
    d_port_t : float
        Diameter of the transmission-sphere sample port in mm.
        The mc_lost binary accepts a single port diameter; when the two values
        differ, the collimated lost fractions (ur1_lost, ut1_lost) are computed
        using d_port_r and the diffuse fractions (uru_lost, utu_lost) using
        d_port_t.  If both are equal, a single call is made.
    d_beam : float
        Beam diameter in mm (default 5.0).
    t_sample : float
        Physical thickness of the slab in mm (default 1.0).
    t_slide : float
        Physical thickness of the cover glass slides in mm (default 0.0,
        i.e., no slide).  Only meaningful when n_slide != 1.0.
    n_photons : int
        Total photon budget for the MC lost-light estimate (default 100 000).
        This matches CWEB ``MC_Lost``: half is used for collimated incidence and,
        for substitution measurements, half is used for diffuse incidence.
    seed : int
        Random seed passed to the mc_lost binary via ``-s``.  Use 0 to seed
        from the current time (non-reproducible).  Default 12345678.
    method : str
        'substitution' or 'comparison'.  When not 'substitution', uru_lost
        and utu_lost are forced to 0.0, mirroring the C implementation.
    binary_path : str
        Path to the mc_lost binary.  If only a name is given, the system PATH
        is searched.

    Returns:
    -------
    tuple[float, float, float, float]
        ``(ur1_lost, ut1_lost, uru_lost, utu_lost)``

    Raises:
    ------
    FileNotFoundError
        If the binary cannot be found.
    RuntimeError
        If the binary exits with a non-zero status or produces unexpected output.
    """

    def _call(d_port, seed_value, *, collimated_only=False, diffuse_only=False):
        """Build and run one mc_lost command; return the 12-float machine line."""
        leg_photons = max(1, int(n_photons) // 2)
        cmd = [
            binary_path,
            "-a",
            f"{float(a):.8g}",
            "-b",
            f"{float(b):.8g}",
            "-g",
            f"{float(g):.8g}",
            "-n",
            f"{float(n_sample):.8g}",
            "-N",
            f"{float(n_slide):.8g}",
            "-P",
            f"{float(d_port):.8g}",
            "-B",
            f"{float(d_beam):.8g}",
            "-t",
            f"{float(t_sample):.8g}",
            "-T",
            f"{float(t_slide):.8g}",
            "-p",
            str(leg_photons),
            "-s",
            str(int(seed_value)),
            "-m",
        ]
        if collimated_only:
            cmd += ["-C"]
        if diffuse_only:
            cmd += ["-D"]

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True,
            )
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"mc_lost binary not found at {shlex.quote(binary_path)!r}. " "Build it with: cd iad && make mc_lost"
            ) from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"mc_lost exited with status {exc.returncode}.\n" f"stderr: {exc.stderr.strip()}"
            ) from exc

        line = result.stdout.strip()
        parts = line.split()
        if len(parts) != 12:
            raise RuntimeError(f"Expected 12 values from mc_lost -m, got {len(parts)}: {line!r}")
        return [float(p) for p in parts]

    # a slide with the index of air is not there, and must not leave a gap where light escapes
    if n_slide == 1:
        t_slide = 0.0

    leg_photons = max(1, int(n_photons) // 2)
    substitution = str(method).lower() == "substitution"

    if d_port_r == d_port_t and substitution:
        # Single call: both ports identical, binary gives both launch types.
        values = _call(d_port_r, seed)
        ur1_lost = values[8]
        ut1_lost = values[9]
        uru_lost = values[10]
        utu_lost = values[11]
    else:
        # Ports differ, or diffuse launch is not needed: match CWEB's stream order.
        c_values = _call(d_port_r, seed, collimated_only=True)
        ur1_lost = c_values[8]
        ut1_lost = c_values[9]

        if substitution:
            diffuse_seed = advance_photon_seed(seed, leg_photons)
            d_values = _call(d_port_t, diffuse_seed, diffuse_only=True)
            uru_lost = d_values[10]
            utu_lost = d_values[11]
        else:
            uru_lost = 0.0
            utu_lost = 0.0

    if not substitution:
        uru_lost = 0.0
        utu_lost = 0.0

    return ur1_lost, ut1_lost, uru_lost, utu_lost


def iad_lost_light(
    a,
    b,
    g,
    *,
    n_sample=1.0,
    n_slides=(1.0, 1.0),
    d_ports,
    d_beam=5.0,
    t_sample=1.0,
    t_slides=(0.0, 0.0),
    b_slides=(0.0, 0.0),
    cos_angle=1.0,
    flip_sample=False,
    comparison=False,
    n_photons=100_000,
    seed=12345678,
    binary_path="mc_lost",
    wall_lengths=(0.0, 0.0),
    wall_reflectances=(1.0, 1.0),
    num_spheres=1,
):
    """Return the lost light that ``iad`` would use for this sample and these ports.

    This runs ``mc_lost -L``, which calls the same function as ``iad``.  The same
    arguments always give the same answer as ``iad``.

    Args:
        a: single scattering albedo
        b: optical thickness
        g: scattering anisotropy
        n_sample: index of refraction of the sample
        n_slides: index of refraction of the (top, bottom) slides, 1 for no slide
        d_ports: sample port diameter of the (reflection, transmission) spheres [mm]
        d_beam: beam diameter [mm]
        t_sample: thickness of the sample [mm]
        t_slides: thickness of the (top, bottom) slides [mm]
        b_slides: optical thickness of the (top, bottom) slides
        cos_angle: cosine of the angle of incidence in air
        flip_sample: True if the sample is turned over to measure transmission
        comparison: True for the comparison method, which has no diffuse losses
        n_photons: number of photons, or the time in milliseconds if negative
        seed: random seed, use 0 for a different one each time
        binary_path: path to the ``mc_lost`` program
        wall_lengths: length of the wall of the sample port of the (reflection, transmission) spheres [mm]
        wall_reflectances: reflectance of these two walls
        num_spheres: spheres used at the same time, which only matters when a port has a wall

    A loss is the total light from the sample less the light that gets to the sphere.  It can be negative
    when a port has a wall, because the wall reflects light too.

    Returns:
        (ur1_lost, ut1_lost, uru_lost, utu_lost, uru_t_lost).  The last is the diffuse
        reflected light lost by the transmission sphere.
    """
    options = {
        "-a": a,
        "-b": min(float(b), 1e9),
        "-g": g,
        "-n": n_sample,
        "-N": n_slides[0],
        "-j": n_slides[1],
        "-P": d_ports[0],
        "-Q": d_ports[1],
        "-B": d_beam,
        "-t": t_sample,
        "-T": t_slides[0],
        "-k": t_slides[1],
        "-E": b_slides[0],
        "-F": b_slides[1],
        "-i": np.degrees(np.arccos(np.clip(cos_angle, 0, 1))),
    }
    cmd = ["-L", "-p", str(int(n_photons)), "-s", str(int(seed))]
    for flag, value in options.items():
        cmd += [flag, repr(float(value))]
    if flip_sample:
        cmd.append("-f")
    if comparison:
        cmd.append("-X")
    if any(length > 0 for length in wall_lengths):
        cmd += _port_wall_options(wall_lengths, wall_reflectances, num_spheres)
    return _run_for_numbers(binary_path, cmd, 5)


def _port_wall_options(wall_lengths, wall_reflectances, num_spheres):
    """Return the ``mc_lost`` options that describe the port walls."""
    options = {"-y": wall_lengths[0], "-Y": wall_lengths[1], "-K": wall_reflectances[0], "-W": wall_reflectances[1]}
    words = ["-S", str(int(num_spheres))]
    for flag, value in options.items():
        words += [flag, repr(float(value))]
    return words


def _run_for_numbers(binary_path, options, count):
    """Run ``mc_lost`` and return the numbers that it prints."""
    cmd = [binary_path, *options]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"There is no mc_lost program at {binary_path!r}") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"mc_lost failed with status {exc.returncode}: {exc.stderr.strip()}") from exc

    numbers = result.stdout.split()
    if len(numbers) != count:
        raise RuntimeError(f"{binary_path} is too old.  Build it again with: cd iad && make mc_lost")
    return tuple(float(x) for x in numbers)


@functools.lru_cache(maxsize=1024)
def iad_wall_effect(
    r_std, d_ports, d_beam, wall_lengths, wall_reflectances, num_spheres=1, seed=12345678, binary_path="mc_lost"
):
    """Return what the port walls do to the calibration, as in `MC_Wall_Effect()` in CWEB.

    This takes about a second, but is usually the same for every row in a file.  Therefore the
    answers are saved, and the arguments must be numbers or tuples.

    Args:
        r_std: reflectance of the standard used for M_R
        d_ports: sample port diameter of the (reflection, transmission) spheres [mm]
        d_beam: beam diameter [mm]
        wall_lengths: length of the wall of the sample port of the (reflection, transmission) spheres [mm]
        wall_reflectances: reflectance of these two walls
        num_spheres: number of spheres used at the same time
        seed: random seed
        binary_path: path to the ``mc_lost`` program

    Returns:
        WallEffect
    """
    options = {"-R": r_std, "-P": d_ports[0], "-Q": d_ports[1], "-B": d_beam}
    cmd = ["-c", "-s", str(int(seed))]
    for flag, value in options.items():
        cmd += [flag, repr(float(value))]
    cmd += _port_wall_options(wall_lengths, wall_reflectances, num_spheres)
    return WallEffect(*_run_for_numbers(binary_path, cmd, 7))


def run_mc_lost_with_stderr(
    a,
    b,
    g,
    *,
    n_sample=1.0,
    n_slide=1.0,
    d_port_r,
    d_port_t,
    d_beam=5.0,
    t_sample=1.0,
    t_slide=0.0,
    n_photons=100_000,
    n_repeats=10,
    initial_seed=12345678,
    method="substitution",
    binary_path="mc_lost",
):
    """Run mc_lost n_repeats times and return the mean and standard error of the four lost-light fractions.

    Divides n_photons by n_repeats so that the total photon budget is preserved,
    then estimates the statistical uncertainty via the standard error of the mean.
    Each repeat uses a distinct seed: initial_seed, initial_seed+1, ..., initial_seed+n_repeats-1.
    Use initial_seed=0 to seed each run from the current time instead.

    Parameters
    ----------
    a, b, g, n_sample, n_slide, d_port_r, d_port_t, d_beam, t_sample, t_slide,
    n_photons, method, binary_path :
        Same as :func:`run_mc_lost`.
    n_repeats : int
        Number of independent mc_lost runs (default 10).  Each run uses
        ``n_photons // n_repeats`` photons.
    initial_seed : int
        Seed for the first run.  Subsequent runs use initial_seed+1, +2, etc.
        Use 0 to seed each run from the current time (non-reproducible).

    Returns:
    -------
    means : tuple[float, float, float, float]
        ``(ur1_lost, ut1_lost, uru_lost, utu_lost)`` — mean over all runs.
    stderrs : tuple[float, float, float, float]
        Standard error of the mean for each quantity.
    """
    n_per_run = max(1, int(n_photons) // n_repeats)
    results = []
    for i in range(n_repeats):
        run_seed = 0 if initial_seed == 0 else initial_seed + i
        results.append(
            run_mc_lost(
                a,
                b,
                g,
                n_sample=n_sample,
                n_slide=n_slide,
                d_port_r=d_port_r,
                d_port_t=d_port_t,
                d_beam=d_beam,
                t_sample=t_sample,
                t_slide=t_slide,
                n_photons=n_per_run,
                seed=run_seed,
                method=method,
                binary_path=binary_path,
            )
        )
    arr = np.array(results, dtype=float)  # shape (n_repeats, 4)
    means = tuple(arr.mean(axis=0).tolist())
    stderrs = tuple((arr.std(axis=0, ddof=1) / np.sqrt(n_repeats)).tolist())
    return means, stderrs
