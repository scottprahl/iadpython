"""Run `iadp` with options, and files, that the other tests leave out."""

# pylint: disable=protected-access

import re
import runpy
import sys
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import iadpython
from iadpython import iadcommand
from iadpython.iadcommand import InputError

HEADER = """IAD1
1.4 1.5 2 1 5 0.98 {spheres}
200 20 13 5 0.97
200 20 {exit_port} 5 0.96
"""
SPHERE = "200 20 13 5 0.97"


@pytest.fixture(name="iadp")
def fixture_iadp(monkeypatch, capsys, tmp_path):
    """Return a function that runs `iadp` and returns its exit code, output, and errors."""
    monkeypatch.chdir(tmp_path)

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["iadp", *(str(x) for x in args)])
        with pytest.raises(SystemExit) as stopped:
            iadcommand.main()
        captured = capsys.readouterr()
        return SimpleNamespace(code=stopped.value.code or 0, out=captured.out, err=captured.err)

    return run


def _write(path, data, spheres=0, exit_port=13):
    """Write a file with measurements and return its name."""
    path.write_text(HEADER.format(spheres=spheres, exit_port=exit_port) + data, encoding="utf-8")
    return path.name


def _rows(text):
    """Return the numbers and the mark on every line of results."""
    lines = [line.split() for line in text.splitlines() if line.strip() and not line.startswith("#")]
    return [([float(x) for x in line[:-1]], line[-1]) for line in lines]


@pytest.mark.parametrize(
    "options, message",
    [
        (["-a", "x"], "x is not a valid number"),
        (["-g", "x"], "x is not a valid number"),
        (["-b", "x"], "x is not a valid number"),
        (["-M", "x"], "x is not a valid integer"),
        (["-s", "x"], "x is not a valid integer"),
        (["-s", "13"], "13 must be between 0 and 12"),
        (["-l", "500"], "-l expects two wavelength limits"),
        (["-l", "500 x"], "limits must be numeric"),
        (["-l", "600 500"], "ascending order"),
        (["-1", "200 20"], "sphere parameters need 5 numbers"),
        (["-1", "200 20 x 5 0.9"], "sphere parameters must be numeric"),
        (["-F", "P 500 1"], "bad -F option"),
        (["-F", "P 500 x -1"], "bad numeric value in -F"),
        (["-F", "P 0 1 -1"], "lambda0 must be positive"),
        (["-r", "0.3", "-F", "P 500 1 -1"], "requires wavelength data or -L"),
        (["-r", "0.3", "-q", "6"], "multiple of 4"),
        (["-r", "0.3", "-1", "200 20 13 5 1.5"], "wall reflectance 1.5 is not between 0 and 1"),
        (["-r", "0.3", "-1", SPHERE, "-w", "0.9"], "-w cannot be used with -1 or -2"),
        (["-r", "0.3", "-2", SPHERE, "-W", "0.9"], "-W cannot be used with -1 or -2"),
        (["-r", "0.3", "-M", "0", "-X", "-1", SPHERE, "-2", SPHERE], "double integrating spheres"),
        (["-r", "0.3", "-M", "0", "-X", "-1", SPHERE, "-f", "0.1"], "-f is non-zero"),
        (["two.rxt", "-M", "0", "-X"], "double integrating spheres"),
        (["one.rxt", "-M", "0", "-X", "-f", "0.1"], "-f is non-zero"),
    ],
)
def test_bad_options(iadp, tmp_path, options, message):
    """The reason for refusing an option is printed."""
    _write(tmp_path / "one.rxt", "r t\n0.3 0.2\n", spheres=1)
    _write(tmp_path / "two.rxt", "r t\n0.3 0.2\n", spheres=2)
    result = iadp(*options)
    assert result.code != 0
    assert message in " ".join((result.out + result.err).split())


@pytest.mark.parametrize("angle", [-5, 90, 91])
def test_bad_angle(iadp, angle):
    """Light at 90 degrees never enters the sample."""
    result = iadp("-z", "-a", "0.5", "-b", "1", "-i", angle)
    assert result.code != 0
    assert "at least 0 and less than 90" in " ".join((result.out + result.err).split())


def test_extreme_anisotropy():
    """Values of exactly -1 and 1 are not possible."""
    assert iadcommand.validator_11("-1") == -0.999999
    assert iadcommand.validator_11("1") == 0.999999


def test_version(iadp, monkeypatch):
    """The long version says who wrote the program."""
    result = iadp("-v")
    assert result.out.startswith(f"iadp {iadpython.__version__}\nCopyright") and "readthedocs" in result.out
    monkeypatch.setattr(iadpython, "__version__", "1.2.dev3")
    assert re.fullmatch(r"1\.2\.dev3 \(\d\d:\d\d on \d+ \w+ \d{4}\)", iadcommand._version_string())


def test_program():
    """The file can be run as a program."""
    with pytest.MonkeyPatch.context() as patch, warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # it was already imported
        patch.setattr(sys, "argv", ["iadp", "-V", "0", "-v"])
        with pytest.raises(SystemExit) as stopped:
            runpy.run_module("iadpython.iadcommand", run_name="__main__")
    assert not stopped.value.code


def test_explanations(iadp, tmp_path):
    """The marks are explained at the end if there was an error, but not if asked to be quiet."""
    good = _write(tmp_path / "good.rxt", "r t\n0.3 0.2\n")
    bad = _write(tmp_path / "bad.rxt", "r t\n0.9 0.8\n0.3 0.2\n")
    assert "Sorry" not in iadp(good).err
    result = iadp(bad, good)
    assert result.err.count("Sorry, but ... errors encountered") == 1 and result.out == ""
    for err in InputError:
        assert re.search(rf"(^|  ) {re.escape(iadcommand.what_char(err))}  ==> ", result.err, re.M)
    assert iadp(bad, "-V", "1").err.count("Sorry") == 0


@pytest.mark.parametrize(
    "error, text",
    [
        (InputError.TOO_MANY_ITERATIONS, "too many iterations"),
        (InputError.MR_TOO_BIG, "M_R is too big"),
        (InputError.MR_TOO_SMALL, "M_R is too small"),
        (InputError.MT_TOO_BIG, "M_T is too big"),
        (InputError.MT_TOO_SMALL, "M_T is too small"),
        (InputError.MU_TOO_BIG, "M_U is too big"),
        (InputError.MU_TOO_SMALL, "M_U is too small"),
        (InputError.TOO_MUCH_LIGHT, "M_R + M_T exceeds 1"),
        (InputError.NOT_A_NUMBER, "not a number"),
        (InputError.BAD_PORTS, "beam does not fit through a port"),
        (InputError.BAD_SPHERE, "a sphere has a port that is too big"),
        (InputError.LOST_LIGHT_FAILED, "nothing fits after correcting for lost light"),
        (InputError.LOST_LIGHT_OUT_OF_REACH, "out of reach"),
        (InputError.CONSTRAINTS_DISAGREE, "contradict each other"),
        (InputError.NOT_ENOUGH_KNOWN, "too little is known"),
    ],
)
def test_long_errors(error, text, capsys):
    """Every error has its own explanation."""
    iadcommand._print_long_error(error)
    errors = capsys.readouterr().err
    assert errors.startswith("Failed Search, ") and text in errors and errors.count("Failed") == 1


def test_progress(capsys):
    """There are 50 marks on each line, in groups of ten."""
    iadcommand.COUNTER = 0
    for _ in range(51):
        iadcommand.print_dot(0, InputError.NO_ERROR, 2)
    assert re.fullmatch(r"(\*{10} ){4}\*{10}   50 done \([\d.]+ s/pt\)\n\*", capsys.readouterr().err)


def test_power_law(iadp, tmp_path):
    """The scattering may depend on the wavelength."""
    alone = [iadp("-V", 0, "-r", 0.2, "-t", 0.2, "-d", 1, "-F", mus).out for mus in (4, 2)]
    expected = [_rows(text)[0][0][5] for text in alone]
    name = _write(tmp_path / "x.rxt", "L r t\n500 0.2 0.2\n1000 0.2 0.2\n")
    assert iadp(name, "-d", 1, "-F", "P 500 4 -1", "-N", 1).code == 0
    result = iadp("-V", 0, "-r", 0.2, "-t", 0.2, "-d", 1, "-F", "P 500 4 -1", "-L", 1000)
    assert _rows(result.out)[0][0][5] == pytest.approx(expected[1])
    assert len(_rows((tmp_path / "x.txt").read_text(encoding="utf-8"))) == 2


def test_wavelength_limits(iadp, tmp_path):
    """Rows outside of the limits are left out, whatever else is in them."""
    data = "L r t i q H\n500 0.2 0.2 0 8 0\n600 0.3 0.2 60 12 1\n700 0.3 0.3 0 8 3\n"
    name = _write(tmp_path / "x.rxt", data, spheres=1)
    output = tmp_path / "x.txt"
    assert iadp(name, "-M", 0).code == 0
    everything = _rows(output.read_text(encoding="utf-8"))
    assert iadp(name, "-M", 0, "-l", "550 650").code == 0
    assert _rows(output.read_text(encoding="utf-8")) == everything[1:2]
    assert "may have a baffle (varies with input row)" in output.read_text(encoding="utf-8")
    result = iadp(name, "-M", 0, "-l", "800 900")
    assert result.code != 0 and "no wavelengths fall within 800 to 900" in result.out + result.err


def test_filter_without_spheres():
    """Values that do not depend on the wavelength are kept."""
    exp = iadpython.Experiment(r=np.array([0.1, 0.2]), t=np.array([0.3]))
    exp.lambda0 = np.array([500, 600])
    found = iadcommand._filter_experiment_by_wavelength(exp, (550, 650))
    assert list(found.m_r) == [0.2] and list(found.m_t) == [0.3]


def test_number_of_rows():
    """There is one row if nothing is a list, and a list with one value is that value."""
    exp = iadpython.Experiment(r=0.1)
    assert iadcommand._row_count(exp) == 1
    assert iadcommand._point_value(np.array([[0.3]])) == 0.3
    assert list(iadcommand._point_value(np.array([1, 2]))) == [1, 2]


@pytest.mark.parametrize("name, output", [("data", "data.txt"), ("data.rxt", "data.txt")])
def test_output_name(iadp, tmp_path, name, output):
    """The results go into a text file with the same name."""
    _write(tmp_path / name, "r t\n0.3 0.2\n")
    assert iadp(name, "-V", 0).code == 0
    assert _rows((tmp_path / output).read_text(encoding="utf-8"))[0][1] == "*"


def test_files(iadp, tmp_path):
    """Other files are ignored, but one output cannot be used twice."""
    for name in ("a.rxt", "b.rxt"):
        _write(tmp_path / name, "r t\n0.3 0.2\n")
    result = iadp("a.rxt", "b.rxt", "-o", "x.txt")
    assert result.code != 0 and "-o cannot be used with multiple input files" in result.out + result.err
    (tmp_path / "notes.md").write_text("nothing", encoding="utf-8")
    assert iadp("notes.md").code == 0
    assert sorted(path.name for path in tmp_path.iterdir()) == ["a.rxt", "b.rxt", "notes.md"]
    args = SimpleNamespace(filename=None)
    assert not iadcommand._input_filenames(args)
    args.filename = "a.rxt"
    assert iadcommand._input_filenames(args) == ["a.rxt"]


G_IS = "Default single scattering anisotropy is   0.000"


@pytest.mark.parametrize(
    "options, varied, default",
    [
        (["-s", 2, "-g", 0.7], "the albedo and optical depth", "Default single scattering anisotropy =   0.700"),
        (["-s", 3, "-b", 2], "the albedo and anisotropy", "Default (mu_t*d) =       2"),
        (["-s", 3], "the albedo and anisotropy", ""),
        (["-s", 0, "-b", 2], "only the albedo", G_IS + "  and (mu_t*d) =       2"),
        (["-s", 1, "-a", 0.5], "only the optical depth", G_IS + " and default albedo =     0.5"),
        (["-s", 1], "only the optical depth", G_IS),
        (["-s", 8, "-F", 1], "only the absorption", "Default (mu_s*d) =       2"),
        (["-s", 9, "-A", 1], "only the scattering", "Default (mu_a*d) =       2"),
    ],
)
def test_search_in_header(iadp, tmp_path, options, varied, default):
    """The header describes a search that was chosen by the user."""
    name = _write(tmp_path / "x.rxt", "r t\n0.3 0.2\n")
    assert iadp(name, *options).code == 0
    lines = (tmp_path / "x.txt").read_text(encoding="utf-8").splitlines()
    first = lines.index(f"# The inverse routine varied {varied}.")
    assert lines[first + 2].lstrip("# ").rstrip() == default


@pytest.mark.parametrize("wall", [None, 0.5])
def test_port_walls_in_header(iadp, tmp_path, monkeypatch, wall):
    """Port walls are in the header if there are any."""
    monkeypatch.setattr(iadcommand, "_discover_mc_lost_binary", lambda: None)
    name = _write(tmp_path / "x.rxt", "r t\n0.3 0.2\n", spheres=1)
    options = ["-M", 0, "-y", 2, "-Y", 3] + ([] if wall is None else ["-K", wall])
    assert iadp(name, *options).code == 0
    text = (tmp_path / "x.txt").read_text(encoding="utf-8")
    lengths = re.findall(r"port wall length = +([\d.]+) mm", text)
    reflectances = re.findall(r"port wall reflectance = +([\d.]+) %", text)
    assert lengths == ["2.0", "3.0"]
    assert reflectances == (["97.0", "96.0"] if wall is None else ["50.0", "50.0"])


def test_unusual_headers(capsys):
    """A header can be printed for any experiment."""
    exp = iadpython.Experiment()
    exp.wall_length_r = exp.wall_length_t = 0
    iadcommand.print_file_header(exp, "iadp")
    assert "using an unknown method." in capsys.readouterr().out
    exp.method, exp.num_spheres = "comparison", 1
    iadcommand.print_file_header(exp, "iadp")
    text = capsys.readouterr().out
    assert "using the comparison (dual-beam) method." in text and "No sphere corrections were needed" in text


@pytest.mark.parametrize("varies", [False, True])
def test_wall_reflectance(iadp, tmp_path, monkeypatch, varies):
    """`-w` is for both measurements only if they were made with the same sphere."""
    seen = []
    monkeypatch.setattr(iadcommand, "invert_file", lambda exp, args: seen.append(exp))
    data = "S r t\n1 0.3 0.2\n2 0.3 0.2\n" if varies else "r t\n0.3 0.2\n"
    iadp(_write(tmp_path / "x.rxt", data, spheres=1), "-M", 0, "-w", 0.9)
    assert np.all(seen[0].r_sphere.r_wall == 0.9)
    assert np.asarray(seen[0].t_sphere.r_wall).tolist() == ([0.9, 0.96] if varies else 0.9)


@pytest.mark.parametrize("option", ["-R", "-T", "-H"])
def test_sphere_options_without_a_sphere(iadp, option):
    """These options do nothing without a sphere."""
    expected = iadp("-V", 0, "-r", 0.3, "-t", 0.2).out
    assert iadp("-V", 0, "-r", 0.3, "-t", 0.2, option, 1).out == expected


def _total(text, name):
    return float(re.search(rf"{re.escape(name)} += (-?[\d.]+)", text)[1])


def test_forward(iadp, tmp_path):
    """Reduced scattering may be used, and a file gives the rest of the sample."""
    direct = iadp("-z", "-a", 0.75, "-b", 8, "-g", 0.5, "-n", 1.4, "-N", 1.5)
    reduced = iadp("-z", "-A", 1, "-j", 1.5, "-d", 2, "-g", 0.5, "-n", 1.4, "-N", 1.5)
    name = _write(tmp_path / "x.rxt", "r t\n0.3 0.2\n")
    file = iadp(name, "-z", "-A", 1, "-F", 3, "-g", 0.5)
    for quantity in ("R total", "T total", "R unscattered"):
        assert _total(direct.out, quantity) == _total(reduced.out, quantity) == _total(file.out, quantity)
    assert _total(iadp("-z", "-a", 0.75).out, "T total") == 0


def test_thickness_is_unknown(capsys):
    """A sample is infinitely thick unless something is known about it."""
    exp = iadpython.Experiment(default_a=0.5)
    exp.sample.d = None
    with pytest.raises(SystemExit):
        iadcommand.forward_calculation(exp)
    assert _total(capsys.readouterr().out, "T total") == 0


def _no_lost_light(monkeypatch, lost=0.0):
    """Use a constant instead of `mc_lost`."""
    monkeypatch.setattr(iadcommand, "_discover_mc_lost_binary", lambda: "none")
    monkeypatch.setattr(iadpython.Experiment, "_find_wall_effect", lambda self: None)
    monkeypatch.setattr(iadpython.Experiment, "_lost_light", lambda *_args, **_kwargs: (lost,) * 5)


def test_forward_with_port_walls(iadp, monkeypatch):
    """The walls are described, and a tilted beam must not hit them."""
    _no_lost_light(monkeypatch)
    options = ["-z", "-a", 0.9, "-b", 2, "-B", 5, "-1", SPHERE, "-2", SPHERE, "-y", 2, "-Y", 3]
    result = iadp(*options)
    assert re.findall(r"port wall length = +([\d.]+) mm", result.out) == ["2.0", "3.0"]
    assert re.findall(r"port wall reflectance = +([\d.]+) %", result.out) == ["97.0", "97.0"]
    assert re.findall(r"port wall reflectance = +([\d.]+) %", iadp(*options, "-K", 0.5).out) == ["50.0", "50.0"]
    tilted = iadp(*options, "-i", 80)
    assert tilted.code != 0 and "tilted beam hits the wall" in tilted.out + tilted.err


def test_forward_with_lost_light(iadp, monkeypatch):
    """Lost light is not part of the measurements."""
    options = ["-z", "-a", 0.9, "-b", 2, "-B", 5, "-1", SPHERE]
    without = iadp(*options, "-M", 0).out
    _no_lost_light(monkeypatch, 0.05)
    lost = iadp(*options).out
    for name in ("M_R (sphere)", "M_T (sphere)"):
        assert _total(lost, name) < _total(without, name)


@pytest.mark.parametrize("options, missing", [(["-S", 1], 1), (["-S", 2], 1), (["-2", SPHERE], 1)])
def test_sphere_without_a_description(iadp, options, missing):
    """A sphere has to be described to correct measurements for it."""
    result = iadp("-r", 0.3, "-t", 0.2, "-M", 0, *options)
    assert result.code != 0 and f"needs a description of the sphere, use -{missing}" in result.out + result.err
    result = iadp("-z", "-a", 0.5, "-b", 1, "-M", 0, "-S", 1)
    assert result.code == 0 and "Sphere properties (1 sphere)" in result.out


def test_slides_in_a_column(iadp, tmp_path):
    """`-N` does not add slides to rows that have none."""
    name = _write(tmp_path / "x.rxt", "r t D\n0.3 0.2 0\n0.3 0.2 1\n")
    iadp(name, "-N", 1.5)
    with_column = _rows((tmp_path / "x.txt").read_text(encoding="utf-8"))
    assert with_column[0][0][5] != with_column[1][0][5]


def test_quiet_port_walls(iadp):
    """The warning about port walls can be turned off."""
    options = ["-r", 0.3, "-t", 0.2, "-y", 2]
    assert "port walls (-y and -Y) are ignored" in iadp(*options).err
    assert iadp(*options, "-V", 0).err == ""


def test_missing_mc_lost(iadp, monkeypatch):
    """The error says how to do without `mc_lost`."""
    monkeypatch.setattr(iadcommand, "_discover_mc_lost_binary", lambda: None)
    result = iadp("-r", 0.3, "-1", SPHERE)
    assert result.code != 0 and "Use -M 0" in result.out + result.err


def test_debugging_one_measurement(iadp):
    """The kind of search is printed when debugging."""
    result = iadp("-r", 0.3, "-t", 0.2, "-x", 32)
    assert result.code == 0 and "SEARCH: final choice for search = FIND_AB" in result.err


def test_grid_of_one_measurement(iadp, tmp_path, monkeypatch):
    """The grid has the measurements for many samples, with the same anisotropy."""
    assert iadp("-r", 0.3, "-t", 0.2, "-g", 0.5, "-J").code == 0
    lines = (tmp_path / "iad.grid").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "# g=0.5000" and len(lines) == 2 + 49
    a, b, g, m_r, m_t = (float(x) for x in lines[2 + 7 + 3].split(","))
    assert (a, b, g) == (0.8, 1, 0.5)
    a = a / (1 - g + a * g)
    assert iadpython.Sample(a=a, b=b / (1 - a * g), g=g, quad_pts=8).rt()[:2] == pytest.approx((m_r, m_t), abs=1e-5)
    assert iadp("-r", 0.3, "-J", "-o", "other.txt").code == 0
    assert (tmp_path / "other.grid").exists()
    _no_lost_light(monkeypatch, 0.02)
    name = _write(tmp_path / "x.rxt", "r t\n0.3 0.2\n", spheres=1)
    iadp(name, "-J")
    with_lost = (tmp_path / "x.grid").read_text(encoding="utf-8")
    iadp(name, "-J", "-M", 0)
    assert (tmp_path / "x.grid").read_text(encoding="utf-8") != with_lost


def test_beam_is_too_big(iadp, tmp_path):
    """The beam has to fit through the sample port."""
    name = _write(tmp_path / "x.rxt", "r t\n0.3 0.2\n", spheres=1)
    iadp(name, "-M", 0, "-B", 30)
    assert _rows((tmp_path / "x.txt").read_text(encoding="utf-8"))[0][1] == "P"


def test_result_without_an_error(capsys):
    """The mark is worked out if it is not given."""
    exp = iadpython.Experiment(r=0.3, t=0.2)
    iadcommand._invert_point(exp)
    iadcommand.print_result_row(exp)
    assert _rows(capsys.readouterr().out)[0][1] == "*"
