"""Run `iad`, `iadp`, and `iadc` on the same measurements and compare the results.

`iadc` uses the same C code as `iad`, and so they must agree to every digit that is printed.  See
iadc_command.py.

Every file that has been used to test `iad` is used, from `../iad_rxt` if it is there, but only
a few rows from the long ones.  The command-line cases cover options that no data file needs.  They
leave out cases with too many constraints, which the two programs handle differently (see
PLAN.md in the iad repository).  Use ``make parity``.  The name of this file keeps
``make iadc-test`` from collecting it.
"""

import itertools
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from rxt_repo import rxt_files

ROOT = Path(__file__).resolve().parent.parent
IAD_REPO = Path(os.environ.get("IAD_REPO", ROOT.parent / "iad"))
IAD = [str(IAD_REPO / "iad")]
IADP = [sys.executable, "-c", "from iadpython.iadcommand import main; main()"]
IADC = [sys.executable, str(Path(__file__).with_name("iadc_command.py"))]
PROGRAMS = (IAD, IADP, IADC)

ROWS = 12  # rows from each file without lost light
LOST_LIGHT_ROWS = 2  # rows from each file with lost light, which is much slower

# iad distinguishes a search that stopped early (x) from one with too many iterations (+)
SAME_MARK = {"x": "+"}


def data_files():
    """Return files used to test iad, or just those in iad if there is no iad_rxt."""
    return rxt_files("iad/tests/rxt/") or sorted((IAD_REPO / "tests" / "rxt").glob("[012]_sphere/*.rxt"))


FILES = data_files()
SPHERE_FILES = [path for path in FILES if "0_sphere" not in path.parts]

SAMPLE = "-V 1 -r 0.16 -t 0.36 -g 0.8 -n 1.4 -d 2 -B 5"
SLIDES = SAMPLE + " -N 1.5 -D 1"
ABSORBING = "-n 1.4 -N 1.6 -d 1 -D 1 -E 0.3 -B 5"
ONE = " -S 1 -1 100,20,13,2,0.95 -2 100,20,0,2,0.95"
TWO = " -S 2 -1 100,20,13,2,0.95 -2 100,20,0,2,0.95"

OPTIONS = [
    SAMPLE + " -S 0",
    "-V 1 -r 0.4 -S 0",
    "-V 1 -r 0.4 -t 0.1 -u 0.002 -S 0",
    "-V 1 -r 0.2262 -t 0.4996 -u 0.2413 -n 1.4 -S 0 -i 60 -q 12",
    "-V 1 -r 0.2 -t 0.4 -n 1.6 -N 1.45 -D 1 -S 0",
    SLIDES + " -S 0 -i 40",
    SLIDES + " -S 0 -E 0.05",
    SLIDES + " -S 0 -G t -E 0.05",
    SLIDES.replace("-D 1", "-D 0") + " -S 0",
    SAMPLE + " -S 0 -A 0.05",
    SAMPLE + " -S 0 -F 0.5",
    "-V 1 -r 0.223 -t 0 -S 0",
    "-V 1 -r 0.223 -t 0 -b 3 -S 0",
    "-V 1 -r 0.223 -t 0 -a 0.9 -S 0",
    "-V 1 -r 0.16 -b 3 -g 0.8 -n 1.4 -S 0",
    "-V 1 -r 0.4 -A 0.2 -S 0",
    "-V 1 -r 0.4 -F 3 -g 0.5 -S 0",
    "-V 1 -r 0.4 -j 1.5 -g 0.5 -S 0",
    "-V 1 -r 0.4 -t 0.2 -a 0.95 -S 0",
    "-V 1 -r 0.4 -t 0.2 -b 6 -S 0",
    "-V 1 -t 0.4 -S 0",
    "-V 1 -r 0.11018 -n 1.4 -A 0.4 -j 0.8 -S 0",
    "-V 1 -r 0.11018 -n 1.4 -b 2 -j 0.8 -S 0",
    "-V 1 -t 0.32195 -n 1.4 -a 0.8 -j 0.8 -S 0",
    "-V 1 -r 0.11018 -t 0.32195 -n 1.4 -j 0.8 -S 0",
    "-V 1 -r 0.09780 -t 0.16075 -n 1.4 -A 0.4 -j 0.8 -S 0",
    "-V 1 -r 0.11018 -u 0.12792 -n 1.4 -j 0.8 -S 0",
    "-V 1 -r 0.3 -A 0.6 -S 0",
    "-V 1 -r 0.3 -F 2 -g 0.5 -n 1.4 -N 1.5 -S 0",
    "-V 1 -r 0.6 -F 2 -g 0.5 -S 0",
    "-V 1 -t 0.32195 -n 1.4 -b 2 -S 0",
    "-V 1 -t 0.32195 -n 1.4 -A 0.4 -g 0.5 -S 0",
    "-V 1 -t 0.32195 -u 0.12792 -n 1.4 -a 0.8 -S 0",
    "-V 1 -r 0.11018 -u 0.12792 -n 1.4 -S 0",
    "-V 1 -r 0.11018 -u 0.12792 -n 1.4 -F 1.6 -S 0",
    "-V 1 -r 0.11018 -t 0.32195 -u 0.12792 -n 1.4 -A 0.4 -S 0",
    "-V 1 -r 0.12 -t 0.32195 -u 0.12792 -n 1.4 -b 2 -g 0.5 -S 0",
    "-V 1 -u 0.12792 -n 1.4 -a 0.8 -S 0",
    "-V 1 -r 0.0277 -n 1.4 -b 10 -g 0 -S 0",
    "-V 1 -r 0.02777 -n 1.4 -b 10 -g 0 -S 0",
    "-V 1 -t 0.0165531 -b 100 -g 0 -S 0",
    "-V 1 -t 0.1597 -a 0.995 -g 0.8 -S 0",
    "-V 1 -t 0.007 -n 1.4 -A 0.1 -g 0.5 -S 0",
    "-V 1 -r 0.0949915 -n 1.4 -a 0.9 -j 0.135 -S 0",
    *[SLIDES + ONE + f" -G {side}" for side in "02tbnf"],
    *[
        f"-V 1 {seen} -g 0.5 {ABSORBING}{spheres} -G {side}"
        for seen in ("-i 40 -r 0.15 -t 0.3", "-i 75 -r 0.33 -t 0.15")
        for spheres in (" -S 0", ONE, TWO)
        for side in "02tbnf"
    ],
    *[SAMPLE + ONE + f" -H {baffle}" for baffle in range(4)],
    SAMPLE + ONE + " -c 0 -C 1",
    SAMPLE + ONE + " -X",
    SAMPLE + ONE + " -f 0.1",
    SAMPLE + ONE + " -R 0.95 -T 0.97",
    SAMPLE + ONE + " -R 0.8",
    SAMPLE + ONE + " -T 0.8",
    SAMPLE + ONE + " -i 40",
    SAMPLE + TWO,
    SLIDES + TWO + " -G t",
    SAMPLE + ONE + " -y 9 -i 60",
    SAMPLE + TWO + " -Y 9 -i 60",
]
LOST_LIGHT_OPTIONS = [
    SAMPLE + ONE,
    SAMPLE + " -S 1 -1 100,25,13,2,0.95 -2 100,13,0,2,0.95",
    SLIDES + ONE + " -G t -E 0.02",
    SLIDES + ONE + " -G f",
    SLIDES + ONE + " -i 40",
    *[f"-V 1 -i 40 -r 0.15 -t 0.3 -g 0.5 {ABSORBING}{ONE} -G {side}" for side in "tbnf"],
    SAMPLE + ONE + " -X",
    SAMPLE + TWO,
    SAMPLE + ONE + " -y 2 -Y 3",
    SAMPLE + ONE + " -y 2 -Y 3 -f 0.1 -H 0 -R 0.9 -K 0.5",
    SAMPLE + ONE + " -y 3 -X",
    SLIDES + ONE + " -y 1 -Y 1 -i 40 -G t",
    SAMPLE + TWO + " -y 2 -Y 3",
    SLIDES + TWO.replace("2,0.95 -2", "2,0.98 -2") + " -y 2 -Y 1 -c 0 -G b",
]


def shorten(source, rows, folder):
    """Copy a data file with only some of its rows and return any options that it recommends."""
    lines = source.read_text(encoding="latin1").splitlines()
    # the data follow a line of column letters or else the first 18 numbers
    first, numbers = 0, 0
    for first, line in enumerate(lines, start=1):
        fields = line.split("#")[0].replace("IAD1", "").split()
        numbers += len(fields)
        if numbers >= 18 or (fields and all(len(field) == 1 and field.isalpha() for field in fields)):
            break
    header = lines[:first]
    data = [line for line in lines[first:] if line.split("#")[0].strip()]
    count = len(data)
    if not data and numbers > 18:
        # the header and all of the data are on one line
        count = (numbers - 18) // int(fields[17])
    assert count, f"no data rows found in {source}"
    if len(data) > rows:
        data = [data[int((i + 0.5) * len(data) / rows)] for i in range(rows)]
        count = rows
    path = folder / "data.rxt"
    path.write_text("\n".join(header + data) + "\n", encoding="latin1")

    # iadp uses these by itself, but iad does not
    match = re.search(r"Use iad options(.*)", "\n".join(header))
    return path, count, match.group(1).split() if match else []


def results(command, options, folder, errors=False):
    """Return the rows of numbers with the mark and perhaps the errors at the end of each."""
    options = [value for option in options for value in ([option.replace(",", " ")])]
    done = subprocess.run(command + options, capture_output=True, text=True, timeout=300, cwd=folder, check=False)
    out = folder / "out.txt"
    text = out.read_text(encoding="utf-8") if "-o" in options else done.stdout
    rows = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) >= 9 and re.fullmatch(r"-?[\d.]+", fields[0]):
            rows.append(([float(x) for x in fields[1:8]], SAME_MARK.get(fields[8], fields[8])))
            if errors:
                rows[-1] += ([float(x) for x in fields[9:]],)
    assert rows, f"no results from {command[0]} {options}: {done.stderr[-500:]}"
    return rows


def compare(iad_options, iadp_options, folder, tolerance, count=1):
    """Fail if the programs disagree on any row."""
    c_rows = results(IAD, ["-U", "0.001"] + iad_options, folder, errors=True)
    p_rows = results(IADP, ["-U", "0.001"] + iadp_options, folder, errors=True)
    library_rows = results(IADC, iadp_options, folder)
    assert len(c_rows) == len(p_rows) == len(library_rows) == count

    problems = []
    for i, ((c, c_mark, _), (x, x_mark)) in enumerate(zip(c_rows, library_rows)):
        if c_mark != x_mark or x != pytest.approx(c, abs=0.00011):
            problems.append(f"row {i + 1}\n  iad  {c} {c_mark}\n  iadc {x} {x_mark}")
    for i, ((c, c_mark, c_errors), (p, p_mark, p_errors)) in enumerate(zip(c_rows, p_rows)):
        same = c_mark == p_mark
        if same and c_mark == "*":
            same = p[4:6] == pytest.approx(c[4:6], rel=tolerance, abs=0.0005)
        if same and c_mark in "*+":
            same = p[:4] == pytest.approx(c[:4], rel=tolerance, abs=0.0005)
        if same:
            same = p_errors == pytest.approx(c_errors, rel=10 * tolerance, abs=0.00003, nan_ok=True)
        if not same:
            problems.append(f"row {i + 1}\n  iad  {c} {c_mark} {c_errors}\n  iadp {p} {p_mark} {p_errors}")
    assert not problems, "\n" + "\n".join(problems)


@pytest.mark.parametrize("source", FILES, ids=lambda path: path.stem)
def test_file(source, tmp_path):
    """Data files without lost light."""
    path, count, extra = shorten(source, ROWS, tmp_path)
    options = ["-M", "0", "-V", "0", "-o", "out.txt", str(path)]
    compare(extra + options, options, tmp_path, 0.002, count)


@pytest.mark.parametrize("spheres", [0, 1, 2])
@pytest.mark.parametrize("options", ["", "-C 0", "-c 0", "-g 0.8", "-b 1"])
def test_impossible_measurements(spheres, options, tmp_path):
    """All programs give the same mark however many measurements are impossible."""
    values = itertools.product((-0.1, 0.02, 0.3, 0.6, 1.1), (-0.1, 0, 0.3, 0.93, 0.99, 1.1), (-0.1, 0, 0.3, 0.93, 1.1))
    rows = [" ".join(map(str, row)) for row in values]
    path = tmp_path / "data.rxt"
    header = f"IAD1 1.4 1.5 1 1 1 0.99 {spheres}  100 20 12 5 0.97  100 20 0 5 0.97\nr t u\n"
    path.write_text(header + "\n".join(rows) + "\n", encoding="utf-8")
    options = ["-M", "0", "-V", "0", *options.split(), "-o", "out.txt", str(path)]
    marks = []
    for command in PROGRAMS:
        marks.append([mark for _, mark in results(command, options, tmp_path)])
        (tmp_path / "out.txt").unlink()
    assert [len(x) for x in marks] == [len(rows)] * 3
    assert [x for x in zip(rows, *marks) if len(set(x[1:])) > 1] == []


@pytest.mark.parametrize("spheres", [1, 2])
@pytest.mark.parametrize("options", ["", "-c 0", "-f 0.2", "-H 0", "-i 30 -q 12"])
def test_white_samples(spheres, options, tmp_path):
    """Both programs have the same limit for M_R when the standard is not white."""
    if spheres == 2 and "-f" in options:
        pytest.skip("not allowed with two spheres")
    values = itertools.product([1 + 0.013 * i for i in range(20)], (0.99, 0.8, 0.5, 0.2))
    path = tmp_path / "data.rxt"
    header = f"IAD1 1.4 1.5 1 1 1 0.99 {spheres}  100 20 12 5 0.97  100 20 0 5 0.97\nr t R\n"
    path.write_text(header + "".join(f"{m_r:.4f} 0 {r_std}\n" for m_r, r_std in values), encoding="utf-8")
    options = ["-M", "0", "-V", "0", *options.split(), "-o", "out.txt", str(path)]
    compare(options, options, tmp_path, 0.002, 80)


@pytest.mark.parametrize("spheres", [1, 2])
def test_white_samples_behind_walls(spheres, tmp_path):
    """Both programs have the same limit for M_R when the sample port has a wall."""
    values = itertools.product((1.02, 1.033, 1.059, 1.072, 1.09), (0.9, 0.8), ((5, 1), (5, 0)))
    path = tmp_path / "data.rxt"
    header = f"IAD1 1.4 1.5 1 1 1 0.99 {spheres}  100 20 12 5 0.97  100 20 0 5 0.97\nr t R y K\n"
    path.write_text(header + "".join(f"{m_r:.4f} 0 {r} {y} {k}\n" for m_r, r, (y, k) in values), encoding="utf-8")
    options = ["-M", "0", "-V", "0", "-o", "out.txt", str(path)]
    compare(options, options, tmp_path, 0.002, 20)


@pytest.mark.parametrize("source", SPHERE_FILES, ids=lambda path: path.stem)
def test_file_with_lost_light(source, tmp_path):
    """Data files with lost light."""
    path, count, extra = shorten(source, LOST_LIGHT_ROWS, tmp_path)
    options = ["-V", "0", "-o", "out.txt", str(path)]
    compare(extra + options, options, tmp_path, 0.01, count)


@pytest.mark.parametrize("options", OPTIONS)
def test_options(options, tmp_path):
    """Command-line options without lost light."""
    options = options.split() + ["-M", "0"]
    compare(options, options, tmp_path, 0.002)


@pytest.mark.parametrize("options", LOST_LIGHT_OPTIONS)
def test_options_with_lost_light(options, tmp_path):
    """Command-line options with lost light."""
    compare(options.split(), options.split(), tmp_path, 0.01)


# two values for each column that has an option
COLUMNS = {
    "a": (0.8, 0.9), "A": (0.05, 0.1), "b": (3, 4), "B": (4, 6), "c": (0, 0.5), "C": (0.5, 1), "d": (1, 3),
    "D": (0, 2), "e": (0.1,), "E": (0.02, 0.1), "f": (0.1, 0.3), "F": (0.5, 1), "g": (0.5, 1), "H": (0, 1),
    "i": (30, 60), "j": (0.5, 1), "n": (1.3, 1.5), "N": (1.4, 1.6), "q": (4, 24), "r": (0.2, 0.3), "R": (0.8, 0.95),
    "S": (0, 1), "t": (0.1, 0.3), "T": (0.8, 0.95), "u": (0.01, 0.02), "w": (0.9, 0.98), "W": (0.9, 0.98),
}  # fmt: skip
COLUMN_HEADER = "IAD1 1.4 1.5 2 1 5 0.99 1  100 20 13 2 0.95  100 20 13 2 0.95\n"


def write_data(folder, letters, rows):
    """Write a data file with these columns."""
    lines = [" ".join(str(value) for value in row) for row in (letters, *rows)]
    (folder / "data.rxt").write_text(COLUMN_HEADER + "\n".join(lines) + "\n", encoding="utf-8")


def check_column(letter, values, options, folder, tolerance):
    """Fail unless a column and the option do the same thing in both programs."""
    others = {name: value for name, value in (("r", 0.3), ("t", 0.2)) if name != letter}
    end = [*options, "-V", "0", "-o", "out.txt", "data.rxt"]
    write_data(folder, [*others, letter], [[*others.values(), value] for value in values])
    if letter != "e":
        # the two programs stop at different places when the tolerance is large
        compare(end, end, folder, tolerance, len(values))
    in_columns = [results(command, end, folder) for command in PROGRAMS]

    write_data(folder, others, [others.values()])
    for command, rows in zip(PROGRAMS, in_columns):
        for value, (expected, expected_mark) in zip(values, rows):
            ((numbers, mark),) = results(command, [f"-{letter}", str(value), *end], folder)
            assert mark == expected_mark, f"-{letter} {value} with {command[0]}"
            assert numbers == pytest.approx(expected, rel=tolerance, abs=0.0002), f"-{letter} {value} with {command[0]}"


@pytest.mark.parametrize("letter", COLUMNS)
def test_column_is_like_option(letter, tmp_path):
    """A column does the same as the option with the same letter."""
    check_column(letter, COLUMNS[letter], ["-M", "0"], tmp_path, 0.002)


def test_iteration_column_is_like_option(tmp_path):
    """The `M` column limits the lost-light iterations."""
    check_column("M", (0, 19), [], tmp_path, 0.01)


@pytest.mark.parametrize("letter, values, others", [("y", (0, 2), []), ("Y", (0, 2), []), ("K", (0.5, 1), ["-y", "2"])])
def test_port_wall_column_is_like_option(letter, values, others, tmp_path):
    """The columns for port walls need lost light."""
    check_column(letter, values, others, tmp_path, 0.01)


@pytest.mark.parametrize("limit, unsettled", [(0, 0), (1, 6), (2, 6), (19, 0)])
def test_limit_warning(limit, unsettled, tmp_path):
    """Both programs say how many rows have lost light that was still changing."""
    source = IAD_REPO / "tests" / "rxt" / "1_sphere" / "lost_light_1_sphere.rxt"
    for command in PROGRAMS:
        options = ["-M", str(limit), "-o", str(tmp_path / "out.txt"), str(source)]
        done = subprocess.run(command + options, capture_output=True, text=True, timeout=300, check=True)
        found = re.findall(r"still changing in (\d+) of (\d+) rows", done.stderr)
        assert found == ([(str(unsettled), "6")] if unsettled else []), command[0]


GOOD_SPHERE = "100,20,13,2,0.95"


@pytest.mark.parametrize("bad", ["20,19,5,1,0.95", "20,5,19,1,0.95", "20,5,5,19,0.95", "20,17.4,5,1,0.95"])
@pytest.mark.parametrize(
    "spheres", ["-S 0 -1 {0} -2 {1}", "-S 1 -1 {0} -2 {1}", "-S 1 -1 {1} -2 {0}", "-S 2 -1 {0} -2 {1}"]
)
@pytest.mark.parametrize("debug", ["", " -x 4"])
def test_big_port(bad, spheres, debug, tmp_path):
    """A port that is too big for its sphere is refused if the sphere is used."""
    options = ("-V 0 -M 0 -r 0.3 -t 0.1 -B 2 " + spheres.format(bad, GOOD_SPHERE) + debug).split()
    marks = [results(command, options, tmp_path)[0][1] for command in PROGRAMS]
    assert marks == (["*"] if "-S 0" in spheres else ["?"]) * 3


@pytest.mark.parametrize("letter", "wWRT")
@pytest.mark.parametrize("spheres", "012")
def test_bad_reflectance_in_column(letter, spheres, tmp_path):
    """A bad reflectance spoils one row and not the entire file."""
    write_data(tmp_path, ["r", "t", letter], [[0.3, 0.1, value] for value in (0.9, 1.2, -0.1, 0.95)])
    options = ["-V", "0", "-M", "0", "-S", spheres, "-o", "out.txt", "data.rxt"]
    for command in PROGRAMS:
        marks = [mark for _, mark in results(command, options, tmp_path)]
        assert marks == (["*"] * 4 if spheres == "0" else ["*", "?", "?", "*"]), command[0]


@pytest.mark.parametrize("letters", ["Ad", "dA", "Fd", "dF", "jd", "dj"])
def test_order_of_columns(letters, tmp_path):
    """The thickness may come before or after a coefficient."""
    value = {"d": 3, "A": 0.05, "F": 1, "j": 1}
    end = ["-M", "0", "-V", "0", "-o", "out.txt", "data.rxt"]
    write_data(tmp_path, ["r", "t", *letters], [[0.3, 0.2, *(value[letter] for letter in letters)]])
    compare(end, end, tmp_path, 0.002)
    ((expected, _),) = results(IADP, end, tmp_path)
    name = letters.replace("d", "")
    write_data(tmp_path, "rt", [[0.3, 0.2]])
    ((numbers, _),) = results(IADP, ["-d", "3", f"-{name}", str(value[name]), *end], tmp_path)
    assert numbers == pytest.approx(expected, rel=0.002, abs=0.0002)


def forward(command, options):
    """Return the reflection and transmission values printed by -z."""
    options = [option.replace(",", " ") for option in options]
    done = subprocess.run(command + options, capture_output=True, text=True, timeout=300, check=False)
    pairs = re.findall(r"^ +([RTM][\w ()]*?) += +(-?[\d.]+)$", done.stdout, flags=re.MULTILINE)
    assert len(pairs) >= 6, f"no results from {command[0]} {options}: {done.stderr[-500:]}"
    return {name: float(value) for name, value in pairs}


@pytest.mark.parametrize("side", "02tbnf")
@pytest.mark.parametrize("spheres", [" -S 0", ONE, TWO])
@pytest.mark.parametrize("angle", [0, 40, 75])
def test_forward(angle, spheres, side):
    """Forward calculations with slides at an angle.  Python prints only three decimals."""
    options = f"-z -a 0.8 -b 1 -g 0.5 {ABSORBING}{spheres} -q 12 -M 0 -i {angle} -G {side}".split()
    assert forward(IADP, options) == pytest.approx(forward(IAD, options), abs=0.0011)
