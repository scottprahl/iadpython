"""Test iadplus and iadsum without `iad`, `git`, or `pdflatex`.

These scripts belong to the iad repository.  Change them there, and then use `make sync-iadplus`.
"""

import csv
import os
import pathlib
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pytest
import iadpython
from iadpython.iadcommand import arg_specs

DATA = pathlib.Path(__file__).parent / "data"
PACKAGE = pathlib.Path(iadpython.__file__).parent
HEADER = (DATA / "basic_A.txt").read_text(encoding="utf-8").splitlines()[1:44]
FIRST_LINE = "# Inverse Adding-Doubling iad 4-0-0 (1 Jan 2027) "
VARIES = "#                     Sample thickness =  (varies with input row)"
IAD_URL = "https://github.com/scottprahl/iad"


def _script(name):
    """Return everything that is defined by a script."""
    return SimpleNamespace(**runpy.run_path(str(PACKAGE / name), run_name="__test__"))


IADPLUS, IADSUM = _script("iadplus"), _script("iadsum")
BOTH = pytest.mark.parametrize("script", [IADPLUS, IADSUM], ids=["iadplus", "iadsum"])


def _output(marks="****", varies=False):
    """Return the output of iad for these marks, with results that depend on the wavelength."""
    lines = [FIRST_LINE, *HEADER]
    if varies:
        lines = [VARIES if "Sample thickness" in line else line for line in lines]
    for i, mark in enumerate(marks):
        lam = 500 + 100 * i
        values = [0.3, 0.3, 0.2, 0.2, 0.1, 2 * (lam / 1000) ** -1.5, 0.5]
        lines.append("\t".join([f"{lam:6.1f}", *(f"{x:9.4f}" for x in values), f" {mark} "]))
    return "\n".join(lines) + "\n"


def _grid(columns=6, skip=(None, None)):
    """Return a file with a grid, which may have the correlation and may lack some values."""
    rows = []
    for a in IADPLUS.GRID_A_LINES:
        for b in IADPLUS.GRID_B_LINES:
            if a != skip[0] and b != skip[1]:
                rho = "nan" if (a, b) == (0.9, 1.0) else a - 0.5
                rows.append(", ".join(str(x) for x in (a, b, 0, a * b / (1 + b), (1 - a / 2) / (1 + b), rho)[:columns]))
    return "\n".join(["# g=0", "# header", *rows]) + "\n"


@pytest.fixture(name="programs")
def fixture_programs(monkeypatch, tmp_path):
    """Replace all programs, and return what they do and the commands that were used."""
    state = SimpleNamespace(
        commands=[], output=_output(), changed={}, grid=_grid(), fail={}, git={}, version="iad 4-0-0 (1 Jan 2027)\n"
    )
    monkeypatch.chdir(tmp_path)

    def run(command, **_kwargs):
        state.commands.append(command)
        name = pathlib.Path(command[0]).name
        if command[-1] == "-v":
            return SimpleNamespace(stdout=state.version)
        failures = state.fail.get(name, [])
        error = failures.pop(0) if failures else None
        if error:
            raise error
        if name in ("iad", "iadp"):
            base = pathlib.Path(command[-1])
            text = state.changed.get(base.stem, state.output).replace(HEADER[0], "# " + " ".join(command))
            base.with_suffix(".txt").write_text(text, encoding="utf-8")
            base.with_suffix(".grid").write_text(state.grid, encoding="utf-8")
        elif name == "git":
            answer = state.git.get(command[1])
            if answer is None:
                raise subprocess.CalledProcessError(1, command)
            return SimpleNamespace(stdout=answer + "\n")
        return SimpleNamespace(stdout="")

    monkeypatch.setattr(subprocess, "run", run)
    shutil.copy(DATA / "basic_A.rxt", tmp_path / "x.rxt")
    return state


def _run(monkeypatch, script, *args):
    """Run a script with these arguments."""
    monkeypatch.setattr(sys, "argv", ["script", *(str(arg) for arg in args)])
    script.main()


def _failed(command="x", output=None):
    return subprocess.CalledProcessError(1, command, output=output)


def test_reports_from_iad(programs, monkeypatch, tmp_path, capsys):
    """Every kind of failure has its own symbol, and the scattering is fitted."""
    programs.output = _output("**RLmxP+?*")
    _run(monkeypatch, IADPLUS, "--html", "--fit", "-M0", "-y", "2", "-Jh", "x")
    assert "created:" in capsys.readouterr().out
    page = (tmp_path / "x_html" / "x.html").read_text(encoding="utf-8")
    assert "Cramér" in page and IAD_URL + '"' in page
    (command,) = (command for command in programs.commands if command[0] == "iad")
    assert command[1:-1] == ["-M", "0", "-y", "2", "-J", "-h", "-J"]
    assert len(list((tmp_path / "x_html").glob("*.svg"))) == 12


def test_the_fit(capsys):
    """The scattering power and size are found."""
    lam = np.array([500.0, 600, 700, 800])
    assert IADPLUS.add_scattering_fit(lam, 2 * (lam / 1000) ** -1.5, lam > 0, "x")
    (line,) = plt.gca().lines
    assert line.get_label() == "x=2 * (lambda_nm/1000)**(-1.5)"
    assert capsys.readouterr().out == ""


def test_every_option_is_passed():
    """`iadplus` knows all options of `iadp`, and which ones have a value."""
    names = {}
    for spec in arg_specs:
        takes_value = spec.get("action") not in ("store_true", "version")
        names.update({flag[1:]: takes_value for flag in spec["flags"] if len(flag) == 2})
    for name in IADPLUS.UNSUPPORTED_OPTIONS:
        del names[name]
    for name, takes_value in names.items():
        assert name in (IADPLUS.IAD_OPTIONS_WITH_VALUES if takes_value else IADPLUS.IAD_OPTIONS_WITHOUT_VALUES), name


@pytest.mark.parametrize(
    "arguments, message",
    [
        ([], "at least one input file is required"),
        (["-z", "x"], "does not support passing -z"),
        (["-o", "y", "x"], "does not support -o"),
        (["-v", "x"], "does not support -v"),
        (["-Z", "x"], "unknown iad option -Z"),
        (["x", "-M"], "-M requires an argument"),
        (["x", "--dir"], "--dir requires an argument"),
        (["x", "--error"], "--error requires an argument"),
        (["x", "--error", "a"], "must be a number between 0 and 1, and not 'a'"),
        (["x", "--error=0"], "must be a number between 0 and 1"),
        (["--help"], "Create a plotted report"),
    ],
)
def test_bad_arguments(arguments, message, monkeypatch, capsys):
    """Mistakes are explained."""
    with pytest.raises(SystemExit):
        _run(monkeypatch, IADPLUS, *arguments)
    captured = capsys.readouterr()
    assert message in captured.out + captured.err


@pytest.mark.parametrize("name", ["iadplus", "iadsum"])
def test_programs(name, monkeypatch):
    """The files can be run as programs, with or without a place for the settings of matplotlib."""
    monkeypatch.setattr(sys, "argv", [name])
    for folder in ("", tempfile.gettempdir()):
        monkeypatch.setenv("MPLCONFIGDIR", folder)
        with pytest.raises(SystemExit) as stopped:
            runpy.run_path(str(PACKAGE / name), run_name="__main__")
        assert stopped.value.code == 2


@pytest.mark.parametrize(
    "options, folder",
    [
        (["--dir", "out"], "out"),
        (["--dir=out"], "out"),
        (["--dir", "."], "."),
        (["--sdir", "all"], "all/x"),
        ([], "x_html"),
    ],
)
def test_output_directory(options, folder, programs, monkeypatch, tmp_path):
    """Reports go to the right place, and never use the results of another command."""
    (tmp_path / "x.txt").write_text("# old\n", encoding="utf-8")
    _run(monkeypatch, IADPLUS, "--html", *options, "--", "x.rxt")
    page = (tmp_path / folder / "x.html").read_text(encoding="utf-8")
    assert "Derived Values Correlation" in page
    assert programs.commands[0][0] == "iad"  # because the old results had another command


def test_wrong_files(programs, monkeypatch, tmp_path, capsys):
    """Files that are missing or something else are skipped, and the exit code shows it."""
    (tmp_path / "notes.md").write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit) as stopped:
        _run(monkeypatch, IADPLUS, "--html", "a", "b.rxt", "notes.md")
    assert stopped.value.code == 1
    assert capsys.readouterr().out == (
        'input file "a.rxt" not found\ninput file "b.rxt" not found\ninput file "notes.md" is not an .rxt file\n'
    )
    with pytest.raises(SystemExit, match="1"):
        _run(monkeypatch, IADPLUS, "--html", "--dir", "notes.md", "x.rxt")
    assert "is an existing file" in capsys.readouterr().out
    assert programs.commands == []


@pytest.mark.parametrize(
    "engine, error, message",
    [
        ("iad", FileNotFoundError(), "Build it with 'make iad'"),
        ("iadp", FileNotFoundError(), "Install it with 'pip install iadpython'"),
        ("iad", _failed(), "Sorry, iad failed"),
    ],
)
@pytest.mark.parametrize("again", [False, True])
def test_engine_failures(engine, error, message, again, programs, monkeypatch, tmp_path, capsys):
    """A failure is explained, also when damaged results have to be replaced."""
    options = ["--html", "--engine", engine, "x.rxt"]
    if again:
        _run(monkeypatch, IADPLUS, *options)
        path = tmp_path / "x_html" / "x.txt"
        path.write_text(path.read_text(encoding="utf-8") + "damaged\n", encoding="utf-8")
        capsys.readouterr()
    programs.fail[engine] = [error]
    with pytest.raises(SystemExit, match="1"):
        _run(monkeypatch, IADPLUS, *options)
    output = capsys.readouterr().out
    assert message in output and "created" not in output
    assert ("could not be parsed" in output) == again


def test_damaged_results(programs, monkeypatch, tmp_path, capsys):
    """Damaged results are replaced once."""
    _run(monkeypatch, IADPLUS, "--html", "x.rxt")
    path = tmp_path / "x_html" / "x.txt"
    good = path.read_text(encoding="utf-8")
    path.write_text(good + "damaged\n", encoding="utf-8")
    _run(monkeypatch, IADPLUS, "--html", "x.rxt")
    assert "rerunning" in capsys.readouterr().out and path.read_text(encoding="utf-8") == good
    programs.output += "damaged\n"
    with pytest.raises(ValueError):
        _run(monkeypatch, IADPLUS, "--html", "--force", "x.rxt")


def test_local_program(programs, monkeypatch, tmp_path):
    """The program in the current directory is preferred."""
    assert programs.commands == []
    assert IADPLUS.iad_executable("iad") == "iad"
    (tmp_path / "iad").write_text("", encoding="utf-8")
    (tmp_path / "iad").chmod(0o755)
    monkeypatch.setattr("os.access", lambda *_args: True)
    assert IADPLUS.iad_executable("iad") == "./iad"


def test_pdf_reports(programs, monkeypatch, tmp_path):
    """LaTeX is run twice for a report and once for a summary, with names that it can use."""
    shutil.move(tmp_path / "x.rxt", tmp_path / "x 1.5_a.rxt")
    _run(monkeypatch, IADPLUS, "x 1.5_a.rxt")
    folder = tmp_path / "x 1.5_a_pdf"
    (tex,) = folder.glob("*.tex")
    assert [command[-1] for command in programs.commands if command[0] == "pdflatex"] == [tex.name] * 2
    assert " " not in tex.name and tex.with_suffix(".grid").exists()
    (folder / "x.pdf").write_text("", encoding="utf-8")

    programs.commands.clear()
    _run(monkeypatch, IADSUM, tmp_path)
    assert ["pdflatex", "-interaction=batchmode", "summary.tex"] in programs.commands
    text = (tmp_path / "summary" / "summary.tex").read_text(encoding="utf-8")
    assert text.count(r"\includegraphics") == 8
    assert text.count(r"\begin{figure}") == text.count(r"\end{figure}") == 8
    assert r"\begin{itemize}" in text and text.endswith("\\end{document}\n")


def test_latex_failures(programs, monkeypatch, tmp_path, capsys):
    """The reason that LaTeX failed is printed."""
    for error, message in (
        (_failed(output="bad report"), "bad report"),
        (_failed(), "pdflatex failed for"),
        (FileNotFoundError(), "pdflatex was not found"),
    ):
        programs.fail["pdflatex"] = [error]
        with pytest.raises(SystemExit, match="1"):
            _run(monkeypatch, IADPLUS, "x")
        assert message in capsys.readouterr().out

    def summarize():
        with pytest.raises(subprocess.CalledProcessError):
            IADSUM.write_pdf_summary(
                tmp_path / "s.pdf", "iadsum", [("iad", "url")], [], [], [[("A", "a.pdf")]], tmp_path
            )
        return capsys.readouterr().out

    capsys.readouterr()
    programs.fail["pdflatex"] = [_failed(output="bad summary"), _failed(), _failed()]
    assert "bad summary" in summarize()
    assert "No commands found." in (tmp_path / "s.tex").read_text(encoding="utf-8")
    assert summarize().count("\n") == 1  # only the command
    (tmp_path / "s.log").write_text("line\n" * 100 + "the end\n", encoding="utf-8")
    assert summarize().count("line\n") == 79


@pytest.mark.usefixtures("programs")
def test_summaries(monkeypatch, tmp_path, capsys):
    """Reports without results, and earlier summaries, are left out."""
    empty = tmp_path / "empty"
    empty.mkdir()
    _run(monkeypatch, IADSUM, empty)
    assert "no iadplus reports found" in capsys.readouterr().out
    (empty / "x.html").write_text("", encoding="utf-8")
    (empty / "folder.html").mkdir()
    _run(monkeypatch, IADSUM, empty)
    output = capsys.readouterr().out
    assert "skipping" in output and "no readable iad .txt outputs found" in output

    _run(monkeypatch, IADPLUS, "--html", "x")
    shutil.copy(tmp_path / "x_html" / "x.html", tmp_path / "x_html" / "copy.html")  # uses the same results
    for _ in range(2):
        _run(monkeypatch, IADSUM, tmp_path)
        output = capsys.readouterr().out
        assert output.count("reading ") == 1
    assert len(list((tmp_path / "summary").glob("*.svg"))) == 8


def test_summary_of_one_measurement(programs, monkeypatch, tmp_path):
    """Something that was not measured is not drawn, and other samples are not affected."""
    shutil.copy(tmp_path / "x.rxt", tmp_path / "y.rxt")
    both, only_r = programs.output, programs.output.replace("0.2000", "0.0000")
    programs.output = only_r
    _run(monkeypatch, IADPLUS, "--html", "x")
    _run(monkeypatch, IADSUM, tmp_path)
    page = (tmp_path / "summary" / "summary.html").read_text(encoding="utf-8")
    assert "summary_mr.svg" in page and "summary_mt.svg" not in page
    assert np.isnan(IADSUM.read_txt(tmp_path / "x_html" / "x.txt")[3]).all()

    programs.output = both
    _run(monkeypatch, IADPLUS, "--html", "y")
    _run(monkeypatch, IADSUM, tmp_path)
    assert "summary_mt.svg" in (tmp_path / "summary" / "summary.html").read_text(encoding="utf-8")
    programs.output = both.replace("0.3000", "0.0000")  # only the transmission
    _run(monkeypatch, IADPLUS, "--html", "--force", "x")
    assert np.isnan(IADSUM.read_txt(tmp_path / "x_html" / "x.txt")[1]).all()


@pytest.mark.usefixtures("programs")
def test_summary_of_greek_names(monkeypatch, tmp_path):
    """LaTeX is told how to show the names of the reports."""
    shutil.move(tmp_path / "x.rxt", tmp_path / "\u03bb.rxt")
    _run(monkeypatch, IADPLUS, "\u03bb")
    (tmp_path / "\u03bb_pdf" / "iadplus_report.pdf").write_text("", encoding="utf-8")
    _run(monkeypatch, IADSUM, tmp_path)
    tex = (tmp_path / "summary" / "summary.tex").read_text(encoding="utf-8")
    assert r"\DeclareUnicodeCharacter{03BB}{\ensuremath{\lambda}}" in tex


def test_shared_functions():
    """Both scripts have the same copy of the functions that they share."""
    sources = [(PACKAGE / name).read_text(encoding="utf-8") for name in ("iadplus", "iadsum")]
    names = ("latex_character_declarations", "measured_quantities", "has_wavelengths", "_read_rxt_columns")
    for name in names:
        first, second = (re.search(rf"^def {name}\(.*?(?=^\S)", text, re.M | re.S).group() for text in sources)
        assert first.strip() == second.strip()


def test_results_for_a_report(tmp_path):
    """The results may have another name if there is only one file."""
    report = tmp_path / "x.html"
    assert IADSUM.txt_for_report(report) is None
    (tmp_path / "a.txt").write_text("", encoding="utf-8")
    assert IADSUM.txt_for_report(report) == tmp_path / "a.txt"
    (tmp_path / "b.txt").write_text("", encoding="utf-8")
    assert IADSUM.txt_for_report(report) is None


@BOTH
def test_thickness(script, tmp_path):
    """The thickness may be in a column, which is not the one for slides."""
    path = tmp_path / "x.txt"
    path.write_text(_output("*"), encoding="utf-8")
    assert script.get_thickness(path) == 100
    path.write_text(_output("**", varies=True), encoding="utf-8")
    rxt = path.with_suffix(".rxt")
    rxt.write_text(
        "IAD1\n1.4 # index\n\nr D d # columns\n0.3 1 2.5\n\nbad row\n0.3 1 3.5 # last\n0.3\n", encoding="utf-8"
    )
    assert list(script.get_thickness(path)) == list(script.get_thickness(path, rxt)) == [2.5, 3.5]
    rxt.write_text("IAD1\nr D\n0.3 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match='column "d"'):
        script.get_thickness(path)
    path.write_text(FIRST_LINE, encoding="utf-8")
    with pytest.raises(ValueError, match="sample thickness"):
        script.get_thickness(path)


@BOTH
@pytest.mark.parametrize("labels", ["L r t d", "Lrtd", "L-r t-d # d"])
def test_thickness_of_each_row(script, labels, tmp_path):
    """The labels are read as in iad, and rows that iad left out are skipped."""
    path = tmp_path / "x.txt"
    path.write_text(_output("**", varies=True), encoding="utf-8")  # at 500 and 600 nm
    rxt = path.with_suffix(".rxt")
    header = b"IAD1 1.4\n# the d is in mm at 20 \xb0C \x85 r t d\n"  # not UTF-8
    rows = "\n400 .3 .2 1\n500 .3 .2 2\n600 .3 .2 3\n700 .3 .2 4\n"
    rxt.write_bytes(header + (labels + rows).encode())
    assert list(script.get_thickness(path)) == [2, 3]
    rxt.write_bytes(header + (labels + "\n500 .3 .2 2\n").encode())
    with pytest.raises(ValueError, match="match the rows"):
        script.get_thickness(path)


@BOTH
def test_wavelengths(script):
    """Numbered rows are not wavelengths, which may be less than 300 nm."""
    assert not script.has_wavelengths([1]) and not script.has_wavelengths([2, 3, 4])
    assert script.has_wavelengths([250, 400]) and script.has_wavelengths([500, 501]) and script.has_wavelengths([0.5])


def test_changed_measurements(programs, monkeypatch, tmp_path, capsys):
    """Results are not used again after the measurements have changed, even if the new analysis failed."""
    _run(monkeypatch, IADPLUS, "--html", "x")
    _run(monkeypatch, IADPLUS, "--html", "x")
    assert "Using existing" in capsys.readouterr().out
    with (tmp_path / "x.rxt").open("a", encoding="utf-8") as file:
        file.write("0.5\n")
    os.utime(tmp_path / "x_html" / "x.txt", (0, 0))  # certainly older than the new copy
    programs.fail["iad"] = [_failed()]
    with pytest.raises(SystemExit):
        _run(monkeypatch, IADPLUS, "--html", "x")
    programs.commands.clear()
    _run(monkeypatch, IADPLUS, "--html", "x")
    assert [command[0] for command in programs.commands].count("iad") == 1


def test_incomplete_results(monkeypatch, tmp_path):
    """Results are removed when the analysis is interrupted, but earlier files are kept."""
    path = tmp_path / "x.txt"

    def interrupt(command, **_kwargs):
        if command == ["late"]:
            path.write_text(_output("*"), encoding="utf-8")
            os.utime(path, (1, 1))
        raise KeyboardInterrupt

    monkeypatch.setattr(subprocess, "run", interrupt)
    path.write_text("earlier", encoding="utf-8")
    for command, kept in (("early", True), ("late", False)):
        with pytest.raises(KeyboardInterrupt):
            IADPLUS.run_iad("iad", [command], path)
        assert path.exists() == kept


@pytest.mark.parametrize(
    "version, again",
    [("iad 4-0-0 (1 Jan 2027)\n", False), ("iad 4-0-1 (1 Feb 2027)\n", True), ("iadp 0.7.0\n", True), ("?", False)],
)
def test_another_version(version, again, programs, monkeypatch, capsys):
    """Results from another version are replaced, unless the version is unknown."""
    _run(monkeypatch, IADPLUS, "--html", "x")
    capsys.readouterr()
    programs.version = version
    _run(monkeypatch, IADPLUS, "--html", "x")
    assert ("running:" in capsys.readouterr().out) == again


def test_unknown_version(monkeypatch, tmp_path):
    """A program without a version, or a file without one, is not an error."""

    def missing(*_args, **_kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(subprocess, "run", missing)
    assert IADPLUS.installed_version("iad") == ""
    path = tmp_path / "x.txt"
    path.write_text("other\n", encoding="utf-8")
    assert not IADPLUS.made_by_installed_version(path, "iad")


def test_summary_of_marks(tmp_path):
    """The most common failures are first, and every mark of iadp is explained."""
    path = tmp_path / "x_y.txt"
    path.write_text(_output("*L!!Z"), encoding="utf-8")
    sentence, rows = IADPLUS.summarize_marks(path)
    assert sentence == "1 of 5 rows was fitted."
    assert [row[:2] for row in rows] == [("!", "2"), ("L", "1"), ("Z", "1")]
    assert rows[-1][2:] == IADPLUS.UNKNOWN_MEANING
    assert "<td>M<sub>R</sub>+M<sub>T</sub>&gt;1</td>" in IADPLUS.html_summary(path)
    assert "| `!` | 2 | $M_R+M_T>1$ |" in IADPLUS.markdown_summary(path)
    assert r"\texttt{!} & 2 & \raggedright $M_R+M_T>1$" in IADPLUS.latex_summary(path)
    for marks, expected in (("*", "The only row was fitted."), ("**", "All 2 rows were fitted.")):
        path.write_text(_output(marks), encoding="utf-8")
        assert IADPLUS.summarize_marks(path) == (expected, [])
        for summary in (IADPLUS.html_summary, IADPLUS.markdown_summary, IADPLUS.latex_summary):
            assert expected in summary(path) and "What to check" not in summary(path)
    assert set("*x+RrTtUu!P?CNLm") == set(IADPLUS.STATUS_MEANINGS)


def test_results_file(programs, monkeypatch, tmp_path):
    """The file for spreadsheets has the derived values, and blanks for what was not measured."""
    programs.output = _output("*L").replace("0.2000", "0.0000")
    _run(monkeypatch, IADPLUS, "--html", "x")
    with (tmp_path / "x_html" / "x_results.csv").open(encoding="utf-8", newline="") as file:
        first, second = csv.DictReader(file)
    assert first["wavelength [nm]"] == "500" and first["M_R"] == "0.3" and first["M_T"] == first["M_T fit"] == ""
    musp = float(first["mu_s' [1/mm]"])
    mus, thickness = float(first["mu_s [1/mm]"]), float(first["sample thickness [mm]"])
    assert mus == pytest.approx(2 * musp) and thickness == 100
    assert float(first["albedo"]) == pytest.approx(mus / (mus + 0.1), abs=1e-5)
    assert float(first["optical thickness"]) == pytest.approx((mus + 0.1) * 100, rel=1e-5)
    assert (first["mark"], second["mark"]) == ("*", "L")


def test_single_html_file(programs, monkeypatch, tmp_path):
    """An HTML report does not need the image files."""
    _run(monkeypatch, IADPLUS, "--html", "x")
    page = (tmp_path / "x_html" / "x.html").read_text(encoding="utf-8")
    assert page.count("<img ") == page.count('src="data:image/svg+xml;base64,') == 12
    assert programs.commands


@pytest.mark.parametrize(
    "values, limits",
    [([1, 1 + 1e-8], (0.95, 1.05)), ([-2, -2], (-2.1, -1.9)), ([1, 2], (0.95, 2.05)), ([0, 0], (-0.055, 0.055))],
)
def test_constant_values(values, limits, monkeypatch, tmp_path):
    """Graphs do not show how values were rounded."""
    monkeypatch.setattr(plt, "close", lambda: None)
    plt.figure()
    plt.plot([1, 2], values)
    IADPLUS.save_graph(tmp_path / "x.svg")
    assert plt.ylim() == pytest.approx(limits, abs=1e-6)


def test_long_lines():
    """Lines are broken at a space or a slash if there is one."""
    assert IADPLUS.verbatim_text("a\tb\n") == "a b\n"
    assert IADPLUS.verbatim_text("1234 6789", 6) == "1234 \n6789\n"
    assert IADPLUS.verbatim_text("1234/6789", 6) == "1234/\n6789\n"
    assert IADPLUS.verbatim_text("123456789", 6) == "123456\n789\n"
    assert IADPLUS.latex_breaks(r"a/b\_c") == r"a/\allowbreak{}b\_\allowbreak{}c"


def _with_errors(marks, *errors):
    """Return the output of iad with `-U` for these marks, with the same errors in each row."""
    lines = _output(marks).splitlines()
    ends = ["\t  Error" * 3, "\t mu_a \t mu_s'\t g", "\t[1/mm]\t[1/mm]\t[---]"]
    lines[41:44] = [line.rstrip() + "\t" + end for line, end in zip(lines[41:44], ends)]
    return "\n".join(lines[:44] + ["\t".join([line, *errors]) for line in lines[44:]]) + "\n"


def test_error_note():
    """The note says what was changed and what is missing."""
    errors = {"mua": np.array([1, np.nan, np.nan]), "g": np.array([0, np.nan, np.nan])}
    status = np.array(["*", "*", "L"])
    note = IADPLUS.error_note(errors, status, (True, True), "0.01")
    assert r"$M_R$ and $M_T$ are each off by $\pm$0.01." in note and "for 1 of the fitted rows" in note
    assert "none for the albedo" in note
    errors = {"mua": np.ones(3), "g": np.ones(3)}
    note = IADPLUS.error_note(errors, status, (False, True), "0.01")
    assert "when $M_T$ is off by" in note and "fitted rows" not in note and "scattering coefficient, albedo" in note


@pytest.mark.parametrize("option", [["--error", "0.01"], ["-U", "0.01"]])
@pytest.mark.parametrize("g_error, mus_error", [("0.00000", 0.06), ("0.10000", None)])
def test_error_bars(option, g_error, mus_error, programs, monkeypatch, tmp_path):
    """The errors are read from the output of iad."""
    programs.output = _with_errors("***", "0.05000", "0.03000", g_error)
    for mode in ("html", "notebook", "pdf"):
        _run(monkeypatch, IADPLUS, "--" + mode, *option, "x")
    commands = [command for command in programs.commands if command[0] == "iad" and command[-1] != "-v"]
    assert len(commands) == 3 and all(command[1:3] == ["-U", "0.01"] for command in commands)
    for name in ("x_html/x.html", "x_notebook/x.ipynb", "x_pdf/x.tex"):
        assert "The error bars show" in (tmp_path / name).read_text(encoding="utf-8")
    with (tmp_path / "x_html" / "x_results.csv").open(encoding="utf-8", newline="") as file:
        row = next(csv.DictReader(file))
    assert row["mark"] == "*" and float(row["mu_a error [1/mm]"]) == 0.05 and float(row["g error"]) == float(g_error)
    assert row["mu_s error [1/mm]"] == ("" if mus_error is None else str(mus_error))
    page = (tmp_path / "x_pdf" / "x.tex").read_text(encoding="utf-8")
    assert "{rrrrrrrrcrrr}" in page and r"\mbox{0.05000}" in page


def test_no_error_bars(programs, monkeypatch, tmp_path):
    """There is nothing about errors unless they are requested."""
    assert not IADPLUS.has_errors(os.devnull)
    _run(monkeypatch, IADPLUS, "--pdf", "x")
    page = (tmp_path / "x_pdf" / "x.tex").read_text(encoding="utf-8")
    assert "The error bars" not in page and "{rrrrrrrrc}" in page
    assert "error" not in (tmp_path / "x_pdf" / "x_results.csv").read_text(encoding="utf-8")
    assert len(programs.commands) > 0


def test_same_report(programs, monkeypatch, tmp_path, capsys):
    """Two files cannot have the same report, but a file may be given twice."""
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
        shutil.copy(tmp_path / "x.rxt", tmp_path / folder)
    with pytest.raises(SystemExit, match="1"):
        _run(monkeypatch, IADPLUS, "--html", "--sdir", "all", "a/x.rxt", "b/x.rxt")
    assert "would both be" in capsys.readouterr().out and programs.commands == []
    _run(monkeypatch, IADPLUS, "--html", "--sdir", "all", "a/x.rxt", "a/x")
    assert capsys.readouterr().out.count("created:") == 1


def test_no_results(programs, monkeypatch, capsys):
    """An empty result, or none at all, is explained."""
    programs.output = _output("")
    with pytest.raises(SystemExit, match="1"):
        _run(monkeypatch, IADPLUS, "--html", "x")
    assert "there are no results" in capsys.readouterr().out
    assert not IADPLUS.has_results("missing.txt")


@BOTH
@pytest.mark.parametrize(
    "text, mr, mt, expected",
    [
        ("# M_R and M_T were measured using", 0, 0, (True, True)),
        ("# Just M_R was measured using", 0.3, 0, (True, False)),
        ("# Just M_R was measured using", 0, 0.3, (False, True)),
        ("# Just M_R was measured using", 0, 0, (True, False)),
        ("# 2 input columns with LABELS: L  r  using the", 0.3, 0, (True, False)),
        ("# 2 input columns with LABELS: L  t  using the", 0, 0, (False, True)),
        ("# 2 input columns with LABELS: L  r  using the", 0.3, 0.2, (True, True)),  # with -t
        ("# 3 input columns with LABELS: L  r  t  (sample flipped)  using", 0, 0, (True, True)),
    ],
)
def test_measured_quantities(script, text, mr, mt, expected, tmp_path):
    """The header and the values show what was measured."""
    path = tmp_path / "x.txt"
    path.write_text("# first\n" + text + " method.\n", encoding="utf-8")
    assert script.measured_quantities(path, np.array([mr]), np.array([mt])) == expected


@pytest.mark.parametrize("measured, labels", [((True, False), ["$M_R$"]), ((False, True), ["$M_T$"])])
def test_one_measurement(measured, labels, monkeypatch, tmp_path):
    """Something that was not measured is not drawn."""
    monkeypatch.setattr(plt, "close", lambda: None)
    x, base = np.array([500.0, 600]), str(tmp_path / "x")
    IADPLUS.plot_rt(x, x, x, base, ".svg", measured)
    assert [line.get_label() for line in plt.gca().lines] == labels
    IADPLUS.plot_grid(x, x, x, x, np.array(["*", "*"]), base, ".svg", measured)
    assert [text.get_text() for text in plt.gca().get_legend().get_texts()] == ["measured " + labels[0]]


def test_report_with_one_measurement(programs, monkeypatch, tmp_path):
    """The graphs of the total are left out."""
    programs.output = _output().replace("0.2000", "0.0000")
    _run(monkeypatch, IADPLUS, "--html", "x")
    names = {path.stem for path in (tmp_path / "x_html").glob("*.svg")}
    assert len(names) == 9 and not names & {"x_T", "x_RTsum", "x_RTmissing"}


@pytest.mark.parametrize(
    "line, title", [("# iad -g -0.3 g=1.rxt  (g=-0.3000)", "x.rxt (assuming g=-0.300)"), ("# iad", "x.rxt")]
)
def test_grid_title(line, title, tmp_path):
    """The anisotropy may be negative or missing."""
    (tmp_path / "x.grid").write_text(line + "\n" + _grid().split("\n", 1)[1], encoding="utf-8")
    IADPLUS.plot_gridlines(str(tmp_path / "x"))
    assert plt.gca().get_title() == title


def test_failed_fit(monkeypatch, capsys):
    """A report is still made if no power law is found."""

    def curve_fit(*_args):
        raise RuntimeError

    monkeypatch.setitem(IADPLUS.add_scattering_fit.__globals__, "curve_fit", curve_fit)
    lam = np.array([500.0, 600])
    assert not IADPLUS.add_scattering_fit(lam, lam, lam > 0, "musp")
    assert "no power law was found for musp" in capsys.readouterr().out


def test_other_characters(programs, monkeypatch, tmp_path):
    """Files that are not UTF-8 or not English can be shown in every kind of report."""
    rxt = tmp_path / "x.rxt"
    text = rxt.read_text(encoding="utf-8") + "# 5 \N{DEGREE SIGN}C\n"
    rxt.write_text(text, encoding="latin-1")
    for mode in ("html", "notebook"):
        _run(monkeypatch, IADPLUS, "--" + mode, "x")
    assert "5 \N{DEGREE SIGN}C" in (tmp_path / "x_html" / "x.html").read_text(encoding="utf-8")
    assert "latin-1" in (tmp_path / "x_notebook" / "x.ipynb").read_text(encoding="utf-8")

    assert IADPLUS.latex_character_declarations("abc \xe9") == ""
    rxt.write_text(text + "# \u03bb \u201cq\u201d \u0105 \u6f22 \u0301\n", encoding="utf-8")
    _run(monkeypatch, IADPLUS, "x")
    tex = (tmp_path / "x_pdf" / "x.tex").read_text(encoding="utf-8")
    for code, shown in (
        ("03BB", r"\ensuremath{\lambda}"),
        ("201C", r"{\char34}"),
        ("0105", "a"),
        ("6F22", "?"),
        ("0301", ""),
    ):
        assert r"\DeclareUnicodeCharacter{%s}{%s}" % (code, shown) in tex
    assert programs.commands[-1][0] == "pdflatex"


@BOTH
def test_latex_characters(script):
    """Known characters are left alone, and unknown ones are replaced."""
    assert script.latex_character_declarations("abc \xe9") == ""
    text = script.latex_character_declarations("\u03bb\u201c\u0105\u6f22")
    assert [line.split("}{", 1)[1][:-1] for line in text.splitlines()] == [
        "a",
        r"\ensuremath{\lambda}",
        r"{\char34}",
        "?",
    ]


def test_formulas_in_html():
    """Browsers do not need other software to show the formulas."""
    assert IADPLUS.html_math("at $\\mu_s&#x27;$ or $\\pm1$") == "at μ<sub>s</sub>′ or ±1"


@BOTH
def test_links(script, programs):
    """Results link to the version of iad that made them, but never to another repository."""
    name = "iadplus" if script is IADPLUS else "iadsum"

    def link():
        (first, url), (second, same) = script.github_version_links("iad", "4-0-0")
        assert (first, second, url) == ("iad", name, same)
        return url

    home = "https://github.com/me/iad"
    assert link() == IAD_URL
    for remote in ("git@github.com:me/data.git", "https://example.com/me/iad"):
        programs.git = {"remote": remote, "rev-parse": "1234"}
        assert link() == IAD_URL
    for remote in ("git@github.com:me/iad.git", home, home + ".git"):
        programs.git = {"remote": remote}
        assert link() == home
        programs.git["rev-parse"] = "1234"
        assert link() == home + "/tree/1234"
        programs.git["describe"] = "v4.0.0"
        assert link() == home + "/tree/1234"  # because there are changes
        programs.git["diff"] = ""
        assert link() == home + "/releases/tag/v4.0.0"


@BOTH
def test_unknown_program(script, tmp_path):
    """The first line has to say what made the file."""
    path = tmp_path / "x.txt"
    path.write_text(FIRST_LINE, encoding="utf-8")
    assert script.output_version(path) == ("iad", "4-0-0")
    path.write_text("nothing\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bad contents"):
        script.output_version(path)


def test_summary_escapes():
    """Special characters are safe in LaTeX."""
    assert IADSUM.latex_escape("a_b & 5%") == r"a\_b \& 5\%"
    assert IADSUM.latex_url("http://a_b") == r"\url{\detokenize{http://a_b}}"


def test_summary_without_links(tmp_path):
    """The list of reports is left out when it is empty."""
    path = tmp_path / "x.html"
    IADSUM.write_html_summary(path, "iadsum", [("iad", IAD_URL)], ["iad x\n"], [], [("A", "a.svg")])
    text = path.read_text(encoding="utf-8")
    assert "Summarized reports" not in text and 'src="a.svg"' in text


def test_grids(tmp_path, capsys):
    """Lines that are not in a grid are not drawn."""
    base = str(tmp_path / "x")
    assert IADPLUS.grid_header(base) == IADPLUS.PLAIN_GRID_HEADER
    IADPLUS.plot_gridlines(base)
    assert "no grid file" in capsys.readouterr().out and not plt.gca().lines
    path = tmp_path / "x.grid"
    path.write_text("# only a header\n", encoding="utf-8")
    assert IADPLUS.grid_header(base) == IADPLUS.PLAIN_GRID_HEADER
    path.write_text(_grid(5), encoding="utf-8")
    IADPLUS.plot_gridlines(base)
    everything = len(plt.gca().lines)
    plt.figure()
    path.write_text(_grid(5, skip=(0.95, 0.5)), encoding="utf-8")
    IADPLUS.plot_gridlines(base)
    assert len(plt.gca().lines) == everything - 2


def test_missing_values_in_grid():
    """Missing values are the mean of the neighbors, starting at the edge of the hole."""
    z = np.array([[1.0, 1, 1], [1, np.nan, 3], [1, np.nan, np.nan]])
    IADPLUS.fill_nan_neighbors(z)
    assert z[1, 1] == pytest.approx(5 / 3) and z[2, 1] == 1 and z[2, 2] == 3
    nothing = np.full((2, 2), np.nan)
    IADPLUS.fill_nan_neighbors(nothing)
    assert np.isnan(nothing).all()


def test_only_failures(tmp_path):
    """A graph does not need any rows that fit."""
    x = np.array([500.0, 600])
    IADPLUS.plot_good_and_bad(x, x, np.array(["R", "R"]))
    assert [line.get_linestyle() for line in plt.gca().lines] == ["None"]
    plt.figure()
    IADPLUS.plot_grid(x, x, x, x, np.array(["R", "R"]), str(tmp_path / "x"), ".svg")
    assert list(tmp_path.glob("x*.svg"))


def test_header_table(tmp_path):
    """The table has the values in the header, with their units and notes."""
    assert IADPLUS.split_output_header_value(" ") == ("", "")
    assert IADPLUS.format_output_header_description("Size", "mm (top)") == "Size [mm] (top)"
    path = tmp_path / "x.txt"
    path.write_text(FIRST_LINE + "\n", encoding="utf-8")
    assert IADPLUS.html_header_table(path) == ""
    assert "|" not in IADPLUS.markdown_header_table(path)
    with (tmp_path / "x.tex").open("w", encoding="utf-8") as file:
        IADPLUS.write_latex_header_table(file, path)
        IADPLUS.write_latex_output_file(file, path)
    text = (tmp_path / "x.tex").read_text(encoding="utf-8")
    assert "longtable" not in text and FIRST_LINE in text


def test_blank_lines_in_results(tmp_path):
    """Blank lines after the results are not part of the table."""
    path = tmp_path / "x.txt"
    counts = []
    for end in ("", "\n\n"):
        path.write_text(_output("**") + end, encoding="utf-8")
        with (tmp_path / "x.tex").open("w", encoding="utf-8") as file:
            IADPLUS.write_latex_output_file(file, path)
        counts.append((tmp_path / "x.tex").read_text(encoding="utf-8").count(r"\\"))
    assert counts[0] == counts[1] > 0


def test_displayed_names(monkeypatch):
    """Windows has no relative path to another drive."""

    def another_drive(_path):
        raise ValueError

    assert IADPLUS.display_input_path("x.rxt") == "x.rxt"
    path = str(DATA / "basic_A.rxt")
    monkeypatch.setattr("os.path.relpath", another_drive)
    assert IADPLUS.display_input_path(path) == path


def test_same_command(tmp_path):
    """Results are only used again if they were made by the same command."""
    path = tmp_path / "x.txt"
    assert not IADPLUS.txt_matches_iad_command(path, "iad x")
    path.write_text("# version\n# iad x\n", encoding="utf-8")
    assert IADPLUS.txt_matches_iad_command(path, "iad x")
    assert not IADPLUS.txt_matches_iad_command(path, "iad y")
    path.write_text("# version\n1 2\n# iad x\n", encoding="utf-8")
    assert not IADPLUS.txt_matches_iad_command(path, "iad x")
