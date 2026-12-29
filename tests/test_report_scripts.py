"""Test iadplus and iadsum without `iad`, `git`, or `pdflatex`.

These scripts belong to the iad repository.  Change them there, and then use `make sync-iadplus`.
"""

import pathlib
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
    state = SimpleNamespace(commands=[], output=_output(), grid=_grid(), fail={}, git={})
    monkeypatch.chdir(tmp_path)

    def run(command, **_kwargs):
        state.commands.append(command)
        name = pathlib.Path(command[0]).name
        failures = state.fail.get(name, [])
        error = failures.pop(0) if failures else None
        if error:
            raise error
        if name in ("iad", "iadp"):
            base = pathlib.Path(command[-1])
            text = state.output.replace(HEADER[0], "# " + " ".join(command))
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
    del names["z"], names["o"]
    for name, takes_value in names.items():
        assert name in (IADPLUS.IAD_OPTIONS_WITH_VALUES if takes_value else IADPLUS.IAD_OPTIONS_WITHOUT_VALUES), name


@pytest.mark.parametrize(
    "arguments, message",
    [
        ([], "at least one input file is required"),
        (["-z", "x"], "does not support passing -z"),
        (["-Z", "x"], "unknown iad option -Z"),
        (["x", "-M"], "-M requires an argument"),
        (["x", "--dir"], "--dir requires an argument"),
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
    [(["--dir", "out"], "out"), (["--dir=out"], "out"), (["--sdir", "all"], "all/x"), ([], "x_html")],
)
def test_output_directory(options, folder, programs, monkeypatch, tmp_path):
    """Files with earlier results are copied into the directory."""
    (tmp_path / "x.txt").write_text("# old\n", encoding="utf-8")
    (tmp_path / "x.grid").write_text(_grid(5), encoding="utf-8")
    _run(monkeypatch, IADPLUS, "--html", *options, "--", "x.rxt")
    page = (tmp_path / folder / "x.html").read_text(encoding="utf-8")
    assert "Derived Values Correlation" in page
    assert programs.commands[0][0] == "iad"  # because the old results had another command


def test_wrong_files(programs, monkeypatch, tmp_path, capsys):
    """Files that are missing or something else are skipped."""
    (tmp_path / "notes.md").write_text("x", encoding="utf-8")
    _run(monkeypatch, IADPLUS, "--html", "a", "b.rxt", "notes.md")
    assert capsys.readouterr().out == 'input file "a.rxt" not found\ninput file "b.rxt" not found\n'
    with pytest.raises(SystemExit):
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
    programs.fail["pdflatex"] = [_failed(output="bad report")]
    _run(monkeypatch, IADPLUS, "x")
    output = capsys.readouterr().out
    assert "bad report" in output and "pdflatex failed for" in output
    programs.fail["pdflatex"] = [_failed()]
    _run(monkeypatch, IADPLUS, "x")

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
