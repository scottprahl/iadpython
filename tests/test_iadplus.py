"""Tests for iadplus and iadsum, which are copied from the iad repository."""

import pathlib
import runpy
import shutil
from unittest.mock import patch

import nbformat
import pytest

import iadpython
from iadpython import iadplus_entry, iadsum_entry

DATA = pathlib.Path(__file__).parent / "data"
PACKAGE = pathlib.Path(iadpython.__file__).parent
IADPLUS = runpy.run_path(str(PACKAGE / "iadplus"), run_name="__iadplus_test__")


def run_iadplus(*args):
    """Run the installed iadplus command."""
    with patch("sys.argv", ["iadplus", *[str(arg) for arg in args]]):
        iadplus_entry.main()


def run_iadsum(*args):
    """Run the installed iadsum command."""
    with patch("sys.argv", ["iadsum", *[str(arg) for arg in args]]):
        iadsum_entry.main()


@pytest.fixture(name="rxt")
def fixture_rxt(tmp_path):
    """Copy a small file of measurements to a temporary directory."""
    return pathlib.Path(shutil.copy(DATA / "basic_A.rxt", tmp_path / "basic_A.rxt"))


@pytest.mark.parametrize("name", ["basic_A", "sample_C", "sample_E"])
def test_html_report(tmp_path, name):
    """Files with zero, one, and two spheres give complete reports."""
    text = (DATA / f"{name}.rxt").read_text(encoding="utf-8")
    rxt = tmp_path / "measured.rxt"
    rxt.write_text(text, encoding="utf-8")
    run_iadplus("--html", "-M", "0", rxt)

    page = (tmp_path / "measured_html" / "measured.html").read_text(encoding="utf-8")
    assert f"iadp {iadpython.__version__}" in page
    assert "zenodo.8361414" in page
    assert "github.com/scottprahl/iad<" not in page
    assert IADPLUS["PLAIN_GRID_HEADER"] in page
    assert "Cramér" not in page  # iadp does not calculate the correlation


def test_every_row_is_read(rxt):
    """The report uses all of the rows, however long the header is."""
    run_iadplus("--html", "-M", "0", rxt)
    lines = (rxt.parent / "basic_A_html" / "basic_A.txt").read_text(encoding="utf-8").splitlines()
    assert all(line.startswith("#") for line in lines[:44])
    assert not any(line.startswith("#") for line in lines[44:])


def test_existing_output_is_reused(rxt, capfd):
    """The analysis is not repeated unless the options change or it is forced."""
    run_iadplus("--html", "-M", "0", rxt)
    assert "running:" in capfd.readouterr().out
    run_iadplus("--html", "-M", "0", rxt)
    assert "Using existing" in capfd.readouterr().out
    run_iadplus("--html", "--force", "-M", "0", rxt)
    assert "running:" in capfd.readouterr().out


def test_notebooks(rxt):
    """The notebooks from iadplus and iadsum are valid."""
    run_iadplus("--notebook", "--fit", "-M", "0", rxt)
    run_iadsum(rxt.parent)
    for path in ("basic_A_notebook/basic_A.ipynb", "summary/summary.ipynb"):
        notebook = nbformat.read(rxt.parent / path, as_version=4)
        nbformat.validate(notebook)
        assert f"iadp {iadpython.__version__}" in notebook.cells[0].source


def test_html_summary(rxt):
    """A summary has the same format as the reports."""
    run_iadplus("--html", "-M", "0", rxt)
    run_iadsum(rxt.parent)
    page = (rxt.parent / "summary" / "summary.html").read_text(encoding="utf-8")
    assert "basic_A.html" in page
    assert f"iadp {iadpython.__version__}" in page


def test_latex_report(rxt, capsys):
    """The LaTeX source is complete, even without pdflatex."""

    def no_pdflatex(_tex_path):
        raise FileNotFoundError

    script = {}

    def run_path(path, run_name):
        script.update(run_script(path, run_name=run_name))
        script["main"].__globals__["run_pdflatex"] = no_pdflatex
        return script

    run_script = runpy.run_path
    with patch.object(iadplus_entry.runpy, "run_path", run_path):
        with pytest.raises(SystemExit):
            run_iadplus("-M", "0", rxt)

    assert "pdflatex was not found" in capsys.readouterr().out
    (tex,) = (rxt.parent / "basic_A_pdf").glob("*.tex")
    source = tex.read_text(encoding="utf-8")
    assert r"\end{document}" in source
    assert "zenodo.8361414" in source


@pytest.mark.parametrize(
    "line, expected",
    [
        ("# Inverse Adding-Doubling iadp 0.7.0 ", ("iadp", "0.7.0")),
        ("# Inverse Adding-Doubling iad 4-0-0 (29 Jul 2026) ", ("iad", "4-0-0")),
        ("# Inverse Adding-Doubling 3-15-2 (8 Mar 2024) ", ("iad", "3-15-2")),
    ],
)
def test_output_version(tmp_path, line, expected):
    """The output of either program is recognized."""
    path = tmp_path / "output.txt"
    path.write_text(line + "\n", encoding="utf-8")
    assert IADPLUS["output_version"](str(path)) == expected


def test_output_version_of_another_file(tmp_path):
    """Other files are rejected."""
    path = tmp_path / "output.txt"
    path.write_text("something else\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bad contents"):
        IADPLUS["output_version"](str(path))
