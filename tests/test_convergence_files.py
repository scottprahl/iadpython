"""Rows from measurements that have been hard to invert.

The files in ``tests/data/convergence`` and the expected results are copies of those in
``iad``, so this also checks that both programs find the same properties.  Lost light is
not included.  Rows that no sample can match must keep failing.
"""

import pathlib
import sys

import pytest

from iadpython import iadcommand

DATA = pathlib.Path(__file__).parent / "data" / "convergence"
FILES = sorted(DATA.glob("*.rxt"))


def _rows(text):
    """Return the fields of every result row."""
    return [line.split() for line in text.splitlines() if line.strip() and not line.startswith("#")]


def _expected():
    """Return the expected rows for each file."""
    sections = (DATA / "expected.txt").read_text(encoding="utf-8").split("# ")[1:]
    return {section.split("\n", 1)[0].strip(): _rows(section.split("\n", 1)[1]) for section in sections}


def test_every_file_has_expected_results():
    """No file may be skipped because its results are missing."""
    assert sorted(_expected()) == [path.stem for path in FILES]


@pytest.mark.parametrize("path", FILES, ids=lambda path: path.stem)
def test_same_result_as_iad(path, tmp_path, monkeypatch):
    """Each row must succeed or fail as in iad, and give the same properties."""
    output = tmp_path / "result.txt"
    options = ["-X"] if path.stem == "dual_beam" else []
    monkeypatch.setattr(sys, "argv", ["iadp", *options, "-M", "0", "-V", "0", "-o", str(output), str(path)])
    with pytest.raises(SystemExit) as stop:
        iadcommand.main()
    assert stop.value.code == 0

    actual = _rows(output.read_text(encoding="utf-8"))
    expected = _expected()[path.stem]
    assert len(actual) == len(expected)
    for found, wanted in zip(actual, expected):
        # iadp uses + for every search that fails, and iad uses x when it has finished searching
        assert found[-1] == wanted[-1].replace("x", "+"), found
        if wanted[-1] == "*":
            assert float(found[5]) == pytest.approx(float(wanted[5]), abs=3e-4, rel=2e-3), found
            assert float(found[6]) == pytest.approx(float(wanted[6]), abs=3e-4, rel=2e-3), found


def _command_line_row(capsys, monkeypatch, *options):
    """Return the result row for a measurement on the command line."""
    monkeypatch.setattr(sys, "argv", ["iadp", "-V", "1", *options])
    with pytest.raises(SystemExit) as stop:
        iadcommand.main()
    assert stop.value.code == 0
    return [row for row in _rows(capsys.readouterr().out) if len(row) > 5][-1]


def test_more_light_out_than_in(capsys, monkeypatch):
    """Without a sphere, M_R + M_T cannot exceed 1."""
    row = _command_line_row(capsys, monkeypatch, "-r", "0.5", "-t", "0.501")
    assert row[-1] == "!"
    assert float(row[5]) == float(row[6]) == 0
    assert _command_line_row(capsys, monkeypatch, "-r", "0.5", "-t", "0.5")[-1] == "*"


def test_error_limit(monkeypatch, tmp_path):
    """A miss of 0.4% is a match only when -e allows it."""
    path = DATA / "medium_sample.rxt"
    for limit, letter in (("0.000001", "+"), ("0.0001", "*")):
        output = tmp_path / "limit.txt"
        options = ["-e", limit, "-M", "0", "-V", "0", "-l", "800 800", "-o", str(output)]
        monkeypatch.setattr(sys, "argv", ["iadp", *options, str(path)])
        with pytest.raises(SystemExit):
            iadcommand.main()
        assert _rows(output.read_text(encoding="utf-8"))[-1][-1] == letter
