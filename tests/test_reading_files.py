"""Test files that are unusual or damaged."""

import io

import numpy as np
import pytest
import iadpython
from iadpython import rxt, txt

HEADER = "IAD1 1.4 {n_slide} 2 {t_slide} 5 0.98 {spheres}\n200 20 13 5 0.97\n200 20 0 5 0.96\n"


def _file(tmp_path, data, comment="", **kwargs):
    """Return a file with these measurements."""
    path = tmp_path / "data.rxt"
    header = HEADER.format(**{"n_slide": 1.5, "t_slide": 1, "spheres": 1, **kwargs})
    path.write_text(comment + header + data, encoding="utf-8")
    return path


def test_seven_old_columns(tmp_path):
    """Old files may have the reflectance of each wall and standard for every wavelength."""
    row = [0.3, 0.2, 0.1, 0.91, 0.92, 0.93, 0.94]
    text = " ".join(str(x) for x in row)
    exp = iadpython.read_rxt(_file(tmp_path, f"7\n500 {text}\n600 {text}\n"))
    found = [
        exp.m_r,
        exp.m_t,
        exp.m_u,
        exp.r_sphere.r_wall,
        exp.t_sphere.r_wall,
        exp.r_sphere.r_std,
        exp.t_sphere.r_std,
    ]
    assert np.transpose(found) == pytest.approx(np.array([row, row]))
    assert list(exp.lambda0) == [500, 600]
    with pytest.raises(ValueError, match="1 to 7"):
        iadpython.read_rxt(_file(tmp_path, f"8\n{text} 0.95\n"))


def test_unknown_column(tmp_path):
    """A letter that means nothing is refused."""
    with pytest.raises(ValueError, match="z"):
        iadpython.read_rxt(_file(tmp_path, "r t z\n0.3 0.2 1\n"))
    exp = iadpython.read_rxt(_file(tmp_path, "r t\n0.3 0.2\n"))
    with pytest.raises(ValueError, match='column type "z"'):
        rxt.fill_in_data_variable(exp, np.array([[1.0]]), "z")


def test_wrong_files(tmp_path):
    """Files that do not exist or are something else are refused."""
    path = tmp_path / "missing.rxt"
    with pytest.raises(FileNotFoundError):
        iadpython.read_rxt(path)
    with pytest.raises(ValueError, match="missing.rxt"):
        rxt.read_and_remove_notation(path)
    path.write_text("IAD2 1.4\n", encoding="utf-8")
    for reader in (iadpython.read_rxt, rxt.read_and_remove_notation):
        with pytest.raises(ValueError, match="[Dd]oes not start with IAD1"):
            reader(path)


def test_remove_notation(tmp_path):
    """Only the numbers are left."""
    path = tmp_path / "data.rxt"
    path.write_text("IAD1 # magic\n 1.4   # index\n\n0.3, 0.2 # data\n", encoding="utf-8")
    assert rxt.read_and_remove_notation(path) == "1.4 0.3 0.2"


def test_slide_without_an_index(tmp_path):
    """An index of zero means that there is no slide."""
    sample = iadpython.read_rxt(_file(tmp_path, "r\n0.3\n", n_slide=0)).sample
    assert (sample.n_above, sample.n_below, sample.d_above, sample.d_below) == (1, 1, 0, 0)


@pytest.mark.parametrize(
    "options, columns, fraction, baffles",
    [
        ("-c 0.4 -H 1", "r t", 0.4, (True, False)),
        ("-H 2", "r t", None, (False, True)),
        ("-H 0 -c 0", "r t", 0, (False, False)),
        ("-H 3", "r t", None, (True, True)),
        ("-c x -H y", "r t", None, (True, True)),
        ("-c 0.4 -H 0", "r c H", 0.7, (True, False)),
        ("-M 0", "r t", None, (True, True)),
    ],
)
def test_options_in_comments(options, columns, fraction, baffles, tmp_path):
    """A comment may have options, but columns are more important."""
    row = {"r t": "0.3 0.2", "r c H": "0.3 0.7 1"}[columns]
    exp = iadpython.read_rxt(_file(tmp_path, f"{columns}\n{row}\n", comment=f"# use iad options {options}\n"))
    default = iadpython.read_rxt(_file(tmp_path, "r t\n0.3 0.2\n")).fraction_of_rc_in_mr
    assert np.all(np.asarray(exp.fraction_of_rc_in_mr) == (default if fraction is None else fraction))
    point = exp.point_at(0)
    assert (bool(point.r_sphere.baffle), bool(point.t_sphere.baffle)) == baffles


def test_result_tables(tmp_path):
    """The mark at the end of a row may be missing, but not the numbers."""
    path = tmp_path / "data.txt"
    path.write_text("# comment\n1 2 3 4 | 5 6 7 8\n", encoding="utf-8")
    numbers, marks = txt.read_iad_output_table(path)
    assert numbers.tolist() == [[1, 2, 3, 4, 5, 6, 7, 8]] and list(marks) == [""]
    path.write_text("1 2 3 4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no IAD result rows"):
        txt.read_iad_output_table(path)


def test_wrong_result_files(tmp_path):
    """Results must exist and come from iad."""
    path = tmp_path / "data.txt"
    with pytest.raises(ValueError, match="data.txt"):
        txt.read_txt(path)
    path.write_text("# something else\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not start with"):
        txt.read_txt(path)


def test_line_without_a_comment(capsys):
    """Every line of the header must be a comment."""
    assert txt.get_number_from_line(io.StringIO("# beam = 5.0 mm\n")) == 5
    assert txt.get_number_from_line(io.StringIO("beam = 5.0 mm\n")) == 0
    assert "should start with" in capsys.readouterr().out
