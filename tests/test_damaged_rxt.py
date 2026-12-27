"""Tests for data files with missing, extra, or unreadable values."""

import numpy as np
import pytest

import iadpython

HEADER = """IAD1 # required
1.4
1.5
1
0
5
0.99
1
203 25 13 2 0.95
203 25 0 2 0.95
"""


def _read(tmp_path, text):
    path = tmp_path / "data.rxt"
    path.write_text(text, encoding="utf-8")
    return iadpython.read_rxt(str(path))


@pytest.mark.parametrize(
    "data, message",
    [
        ("L r t\n800 0.3 0.1\n801 0.3 7.8e-\n", "line 13 .*'7.8e-' is not a number"),
        ("L r t\n800 0.3 0.1\n801 0.3\n802 0.3 0.1\n", "line 13 .*should be 3 values, but this has 2"),
        ("2\n800 0.3 0.1\n801 0.3\n802 0.3 0.1\n", "line 13 .*should be 3 values, but this has 2"),
        ("r t\n0.3 0.1\n\n0.3 0.1 0.2 # note\n", "line 14 .*should be 2 values, but this has 3"),
        ("600.00 0.3 0.1\n601.00 0.3 0.1\n", "line 11 .*'600.00' should be the number of measurements"),
        ("2 0.3 0.1 0.4\n", "line 11 .*should be 2 values, but this has 1"),
        ("L r t\n", "no data"),
        ("", "ends before the end of the header"),
    ],
)
def test_damaged_data(tmp_path, data, message):
    """The error says which line is wrong and why."""
    with pytest.raises(ValueError, match=message):
        _read(tmp_path, HEADER + data)


def test_damaged_header(tmp_path):
    """Problems in the header are also described."""
    with pytest.raises(ValueError, match="line 2 .*'1x' is not a number"):
        _read(tmp_path, HEADER.replace("1.4", "1x") + "r\n0.3\n")
    with pytest.raises(ValueError, match="ends before the end of the header"):
        _read(tmp_path, "IAD1\n1.4\n")


@pytest.mark.parametrize("legend", ["2", "2.00", "2 # note", "2 measurements", "L r t", "L-r-t"])
def test_undamaged_data(tmp_path, legend):
    """Comments and blank lines are fine, and so is 2.00 for the number of measurements."""
    exp = _read(tmp_path, HEADER + legend + "\n800 0.3 0.1\n\n# note\n801 0.4 0.2 # note\n")
    np.testing.assert_array_equal(exp.lambda0, [800, 801])
    np.testing.assert_array_equal(exp.m_r, [0.3, 0.4])
    np.testing.assert_array_equal(exp.m_t, [0.1, 0.2])
    assert exp.num_measures == 2


def test_everything_on_one_line(tmp_path):
    """A line can hold several rows when the data follows the number of measurements."""
    exp = _read(tmp_path, HEADER.replace(" # required", "").replace("\n", " ") + "2 0.3 0.1 0.4 0.2")
    np.testing.assert_array_equal(exp.m_r, [0.3, 0.4])
    np.testing.assert_array_equal(exp.m_t, [0.1, 0.2])
