"""Module for reading rxt files.

This reads an input rxt file and saves the parameters into an
Experiment object.

Example::

    >>> import numpy
    >>> import matplotlib.pyplot as plt
    >>> import iadpython
    >>>
    >>> filename = 'ink.rxt'
    >>> exp = iadpython.read_rxt(filename)
    >>> if exp.lambda0 is None:
    >>>     plt.plot(exp.m_r)
    >>> else:
    >>>     plt.plot(exp.lambda0, exp.m_r)
    >>> plt.ylabel("measured reflectance")
    >>> plt.title(filename)
    >>> plt.show()
"""

import re
from pathlib import Path
import numpy as np
import iadpython

__all__ = ("read_rxt", "read_and_remove_notation")


def _read_text(filename):
    """Return the text in a file, which may be in an older encoding than UTF-8."""
    try:
        return Path(filename).read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return Path(filename).read_text(encoding="latin-1")


def read_and_remove_notation(filename):
    """Read file and remove all whitespace and comments."""
    s = ""

    if not Path(filename).exists():
        raise ValueError('input file "%s" must end in ".rxt"' % filename)

    for line in _read_text(filename).split("\n"):
        line = re.sub(r"\s*#.*", "", line)
        line = re.sub(r", ", " ", line)
        s += line + "\n"

    if len(re.findall("IAD1", s)) == 0:
        raise ValueError("Not an .rxt file. (Does not start with IAD1)")

    s = re.sub(r"IAD1", "", s)
    s = re.sub(r"\s+", " ", s)
    s = s.rstrip()
    s = s.lstrip()
    return s


def _to_float(word, line):
    """Return a number or raise ValueError that says where the problem is."""
    try:
        return float(word)
    except ValueError:
        raise ValueError(f"line {line} of the input file: '{word}' is not a number") from None


def _read_lines(filename):
    """Return a list with the line number and the words of every line that is not blank."""
    text = _read_text(filename)
    if "IAD1" not in text:
        raise ValueError("Not an .rxt file. (Does not start with IAD1)")

    lines = []
    for number, line in enumerate(text.split("\n"), 1):
        words = line.split("#")[0].replace("IAD1", "").replace(", ", " ").split()
        if words:
            lines.append((number, words))
    return lines


def _read_header(lines):
    """Remove the header from lines and return the 17 numbers in it."""
    header = []
    while len(header) < 17:
        if not lines:
            raise ValueError("the input file ends before the end of the header")
        number, words = lines[0]
        header.append(_to_float(words.pop(0), number))
        if not words:
            lines.pop(0)
    return header


def _read_legend(lines):
    """Remove the line that describes the columns.

    This line has a letter for each column or the number of measurements in each row.  The first
    row of data may follow the number on the same line, and then a line can hold several rows.

    Returns:
        letters (possibly empty), the number of measurements (zero if there are letters), and
        whether a line can hold several rows
    """
    if not lines:
        raise ValueError("the input file ends before the end of the header")
    number, words = lines.pop(0)
    if not words[0][0].isdigit():
        return "".join(words).replace("-", ""), 0, False

    match = re.match(r"[\d.]+", words[0])
    if match[0].count(".") > 1 or float(match[0]) not in range(1, 8):
        raise ValueError(
            f"line {number} of the input file: '{words[0]}' should be the number of measurements "
            "in each row (1 to 7) or a letter for each column"
        )
    terse = len(words) > 1 and words[1][0] in "0123456789.-+"
    if terse:
        lines.insert(0, (number, words[1:]))
    return "", int(float(match[0])), terse


def _read_rows(lines, columns, terse=False):
    """Return an array with a row for each line, or for several on each line if terse."""
    rows = []
    for number, words in lines:
        values = [_to_float(word, number) for word in words]
        size = columns if terse else len(values)
        for i in range(0, len(values), size):
            row = values[i : i + size]
            if len(row) != columns:
                raise ValueError(
                    f"line {number} of the input file: there should be {columns} values, but this has {len(row)}"
                )
            rows.append(row)
    return np.array(rows)


def fill_in_data_fixed(exp, data_in_columns):
    """Read data the old way, by fixed column position."""
    col = 0
    if data_in_columns[0, 0] > 1:
        exp.lambda0 = data_in_columns[:, 0]
        col = 1
    exp.m_r = data_in_columns[:, col]
    if exp.num_measures >= 2:
        exp.m_t = data_in_columns[:, col + 1]
    if exp.num_measures >= 3:
        exp.m_u = data_in_columns[:, col + 2]
    if exp.num_measures >= 4:
        exp.r_sphere.set_unchecked(r_wall=data_in_columns[:, col + 3])
    if exp.num_measures >= 5:
        exp.t_sphere.set_unchecked(r_wall=data_in_columns[:, col + 4])
    if exp.num_measures >= 6:
        exp.r_sphere.set_unchecked(r_std=data_in_columns[:, col + 5])
    if exp.num_measures >= 7:
        exp.t_sphere.set_unchecked(r_std=data_in_columns[:, col + 6])


# A column has the same limits as the command-line option with the same letter.  The measurements
# and the reflectances of the wall and the standards only affect one row and are tested later.
_COLUMN_LIMITS = {
    **dict.fromkeys("acCfK", (0, 1, 0)),
    **dict.fromkeys("AbBdDeEFjyY", (0, np.inf, 0)),
    "g": (-1, 1, 0),
    "H": (0, 3, 1),
    "i": (0, 90, 0),
    "M": (0, 50, 1),
    **dict.fromkeys("nN", (0.1, 10, 0)),
    "q": (4, np.inf, 4),
    "S": (0, 2, 1),
}


def _check_column(letter, values):
    """Raise an error if a value in a column is not allowed by the option with the same letter."""
    if letter not in _COLUMN_LIMITS:
        return
    low, high, step = _COLUMN_LIMITS[letter]
    bad = (values < low) | (values > high)
    if letter == "i":
        bad |= values == high  # light at 90 degrees never enters the sample
    if step:
        bad |= values % step != 0
    if np.any(bad):
        rule = f"at least {low:g}" if high == np.inf else f"from {low:g} to {high:g}"
        if letter == "i":
            rule = "at least 0 and less than 90"
        if step:
            rule += " and a whole number" if step == 1 else f" and a multiple of {step}"
        raise ValueError(f"column '{letter}' of the input file has {values[bad][0]:g}, but it must be {rule}")


def fill_in_data_variable(exp, data_in_columns, column_letters_str):
    """Read data and interpret it according to column_letters_str."""
    for col, letter in enumerate(column_letters_str):
        _check_column(letter, data_in_columns[:, col])
        if letter == "A":
            exp.default_mua = data_in_columns[:, col]
        elif letter == "a":
            exp.default_a = data_in_columns[:, col]
        elif letter == "b":
            exp.default_b = data_in_columns[:, col]
        elif letter == "B":
            exp.d_beam = data_in_columns[:, col]
        elif letter == "c":
            exp.fraction_of_rc_in_mr = data_in_columns[:, col]
        elif letter == "C":
            exp.fraction_of_tc_in_mt = data_in_columns[:, col]
        elif letter == "d":
            exp.sample.d = data_in_columns[:, col]
        elif letter == "D":
            exp.sample.d_above = data_in_columns[:, col]
            exp.sample.d_below = data_in_columns[:, col]
        elif letter == "E":
            exp.sample.b_above = data_in_columns[:, col]
            exp.sample.b_below = data_in_columns[:, col]
        elif letter == "e":
            exp.tolerance = data_in_columns[:, col]
        elif letter == "f":
            exp.f_r = data_in_columns[:, col]
        elif letter == "g":
            exp.default_g = np.clip(data_in_columns[:, col], -0.999999, 0.999999)  # as -g does
        elif letter == "H":
            exp._row_baffles = data_in_columns[:, col].astype(int)  # pylint: disable=protected-access
        elif letter == "i":
            exp._row_nu_0 = np.cos(np.radians(data_in_columns[:, col]))  # pylint: disable=protected-access
        elif letter == "j":
            exp.default_musp = data_in_columns[:, col]
        elif letter == "t":
            exp.m_t = data_in_columns[:, col]
        elif letter == "L":
            exp.lambda0 = data_in_columns[:, col]
        elif letter == "F":
            exp.default_mus = data_in_columns[:, col]
        elif letter == "n":
            exp.sample.n = data_in_columns[:, col]
        elif letter == "N":
            exp.sample.n_above = data_in_columns[:, col]
            exp.sample.n_below = data_in_columns[:, col]
        elif letter == "r":
            exp.m_r = data_in_columns[:, col]
        elif letter == "R":
            exp.r_sphere.set_unchecked(r_std=data_in_columns[:, col])
        elif letter == "M":
            exp.max_mc_iterations = data_in_columns[:, col].astype(int)
        elif letter == "q":
            exp._row_quad_pts = data_in_columns[:, col].astype(int)  # pylint: disable=protected-access
        elif letter == "S":
            exp.num_spheres = data_in_columns[:, col].astype(int)
        elif letter == "T":
            exp.t_sphere.set_unchecked(r_std=data_in_columns[:, col])
        elif letter == "u":
            exp.m_u = data_in_columns[:, col]
        elif letter == "w":
            exp.r_sphere.set_unchecked(r_wall=data_in_columns[:, col])
            if "W" not in column_letters_str:
                exp.t_sphere.set_unchecked(r_wall=data_in_columns[:, col])
        elif letter == "W":
            exp.t_sphere.set_unchecked(r_wall=data_in_columns[:, col])
        elif letter == "y":
            exp.wall_length_r = data_in_columns[:, col]
        elif letter == "Y":
            exp.wall_length_t = data_in_columns[:, col]
        elif letter == "K":
            exp.wall_reflectance = data_in_columns[:, col]
        else:
            raise ValueError('unimplemented column type "%s"' % letter)

    # last because the thickness may be in a later column
    exp.scale_constraints()


def _parse_iad_options_from_comments(filename):
    """Scan rxt comment lines for embedded iad command-line options.

    Lines matching ``# ... Use iad options ... -FLAG VALUE ...`` are parsed for
    recognized flags and returned as a dict.  This allows rxt files that were
    designed for the C iad binary with specific flags to encode those flags as
    documentation comments that the Python parser can also honor.

    Currently recognized flags:
        -c VALUE   fraction of unscattered reflectance collected (fraction_of_rc_in_mr)
        -H VALUE   sphere baffle configuration  (0=none, 1=R, 2=T, 3=both)
    """
    opts = {}
    for line in _read_text(filename).split("\n"):
        m = re.search(r"#.*[Uu]se iad options(.*)", line)
        if not m:
            continue
        flag_str = m.group(1)
        mc = re.search(r"-c\s+(\S+)", flag_str)
        if mc:
            try:
                opts["fraction_of_rc_in_mr"] = float(mc.group(1))
            except ValueError:
                pass
        mh = re.search(r"-H\s+(\S+)", flag_str)
        if mh:
            try:
                opts["H"] = int(mh.group(1))
            except ValueError:
                pass
    return opts


def read_rxt(filename):
    """Read an IAD input file in .rxt format.

    Args:
        filename: .rxt filename

    Returns:
        Experiment object
    """
    iad_opts = _parse_iad_options_from_comments(filename)
    lines = _read_lines(filename)
    x = _read_header(lines)
    column_letters_str, num_measures, terse = _read_legend(lines)
    if not lines:
        raise ValueError("the input file has no data")

    sample = iadpython.Sample(a=None, b=None, g=None, quad_pts=8)
    sample.n = x[0]
    sample.n_above = x[1]
    sample.d = x[2]
    sample.d_above = x[3]

    # try to save people from themselves
    if sample.d_above == 0:
        sample.n_above = 1
    if sample.n_above == 1:
        sample.d_above = 0
    if sample.n_above == 0:
        sample.n_above = 1
        sample.d_above = 0
    sample.d_below = sample.d_above
    sample.n_below = sample.n_above
    exp = iadpython.Experiment(sample=sample)

    exp.d_beam = x[4]
    exp.rstd_r = x[5]
    exp.num_spheres = x[6]
    exp.method = "substitution"
    exp.input_column_labels = column_letters_str

    # rxt format: d_sphere, d_sample, d_third(entrance), d_detector, r_wall.
    # These values are part of the file header even when num_spheres is zero.
    # Keeping them lets iadp reproduce iad's output header and enables CLI
    # overrides such as `-S 1` to reuse the file's sphere geometry.
    exp.r_sphere = iadpython.Sphere(x[7], x[8], x[9], 0, x[10], 0, r_std=exp.rstd_r, r_wall=x[11])
    exp.r_sphere.baffle = True

    exp.t_sphere = iadpython.Sphere(x[12], x[13], x[14], 0, x[15], 0, r_std=1.0, r_wall=x[16], refl=False)
    exp.t_sphere.baffle = True

    # Read data
    if column_letters_str == "":
        # old style data format
        exp.num_measures = num_measures
        columns = num_measures
        if _to_float(lines[0][1][0], lines[0][0]) > 1:
            columns += 1
        exp.input_column_count = columns
        data_in_columns = _read_rows(lines, columns, terse)
        fill_in_data_fixed(exp, data_in_columns)
    else:
        # new style variable header format
        exp.num_measures = 0
        if "r" in column_letters_str:
            exp.num_measures += 1
        if "t" in column_letters_str:
            exp.num_measures += 1
        if "u" in column_letters_str:
            exp.num_measures += 1
        columns = len(column_letters_str)
        exp.input_column_count = columns
        data_in_columns = _read_rows(lines, columns)
        fill_in_data_variable(exp, data_in_columns, column_letters_str)

    # Apply iad command-line options embedded in comment lines.
    # These take precedence over per-row column values only when no column
    # for the same attribute is present in the data.
    if "fraction_of_rc_in_mr" in iad_opts:
        if "c" not in column_letters_str:
            exp.fraction_of_rc_in_mr = iad_opts["fraction_of_rc_in_mr"]
    if "H" in iad_opts and "H" not in column_letters_str:
        h_val = iad_opts["H"]
        exp.r_sphere.baffle = h_val in (1, 3)
        exp.t_sphere.baffle = h_val in (2, 3)

    return exp
