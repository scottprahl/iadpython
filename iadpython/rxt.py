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

import os
import re
import numpy as np
import iadpython

__all__ = ("read_rxt", "read_and_remove_notation")


def read_and_remove_notation(filename):
    """Read file and remove all whitespace and comments."""
    s = ""

    if not os.path.exists(filename):
        raise ValueError('input file "%s" must end in ".rxt"' % filename)

    with open(filename, encoding="utf-8") as f:
        for line in f:
            line = re.sub(r"\s*#.*", "", line)
            line = re.sub(r", ", " ", line)
            s += line

    if len(re.findall("IAD1", s)) == 0:
        raise ValueError("Not an .rxt file. (Does not start with IAD1)")

    s = re.sub(r"IAD1", "", s)
    s = re.sub(r"\s+", " ", s)
    s = s.rstrip()
    s = s.lstrip()
    return s


def fill_in_data_fixed(exp, data_in_columns):
    """Read data the old way by fixed column position."""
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
        exp.r_sphere.r_wall = data_in_columns[:, col + 3]
    if exp.num_measures >= 5:
        exp.t_sphere.r_wall = data_in_columns[:, col + 4]
    if exp.num_measures >= 6:
        exp.r_sphere.r_std = data_in_columns[:, col + 5]
    if exp.num_measures >= 7:
        exp.t_sphere.r_std = data_in_columns[:, col + 6]
    if exp.num_measures > 7:
        raise ValueError("unimplemented")


def fill_in_data_variable(exp, data_in_columns, column_letters_str):
    """Read data and interpret according to column_letters_str."""
    for col, letter in enumerate(column_letters_str):
        if letter == "A":
            exp.default_mua = data_in_columns[:, col]
            exp.default_ba = exp.default_mua * exp.sample.d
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
            exp.error = data_in_columns[:, col]
        elif letter == "g":
            exp.default_g = data_in_columns[:, col]
        elif letter == "i":
            angle = data_in_columns[:, col]
            if np.any(angle < 0) or np.any(angle > 90):
                raise ValueError("incident angles must be between 0 and 90 degrees")
            exp._row_nu_0 = np.cos(np.radians(angle))  # pylint: disable=protected-access
        elif letter == "t":
            exp.m_t = data_in_columns[:, col]
        elif letter == "L":
            exp.lambda0 = data_in_columns[:, col]
        elif letter == "F":
            exp.default_mus = data_in_columns[:, col]
            exp.default_bs = exp.default_mus * exp.sample.d
        elif letter == "n":
            exp.sample.n = data_in_columns[:, col]
        elif letter == "N":
            exp.sample.n_above = data_in_columns[:, col]
            exp.sample.n_below = data_in_columns[:, col]
        elif letter == "r":
            exp.m_r = data_in_columns[:, col]
        elif letter == "R":
            exp.r_sphere.r_std = data_in_columns[:, col]
        elif letter == "M":
            # another name for the number of spheres
            if "S" not in column_letters_str:
                exp.num_spheres = data_in_columns[:, col]
        elif letter == "S":
            exp.num_spheres = data_in_columns[:, col]
        elif letter == "T":
            exp.t_sphere.r_std = data_in_columns[:, col]
        elif letter == "u":
            exp.m_u = data_in_columns[:, col]
        elif letter == "w":
            exp.r_sphere.r_wall = data_in_columns[:, col]
            if "W" not in column_letters_str:
                exp.t_sphere.r_wall = data_in_columns[:, col]
        elif letter == "W":
            exp.t_sphere.r_wall = data_in_columns[:, col]
        else:
            raise ValueError('unimplemented column type "%s"' % letter)


def _parse_iad_options_from_comments(filename):
    """Scan rxt comment lines for embedded iad command-line options.

    Lines matching ``# ... Use iad options ... -FLAG VALUE ...`` are parsed for
    recognised flags and returned as a dict.  This allows rxt files that were
    designed for the C iad binary with specific flags to encode those flags as
    documentation comments that the Python parser can also honour.

    Currently recognised flags:
        -c VALUE   fraction of coherent reflectance collected (fraction_of_rc_in_mr)
        -H VALUE   sphere baffle configuration  (0=none, 1=R, 2=T, 3=both)
    """
    opts = {}
    with open(filename, encoding="utf-8") as f:
        for line in f:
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
    s = read_and_remove_notation(filename)
    x = s.split(" ")

    # Remove single-letter entries and save them
    column_letters = [item for item in x if len(item) == 1 and item.isalpha()]
    x = [item for item in x if not (len(item) == 1 and item.isalpha())]
    column_letters_str = "".join(column_letters)

    x = np.array([float(item) for item in x])

    sample = iadpython.Sample(a=None, b=None, g=None, quad_pts=8)
    sample.n = x[0]
    sample.n_above = x[1]
    sample.d = x[2]
    sample.d_above = x[3]

    # try and save people from themselves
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
        exp.num_measures = x[17]
        data = x[18:]
        columns = int(exp.num_measures)
        if data[0] > 1:
            columns += 1
        exp.input_column_count = columns
        data_in_columns = data.reshape(-1, columns)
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
        data = x[17:]
        columns = len(column_letters_str)
        exp.input_column_count = columns
        data_in_columns = data.reshape(-1, columns)
        fill_in_data_variable(exp, data_in_columns, column_letters_str)

    # Apply iad command-line options embedded in comment lines.
    # These take precedence over per-row column values only when no column
    # for the same attribute is present in the data.
    if "fraction_of_rc_in_mr" in iad_opts:
        if "c" not in column_letters_str:
            exp.fraction_of_rc_in_mr = iad_opts["fraction_of_rc_in_mr"]
    if "H" in iad_opts:
        h_val = iad_opts["H"]
        if exp.r_sphere is not None:
            exp.r_sphere.baffle = h_val in (1, 3)
        if exp.t_sphere is not None:
            exp.t_sphere.baffle = h_val in (2, 3)

    return exp
