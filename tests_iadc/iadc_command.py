"""Run `iadp`, but let the C library check, invert, and calculate the fitted values.

`iad` has no other way to be compared with `iadpython.iadc`, which is not a program.  The options and
the data files are read by `iadp`.  Nothing else is done in Python.  This is used by parity.py.
"""

# pylint: disable=protected-access

import numpy as np

from iadpython import iadc, iadcommand
from iadpython.iadcommand import InputError

MARKS = {
    0: InputError.NO_ERROR,
    1: InputError.TOO_MANY_ITERATIONS,
    32: InputError.MR_TOO_SMALL,
    33: InputError.MR_TOO_BIG,
    34: InputError.MT_TOO_SMALL,
    35: InputError.MT_TOO_BIG,
    36: InputError.MU_TOO_SMALL,
    37: InputError.MU_TOO_BIG,
    38: InputError.TOO_MUCH_LIGHT,
    40: InputError.TOO_MANY_ITERATIONS,
    41: InputError.LOST_LIGHT_FAILED,
    **dict.fromkeys((42, 43, 44, 45, 46, 51), InputError.BAD_PORTS),
    47: InputError.LOST_LIGHT_OUT_OF_REACH,
    48: InputError.CONSTRAINTS_DISAGREE,
    49: InputError.NOT_ENOUGH_KNOWN,
}


def invert(point):
    """Find the optical properties, which are printed as zeros when there are none."""
    values = iadc.invert_rt(point)
    point.has_answer = not np.isnan(values[0])
    if not point.has_answer:
        point.sample.a, point.sample.b, point.sample.g = 0.0, 0.0, 0.0


def print_row(point, line=0, err=None, **_):
    """Print the same columns as `iad`."""
    fit = (0.0, 0.0)
    if point.has_answer:
        fit = iadc._c_calculate_measured_rt(point, include_mc=True)
    mu_a, _, mu_sp = point.coefficients()
    numbers = (point.m_r or 0, fit[0], point.m_t or 0, fit[1], min(mu_a, 199.9999), min(mu_sp, 999.9999))
    print(f"{point.lambda0 or line:6.1f}", *[f"{x:9.4f}" for x in (*numbers, point.sample.g)], sep="\t", end="\t")
    print(iadcommand.what_char(err))


if __name__ == "__main__":
    iadcommand._invert_point = invert
    iadcommand._result_input_error = lambda point: MARKS.get(point.error)
    iadcommand.print_result_row = print_row
    iadcommand.main()
