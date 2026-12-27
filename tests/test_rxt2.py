# pylint: disable=broad-exception-caught
"""Tests for measurements in the private repository iad_rxt.

These files are not shipped, so the tests are skipped when ``../iad_rxt`` is missing.  The
environment variable ``RXT_REPO`` gives another location.

Run convergence report::

    .venv/bin/python tests/test_rxt2.py
"""

import os
import sys
import unittest
from pathlib import Path
import numpy as np
import iadpython

RXT_REPO = Path(os.environ.get("RXT_REPO", Path(__file__).resolve().parents[2] / "iad_rxt"))


def _find(name):
    """Return the path of a file, whichever folder it is in."""
    paths = list(RXT_REPO.glob(f"[012]_sphere/*/{name}"))
    if len(paths) != 1:
        raise FileNotFoundError(f"expected one {name} in {RXT_REPO}, but found {len(paths)}")
    return paths[0]


# Files that are expected to converge.
# x_bad_data is tested separately because some of its rows have invalid inputs.
_SMOKE_FILES = [
    "510nm_phantom.rxt",
    "basic_F.rxt",
    "d_746nm_0pt90pct_2mm.rxt",
    "double.rxt",
    "example2.rxt",
    "fairway_A.rxt",
    "fairway_B.rxt",
    "fairway_C.rxt",
    "fairway_D.rxt",
    "fairway_E.rxt",
    "il_A.rxt",
    "il_B.rxt",
    "il_C.rxt",
    "ink_A.rxt",
    "ink_B.rxt",
    "ink_C.rxt",
    "kenlee_A.rxt",
    "mayna.rxt",
    "newton.rxt",
    "royston1.rxt",
    "royston2.rxt",
    "royston3_A.rxt",
    "royston3_B.rxt",
    "royston3_C.rxt",
    "royston3_D.rxt",
    "royston3_E.rxt",
    "royston9_A.rxt",
    "royston9_B.rxt",
    "royston9_C.rxt",
    "royston9_D.rxt",
    "terse_A.rxt",
    "tio2_vis.rxt",
    "ville1.rxt",
    "vio_A.rxt",
    "vio_B.rxt",
]


def _prepare_no_mc(exp):
    """Force an experiment onto the no-MC path."""
    exp.mc_lost_path = None
    exp.max_mc_iterations = 0
    exp.n_photons = 0
    exp.ur1_lost = 0
    exp.ut1_lost = 0
    exp.uru_lost = 0
    exp.utu_lost = 0
    exp.first_pass_abg = None
    return exp


def _scalar_exp_at(exp, i):
    """Return a scalar no-MC experiment for wavelength index `i`."""
    point = exp.point_at(i)
    point.verbosity = 0
    return _prepare_no_mc(point)


def _row_count(exp):
    """Return the number of measurement rows in an experiment."""
    for attr in ("m_r", "m_t", "m_u"):
        val = getattr(exp, attr, None)
        if val is not None:
            return len(np.atleast_1d(val))
    return 0


def _row_indices_for_smoke(exp):
    """Return first and last row indices (all rows if ≤ 3)."""
    n = _row_count(exp)
    if n <= 3:
        return list(range(n))
    return [0, n - 1]


def run_convergence_report():
    """Print a no-MC convergence summary for all smoke files."""
    hdr = f"{'file':30s}  {'rows':5s}  {'dist[0]':10s}  {'dist[-1]':10s}"
    print(hdr)
    print("-" * len(hdr))
    for fname in _SMOKE_FILES:
        fpath = _find(fname)
        try:
            exp = iadpython.read_rxt(fpath)
        except Exception as exc:
            print(f"{fname:30s}  READ ERROR: {exc}")
            continue
        n = _row_count(exp)
        indices = _row_indices_for_smoke(exp)
        dists = []
        for i in indices:
            try:
                pt = _scalar_exp_at(exp, i)
                pt.invert_rt()
                dists.append(f"{pt.final_distance:.2e}")
            except Exception as exc:
                dists.append(f"ERR:{exc}")
        while len(dists) < 2:
            dists.append("—")
        print(f"{fname:30s}  {n:5d}  {dists[0]:10s}  {dists[-1]:10s}")


@unittest.skipUnless(RXT_REPO.is_dir(), f"no {RXT_REPO}")
class TestConvergence(unittest.TestCase):
    """No-MC convergence smoke tests."""

    def test_no_mc_convergence_smoke(self):
        """All smoke files should converge through the no-MC path."""
        for fname in _SMOKE_FILES:
            fpath = _find(fname)
            exp_base = iadpython.read_rxt(fpath)
            for index in _row_indices_for_smoke(exp_base):
                with self.subTest(file=fname, row=index):
                    point = _scalar_exp_at(exp_base, index)
                    point.invert_rt()
                    self.assertIsNotNone(point.first_pass_abg)
                    self.assertTrue(np.isfinite(point.final_distance))
                    self.assertLess(point.final_distance, 0.1)

    def test_x_bad_data_invalid_rows_raise_on_inversion(self):
        """x_bad_data rows with negative transmittance should raise on inversion."""
        exp_base = iadpython.read_rxt(_find("x_bad_data.rxt"))
        for index in [0, 1]:
            with self.subTest(row=index):
                point = _scalar_exp_at(exp_base, index)
                with self.assertRaises(Exception):
                    point.invert_rt()

    def test_x_bad_data_valid_row_converges(self):
        """x_bad_data row 2 (valid data) should converge."""
        exp_base = iadpython.read_rxt(_find("x_bad_data.rxt"))
        point = _scalar_exp_at(exp_base, 2)
        point.invert_rt()
        self.assertLess(point.final_distance, 5e-2)


@unittest.skipUnless(RXT_REPO.is_dir(), f"no {RXT_REPO}")
class TestNoMCCoefficients(unittest.TestCase):
    """Coefficient comparison against no-MC C references.

    Only tio2_vis.rxt is included here: it was generated with ``iad -M 0``
    and no other special flags, so Python and C should agree closely.

    fairway_A and fairway_E were generated with ``-c 0 -M 0``.  The ``-c 0``
    flag sets ``fraction_of_rc_in_mr = 0``, which is not encoded in the .rxt
    file and is not applied by ``read_rxt``, so coefficient comparison against
    those references is not meaningful.
    """

    def test_tio2_vis_no_mc_coefficients_match_c_reference(self):
        """tio2_vis no-MC Python inversion should match C iad -M 0 reference."""
        # mu_a and mu_s' in the first and last rows from iad -M 0
        expected = [(0.0164, 1.4852), (0.0059, 1.3523)]
        exp_base = iadpython.read_rxt(_find("tio2_vis.rxt"))
        for index, (mu_a, mu_sp) in zip(_row_indices_for_smoke(exp_base), expected):
            with self.subTest(row=index):
                point = _scalar_exp_at(exp_base, index)
                point.invert_rt()
                self.assertAlmostEqual(point.sample.mu_a(), mu_a, delta=0.008)
                self.assertAlmostEqual(point.sample.mu_sp(), mu_sp, delta=0.02)


if __name__ == "__main__":
    if "--report" in sys.argv or len(sys.argv) == 1:
        print("No-MC convergence report\n")
        run_convergence_report()
    else:
        unittest.main()
