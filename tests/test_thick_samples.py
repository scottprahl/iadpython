"""Tests for samples that transmit nothing and for the angle column in data files."""

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock
from pathlib import Path

import numpy as np

import iadpython
from iadpython import iadcommand

HEADER = "IAD1\n1.4 1.5\n1 1\n0.1\n1\n1\n203.2 25.4 12.7 1 0.96\n203.2 25.4 12.7 1 0.96\n"


def thick(**known):
    """Invert a reflectance of 0.4 with no transmission."""
    exp = iadpython.Experiment(r=0.4, t=known.pop("t", None), sample=iadpython.Sample(d=1, quad_pts=8))
    for name, value in known.items():
        setattr(exp, name, value)
    exp.invert_rt()
    return exp


def result_rows(name, *options):
    """Return the numbers in the rows that iadp finds for a data file."""
    out_name = name.with_suffix(".out")
    argv = ["iadp", "-M", "0", "-V", "1", "-o", str(out_name), *options, str(name)]
    with mock.patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        try:
            iadcommand.main()
        except SystemExit as stop:
            assert not stop.code
    with out_name.open(encoding="utf-8") as f:
        rows = [line.split() for line in f if line.strip() and line[0] != "#"]
    return [[float(x) for x in row[:8]] for row in rows]


class ThickSampleTest(unittest.TestCase):
    """Without transmission only the albedo can be found."""

    def test_zero_transmission_is_no_transmission(self):
        """A transmission of zero gives the same albedo as none at all."""
        missing, zero = thick(), thick(t=0)
        self.assertEqual(zero.search, "find_a")
        self.assertAlmostEqual(zero.sample.a, missing.sample.a, 6)
        self.assertTrue(np.isinf(zero.sample.b))

    def test_known_absorption(self):
        """The albedo scales the known absorption coefficient."""
        exp = thick(default_mua=0.2, default_ba=0.2)
        mu_a, mu_s, _ = exp.coefficients()
        self.assertAlmostEqual(exp.measured_rt()[0], 0.4, 3)
        self.assertAlmostEqual(mu_a, 0.2)
        self.assertAlmostEqual(mu_s / (mu_a + mu_s), exp.sample.a)

    def test_known_scattering(self):
        """The albedo scales the known scattering coefficient."""
        exp = thick(default_mus=3, default_bs=3, default_g=0.5)
        mu_a, mu_s, mu_sp = exp.coefficients()
        self.assertAlmostEqual(exp.measured_rt()[0], 0.4, 3)
        self.assertAlmostEqual(mu_s, 3)
        self.assertAlmostEqual(mu_sp, 1.5)
        self.assertAlmostEqual(mu_s / (mu_a + mu_s), exp.sample.a)


class AngleColumnTest(unittest.TestCase):
    """The i column holds the angle of incidence in degrees."""

    def rows(self, data, *options):
        """Run iadp on a small data file."""
        with tempfile.TemporaryDirectory() as folder:
            name = Path(folder) / "angle.rxt"
            with name.open("w", encoding="utf-8") as f:
                f.write(HEADER + data)
            return result_rows(name, *options)

    def test_column_matches_option(self):
        """An angle in the file and the same angle with -i agree."""
        column = self.rows("r t i\n0.2 0.3 0\n0.2 0.3 40\n")
        option = self.rows("r t\n0.2 0.3\n", "-i", "40")
        np.testing.assert_allclose(column[1][1:], option[0][1:], atol=1e-4)
        self.assertGreater(abs(column[1][6] - column[0][6]), 0.01)

    def test_bad_angle(self):
        """Angles must be at least 0 and less than 90 degrees."""
        for angle in (-5, 90, 95):
            with self.subTest(angle=angle), tempfile.TemporaryDirectory() as folder:
                name = Path(folder) / "angle.rxt"
                with name.open("w", encoding="utf-8") as f:
                    f.write(HEADER + f"r t i\n0.2 0.3 {angle}\n")
                with self.assertRaisesRegex(ValueError, "at least 0 and less than 90"):
                    iadpython.read_rxt(name)


if __name__ == "__main__":
    unittest.main()
