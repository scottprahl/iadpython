# pylint: disable=protected-access
"""Tests for spheres that are not possible."""

import tempfile
import unittest
from pathlib import Path

import iadpython as iad
from iadpython import iadcommand

HEADER = "IAD1 1.4 1.5 1 1 1 1 1  100 20 13 2 0.95  100 20 13 2 0.95\n"


def read(text):
    """Read a data file with this text after the header."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "data.rxt"
        path.write_text(HEADER + text, encoding="utf-8")
        return iad.read_rxt(str(path))


class TestBadSphere(unittest.TestCase):
    """An impossible sphere is refused, but only for the rows that use it."""

    def test_ports(self):
        """Each port must be less than 20% of the area of the sphere."""
        self.assertTrue(iad.Sphere(100, 20, d_third=13, d_detector=2).is_possible())
        self.assertTrue(iad.Sphere(100, 79, d_third=13).is_possible())  # 19.3%
        self.assertFalse(iad.Sphere(100, 81, d_third=13).is_possible())  # 20.7%
        self.assertFalse(iad.Sphere(100, 20, d_third=81).is_possible())
        self.assertFalse(iad.Sphere(100, 20, d_detector=81).is_possible())

    def test_reflectances(self):
        """Each reflectance must be between 0 and 1, including the limits."""
        for name in ("r_wall", "r_std", "r_detector"):
            for value, possible in ((0, True), (1, True), (1.01, False), (-0.01, False)):
                with self.subTest(name=name, value=value):
                    self.assertEqual(iad.Sphere(100, 20, **{name: value}).is_possible(), possible)

    def test_marks(self):
        """Only the bad row in a file is marked."""
        for letter in "wWRT":
            exp = read(f"r t {letter}\n0.3 0.1 0.9\n0.3 0.1 1.2\n")
            for i, bad in enumerate((False, True)):
                with self.subTest(letter=letter, row=i):
                    point = iadcommand._point_experiment(exp, i)
                    self.assertEqual(iadcommand._cannot_be_inverted(point), bad)
                    if bad:
                        for point.debug_level in (0, iad.DEBUG_ITERATIONS):
                            err = iadcommand._result_input_error(point)
                            self.assertEqual(err, iadcommand.InputError.BAD_SPHERE)
                            self.assertEqual(iadcommand.what_char(err), "?")

    def test_library(self):
        """A bad reflectance is an error when a sphere is used without `iadp`."""
        exp = read("r t w\n0.3 0.1 1.2\n")
        with self.assertRaisesRegex(ValueError, "Invalid reflectance"):
            exp.invert_rt()
        exp.num_spheres = 0
        a, _, _ = exp.invert_rt()
        self.assertGreater(a[0], 0)


if __name__ == "__main__":
    unittest.main()
