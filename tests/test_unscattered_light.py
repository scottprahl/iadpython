"""Every combination of collecting or losing unscattered light with one and two spheres.

The options are `-c` for unscattered reflected light and `-C` for unscattered transmitted light:

    -c 1   specular light is reflected by the wall of the reflection sphere
    -c 0   specular light leaves through the entrance port
    -C 1   transmitted light is reflected by the wall, if the exit port has no area, or
           else by the reflectance standard in the exit port
    -C 0   transmitted light leaves through the open exit port

The expected values in data/unscattered_light.txt are also used to test `iad`.
"""

import contextlib
import io
import pathlib
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import sphere_reference as reference

import iadpython
from iadpython import iadcommand

DATA = pathlib.Path(__file__).parent / "data"
CASES = np.loadtxt(DATA / "unscattered_light.txt")
R_STD, T_STD = 0.99, 0.95


def make_experiment(n_spheres, d_exit, h_option, f_ru=None, f_tu=None):
    """Return an experiment like the ones in the table."""
    sample = iadpython.Sample(a=0.8, b=1, g=0.5, n=1.4, quad_pts=8)
    r_sphere = iadpython.Sphere(100, 20, d_third=10, d_detector=5, r_wall=0.97, r_std=R_STD)
    t_sphere = iadpython.Sphere(100, 20, d_third=d_exit, d_detector=5, r_wall=0.97, r_std=T_STD, refl=False)
    r_sphere.baffle = t_sphere.baffle = h_option == 3
    exp = iadpython.Experiment(sample=sample, num_spheres=int(n_spheres), r_sphere=r_sphere, t_sphere=t_sphere)
    if f_ru is not None:
        exp.fraction_of_rc_in_mr = f_ru
    if f_tu is not None:
        exp.fraction_of_tc_in_mt = f_tu
    return exp


def geometry(sphere):
    """Describe a sphere to the reference."""
    areas = sphere.sample.a, sphere.third.a, sphere.detector.a
    return reference.Geometry(*areas, sphere.r_wall, sphere.detector.uru, sphere.baffle)


class UnscatteredLightTest(unittest.TestCase):
    """Unscattered light is collected or lost as requested."""

    def test_all_combinations_are_present(self):
        """There must be one row for each combination."""
        self.assertEqual(len({tuple(row[:5]) for row in CASES}), 32)

    def test_table(self):
        """Measurements match the table shared with `iad`."""
        for *options, m_r, m_t in CASES:
            with self.subTest(options=options):
                np.testing.assert_allclose(make_experiment(*options).measured_rt(), (m_r, m_t), atol=5.1e-5)

    def test_power_balance(self):
        """Measurements match an independent calculation with more digits than the table."""
        for *options, _, _ in CASES:
            with self.subTest(options=options):
                exp = make_experiment(*options)
                s = exp.sample
                ur1, ut1, uru, utu = s.rt()
                r_u, t_u = iadpython.specular_rt(1, s.n, 1, s.b, 1)
                r_geometry, t_geometry = geometry(exp.r_sphere), geometry(exp.t_sphere)
                n_spheres, _, _, f_ru, f_tu = options
                if n_spheres == 1:
                    expected = (
                        reference.one_sphere_mr(r_geometry, R_STD, ur1, uru, r_u, f_ru),
                        reference.one_sphere_mt(t_geometry, T_STD, ut1, uru, t_u, f_tu),
                    )
                else:
                    light = {"r_u": r_u, "t_u": t_u, "f_ru": f_ru, "f_tu": f_tu, "t_sphere_std": T_STD}
                    expected = reference.two_sphere_rt(r_geometry, t_geometry, R_STD, ur1, ut1, uru, utu, **light)
                np.testing.assert_allclose(exp.measured_rt(), expected, atol=1e-5)

    def test_default_collects_everything(self):
        """Without `-c` and `-C`, all light is collected and an exit port holds the standard."""
        for n_spheres in (1, 2):
            for d_exit in (0, 20):
                with self.subTest(n_spheres=n_spheres, d_exit=d_exit):
                    default = make_experiment(n_spheres, d_exit, 3).measured_rt()
                    collected = make_experiment(n_spheres, d_exit, 3, 1, 1).measured_rt()
                    np.testing.assert_array_equal(default, collected)

    def test_exit_port_uses_transmission_standard(self):
        """The standard in the exit port is the one for the transmission sphere."""
        for n_spheres in (1, 2):
            for f_tu in (0, 1):
                with self.subTest(n_spheres=n_spheres, f_tu=f_tu):
                    exp = make_experiment(n_spheres, 20, 3, 1, f_tu)
                    before = exp.measured_rt()[1]
                    exp.t_sphere.r_std = 0.5
                    self.assertGreater(abs(exp.measured_rt()[1] - before), 1e-3)
                    # a closed port never holds the standard
                    exp = make_experiment(n_spheres, 0, 3, 1, f_tu)
                    before = exp.measured_rt()[1]
                    exp.t_sphere.r_std = 0.5
                    self.assertEqual(exp.measured_rt()[1], before)

    def test_inversion(self):
        """All three optical properties are recovered when `M_U` is also measured."""
        for *options, _, _ in CASES:
            with self.subTest(options=options):
                exp = make_experiment(*options)
                exp.m_r, exp.m_t = exp.measured_rt()
                exp.m_u = np.exp(-1) * (1 - ((1.4 - 1) / 2.4) ** 2) ** 2 / (1 - ((0.4 / 2.4) ** 4) * np.exp(-2))
                exp.sample.a, exp.sample.b, exp.sample.g = 0.5, 0.5, 0
                np.testing.assert_allclose(exp.invert_rt(), (0.8, 1, 0.5), atol=2e-3)


class ExitPortWarningTest(unittest.TestCase):
    """`iadp` warns when the exit port does not suit the unscattered light, and only then."""

    def count_warnings(self, *options):
        """Run `iadp` and count the warnings."""
        errors = io.StringIO()
        with patch("sys.argv", ["iadp", "-M", "0", "-q", "8", *options]):
            with contextlib.redirect_stderr(errors), contextlib.redirect_stdout(io.StringIO()):
                with contextlib.suppress(SystemExit):
                    iadcommand.main()
        return errors.getvalue().count("Warning:")

    def test_command_line(self):
        """These are the same cases as in the test for `iad`."""
        forward = ("-z", "-a", "0.8", "-b", "1")
        inverse = ("-r", "0.1", "-t", "0.2")
        closed = ("-1", "100 20 10 5 0.97", "-2", "100 20 0 5 0.97")
        is_open = ("-1", "100 20 10 5 0.97", "-2", "100 20 20 5 0.97")
        small = ("-1", "100 20 10 5 0.97", "-2", "100 20 5 5 0.97")
        lost = ("-C", "0")
        cases = [(0, ("-r", "0.1", "-S", "1", *closed, *lost)), (0, (*inverse, "-S", "1", *closed, *lost, "-X"))]
        for n in ("1", "2"):
            cases.append((1, (*forward, "-S", n, *closed, *lost)))
            cases.append((1, (*inverse, "-S", n, *closed, *lost)))
            cases.append((0, (*inverse, "-S", n, *closed)))
            cases.append((0, (*inverse, "-S", n, *is_open, *lost)))
            cases.append((1, (*forward, "-S", n, *small, *lost, "-B", "8")))
            cases.append((1, (*inverse, "-S", n, *small, *lost, "-B", "8")))
            cases.append((1, (*forward, "-S", n, *small, "-C", "1", "-B", "8")))
            cases.append((1, (*inverse, "-S", n, *small, "-B", "8")))
            cases.append((0, (*inverse, "-S", n, *small, "-B", "5")))
            cases.append((0, (*inverse, "-S", n, *small, *lost, "-B", "5")))
            cases.append((0, (*inverse, "-S", n, *closed, *lost, "-V", "0")))
        for expected, options in cases:
            with self.subTest(options=options):
                self.assertEqual(self.count_warnings(*options), expected)

    def test_wide_beam(self):
        """The standard reflects the entire beam, but an open port must be wide enough."""
        for n_spheres in (1, 2):
            for f_tu, bad in ((1, False), (0, True)):
                with self.subTest(n_spheres=n_spheres, f_tu=f_tu):
                    exp = make_experiment(n_spheres, 5, 3, 1, f_tu)
                    fits = exp.measured_rt()
                    self.assertFalse(iadcommand._ports_are_bad(exp))  # pylint: disable=protected-access
                    exp.d_beam = 8
                    self.assertEqual(iadcommand._ports_are_bad(exp), bad)  # pylint: disable=protected-access
                    np.testing.assert_array_equal(exp.measured_rt(), fits)

    def test_file(self):
        """A file with many rows has just one warning."""
        with tempfile.TemporaryDirectory() as folder:
            out = str(pathlib.Path(folder) / "out.txt")
            name = str(DATA / "convergence" / "two_sphere.rxt")
            self.assertEqual(self.count_warnings("-C", "0", "-o", out, name), 1)
            self.assertGreater(len(np.loadtxt(out, usecols=(0,))), 1)


if __name__ == "__main__":
    unittest.main()
