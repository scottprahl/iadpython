# pylint: disable=protected-access

"""Tests for the double-sphere object."""

import random
import itertools
import unittest
import numpy as np
import pytest
import iadpython


class TestDoubleSphere(unittest.TestCase):
    """Simple Double Sphere Tests."""

    def setUp(self):
        """Set up all these tests."""
        random.seed(0)
        r_sphere = iadpython.Sphere(100, 30, d_detector=10, r_wall=1)
        t_sphere = iadpython.Sphere(100, 30, d_detector=10, r_wall=1)
        self.double = iadpython.DoubleSphere(r_sphere, t_sphere)
        self.double.ur1 = 0
        self.double.uru = 0
        self.double.ut1 = 1
        self.double.utu = 1

    def test_init(self):
        """Make sure basics work."""
        self.assertEqual(self.double.ur1, 0.0)
        self.assertEqual(self.double.ut1, 1.0)
        self.assertEqual(self.double.uru, 0.0)
        self.assertEqual(self.double.utu, 1.0)

    def test_str(self):
        """Test string describing the object."""
        output = str(self.double)
        self.assertIn("Reflection Sphere", output)
        self.assertIn("Transmission Sphere", output)
        self.assertIn("ur1 =   0.000", output)
        self.assertIn("ut1 =   1.000", output)
        self.assertIn("uru =   0.000", output)
        self.assertIn("utu =   1.000", output)

    def test_no_sample(self):
        """Light passes unhindered between spheres."""
        self.double.ur1 = 0
        self.double.ut1 = 1
        self.double.uru = self.double.ur1
        self.double.utu = self.double.ut1
        N = 1000
        r_total = 0
        t_total = 0
        #        print("no sample")
        for _ in range(N):
            r_detected, t_detected = self.double.do_one_photon()
            r_total += r_detected
            t_total += t_detected
        #            print(r_total, t_total)

        self.assertAlmostEqual(r_total / N, 0.5, delta=0.06)
        self.assertAlmostEqual(t_total / N, 0.5, delta=0.06)

    def test_no_sample_N(self):
        """Light passes unhindered between spheres."""
        self.double.ur1 = 0
        self.double.ut1 = 1
        self.double.uru = self.double.ur1
        self.double.utu = self.double.ut1
        r, r_err, t, t_err = self.double.do_N_photons(100000, seed=1)
        self.assertLess(r_err, 0.002)
        self.assertAlmostEqual(r, self.double.two_sphere_r(0, 0, 1, 1), delta=4 * r_err)
        self.assertAlmostEqual(t, self.double.two_sphere_t(0, 0, 1, 1), delta=4 * t_err)
        self.assertAlmostEqual(r + t, 1, places=5)  # nothing else absorbs light

    def test_mirror_sample(self):
        """A mirror keeps all the light in the reflection sphere."""
        self.double.ur1 = 1
        self.double.ut1 = 0
        self.double.uru = self.double.ur1
        self.double.utu = self.double.ut1

        N = 10
        r_total = 0
        t_total = 0
        for _ in range(N):
            r_detected, t_detected = self.double.do_one_photon()
            r_total += r_detected
            t_total += t_detected
        self.assertAlmostEqual(r_total / N, 1.0, places=5)
        self.assertAlmostEqual(t_total / N, 0.0, places=5)

    def test_mirror_sample_N(self):
        """A mirror keeps all the light in the reflection sphere."""
        self.double.ur1 = 1
        self.double.ut1 = 0
        self.double.uru = self.double.ur1
        self.double.utu = self.double.ut1

        N = 10
        r, _, t, _ = self.double.do_N_photons(N)
        self.assertAlmostEqual(r, 1.0, places=5)
        self.assertAlmostEqual(t, 0.0, places=5)

    def test_photons_with_reflecting_sample(self):
        """A photon that is not reflected is transmitted with probability utu/(1-uru)."""
        self.double.ur1, self.double.ut1 = 0, 1
        self.double.uru, self.double.utu = 0.9, 0.1  # nothing absorbs light except the detectors
        light = np.array([self.double.do_one_photon() for _ in range(500)])
        np.testing.assert_allclose(light.sum(axis=1), 1, atol=1e-9)
        light = self.double._follow_photons(500, np.random.default_rng(1), (0, 0.9, 1, 0.1))
        np.testing.assert_allclose(light.sum(axis=0), 1, atol=1e-9)

    def test_photons_keep_light_detected_before_crossing(self):
        """Light absorbed by a reflecting detector counts even if the rest goes to the other sphere."""
        spheres = [iadpython.Sphere(100, 60, d_detector=50, r_detector=0.5, r_wall=1) for _ in range(2)]
        double = iadpython.DoubleSphere(*spheres)
        double.ur1, double.ut1, double.uru, double.utu = 1, 0, 0, 1
        light = np.array([double.do_one_photon() for _ in range(1000)])
        light = np.vstack([light, double._follow_photons(1000, np.random.default_rng(1), (1, 0, 0, 1)).T])
        # tiny weights are ended at random, so the sum is 1 only on average
        np.testing.assert_allclose(light.sum(axis=1), 1, atol=0.05)
        self.assertGreater(np.sum(np.all(light > 0, axis=1)), 500)

    def test_photons_with_one_sphere_used_twice(self):
        """The same Sphere object can describe both spheres."""
        s = iadpython.Sphere(100, 30, d_detector=10, r_wall=0.9)
        double = iadpython.DoubleSphere(s, s)
        double.ur1, double.ut1, double.uru, double.utu = 0, 1, 0, 0
        for _ in range(100):
            self.assertEqual(double.do_one_photon()[0], 0)  # all light is in the transmission sphere

    def test_photon_measured_rt(self):
        """Simulated `M_R` and `M_T` agree with the equations when the sample faces differ."""
        r_sphere = iadpython.Sphere(60, 25, d_third=10, d_detector=20, r_detector=0.2, r_wall=0.8, r_std=0.9)
        t_sphere = iadpython.Sphere(80, 25, d_third=15, d_detector=25, r_detector=0.4, r_wall=0.7)
        double = iadpython.DoubleSphere(r_sphere, t_sphere)
        double.f_r = 0.2
        double.ur1, double.ut1, double.uru, double.utu = 0.4, 0.3, 0.5, 0.4
        m_r, r_err, m_t, t_err = double.photon_measured_rt(300000, seed=3, uru_t=0.2)
        r_calc, t_calc = double.measured_rt(0.4, 0.5, 0.3, 0.4, uru_t=0.2)
        self.assertLess(max(r_err, t_err), 0.004)
        self.assertAlmostEqual(m_r, r_calc, delta=4 * r_err)
        self.assertAlmostEqual(m_t, t_calc, delta=4 * t_err)

    @pytest.mark.slow
    def test_photon_measured_rt_with_unscattered_light(self):
        """Simulated measurements agree when specular and straight-through light is collected or lost."""
        cases = itertools.product((True, False), ((0, 1), (15, 0), (15, 0.6)))
        for baffle, (d_third, f_tu) in cases:
            with self.subTest(baffle=baffle, d_third=d_third, f_tu=f_tu):
                r_sphere = iadpython.Sphere(60, 25, d_third=10, d_detector=20, r_detector=0.2, r_wall=0.8, r_std=0.9)
                t_sphere = iadpython.Sphere(
                    80, 25, d_third=d_third, d_detector=25, r_detector=0.4, r_wall=0.7, r_std=0.95
                )
                r_sphere.baffle = t_sphere.baffle = baffle
                double = iadpython.DoubleSphere(r_sphere, t_sphere)
                double.f_r = 0.1
                double.ur1, double.ut1, double.uru, double.utu = 0.3, 0.6, 0.4, 0.5
                light = {"R_u": 0.1, "T_u": 0.4, "f_ru": 0.7, "f_tu": f_tu}
                m_r, r_err, m_t, t_err = double.photon_measured_rt(400000, seed=5, **light)
                r_calc, t_calc = double.measured_rt(0.3, 0.4, 0.6, 0.5, **light)
                self.assertLess(max(r_err, t_err), 0.006)
                self.assertAlmostEqual(m_r, r_calc, delta=4 * r_err)
                self.assertAlmostEqual(m_t, t_calc, delta=4 * t_err)

    def test_black_reflection_sphere_matches_one_sphere(self):
        """If nothing returns from the reflection sphere, then `M_T` is the same as for one sphere."""
        for baffle, d_third, f_tu in itertools.product((True, False), (0, 12), (0, 0.5, 1)):
            with self.subTest(baffle=baffle, d_third=d_third, f_tu=f_tu):
                r_sphere = iadpython.Sphere(100, 25, d_third=10, d_detector=8, r_wall=0)
                t_sphere = iadpython.Sphere(100, 25, d_third=d_third, d_detector=8, r_wall=0.95, r_std=0.98)
                t_sphere.baffle = baffle
                double = iadpython.DoubleSphere(r_sphere, t_sphere)
                _, m_t = double.measured_rt(0.1, 0.2, 0.7, 0.6, R_u=0.05, T_u=0.3, f_tu=f_tu)
                self.assertAlmostEqual(m_t, t_sphere.MT(0.7, 0.2, T_u=0.3, f_u=f_tu), places=12)

    def test_open_exit_port_loses_unscattered_light(self):
        """Nothing is measured for a clear sample when the exit port is open."""
        t_sphere = iadpython.Sphere(100, 25, d_third=12, d_detector=8, r_wall=0.95, r_std=0.98)
        double = iadpython.DoubleSphere(iadpython.Sphere(100, 25, d_third=10, d_detector=8), t_sphere)
        self.assertAlmostEqual(double.measured_rt(0, 0, 1, 1, T_u=1, f_tu=0)[1], 0, places=12)
        self.assertAlmostEqual(double.measured_rt(0, 0, 1, 1, T_u=1, f_tu=1)[1], 1, places=12)

    def test_photons_reject_sample_that_creates_light(self):
        """More light cannot leave the sample than reached it."""
        self.double.uru, self.double.utu = 0.6, 0.5
        with self.assertRaises(ValueError):
            self.double.do_one_photon()
        with self.assertRaises(ValueError):
            self.double.do_N_photons(10)

    def test_cweb_two_sphere_formulas(self):
        """Two-sphere gain/power formulas should match the equations in iad_calc.w exactly."""
        r_sphere = iadpython.Sphere(180, 25, d_third=12, d_detector=8, r_detector=0.08, r_wall=0.95, r_std=0.98)
        t_sphere = iadpython.Sphere(170, 22, d_third=9, d_detector=7, r_detector=0.05, r_wall=0.94, r_std=0.97)
        r_sphere.baffle = True
        t_sphere.baffle = False
        ds = iadpython.DoubleSphere(r_sphere, t_sphere)
        ds.f_r = 0.23

        ur1 = 0.31
        uru = 0.42
        ut1 = 0.27
        utu = 0.35

        def gain_manual(sphere, uru_sample, uru_third):
            as_x = sphere.sample.a
            ad_x = sphere.detector.a
            at_x = sphere.third.a
            aw_x = sphere.a_wall
            rd_x = sphere.detector.uru
            rw_x = sphere.r_wall
            if sphere.baffle:
                inv_gain = rw_x + (at_x / aw_x) * uru_third
                inv_gain *= aw_x + (1 - at_x) * (ad_x * rd_x + as_x * uru_sample)
                inv_gain = 1.0 - inv_gain
            else:
                # none of the light leaving a flat port returns directly to it
                inv_gain = 1.0 - aw_x * rw_x - at_x * uru_third
                inv_gain -= ad_x * rd_x / (1 - ad_x * (1 - rd_x))
                inv_gain -= as_x * uru_sample / (1 - as_x * (1 - uru_sample))
                inv_gain *= (1 - ad_x * (1 - rd_x)) / (1 - ad_x)
            return 1.0 / inv_gain

        g = gain_manual(r_sphere, uru, 0.0)
        gp = gain_manual(t_sphere, uru, 0.0)

        # with a baffle, light from the sample must bounce before it reaches anything else
        r_first = r_sphere.r_wall * (1 - r_sphere.third.a)
        r_returns = r_sphere.sample.a * r_first * g
        # without one, none of it lands on the flat sample that it came from
        t_first = 1 / (1 - t_sphere.sample.a * (1 - uru))
        t_uniform = gp * (1 - t_sphere.detector.a * (1 - 0.05)) / (1 - t_sphere.detector.a)
        t_returns = t_first * t_sphere.sample.a * ((1 - t_sphere.sample.a) * t_first * t_uniform - 1)
        gain_denom = 1 - r_returns * t_returns * utu * utu
        g11 = g / gain_denom
        g22 = gp / gain_denom

        r_expected = r_sphere.detector.a * r_first * g11
        r_expected *= (1 - ds.f_r) * ur1 + r_sphere.r_wall * ds.f_r + (1 - ds.f_r) * t_returns * ut1 * utu

        t_expected = t_sphere.detector.a * t_first * g22
        t_expected *= (1 - ds.f_r) * ut1 + r_returns * utu * (ds.f_r * r_sphere.r_wall + (1 - ds.f_r) * ur1)

        self.assertAlmostEqual(ds.gain_single(ds.REFLECTION_SPHERE, uru, 0.0), g, places=12)
        self.assertAlmostEqual(ds.gain_single(ds.TRANSMISSION_SPHERE, uru, 0.0), gp, places=12)
        self.assertAlmostEqual(ds.gain_11(uru, utu), g11, places=12)
        self.assertAlmostEqual(ds.gain_22(uru, utu), g22, places=12)
        self.assertAlmostEqual(ds.two_sphere_r(ur1, uru, ut1, utu), r_expected, places=12)
        self.assertAlmostEqual(ds.two_sphere_t(ur1, uru, ut1, utu), t_expected, places=12)

        r_0 = ds.two_sphere_r(0, 0, 0, 0)
        mr_expected = (
            r_sphere.r_std * (r_expected - r_0) / (ds.two_sphere_r(r_sphere.r_std, r_sphere.r_std, 0, 0) - r_0)
        )

        # empty port: all light crosses the second sphere and hits the standard in the third port
        g = gain_manual(r_sphere, 0.0, 0.0)
        gp = gain_manual(t_sphere, 0.0, t_sphere.r_std)
        r_returns = r_sphere.sample.a * r_first * g
        t_first = 1 / (1 - t_sphere.sample.a)
        t_uniform = gp * (1 - t_sphere.detector.a * (1 - 0.05)) / (1 - t_sphere.detector.a)
        t_spread = t_sphere.sample.a * (1 - t_sphere.sample.a) * t_first * t_uniform
        t_returns = t_first * (t_spread - t_sphere.sample.a)
        straight = (1 - ds.f_r) * t_sphere.r_std
        r_returns_twice = r_returns * (ds.f_r * r_sphere.r_wall + t_spread * straight) / (1 - r_returns * t_returns)
        t_empty = t_sphere.detector.a * gp * (straight + t_first * r_returns_twice)
        mt_expected = t_expected / t_empty

        mr_calc, mt_calc = ds.measured_rt(ur1, uru, ut1, utu, f_tu=0)
        self.assertAlmostEqual(mr_calc, mr_expected, places=12)
        self.assertAlmostEqual(mt_calc, mt_expected, places=12)

    def test_experiment_measured_rt_uses_two_sphere_path(self):
        """Experiment should use two-sphere equations when num_spheres==2."""
        sample = iadpython.Sample(a=0.7, b=1.2, g=0.5, n=1.4, n_above=1.5, n_below=1.5, quad_pts=16)
        r_sphere = iadpython.Sphere(150, 10, d_third=10, d_detector=5, r_detector=0.04, r_wall=0.98, r_std=0.99)
        t_sphere = iadpython.Sphere(150, 10, d_third=10, d_detector=5, r_detector=0.04, r_wall=0.98, r_std=0.99)
        exp = iadpython.Experiment(sample=sample, num_spheres=2, r_sphere=r_sphere, t_sphere=t_sphere)
        exp.f_r = 0.17
        exp.fraction_of_rc_in_mr = 0.91
        exp.fraction_of_tc_in_mt = 0.83
        exp.ur1_lost = 0.01
        exp.ut1_lost = 0.02
        exp.uru_lost = 0.03
        exp.utu_lost = 0.04

        m_r, m_t = exp.measured_rt()

        ur1, ut1, uru, utu = sample.rt()
        nu_inside = iadpython.cos_snell(1, sample.nu_0, sample.n)
        r_u, t_u = iadpython.specular_rt(sample.n_above, sample.n, sample.n_below, sample.b, nu_inside)
        uru_calc = max(uru - exp.uru_lost, 0.0)
        utu_calc = max(utu - exp.utu_lost, 0.0)

        ds = iadpython.DoubleSphere(r_sphere, t_sphere)
        ds.f_r = exp.f_r
        expected_r, expected_t = ds.measured_rt(
            ur1 - exp.ur1_lost, uru_calc, ut1 - exp.ut1_lost, utu_calc, R_u=r_u, T_u=t_u, f_ru=0.91, f_tu=0.83
        )
        self.assertAlmostEqual(float(m_r), float(expected_r), places=12)
        self.assertAlmostEqual(float(m_t), float(expected_t), places=12)

    def test_measured_rt_reference_normalization_points(self):
        """Two-sphere normalization should match CWEB reference points."""
        r_sphere = iadpython.Sphere(190, 22, d_third=11, d_detector=7, r_detector=0.03, r_wall=0.96, r_std=0.98)
        t_sphere = iadpython.Sphere(170, 20, d_third=9, d_detector=6, r_detector=0.02, r_wall=0.95, r_std=0.97)
        ds = iadpython.DoubleSphere(r_sphere, t_sphere)
        ds.f_r = 0.19

        mr0, mt0 = ds.measured_rt(0.0, 0.0, 0.0, 0.0)
        self.assertAlmostEqual(mr0, 0.0, places=12)
        self.assertAlmostEqual(mt0, 0.0, places=12)

        mr_std, _ = ds.measured_rt(r_sphere.r_std, r_sphere.r_std, 0.0, 0.0)
        self.assertAlmostEqual(mr_std, r_sphere.r_std, places=12)

        _, mt_std = ds.measured_rt(0.0, 0.0, 1.0, 1.0, T_u=1.0)
        self.assertAlmostEqual(mt_std, 1.0, places=12)

    def test_mr_mt_wrappers_match_measured_rt(self):
        """`MR`/`MT` wrappers should return the same values as `measured_rt`."""
        r_sphere = iadpython.Sphere(160, 18, d_third=8, d_detector=6, r_detector=0.05, r_wall=0.97, r_std=0.99)
        t_sphere = iadpython.Sphere(155, 18, d_third=8, d_detector=6, r_detector=0.06, r_wall=0.96, r_std=0.98)
        ds = iadpython.DoubleSphere(r_sphere, t_sphere)
        ds.f_r = 0.11

        ur1 = 0.27
        uru = 0.31
        ut1 = 0.39
        utu = 0.43

        mr, mt = ds.measured_rt(ur1, uru, ut1, utu)
        self.assertAlmostEqual(ds.MR(ur1, uru, ut1, utu), mr, places=12)
        self.assertAlmostEqual(ds.MT(ur1, uru, ut1, utu), mt, places=12)

    def test_experiment_two_sphere_requires_both_spheres(self):
        """Two-sphere forward path should validate required sphere objects."""
        sample = iadpython.Sample(a=0.6, b=1.0, g=0.4, quad_pts=16)
        r_sphere = iadpython.Sphere(150, 10, d_third=10, d_detector=5, r_wall=0.98, r_std=0.99)
        exp = iadpython.Experiment(sample=sample, num_spheres=2, r_sphere=r_sphere, t_sphere=None)
        with self.assertRaises(ValueError):
            exp.measured_rt()

    def test_experiment_two_sphere_clips_negative_corrected_values(self):
        """Negative corrected UR/UT values should be clipped to zero before CWEB equations."""
        sample = iadpython.Sample(a=0.8, b=1.5, g=0.6, quad_pts=16)
        r_sphere = iadpython.Sphere(150, 10, d_third=10, d_detector=5, r_detector=0.02, r_wall=0.98, r_std=0.99)
        t_sphere = iadpython.Sphere(150, 10, d_third=10, d_detector=5, r_detector=0.02, r_wall=0.98, r_std=0.99)
        exp = iadpython.Experiment(sample=sample, num_spheres=2, r_sphere=r_sphere, t_sphere=t_sphere)
        exp.ur1_lost = 10.0
        exp.ut1_lost = 10.0
        exp.uru_lost = 10.0
        exp.utu_lost = 10.0
        exp.fraction_of_rc_in_mr = 1.0
        exp.fraction_of_tc_in_mt = 1.0

        # only scattered light can be lost, so light that goes straight through is still there
        t_u = np.exp(-sample.b)
        _, expected_t = iadpython.DoubleSphere(r_sphere, t_sphere).measured_rt(0, 0, t_u, 0, T_u=t_u)
        m_r, m_t = exp.measured_rt()
        self.assertAlmostEqual(float(m_r), 0.0, places=12)
        self.assertAlmostEqual(float(m_t), expected_t, places=12)

        exp.fraction_of_tc_in_mt = 0.0
        self.assertAlmostEqual(float(exp.measured_rt()[1]), 0.0, places=12)


if __name__ == "__main__":
    unittest.main()
