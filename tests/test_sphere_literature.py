"""Compare the one-sphere equations with those published by other authors.

The published equations are written out here as printed, using the names

    f     fraction of the sphere covered by a port (curved area)
    rho   reflectance of the port

Benford, Gen. Elec. Rev. 23, 72 (1920)
Taylor, J. Opt. Soc. Am. 4, 9 (1920), as quoted by Karrer, Sci. Papers Bur. Std. 17, 203 (1921)
Goebel, Appl. Opt. 6, 125 (1967)
Hanssen, Appl. Opt. 28, 2097 (1989)

None of them includes a baffle.  Goebel and Hanssen assume that everything in a port is
curved to match the sphere.  Taylor and iadpython assume that the sample is flat.
"""

import unittest

import numpy as np

import iadpython

N_SPHERES = 200


def curved_equivalent(f, rho):
    """Reflectance of the curved surface that acts like a flat one of reflectance rho."""
    return rho / (1 - f * (1 - rho))


def goebel_efficiency(f_i, rho_0, rho_w, ports):
    """Fraction of the light that reaches port i when light first hits rho_0, Goebel eq. 3."""
    f_wall = 1 - sum(f for f, _ in ports)
    return f_i * rho_0 / (1 - rho_w * f_wall - sum(f * rho for f, rho in ports))


def random_sphere(rng):
    """Return a sphere without a baffle that has a sample, detector and empty third port."""
    s = iadpython.Sphere(
        200,
        rng.uniform(5, 90),
        d_third=rng.uniform(5, 50),
        d_detector=rng.uniform(2, 40),
        r_detector=rng.uniform(0, 0.9),
        r_wall=rng.uniform(0.6, 0.999),
    )
    s.baffle = False
    return s


def one_port_sphere(f, r_wall):
    """Return a sphere without a baffle whose only port covers a fraction f of it."""
    s = iadpython.Sphere(200, 400 * np.sqrt(f * (1 - f)), d_third=0, d_detector=0, r_detector=0, r_wall=r_wall)
    s.baffle = False
    return s


class PublishedSphereEquationsTest(unittest.TestCase):
    """One-sphere equations agree with those of other authors."""

    def setUp(self):
        """Use the same random spheres every time."""
        self.rng = np.random.default_rng(1967)

    def test_goebel_port_areas(self):
        """Goebel Table I: fraction of the sphere covered by a port of diameter d."""
        table = {
            0.10: 0.002504,
            0.20: 0.01010,
            0.25: 0.01588,
            0.50: 0.06699,
            0.60: 0.1000,
            0.80: 0.2000,
        }
        for ratio, f in table.items():
            with self.subTest(ratio=ratio):
                s = iadpython.Sphere(200, 200 * ratio)
                self.assertAlmostEqual(s.sample.a, f, delta=6e-6)

    def test_goebel_beam_on_sample(self):
        """Goebel eq. 7, which is also Hanssen eq. 10, with flat ports made curved."""
        for _ in range(N_SPHERES):
            s = random_sphere(self.rng)
            r = self.rng.uniform(0, 1)
            f_s, f_d, r_d = s.sample.a, s.detector.a, s.detector.uru
            rho_s, rho_d = curved_equivalent(f_s, r), curved_equivalent(f_d, r_d)
            ports = [(f_s, rho_s), (f_d, rho_d), (s.third.a, 0)]

            expected = goebel_efficiency(f_d, rho_s, s.r_wall, ports) * (1 - rho_d)
            detected = f_d * (1 - r_d) * s.gain(r, 0) * s.first_bounce(r) * r
            np.testing.assert_allclose(detected, expected, rtol=1e-12)

    def test_goebel_beam_on_wall(self):
        """Goebel eq. 8, which is also Hanssen eq. 21, with flat ports made curved."""
        for _ in range(N_SPHERES):
            s = random_sphere(self.rng)
            r = self.rng.uniform(0, 1)
            f_s, f_d, r_d = s.sample.a, s.detector.a, s.detector.uru
            rho_s, rho_d = curved_equivalent(f_s, r), curved_equivalent(f_d, r_d)
            ports = [(f_s, rho_s), (f_d, rho_d), (s.third.a, 0)]

            expected = goebel_efficiency(f_d, s.r_wall, s.r_wall, ports) * (1 - rho_d)
            detected = f_d * (1 - r_d) * s.gain(r, 0) * s.first_bounce_from_wall() * s.r_wall
            np.testing.assert_allclose(detected, expected, rtol=1e-12)

    def test_hanssen_wall_reflectance(self):
        """Hanssen eq. 52: wall reflectance from readings with a port covered and empty."""
        for _ in range(N_SPHERES):
            s = random_sphere(self.rng)
            r_cap = self.rng.uniform(0.5, 1)
            f_cap, f_d = s.sample.a, s.detector.a
            rho_cap, rho_d = curved_equivalent(f_cap, r_cap), curved_equivalent(f_d, s.detector.uru)

            ratio = s.gain(r_cap, 0) / s.gain(0, 0)
            total = f_cap * rho_cap + f_d * rho_d
            r_wall = (1 - total - f_cap * rho_cap / (ratio - 1)) / (1 - f_cap - f_d - s.third.a)
            np.testing.assert_allclose(r_wall, s.r_wall, rtol=1e-9)

    def test_taylor_flat_sample_lit_by_wall(self):
        """Karrer method 3: flat sample, compared with an empty port."""
        for _ in range(N_SPHERES):
            q, rho = self.rng.uniform(0.01, 0.3), self.rng.uniform(0.6, 0.99)
            r = self.rng.uniform(0.05, 1)
            p = q * (1 - q)  # flat area of the port
            s = one_port_sphere(q, rho)

            b = s.gain(0, 0) / s.gain(r, 0)
            rho_x = (1 - b) / (q / (1 - q) * b + rho * p / (rho * p + (1 - q) * (1 - rho)))
            np.testing.assert_allclose(rho_x, r, rtol=1e-9)

    def test_taylor_flat_sample_lit_by_beam(self):
        """Karrer method 4: flat sample, compared with a flat piece of the sphere wall."""
        for _ in range(N_SPHERES):
            q, rho = self.rng.uniform(0.01, 0.3), self.rng.uniform(0.6, 0.99)
            r = self.rng.uniform(0.05, 1)
            p = q * (1 - q)
            s = one_port_sphere(q, rho)

            b_x = s.gain(r, 0) * s.first_bounce(r) * r
            b = s.gain(rho, 0) * s.first_bounce(rho) * rho
            rho_x = rho * b_x / b / (1 - rho**2 * p * (1 - b_x / b) / (1 - q + rho * (p + q - 1)))
            np.testing.assert_allclose(rho_x, r, rtol=1e-9)

    def test_benford_wall_reflectance(self):
        """Benford eq. 11: wall reflectance from two sizes of opening."""
        for _ in range(N_SPHERES):
            rho = self.rng.uniform(0.5, 0.99)
            s1 = one_port_sphere(self.rng.uniform(0.01, 0.1), rho)
            s2 = one_port_sphere(self.rng.uniform(0.2, 0.4), rho)
            b1, b2 = s1.gain(0, 0), s2.gain(0, 0)

            r_wall = (b1 - b2) / (b1 * s1.a_wall - b2 * s2.a_wall)
            np.testing.assert_allclose(r_wall, rho, rtol=1e-9)


if __name__ == "__main__":
    unittest.main()
