"""Compare the sphere equations with those published by other authors.

The published equations are written out here as printed, using the names

    f     fraction of the sphere covered by a port (curved area)
    rho   reflectance of the port

Benford, Gen. Elec. Rev. 23, 72 (1920)
Taylor, J. Opt. Soc. Am. 4, 9 (1920), as quoted by Karrer, Sci. Papers Bur. Std. 17, 203 (1921)
Goebel, Appl. Opt. 6, 125 (1967)
Hanssen, Appl. Opt. 28, 2097 (1989)
Pickering, Moes, Sterenborg, Prahl, and van Gemert, J. Opt. Soc. Am. A 9, 621 (1992)

Only Pickering includes two spheres or a baffle.  Goebel, Hanssen, and Pickering assume that
everything in a port is curved to match the sphere.  Taylor and iadpython assume that the sample is flat.
"""

import unittest

import numpy as np
import sphere_reference as ref

import iadpython

N_SPHERES = 200


def curved_equivalent(f, rho):
    """Reflectance of the curved surface that acts like a flat one of reflectance rho."""
    return rho / (1 - f * (1 - rho))


def goebel_efficiency(f_i, rho_0, rho_w, ports):
    """Fraction of the light that reaches port i when light first hits rho_0, Goebel eq. 3."""
    f_wall = 1 - sum(f for f, _ in ports)
    return f_i * rho_0 / (1 - rho_w * f_wall - sum(f * rho for f, rho in ports))


def curved_sample(f, r, t):
    """Reflectance and transmittance of the curved sample that acts like a flat one.

    Light leaving a flat sample is spread over the rest of the sphere.  Light leaving a curved
    one may land on the sample again.

    Returns:
        (r, t) for diffuse light, and a function that converts (r, t) for the incident beam
    """
    flat = np.array([[r, t], [t, r]]) / (1 - f)
    curved = flat @ np.linalg.inv(np.eye(2) + f * flat)
    leaves = (np.eye(2) - f * curved) / (1 - f)
    return *curved[0], lambda r_beam, t_beam: leaves @ [r_beam, t_beam]


def pickering_two_spheres(r_sphere, t_sphere, beam, r_d, t_d):
    """Pickering Table 4, collimated incident light on two spheres.

    Args:
        r_sphere: reflection sphere
        t_sphere: transmission sphere with the same kind of baffle
        beam: (R_c, R_cd, T_c, T_cd) for the incident beam
        r_d: diffuse reflectance of the curved sample
        t_d: diffuse transmittance of the curved sample

    Returns:
        power on the detector in each sphere
    """
    r_c, r_cd, t_c, t_cd = beam
    (m, s, delta, alpha), (m2, s2, delta2, alpha2) = (
        (x.r_wall, x.sample.a, x.detector.a, x.a_wall) for x in (r_sphere, t_sphere)
    )
    v = 1 - (m * alpha + r_d * s)
    v2 = 1 - (m2 * alpha2 + r_d * s2)
    t, t2 = s * t_d / v, s2 * t_d / v2
    if r_sphere.baffle:
        p = (r_cd + t2 * (t_cd + m2 * t_c)) * m * alpha + m * r_c * (1 - r_d * s)
        p2 = (t_cd + t * (r_cd + m * r_c)) * m2 * alpha2 + m2 * t_c * (1 - r_d * s2)
    else:
        p = m * r_c + r_cd + t2 * (t_cd + m2 * t_c)
        p2 = m2 * t_c + t_cd + t * (r_cd + m * r_c)
    return delta / v * p / (1 - t * t2), delta2 / v2 * p2 / (1 - t * t2)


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

    def test_wall_reflectance_in_manual(self):
        """Equations in the manual and paper for the wall reflectance, with and without a baffle."""
        for i in range(N_SPHERES):
            s = random_sphere(self.rng)
            s.baffle = i % 2 == 0
            r_std = self.rng.uniform(0.5, 1)
            a_s, a_d, r_d = s.sample.a, s.detector.a, s.detector.uru
            geometry = ref.Geometry(a_s, s.third.a, a_d, s.r_wall, r_d, s.baffle)

            # a baffle may or may not hide the place where the beam hits the wall
            for start in (ref.WALL, geometry.beside_sample):
                leaving = np.zeros(4)
                leaving[start] = s.r_wall
                p_0, p_std = (np.ravel(ref.detected([geometry], [leaving], r))[0] for r in (0, r_std))
                np.testing.assert_allclose(p_0 / p_std, s.gain(0, 0) / s.gain(r_std, 0), rtol=1e-12)

                gamma = p_std / (p_std - p_0)
                if s.baffle:
                    r_wall = 1 / (s.a_wall + (1 - s.third.a) * (a_d * r_d + a_s * r_std * gamma))
                else:
                    detector = a_d * r_d / (1 - a_d * (1 - r_d))
                    sample = a_s * r_std / (1 - a_s * (1 - r_std))
                    r_wall = (1 - detector - sample * gamma) / s.a_wall
                np.testing.assert_allclose(r_wall, s.r_wall, rtol=1e-9)

    def test_wall_reflectance_must_be_a_fraction(self):
        """Every value in a column is checked."""
        s = iadpython.Sphere(200, 20)
        for bad in (1.2, -0.1, np.array([0.9, 1.2]), np.array([-0.1, 0.9])):
            for name in ("r_wall", "r_std"):
                with self.assertRaises(ValueError):
                    setattr(s, name, bad)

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

    def random_two_spheres(self, baffle, d_detector):
        """Return two spheres whose detectors do not reflect, and which have no open ports if baffled."""
        spheres = []
        for _ in range(2):
            third = 0 if baffle else self.rng.uniform(5, 50)
            r_wall = self.rng.uniform(0.6, 0.99)
            s = iadpython.Sphere(200, 60, d_third=third, d_detector=d_detector, r_detector=0, r_wall=r_wall)
            s.baffle = baffle
            spheres.append(s)
        return iadpython.DoubleSphere(spheres[0], spheres[1])

    def random_two_sphere_sample(self):
        """Return (r, t) for diffuse light, and scattered and unscattered light for the beam."""
        r, t, _ = self.rng.dirichlet([1, 1, 1])
        return r, t, self.rng.dirichlet([1, 1, 1, 1, 1])[:4]

    def test_pickering_without_baffles(self):
        """Pickering Table 4, two spheres without baffles, with flat sample made curved."""
        for _ in range(N_SPHERES):
            double = self.random_two_spheres(False, self.rng.uniform(5, 40))
            r, t, (r_beam, t_beam, r_u, t_u) = self.random_two_sphere_sample()
            r_d, t_d, leaving = curved_sample(double.r_sphere.sample.a, r, t)
            r_cd, t_cd = leaving(r_beam, t_beam)

            # the open transmission port in these equations does not matter to the unscattered light that hits the wall
            args = (r_beam, r, t_beam, t, None, r_u, 0, 0)
            expected = pickering_two_spheres(double.r_sphere, double.t_sphere, (r_u, r_cd, 0, t_cd), r_d, t_d)
            actual = double.two_sphere_r(*args), double.two_sphere_t(*args)
            np.testing.assert_allclose(actual, expected, rtol=1e-11)

            double.t_sphere.third.d = 0
            double.t_sphere.d = double.t_sphere.d  # updates the area of the wall
            args = (r_beam, r, t_beam, t, None, r_u, t_u, double.t_sphere.r_wall)
            expected = pickering_two_spheres(double.r_sphere, double.t_sphere, (r_u, r_cd, t_u, t_cd), r_d, t_d)
            actual = double.two_sphere_r(*args), double.two_sphere_t(*args)
            np.testing.assert_allclose(actual, expected, rtol=1e-11)

    def test_pickering_with_baffles(self):
        """Pickering Table 4, two spheres with baffles, tiny detectors, and no unscattered light.

        That equation loses the light that a baffle keeps from the detector, so the detector
        must be small.  The terms with unscattered light also count light that comes back
        through the sample as if the detector could see it, and are not used here.
        """
        for _ in range(N_SPHERES):
            double = self.random_two_spheres(True, 0.02)
            r, t, (r_beam, t_beam, _, _) = self.random_two_sphere_sample()
            r_d, t_d, leaving = curved_sample(double.r_sphere.sample.a, r, t)
            r_cd, t_cd = leaving(r_beam, t_beam)

            expected = pickering_two_spheres(double.r_sphere, double.t_sphere, (0, r_cd, 0, t_cd), r_d, t_d)
            actual = double.two_sphere_r(r_beam, r, t_beam, t), double.two_sphere_t(r_beam, r, t_beam, t)
            np.testing.assert_allclose(actual, expected, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
