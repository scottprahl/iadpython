# pylint: disable=invalid-name

"""Tests for the redistribution function."""

import unittest
import numpy as np
import iadpython


class redistribution(unittest.TestCase):
    """Redistribution function tests."""

    def test_01(self):
        """Isotropic scattering."""
        n = 4
        s = iadpython.ad.Sample(g=0.0, quad_pts=n)
        hp, hm = iadpython.redistribution.hg_legendre(s)

        np.testing.assert_allclose(hp, np.ones([n, n]))
        np.testing.assert_allclose(hm, np.ones([n, n]))

    def test_02(self):
        """Redistribution matrix for HG function with g=0.9."""
        h = np.array(
            [
                [
                    6.84908,
                    3.69902,
                    0.65844,
                    -0.09856,
                    0.00000,
                    -0.08633,
                    0.22946,
                    0.22803,
                    -0.37395,
                ],
                [
                    3.69902,
                    2.73731,
                    1.42038,
                    0.67022,
                    0.00000,
                    0.38894,
                    0.10074,
                    0.09250,
                    0.22803,
                ],
                [
                    0.65844,
                    1.42038,
                    1.78555,
                    1.43478,
                    0.00000,
                    1.10818,
                    0.49081,
                    0.10074,
                    0.22946,
                ],
                [
                    -0.09856,
                    0.67022,
                    1.43478,
                    1.57558,
                    0.00000,
                    1.49114,
                    1.10818,
                    0.38894,
                    -0.08633,
                ],
                [
                    0.00000,
                    0.00000,
                    0.00000,
                    0.00000,
                    0.00000,
                    0.00000,
                    0.00000,
                    0.00000,
                    0.00000,
                ],
                [
                    -0.08633,
                    0.38894,
                    1.10818,
                    1.49114,
                    0.00000,
                    1.57558,
                    1.43478,
                    0.67022,
                    -0.09856,
                ],
                [
                    0.22946,
                    0.10074,
                    0.49081,
                    1.10818,
                    0.00000,
                    1.43478,
                    1.78555,
                    1.42038,
                    0.65844,
                ],
                [
                    0.22803,
                    0.09250,
                    0.10074,
                    0.38894,
                    0.00000,
                    0.67022,
                    1.42038,
                    2.73731,
                    3.69902,
                ],
                [
                    -0.37395,
                    0.22803,
                    0.22946,
                    -0.08633,
                    0.00000,
                    -0.09856,
                    0.65844,
                    3.69902,
                    6.84908,
                ],
            ]
        )

        n = 4
        s = iadpython.ad.Sample(g=0.9, quad_pts=n)
        s.update_quadrature()
        hp, hm = iadpython.redistribution.hg_legendre(s)

        hh = h[n + 1 :, n + 1 :]
        np.testing.assert_allclose(hp, hh, rtol=1e-4)

        hh = np.fliplr(h[n + 1 :, 0:n])
        np.testing.assert_allclose(hm, hh, rtol=1e-4)

    def test_direct_sum(self):
        """The matrix product equals the sum over Legendre polynomials."""
        for n in (4, 16):
            for g in (-0.9, -0.3, 0.5, 0.9, 0.99):
                with self.subTest(n=n, g=g):
                    s = iadpython.Sample(g=g, quad_pts=n, n=1.4)
                    hp, hm = iadpython.hg_legendre(s)
                    plus = np.ones([n, n])
                    minus = np.ones([n, n])
                    for k in range(1, n):
                        chi = (2 * k + 1) * (g**k - g**n) / (1 - g**n)
                        p = np.polynomial.Legendre.basis(k)(s.nu)
                        plus += chi * np.outer(p, p)
                        minus += (-1) ** k * chi * np.outer(p, p)
                    np.testing.assert_allclose(hp, plus, atol=1e-11)
                    np.testing.assert_allclose(hm, minus, atol=1e-11)


if __name__ == "__main__":
    unittest.main()
