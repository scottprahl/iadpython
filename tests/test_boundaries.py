"""Compare boundaries, phase functions, and quadrature with direct integration."""

import numpy as np
import pytest
from scipy.integrate import quad
import iadpython
from iadpython import fresnel, quadrature, redistribution, start


def _sample(**kwargs):
    """Return a sample with quadrature angles."""
    sample = iadpython.Sample(**{"a": 0, "b": 0.5, "n": 1.4, "quad_pts": 16, **kwargs})
    sample.update_quadrature()
    return sample


@pytest.mark.parametrize("n_i, n_t", [(1, 1.4), (1.4, 1), (1.5, 1.33), (1.4, 1.4)])
def test_diffuse_reflection(n_i, n_t):
    """The formula is the average of the Fresnel reflection over a hemisphere."""
    critical = np.sqrt(max(0, 1 - (n_t / n_i) ** 2))
    parts = [(0, critical), (critical, 1)]
    average = sum(quad(lambda nu: 2 * nu * fresnel.fresnel_reflection(n_i, nu, n_t), *x)[0] for x in parts)
    assert fresnel.R1(n_i, n_t) == pytest.approx(average, abs=1e-7)


def test_diffuse_reflection_from_a_slide():
    """All the light bouncing between the two surfaces of a slide is included."""
    top, bottom = fresnel.R1(1, 1.5), fresnel.R1(1.5, 1.4)
    total, inside = top, 1 - top
    for _ in range(50):
        inside *= bottom
        total += inside * (1 - top)
        inside *= top
    assert fresnel.diffuse_glass_R(1, 1.5, 1.4) == pytest.approx(total)
    assert fresnel.diffuse_glass_R(1.5, 1.5, 1.4) == pytest.approx(bottom)


def test_diffuse_reflection_from_a_mirror(monkeypatch):
    """Two perfect mirrors do not divide by zero."""
    monkeypatch.setattr(fresnel, "R1", lambda *_: 1.0)
    assert fresnel.diffuse_glass_R(1, 1.5, 1.4) == 1


def test_critical_angles():
    """There is total internal reflection only from a higher index to a lower one."""
    nu = fresnel.cos_critical(np.array([1.0, 1.4, 1.5]), 1.4)
    assert nu == pytest.approx([0, 0, np.sqrt(1 - (1.4 / 1.5) ** 2)])


def test_total_reflection_by_a_slide():
    """Light at grazing incidence is reflected."""
    assert fresnel.glass(1.0, 1.5, 1.4, 0.0) == pytest.approx(1)
    assert fresnel.glass(1.5, 1.4, 1.0, 0.2) == 1


def test_light_along_the_surface():
    """Light travelling along a layer never gets through it."""
    r, t = fresnel.specular_rt(1, 1.4, 1, 0.5, 0.0)
    assert (r, t) == (1, 0)
    # beyond the critical angle light would bounce forever in a clear layer
    r, t = fresnel.specular_rt(1, 1.4, 1, 0, 0.1)
    assert (r, t) == (1, 0)


@pytest.mark.parametrize("g", [0, 0.3, 0.9, -0.5])
def test_elliptic_redistribution(g):
    """The elliptic integral is the average of the phase function over azimuthal angles."""
    sample = iadpython.Sample(g=g, quad_pts=4)

    def average(nu_i, nu_j):
        side = np.sqrt((1 - nu_i**2) * (1 - nu_j**2))
        return quad(
            lambda phi: (1 - g**2) / (1 + g**2 - 2 * g * (nu_i * nu_j + side * np.cos(phi))) ** 1.5, 0, np.pi
        )[0]

    hp, hm = redistribution.hg_elliptic(sample)
    for i, nu_i in enumerate(sample.nu):
        for j, nu_j in enumerate(sample.nu):
            assert hp[i, j] == pytest.approx(average(nu_i, nu_j) / np.pi)
            assert hm[i, j] == pytest.approx(average(nu_i, -nu_j) / np.pi)


def test_redistributions_agree():
    """The Legendre expansion is the same when scattering is nearly isotropic."""
    sample = iadpython.Sample(g=0.1, quad_pts=8)
    for elliptic, legendre in zip(redistribution.hg_elliptic(sample), redistribution.hg_legendre(sample)):
        assert elliptic == pytest.approx(legendre, rel=1e-6)
    again = redistribution.hg_elliptic(sample)[0]
    assert np.all(again == redistribution.hg_elliptic(iadpython.Sample(g=0.1, quad_pts=8))[0])


@pytest.mark.parametrize("slides", [{}, {"n_above": 1.5, "n_below": 1.6, "b_above": 0.1, "b_below": 0.2}])
@pytest.mark.parametrize("nu_0", [1, 0.6])
def test_unscattered_light(slides, nu_0):
    """Without scattering, unscattered light is all of the light."""
    sample = _sample(**{k: v for k, v in slides.items() if k[0] == "n"})
    sample.b_above, sample.b_below = slides.get("b_above", 0), slides.get("b_below", 0)
    sample.nu_0 = nu_0
    sample.nu = None
    found = start.unscattered(sample)
    assert found == pytest.approx(sample.rt(), rel=2e-4)
    assert start.unscattered(sample) == found


def test_unscattered_matrices():
    """The diagonal matrices describe a layer that does not scatter."""
    sample = _sample(n=1, n_above=1, n_below=1)
    r_down, r_up, t_down, t_up = start.unscattered_rt(sample)
    assert np.all(r_down == 0) and np.all(r_up == 0)
    assert np.diag(t_down) * sample.twonuw == pytest.approx(np.exp(-0.5 / sample.nu))
    assert t_up == pytest.approx(t_down)


def test_no_thickness():
    """A layer without thickness transmits everything, and finds its own angles."""
    sample = iadpython.Sample(a=0.5, b=0, quad_pts=4)
    for r, t in (start.zero_layer(sample), start.thinnest_layer(sample)):
        assert np.all(r == 0)
        assert np.diag(t) * sample.twonuw == pytest.approx(np.ones(4))


def test_gaussian_quadrature_points():
    """They are the zeroes of the Legendre polynomial."""
    x, _ = quadrature.gauss(6)
    assert quadrature._gauss_func(6, x) == pytest.approx(np.zeros(6), abs=1e-12)  # pylint: disable=protected-access
