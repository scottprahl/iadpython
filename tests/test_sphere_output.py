"""Test descriptions of spheres and simple photon simulations."""

import re

import numpy as np
import pytest
import iadpython
from iadpython import nist, sphere


def _sphere(**kwargs):
    """Return a sphere with three ports."""
    s = iadpython.Sphere(100, 20, d_third=10, d_detector=15, r_detector=0.3, r_wall=0.9, **kwargs)
    s.sample.uru = 0.4
    return s


def _numbers(line):
    return [float(x) for x in re.findall(r"-?\d+\.\d+", line)]


def test_short_descriptions():
    """The short description has every port."""
    s = _sphere(r_std=0.8)
    assert _numbers(repr(s)) == [100, 90, 80, 20, 40, 10, 0, 15, 30]
    double = iadpython.DoubleSphere(s, _sphere(refl=False))
    double.ur1, double.ut1, double.uru, double.utu = 0.1, 0.2, 0.3, 0.4
    text = repr(double)
    assert _numbers(text)[:4] == [10, 30, 20, 40]
    assert "R Sphere" in text and "T Sphere" in text


def test_port_area():
    """The flat area is nearly the same as the curved area of a small port."""
    port = iadpython.Sphere(100, 2).sample
    assert port.cap_area() == pytest.approx(np.pi)
    assert port.cap_area() == pytest.approx(port.cap_area_exact(), rel=1e-3)


@pytest.mark.parametrize("a_wall", [0.99, 0.8, 0.5, 1])
def test_wall_area(a_wall):
    """Changing the area of the wall makes one port that has the rest of the area."""
    s = _sphere()
    s.a_wall = a_wall
    assert s.a_wall == a_wall
    assert s.sample.a == pytest.approx(1 - a_wall)
    assert s.third.a == s.detector.a == 0


def test_diffuse_reflectance_is_optional():
    """The total reflectance is a good guess for diffuse light."""
    s = _sphere()
    assert s.MR(0.4) == s.MR(0.4, 0.4)


def test_detector_power(capsys):
    """The bounces add up to the same power as the formula, for three different ways to add them."""
    s = _sphere()
    s.pdetector()
    lines = [_numbers(line) for line in capsys.readouterr().out.splitlines() if _numbers(line)]
    start = (1 - s.third.a) * s.r_wall
    share = (1 - s.third.a) * (s.detector.a * s.detector.uru + s.sample.a * s.sample.uru)
    power = s.detector.a * start / (1 - s.r_wall * (s.a_wall + share))
    assert len(lines) == 24
    for total in (lines[10][2], lines[21][2], *lines[22], *lines[23]):
        assert total == pytest.approx(power, abs=2e-5)


@pytest.mark.slow
def test_photon_gain(monkeypatch):
    """Following photons gives the same gain as the formula."""
    monkeypatch.setattr(sphere.time, "time", lambda: 12345)
    s = _sphere()
    gain, error = s.do_N_photons_gain(20000)
    assert gain == pytest.approx(s.gain(), abs=4 * error)
    assert error < 0.05 * gain
    detected, bounces = s.do_N_photons_raw_array(100, num_trials=5)
    assert detected.shape == bounces.shape == (5,)
    assert np.all(bounces >= 1)


def test_random_point(monkeypatch):
    """The center of a sphere has no direction and is not used."""
    values = iter([0, 0, 0, 3, 0, 4])
    monkeypatch.setattr(sphere.random, "gauss", lambda: next(values))
    assert _sphere().uniform() == pytest.approx([30, 0, 40])


def test_photon_that_hits_the_wall_first(monkeypatch):
    """Nothing gets through the sample when it is opaque, wherever the light starts."""
    r_sphere, t_sphere = _sphere(), _sphere(refl=False)
    double = iadpython.DoubleSphere(r_sphere, t_sphere)
    double.ur1, double.uru, double.ut1, double.utu = 0.4, 0.4, 0, 0
    double.f_r = 1
    starts = []
    follow = r_sphere.do_one_photon
    monkeypatch.setattr(r_sphere, "do_one_photon", lambda **kw: starts.append(kw) or follow(**kw))
    for baffle in (True, False):
        r_sphere.baffle = baffle
        reflected, transmitted, passes = double.do_one_photon(return_passes=True)
        assert 0 <= reflected <= r_sphere.r_wall
        assert transmitted == passes == 0
    assert [start["weight"] for start in starts] == [0.9, 0.9]
    assert [start["start"].name for start in starts] == ["SAMPLE", "WALL"]


def test_gains_of_two_spheres():
    """The light of the sample is used unless something else is given."""
    double = iadpython.DoubleSphere(_sphere(), _sphere(refl=False))
    double.uru, double.utu = 0.3, 0.2
    assert double.gain() == double.gain(0.3, 0.2) == double.gain(uru=0.3) == double.gain(utu=0.2)
    assert double.gain(0.3, 0) != double.gain()
    assert double.gain(0.3, 0)[0] == pytest.approx(double.r_sphere.gain(0.3))
    assert double.first_bounce(double.REFLECTION_SPHERE, 0.3) == double.r_sphere.first_bounce(0.3)
    with pytest.raises(ValueError, match="Unknown sphere"):
        double.first_bounce(3, 0.3)


def test_inverse():
    """Arrays may have zeroes."""
    inverse = iadpython.DoubleSphere._safe_inverse  # pylint: disable=protected-access
    with np.errstate(divide="ignore"):
        assert list(inverse([2, 0, 4])) == [0.5, np.inf, 0.25]
        assert inverse(4) == 0.25


@pytest.mark.parametrize("number", [0, 101])
def test_subject_numbers(number):
    """There are 100 people in the data."""
    for function in (nist.subject_reflectances, nist.subject_average_reflectance):
        with pytest.raises(ValueError, match="1 to 100"):
            function(number)
