"""Tests for finding the lost light, which do not need the `mc_lost` program."""

# pylint: disable=protected-access

import numpy as np
import pytest
import iadpython
from iadpython.iadcommand import InputError, _join_negative_numbers, _search_error


def _experiment(**kwargs):
    """Return an experiment with one sphere for each measurement."""
    exp = iadpython.Experiment(r=0.4, t=0.3, sample=iadpython.Sample(a=0.9, b=2, g=0, n=1.4, quad_pts=8))
    exp.num_spheres = 1
    exp.r_sphere = iadpython.Sphere(100, 20, d_third=10, r_wall=0.97)
    exp.t_sphere = iadpython.Sphere(100, 15, r_wall=0.97, refl=False)
    for name, value in kwargs.items():
        setattr(exp, name, value)
    return exp


@pytest.mark.parametrize("slope", [-0.8, 0.0, 0.3, 0.6])
def test_update_finds_the_answer(slope, monkeypatch):
    """The losses settle in a few passes however strongly they depend on themselves."""
    exp = _experiment()
    answer = np.array([0.03, 0.02, 0.10, 0.09, 0.12])

    def losses(*_args):
        x = np.array([exp.ur1_lost, exp.ut1_lost, exp.uru_lost, exp.utu_lost, exp._uru_t_lost()])
        return answer + slope * (x - answer)

    monkeypatch.setattr(exp, "_lost_light", losses)
    exp._lost_history, exp._lost_cautious = None, False
    for _ in range(3):
        exp._update_lost_light(0.9, 2, 0)
    np.testing.assert_allclose(exp._get_losses(), answer, atol=1e-9)


def test_each_sphere_has_its_own_diffuse_loss():
    """Only M_T depends on the diffuse light lost by the transmission sphere."""
    exp = _experiment(uru_lost=0.05)
    m_r, m_t = exp.measured_rt()
    exp.uru_t_lost = 0.05
    assert exp.measured_rt() == (m_r, m_t)
    exp.uru_t_lost = 0.10
    assert exp.measured_rt()[0] == m_r
    assert exp.measured_rt()[1] < m_t


def test_all_of_the_geometry_is_used(monkeypatch):
    """Everything that affects lost light is passed to `mc_lost`."""
    seen = {}
    exp = _experiment(flip_sample=True, method="comparison", d_beam=3, n_photons=-200)
    s = exp.sample
    s.n_above, s.n_below, s.d_above, s.d_below, s.b_above, s.b_below = 1.5, 1.6, 1.1, 1.2, 0.1, 0.2
    monkeypatch.setitem(type(exp)._lost_light.__globals__, "iad_lost_light", seen.update)
    exp._lost_light(0.9, 2, 0)
    assert seen["d_ports"] == (20, 15)
    assert seen["n_slides"] == (1.5, 1.6)
    assert seen["t_slides"] == [1.1, 1.2]
    assert seen["b_slides"] == (0.1, 0.2)
    assert seen["n_photons"] == -200
    assert seen["flip_sample"] and seen["comparison"]


def test_out_of_reach():
    """Losing more light can make measurements impossible to match."""
    exp = _experiment()
    exp.sample.a = 1
    m_r, m_t = exp.measured_rt()
    exp.m_r, exp.m_t = m_r - 0.01, m_t
    assert not exp._out_of_reach()
    exp.m_r = m_r + 0.01
    assert exp._out_of_reach()
    assert (exp.sample.a, exp.sample.b) == (1, 2)


def test_failure_reasons():
    """Lost light is given as the reason when it is why the search failed."""
    exp = _experiment(found=False)
    assert _search_error(exp) == InputError.TOO_MANY_ITERATIONS
    exp.lost_light_error = "unreachable"
    assert _search_error(exp) == InputError.LOST_LIGHT_OUT_OF_REACH
    exp.lost_light_error = "not converged"
    assert _search_error(exp) == InputError.LOST_LIGHT_FAILED
    exp.found = True
    assert _search_error(exp) == InputError.NO_ERROR


def test_flipped_sample():
    """Flipping only changes light that crosses the sample, and only if the slides differ."""
    s = iadpython.Sample(a=0.95, b=5, g=0.8, n=1.4, n_above=1.5, n_below=1, quad_pts=16)
    ur1, ut1, uru, utu = s.rt()
    s.n_above, s.n_below = 1, 1.5
    other = s.rt()
    s.n_above, s.n_below = 1.5, 1
    s.flip_sample = True
    np.testing.assert_allclose(s.rt(), (ur1, other[1], uru, utu), atol=1e-9)
    assert abs(other[1] - ut1) > 1e-4


def test_negative_option_values():
    """Negative values are not mistaken for the options -1 and -2."""
    args = ["-p", "-300", "-g", "-0.2", "-1", "100 13 13 2 0.95", "file.rxt"]
    assert _join_negative_numbers(args) == ["-p-300", "-g-0.2", *args[4:]]
