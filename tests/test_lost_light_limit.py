"""Tests for the warning when the limit on lost-light iterations is reached."""

from unittest.mock import patch

import pytest

import iadpython as iad
from iadpython import iadcommand


def experiment(limit):
    """Return a measurement with one sphere."""
    exp = iad.Experiment(r=0.3, t=0.2, num_spheres=1)
    exp.r_sphere = iad.Sphere(100, 20, d_third=13, d_detector=2)
    exp.t_sphere = iad.Sphere(100, 20, d_third=13, d_detector=2, refl=False)
    exp.d_beam = 5
    exp.mc_lost_path = "not used"
    exp.max_mc_iterations = limit
    return exp


@pytest.mark.parametrize("limit, change, settled", [(0, 1, True), (1, 1, False), (3, 1, False), (3, 0, True)])
def test_settled(limit, change, settled):
    """Lost light has settled unless it was still changing at the limit."""
    exp = experiment(limit)
    with patch.object(iad.Experiment, "_update_lost_light", return_value=(change,) * 5):
        exp.invert_rt()
    assert exp.found
    assert exp.lost_light_settled is settled
    assert iadcommand._is_unsettled(exp) is not settled  # pylint: disable=protected-access


def test_warning(capsys):
    """The warning is printed only when it is needed."""
    warn = iadcommand._warn_unsettled  # pylint: disable=protected-access
    warn(0, 6, 1)
    warn(2, 6, 0)
    assert capsys.readouterr().err == ""
    warn(2, 6, 1)
    assert "still changing in 2 of 6 rows" in capsys.readouterr().err
