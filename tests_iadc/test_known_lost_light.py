"""Recover known samples from measurements that lose light out the sides.

These are the same as in ``check_lost_light`` in the ``iad`` tests.  The measurements come from
the sphere equations with lost light from six million ``mc_lost`` photons.
"""

import sys

import pytest

from iadpython import iadcommand, mc_lost

pytestmark = pytest.mark.skipif(mc_lost.find_mc_lost() is None, reason="mc_lost is not available")

THIN = "-g 0.8 -n 1.4 -d 2 -B 5".split()
THICK = "-g 0.8 -n 1.4 -d 4 -B 4".split()
THICK_SPHERES = ["-1", "150 20 10 5 0.97", "-2", "150 20 0 5 0.97"]

CASES = [
    (0.125, 0.475, ["-S", "1", "-r", "0.14644", "-t", "0.34630", *THIN], 100),
    (0.020, 0.396, ["-S", "1", "-r", "0.27897", "-t", "0.38659", *THICK], None),
    (0.125, 0.475, ["-S", "2", "-r", "0.15436", "-t", "0.34338", *THIN], 200),
    (0.020, 0.396, ["-S", "2", "-r", "0.29081", "-t", "0.39145", *THICK], None),
]


@pytest.mark.parametrize("mu_a,mu_sp,options,d_sphere", CASES)
def test_known_sample(mu_a, mu_sp, options, d_sphere, capsys, monkeypatch):
    """The answer is right with lost light, and mu_a is too large without it."""
    spheres = THICK_SPHERES
    if d_sphere:
        spheres = ["-1", f"{d_sphere} 13 13 2 0.95", "-2", f"{d_sphere} 13 0 2 0.95"]
    rows = {}
    for n_mc in ("0", "19"):
        argv = ["iadp", "-V", "1", "-q", "16", "-R", "1", "-T", "1", "-H", "3", "-M", n_mc, *options, *spheres]
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit):
            iadcommand.main()
        lines = [line.split() for line in capsys.readouterr().out.splitlines() if not line.startswith("#")]
        rows[n_mc] = [line for line in lines if len(line) > 5][-1]

    ignored, found = rows["0"], rows["19"]
    assert ignored[-1] == found[-1] == "*"
    assert float(ignored[5]) > 1.05 * mu_a
    assert float(found[5]) == pytest.approx(mu_a, rel=0.02)
    assert float(found[6]) == pytest.approx(mu_sp, rel=0.02)
