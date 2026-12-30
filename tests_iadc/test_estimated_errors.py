"""Compare the errors found from two nearby samples with those from repeating the search.

These need `mc_lost` because the lost light also changes when the measurements do.
"""

import sys

import numpy as np
import pytest

from iadpython import iadcommand, mc_lost

pytestmark = pytest.mark.skipif(mc_lost.find_mc_lost() is None, reason="mc_lost is not available")

SPHERES = ["-1", "100 13 13 2 0.95", "-2", "100 13 0 2 0.95"]
SAMPLE = [*"-V 0 -g 0.8 -n 1.4 -d 2 -B 5 -p 200000".split(), *SPHERES]
SIZE = 0.01


def _row(capsys, monkeypatch, m_r, m_t, *options):
    monkeypatch.setattr(sys, "argv", ["iadp", *SAMPLE, "-r", str(m_r), "-t", str(m_t), *options])
    with pytest.raises(SystemExit):
        iadcommand.main()
    fields = capsys.readouterr().out.splitlines()[-1].split()
    assert fields[8] == "*"
    return np.array([float(x) for x in fields[5:7] + fields[9:11]])


@pytest.mark.parametrize("spheres, m_r, m_t", [(1, 0.14644, 0.34630), (2, 0.15436, 0.34338)])
def test_errors_with_lost_light(spheres, m_r, m_t, capsys, monkeypatch):
    """Half of the error in mu_a comes from the lost light."""

    def row(*args):
        return _row(capsys, monkeypatch, *args, "-S", spheres_option)

    spheres_option = str(spheres)
    pairs = [
        (row(m_r + SIZE, m_t), row(m_r - SIZE, m_t)),
        (row(m_r, m_t + SIZE), row(m_r, m_t - SIZE)),
    ]
    expected = np.sqrt(sum(((high - low) / 2) ** 2 for high, low in pairs))
    found = row(m_r, m_t, "-U", str(SIZE))[2:]
    np.testing.assert_allclose(found, expected[:2], rtol=0.1)
