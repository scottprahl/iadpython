# pylint: disable=invalid-name

"""Shared pytest fixtures for the iadpython test suite."""

import pytest

from iadpython.mc_lost import find_mc_lost


@pytest.fixture(scope="session")
def mc_lost_path():
    """Path to the mc_lost binary; skip the test if it cannot be found.

    Build with::

        cd ../iad && make mc_lost
    """
    path = find_mc_lost()
    if path is None:
        pytest.skip("mc_lost binary not found; build with: cd ../iad && make mc_lost")
    return path
