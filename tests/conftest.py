"""Settings for all tests."""

import matplotlib.pyplot as plt
import pytest


@pytest.fixture(autouse=True)
def _no_windows():
    """Draw without a window, and close every figure."""
    plt.switch_backend("Agg")
    yield
    plt.close("all")
