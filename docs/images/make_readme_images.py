"""Generate the image in README.rst, using the forward calculation shown there."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import iadpython as iad

IMAGES = Path(__file__).resolve().parent


def make_albedo():
    """Total reflection and transmission of a sample between glass slides."""
    mu_s = 10  # scattering coefficient [1/mm]
    g = 0.9  # scattering anisotropy
    d = 1  # thickness [mm]

    mu_a = np.logspace(-3, 1, 50)  # absorption coefficient [1/mm]
    ur1 = np.empty_like(mu_a)
    ut1 = np.empty_like(mu_a)
    for i, absorption in enumerate(mu_a):
        a = mu_s / (absorption + mu_s)
        b = (absorption + mu_s) * d
        s = iad.Sample(a=a, b=b, g=g, n=1.4, n_above=1.5, n_below=1.5)
        ur1[i], ut1[i], _, _ = s.rt()

    plt.figure(figsize=(7, 4.5))
    plt.semilogx(mu_a, ur1, "b", label="total reflection")
    plt.semilogx(mu_a, ut1, "r", label="total transmission")
    plt.xlabel("Absorption Coefficient [1/mm]")
    plt.ylabel("Fraction of Incident Light")
    plt.title("1 mm sample between glass slides, $\\mu_s$=10/mm, g=0.9, n=1.4")
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()
    plt.savefig(IMAGES / "forward.svg")
    plt.close()
    print(f"wrote {IMAGES / 'forward.svg'}")


if __name__ == "__main__":
    plt.switch_backend("Agg")
    plt.rcParams["svg.hashsalt"] = "iadpython"  # the same file every time
    make_albedo()
