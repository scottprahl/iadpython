"""Independent power balance for one or two integrating spheres.

This is the reference for ``test_verify_spheres.py``.  It must never import
``iadpython`` or repeat its formulas.  It uses only these statements about where
light goes:

* light leaving the wall or the third port reaches every surface in proportion to
  its share of the area of the sphere,
* the sample and detector are flat, so light leaving one of them never returns directly
  to it.  Without a baffle it reaches the others in proportion to their areas,
* with a baffle, light leaving the sample or detector cannot reach either of them.
  It reaches the third port in proportion to its area, and the wall gets the rest,
* each surface reflects a fixed fraction of the light that reaches it, and
* with two spheres, light that passes through the sample leaves it in the other sphere.

These give one linear equation for each surface, and solving them adds up every
bounce at once.
"""

from dataclasses import dataclass
import numpy as np

WALL, SAMPLE, DETECTOR, THIRD = range(4)


@dataclass(frozen=True)
class Geometry:
    """One integrating sphere: areas are fractions of the whole sphere."""

    a_sample: float
    a_third: float
    a_detector: float
    r_wall: float
    r_detector: float = 0.0
    baffle: bool = True

    @property
    def a_wall(self):
        """Fraction of the sphere that is wall."""
        return 1 - self.a_sample - self.a_third - self.a_detector

    def destinations(self):
        """Return a matrix whose [to, from] entry is the fraction of light going there."""
        areas = np.array([self.a_wall, self.a_sample, self.a_detector, self.a_third])
        go = np.tile(areas[:, None], (1, 4))
        if self.baffle:
            blocked = np.array([1 - self.a_third, 0, 0, self.a_third])
            go[:, SAMPLE] = blocked
            go[:, DETECTOR] = blocked
        else:
            for flat in (SAMPLE, DETECTOR):
                go[flat, flat] = 0
                go[:, flat] /= go[:, flat].sum()
        return go

    @property
    def beside_sample(self):
        """Where light starts after hitting the wall next to the sample.

        A baffle hides that part of the wall from the detector, as it hides the sample.
        """
        return SAMPLE if self.baffle else WALL


def detected(spheres, leaving, uru, utu=0.0, r_third=0.0):
    """Return the light reaching the detector in each sphere.

    Args:
        spheres: one or two Geometry objects
        leaving: for each sphere, the light that first leaves [wall, sample, detector, third]
        uru: diffuse reflectance of the sample face seen by each sphere
        utu: diffuse transmittance of the sample
        r_third: reflectance of whatever is in the third port of each sphere
    """
    n = len(spheres)
    uru = np.broadcast_to(uru, n)
    r_third = np.broadcast_to(r_third, n)
    go = np.zeros((4 * n, 4 * n))
    bounce = np.zeros((4 * n, 4 * n))
    for i, sphere in enumerate(spheres):
        block = slice(4 * i, 4 * i + 4)
        go[block, block] = sphere.destinations()
        bounce[block, block] = np.diag([sphere.r_wall, uru[i], sphere.r_detector, r_third[i]])
        if n == 2:
            bounce[4 * i + SAMPLE, 4 * (1 - i) + SAMPLE] = utu

    first = np.asarray(leaving, dtype=float).reshape(4 * n)
    total_leaving = np.linalg.solve(np.eye(4 * n) - bounce @ go, first)
    return (go @ total_leaving)[DETECTOR::4]


def one_sphere_mr(sphere, r_std, ur1, uru, r_u=0.0, f_u=1.0, f_wall=0.0):
    """Measured reflectance: r_std (sample - open) / (standard - open)."""

    def signal(direct, diffuse, unscattered):
        leaving = np.zeros(4)
        leaving[SAMPLE] = (1 - f_wall) * (direct - unscattered)
        leaving[sphere.beside_sample] += f_wall * sphere.r_wall
        # unscattered light that is collected is reflected by the wall it lands on
        leaving[WALL] += (1 - f_wall) * f_u * unscattered * sphere.r_wall
        return detected([sphere], leaving, diffuse)[0]

    empty = signal(0, 0, 0)
    return r_std * (signal(ur1, uru, r_u) - empty) / (signal(r_std, r_std, 0) - empty)


def one_sphere_mt(sphere, r_std, ut1, uru, t_u=0.0, f_u=1.0):
    """Measured transmittance: sample / empty port, so an empty port gives 1."""
    if sphere.a_third == 0:
        r_empty = r_sample = sphere.r_wall
    elif f_u > 0:
        r_empty = r_sample = r_std
    else:
        r_empty, r_sample = r_std, 0.0

    leaving = [0, ut1 - t_u, 0, f_u * t_u * r_sample]
    sample = detected([sphere], leaving, uru, r_third=r_sample)[0]
    empty = detected([sphere], [0, 0, 0, r_empty], 0, r_third=r_empty)[0]
    return sample / empty


def two_sphere_rt(
    r_sphere,
    t_sphere,
    r_std,
    ur1,
    ut1,
    uru,
    utu,
    uru_bottom=None,
    f_wall=0.0,
    r_u=0.0,
    t_u=0.0,
    f_ru=1.0,
    f_tu=1.0,
    t_sphere_std=None,
):
    """Measured reflectance and transmittance with the sample between two spheres.

    Here `ur1` and `ut1` include the unscattered light `r_u` and `t_u`.  The exit port of the
    transmission sphere holds a standard with reflectance `t_sphere_std`, or `r_std` if omitted.
    """
    if t_sphere_std is None:
        t_sphere_std = r_std
    if t_sphere.a_third == 0:
        r_empty = r_sample = t_sphere.r_wall
    else:
        r_empty, r_sample = t_sphere_std, (t_sphere_std if f_tu > 0 else 0.0)

    def signals(r_direct, t_direct, r_diffuse, r_bottom, t_diffuse, specular=0.0, straight=0.0, r_third=0.0):
        leaving = np.zeros((2, 4))
        leaving[0, SAMPLE] = (1 - f_wall) * r_direct
        leaving[0, WALL] = (1 - f_wall) * specular * r_sphere.r_wall
        leaving[0, r_sphere.beside_sample] += f_wall * r_sphere.r_wall
        leaving[1, SAMPLE] = (1 - f_wall) * t_direct
        leaving[1, THIRD] = (1 - f_wall) * straight * r_third
        return detected([r_sphere, t_sphere], leaving, [r_diffuse, r_bottom], t_diffuse, [0, r_third])

    if uru_bottom is None:
        uru_bottom = uru
    sample = signals(ur1 - r_u, ut1 - t_u, uru, uru_bottom, utu, f_ru * r_u, f_tu * t_u, r_sample)
    nothing = signals(0, 0, 0, 0, 0)
    standard = signals(r_std, 0, r_std, r_std, 0)
    empty = signals(0, 0, 0, 0, 1, straight=1, r_third=r_empty)
    m_r = r_std * (sample[0] - nothing[0]) / (standard[0] - nothing[0])
    m_t = (sample[1] - nothing[1]) / (empty[1] - nothing[1])
    return m_r, m_t
