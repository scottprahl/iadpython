"""Trace rays through one or two integrating spheres using only geometry.

This is a second reference for ``verify_spheres.py``.  Like ``sphere_reference.py`` it
must never import ``iadpython``.  It does not know that light spreads evenly over a sphere
or that ports have fractional areas.  Rays leave points on the wall, the flat sample, or
the flat detector in Lambertian directions and go straight until they reach a surface.

There are no baffles.  In each sphere the sample is at the bottom, the third port is
open at the top, and the detector is on the side.
"""

from dataclasses import dataclass
import numpy as np

SAMPLE, DETECTOR, THIRD = range(3)
CENTERS = np.array([[0, 0, -1.0], [1, 0, 0], [0, 0, 1]])


@dataclass(frozen=True)
class RoundSphere:
    """One integrating sphere described by diameters."""

    d_sphere: float
    d_sample: float
    d_detector: float
    d_third: float
    r_wall: float
    r_detector: float

    @property
    def radius(self):
        """Radius of the sphere."""
        return self.d_sphere / 2

    @property
    def planes(self):
        """Distance from the center of the sphere to the opening of each port."""
        return np.sqrt(self.radius**2 - (np.array([self.d_sample, self.d_detector, self.d_third]) / 2) ** 2)


def lambertian(normals, rng):
    """Return a random direction for each normal, with probability proportional to the cosine."""
    v = rng.normal(size=normals.shape)
    v = v / np.linalg.norm(v, axis=1)[:, None] + normals
    return v / np.linalg.norm(v, axis=1)[:, None]


def land(sphere, points, directions):
    """Return where rays land, the inward normals there, and which port was hit (or -1)."""
    b = np.sum(points * directions, axis=1)
    distance = -b + np.sqrt(np.maximum(b**2 - np.sum(points**2, axis=1) + sphere.radius**2, 0))
    end = points + distance[:, None] * directions
    normals = -end / sphere.radius
    port = np.full(len(points), -1)
    behind = end @ CENTERS.T > sphere.planes
    for k in (SAMPLE, DETECTOR, THIRD):
        port[behind[:, k]] = k
    for k in (SAMPLE, DETECTOR):  # these are flat, so stop at the opening
        j = np.flatnonzero(port == k)
        distance = (sphere.planes[k] - points[j] @ CENTERS[k]) / (directions[j] @ CENTERS[k])
        end[j] = points[j] + distance[:, None] * directions[j]
        normals[j] = -CENTERS[k]
    return end, normals, port


def trace(spheres, sample, n, rng):
    """Return the light absorbed by each detector for n rays spread evenly over the sample.

    Args:
        spheres: reflection sphere and transmission sphere, with the same sample diameter
        sample: tuple of (ur1, uru, ut1, utu)
        n: number of rays
        rng: numpy random number generator
    """
    ur1, uru, ut1, utu = sample
    x = rng.random(n)
    side = np.where(x < ur1, 0, 1)
    weight = np.where(x < ur1 + ut1, 1.0, 0.0)
    r = spheres[0].d_sample / 2 * np.sqrt(rng.random(n))
    phi = 2 * np.pi * rng.random(n)
    bottom = np.array([-s.planes[SAMPLE] for s in spheres])
    points = np.stack([r * np.cos(phi), r * np.sin(phi), bottom[side]], axis=1)
    normals = np.tile([0, 0, 1.0], (n, 1))
    detected = np.zeros((2, n))

    active = np.flatnonzero(weight)
    while len(active) > 0:
        crossed = []
        for i, sphere in enumerate(spheres):
            ids = active[side[active] == i]
            points[ids], normals[ids], port = land(sphere, points[ids], lambertian(normals[ids], rng))
            found = ids[port == DETECTOR]
            detected[i, found] += weight[found] * (1 - sphere.r_detector)
            weight[found] *= sphere.r_detector
            weight[ids[port == THIRD]] = 0
            weight[ids[port == -1]] *= sphere.r_wall
            at_sample = ids[port == SAMPLE]
            x = rng.random(len(at_sample))
            weight[at_sample[x >= uru + utu]] = 0
            crossed.append(at_sample[(x >= uru) & (x < uru + utu)])

        # light goes straight through the sample and leaves the same place on the other side
        for i, ids in enumerate(crossed):
            side[ids] = 1 - i
            points[ids, 2] = bottom[1 - i]
            normals[ids] = [0, 0, 1.0]

        low = active[(weight[active] > 0) & (weight[active] < 1e-3)]
        weight[low] *= np.where(rng.random(len(low)) < 0.1, 10, 0)
        active = active[weight[active] > 0]
    return detected
