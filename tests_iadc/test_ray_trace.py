"""Compare M_R and M_T with a ray tracer that knows nothing about lost light.

The values come from `iad/tests/ray_trace/ray_trace.c`, which follows light through the
sample and around the inside of the spheres.  They are good to about 0.1%.
"""

# pylint: disable=protected-access

import pytest
import iadpython

# spheres, slides, b_slide, (a, b, g, thickness), (d_sphere, d_sample, d_entrance), M_R, M_T
TRACED = [
    (1, "0", 0, (0.95, 5, 0.8, 2), (50, 13, 6), 0.09107, 0.38308),
    (1, "0", 0, (0.99, 3, 0, 2), (50, 13, 6), 0.37658, 0.45902),
    (1, "0", 0, (0.999, 10, 0.8, 4), (60, 20, 8), 0.27147, 0.55426),
    (1, "2", 0.1, (0.97, 4, 0.8, 2), (60, 16, 7), 0.05617, 0.36503),
    (1, "2", 0, (0.97, 4, 0.8, 2), (60, 16, 7), 0.07742, 0.46503),
    (1, "b", 0, (0.97, 4, 0.8, 2), (60, 16, 7), 0.09270, 0.49704),
    (1, "t", 0, (0.97, 4, 0.8, 2), (60, 16, 7), 0.09836, 0.49973),
    (2, "0", 0, (0.95, 5, 0.8, 2), (50, 13, 6), 0.11455, 0.34920),
    (2, "0", 0, (0.99, 3, 0, 2), (50, 13, 6), 0.41474, 0.46388),
    (2, "0", 0, (0.999, 10, 0.8, 4), (60, 20, 8), 0.33258, 0.51137),
    (2, "2", 0.1, (0.97, 4, 0.8, 2), (60, 16, 7), 0.07518, 0.32476),
    (2, "2", 0, (0.97, 4, 0.8, 2), (60, 16, 7), 0.10903, 0.41844),
    (2, "b", 0, (0.97, 4, 0.8, 2), (60, 16, 7), 0.13153, 0.45127),
    (2, "t", 0, (0.97, 4, 0.8, 2), (60, 16, 7), 0.13771, 0.45607),
]


# spheres, (a, b, g, thickness), (d_sphere, d_sample, d_entrance), (length_r, length_t), r_port_wall, M_R, M_T
TRACED_WALLS = [
    (1, (0.6, 5, 0, 2), (50, 13, 6), (5, 5), 0.97, 0.04806, 0.01237),
    (1, (0.95, 5, 0.8, 2), (50, 13, 6), (2, 4), 0.97, 0.08825, 0.32958),
    (1, (0.99, 3, 0, 2), (50, 13, 6), (2, 2), 0, 0.41109, 0.37193),
    (1, (0.99, 3, 0, 2), (50, 13, 6), (2, 2), 0.97, 0.37225, 0.42836),
    (1, (0.99, 3, 0, 2), (50, 13, 6), (5, 5), 0.97, 0.34933, 0.37401),
    (1, (0.999, 10, 0.8, 4), (60, 20, 8), (5, 2), 0.9, 0.26865, 0.52002),
    (2, (0.6, 5, 0, 2), (50, 13, 6), (5, 5), 0.97, 0.04807, 0.01125),
    (2, (0.95, 5, 0.8, 2), (50, 13, 6), (2, 4), 0.97, 0.11222, 0.30967),
    (2, (0.99, 3, 0, 2), (50, 13, 6), (2, 2), 0, 0.43339, 0.38701),
    (2, (0.99, 3, 0, 2), (50, 13, 6), (2, 2), 0.97, 0.41114, 0.43635),
    (2, (0.99, 3, 0, 2), (50, 13, 6), (5, 5), 0.97, 0.39285, 0.40067),
    (2, (0.999, 10, 0.8, 4), (60, 20, 8), (5, 2), 0.9, 0.32546, 0.49028),
]


def _experiment(sample, spheres, sphere):
    """Return an experiment like the one that was traced."""
    exp = iadpython.Experiment(sample=sample)
    exp.num_spheres = spheres
    exp.d_beam = 5
    exp.fraction_of_rc_in_mr = 0
    d_sphere, d_sample, d_entrance = sphere
    exp.r_sphere = iadpython.Sphere(d_sphere, d_sample, d_third=d_entrance, r_wall=0.97, r_std=0.99)
    exp.t_sphere = iadpython.Sphere(d_sphere, d_sample, r_wall=0.97, r_std=0.99, refl=False)
    exp.r_sphere.baffle = exp.t_sphere.baffle = False
    exp.mc_lost_path = iadpython.mc_lost.find_mc_lost()
    return exp


def _add_lost_light(exp):
    """Find the lost light and the effect of the port walls."""
    s = exp.sample
    exp._find_wall_effect()
    exp._set_losses(exp._lost_light(s.a, s.b, s.g, 1_000_000))


@pytest.mark.parametrize("spheres,slides,b_slide,sample,sphere,m_r,m_t", TRACED)
def test_ray_trace(spheres, slides, b_slide, sample, sphere, m_r, m_t):
    """The sphere equations with lost light give the traced values."""
    a, b, g, d = sample
    s = iadpython.Sample(a=a, b=b, g=g, d=d, n=1.4, quad_pts=16)
    if slides in "2t":
        s.n_above, s.d_above, s.b_above = 1.5, 2, b_slide
    if slides in "2b":
        s.n_below, s.d_below, s.b_below = 1.5, 2, b_slide

    exp = _experiment(s, spheres, sphere)
    _add_lost_light(exp)
    assert exp.measured_rt() == pytest.approx((m_r, m_t), rel=0.01)


@pytest.mark.parametrize("spheres,sample,sphere,lengths,white,m_r,m_t", TRACED_WALLS)
def test_ray_trace_port_walls(spheres, sample, sphere, lengths, white, m_r, m_t):
    """The same when the sample ports have walls."""
    a, b, g, d = sample
    exp = _experiment(iadpython.Sample(a=a, b=b, g=g, d=d, n=1.4, quad_pts=16), spheres, sphere)
    exp.wall_length_r, exp.wall_length_t = lengths
    exp.wall_reflectance = white
    _add_lost_light(exp)
    assert exp.measured_rt() == pytest.approx((m_r, m_t), rel=0.01)
