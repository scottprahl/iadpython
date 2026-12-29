# pylint: disable=protected-access
"""Compare port walls in Python with those in libiad."""

import pytest
import iadpython
from iadpython import iadc


def _experiment(spheres, method="substitution", baffle=True, f_r=0.0):
    """Return an experiment with walls in both ports, and its lost light."""
    sample = iadpython.Sample(a=0.95, b=4, g=0.5, d=2, n=1.4, n_above=1.5, quad_pts=16)
    sample.d_above = 1
    exp = iadpython.Experiment(sample=sample, num_spheres=spheres)
    exp.method = method
    exp.d_beam = 3
    exp.f_r = f_r
    exp.fraction_of_rc_in_mr = 0
    exp.r_sphere = iadpython.Sphere(100, 15, d_third=10, d_detector=5, r_detector=0.1, r_wall=0.97, r_std=0.95)
    exp.t_sphere = iadpython.Sphere(150, 15, d_detector=5, r_wall=0.94, refl=False)
    exp.r_sphere.baffle = exp.t_sphere.baffle = baffle
    exp.wall_length_r = 2.0
    exp.wall_length_t = 4.0
    exp.mc_lost_path = iadpython.mc_lost.find_mc_lost()
    exp._find_wall_effect()
    exp._set_losses(exp._lost_light(0.95, 4, 0.5, 100_000))
    return exp


@pytest.mark.parametrize("reflectance", [None, 0.3])
@pytest.mark.parametrize("spheres", [1, 2])
def test_wall_effect(spheres, reflectance):
    """The library finds the same calibration values as `mc_lost`."""
    exp = _experiment(spheres)
    exp.wall_reflectance = reflectance
    exp._find_wall_effect()
    expected = exp.wall_effect
    exp.wall_effect = None
    measure = iadc._measure_from_experiment(exp)
    assert not measure.effect.known
    iadc.libiad.MC_Wall_Effect(measure)
    assert measure.effect.known
    for name, value in expected._asdict().items():
        assert getattr(measure.effect, name) == pytest.approx(value, abs=1e-6), name


@pytest.mark.parametrize(
    "options",
    [
        {"spheres": 1},
        {"spheres": 1, "baffle": False},
        {"spheres": 1, "f_r": 0.2},
        {"spheres": 1, "method": "comparison"},
        {"spheres": 2},
        {"spheres": 2, "baffle": False},
        {"spheres": 2, "f_r": 0.2},
    ],
    ids=str,
)
def test_same_measurements(options):
    """Both programs calculate the same M_R and M_T from the same lost light."""
    exp = _experiment(**options)
    with_walls = exp.measured_rt()
    assert iadc._c_calculate_measured_rt(exp, include_mc=True) == pytest.approx(with_walls, abs=2e-5)

    # the test means nothing if the walls do not matter
    exp.wall_effect = None
    assert exp.measured_rt() != pytest.approx(with_walls, abs=5e-4)


@pytest.mark.parametrize("spheres", [1, 2])
def test_each_side_has_its_own_diffuse_loss(spheres):
    """The library uses the diffuse light lost by the transmission sphere."""
    exp = _experiment(spheres)
    _, before = iadc._c_calculate_measured_rt(exp, include_mc=True)
    exp.uru_t_lost += 0.1
    _, after = iadc._c_calculate_measured_rt(exp, include_mc=True)
    assert after == pytest.approx(exp.measured_rt()[1], abs=2e-5)
    assert abs(after - before) > 1e-4


def _c_experiment():
    """Return an `iadc` experiment with one sphere at a time."""
    exp = iadc.Experiment()
    exp.illumination.num_spheres = 1
    exp.sample.sample_thickness = 2
    exp.measurement.reflectance = 0.3
    exp.measurement.transmittance = 0.3
    exp.analysis.monte_carlo_runs = 4
    for sphere in (exp.r_sphere, exp.t_sphere):
        sphere.d_sample = 12.7
    return exp


def test_invert():
    """`iadc.Experiment` finds the same properties as `iadpython.Experiment`."""
    found = []
    for length in (0, 3):
        exp = _c_experiment()
        exp.analysis.num_photons = 400_000
        exp.r_sphere.port_wall_length = exp.t_sphere.port_wall_length = length
        found.append(exp.invert())
    assert "port wall length       = 3.0 mm" in str(exp)
    assert "port wall reflectivity = 0.980" in str(exp)
    assert found[1][0] > found[0][0] + 0.001  # more light is lost

    sample = iadpython.Sample(a=None, b=None, g=None, d=2, n=1.4, n_above=1.5, n_below=1.5, quad_pts=8)
    sample.d_above = sample.d_below = 1
    same = iadpython.Experiment(r=0.3, t=0.3, sample=sample, num_spheres=1)
    same.method = "substitution"
    same.d_beam = 5
    detector = {"d_detector": 12.7, "r_detector": 0.05}
    same.r_sphere = iadpython.Sphere(203.2, 12.7, d_third=25.4, r_wall=0.98, r_std=0.98, **detector)
    same.t_sphere = iadpython.Sphere(203.2, 12.7, d_third=25.4, r_wall=0.98, r_std=1, refl=False, **detector)
    same.r_sphere.baffle = same.t_sphere.baffle = True
    same.wall_length_r = same.wall_length_t = 3
    same.mc_lost_path = iadpython.mc_lost.find_mc_lost()
    a, b, _ = same.invert_rt()
    assert found[1][:2] == [pytest.approx(a, abs=0.002), pytest.approx(b, rel=0.01)]


def test_walls_without_lost_light():
    """Say so when the walls are ignored."""
    exp = _c_experiment()
    exp.analysis.monte_carlo_runs = 0
    expected = exp.invert()
    exp.r_sphere.port_wall_length = 3
    with pytest.warns(UserWarning, match="port walls are ignored"):
        # the last digits depend on the earlier inversions
        assert exp.invert() == pytest.approx(expected, abs=1e-6)


def test_tilted_beam():
    """The library refuses a beam that hits the wall of a port."""
    exp = _c_experiment()
    exp.r_sphere.port_wall_length = 10
    measure = exp._as_measure()
    result = iadc.InvertType()
    for cos_angle, error in ((1.0, 0), (0.5, 50)):
        measure.slab_cos_angle = cos_angle
        iadc.libiad.Initialize_Result(measure, result, 1)
        result.method.quad_pts = 12
        iadc.libiad.Inverse_RT(measure, result)
        assert result.error == error
