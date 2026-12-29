# pylint: disable=protected-access
"""Tests that the structures and classes in iadc match the installed libiad."""

import ctypes
from types import SimpleNamespace

import numpy as np
import pytest

from iadpython import iadc


def test_measure_type_matches_c():
    """Defaults set by C are in the right fields, up to the end of the structure."""
    measure = iadc.MeasureType()
    ctypes.memset(ctypes.byref(measure), 0xFF, ctypes.sizeof(measure))
    iadc.libiad.Initialize_Measure(measure)
    assert measure.slab_index == 1
    assert (measure.baffle_r, measure.baffle_t) == (1, 1)
    assert measure.rstd_t == 1
    assert (measure.lost_r.direct, measure.lost_r.diffuse) == (0, 0)
    assert (measure.lost_t.direct, measure.lost_t.diffuse) == (0, 0)
    assert measure.utu_lost == 0
    assert (measure.d_sphere_r, measure.d_sphere_t) == (203.2, 203.2)
    for wall in (measure.wall_r, measure.wall_t):
        assert (wall.length, wall.reflectance) == (0, -99)
    assert [getattr(measure.effect, name) for name, _ in measure.effect._fields_] == [0] * 8


def test_a_library_that_does_not_match_is_refused(monkeypatch):
    """The sizes of the structures must be the same in C and Python."""
    iadc._check_structures(iadc.libiad, "libiad")

    # any library without the sizes, as in earlier versions of libiad
    with pytest.raises(ImportError, match="does not match"):
        iadc._check_structures(ctypes.CDLL(None), "old")

    monkeypatch.setattr(iadc, "InvertType", iadc.MeasureType)
    with pytest.raises(ImportError, match="does not match"):
        iadc._check_structures(iadc.libiad, "libiad")


def test_order_of_libraries(monkeypatch, tmp_path):
    """The repository is used before the installed package, and that before other copies."""
    package = SimpleNamespace(libiad=lambda: "packaged")
    monkeypatch.setattr(iadc, "compiled_package", lambda: package)
    monkeypatch.setattr(iadc.ctypes.util, "find_library", lambda name: "system")
    monkeypatch.delenv("IADPYTHON_LIBIAD", raising=False)
    monkeypatch.setenv("IAD_REPO", str(tmp_path))
    assert list(iadc._libiad_candidates()) == ["packaged", "system", "system"]

    (tmp_path / "libiad.so").touch()
    assert next(iadc._libiad_candidates()) == str(tmp_path.resolve() / "libiad.so")

    monkeypatch.setenv("IADPYTHON_LIBIAD", "chosen")
    assert next(iadc._libiad_candidates()) == "chosen"


def test_structures_fit():
    """C must not write past the end of either structure."""

    class Guarded(ctypes.Structure):
        """The structures followed by bytes that must not change."""

        _fields_ = (
            ("measure", iadc.MeasureType),
            ("guard1", ctypes.c_ubyte * 64),
            ("result", iadc.InvertType),
            ("guard2", ctypes.c_ubyte * 64),
        )

    both = Guarded()
    ctypes.memset(ctypes.byref(both), 0xA5, ctypes.sizeof(both))
    iadc.libiad.Initialize_Measure(both.measure)
    iadc.libiad.Initialize_Result(both.measure, both.result, 1)
    both.measure.m_r = 0.3
    iadc.libiad.Inverse_RT(both.measure, both.result)
    iadc.libiad.Get_Calc_State(both.measure, both.result)
    assert set(both.guard1) == {0xA5}
    assert set(both.guard2) == {0xA5}


@pytest.mark.parametrize("num_spheres", [0, 1, 2])
@pytest.mark.parametrize("direct_excluded", [0, 1])
@pytest.mark.parametrize("excluded", [0, 1])
def test_experiment_round_trip(num_spheres, excluded, direct_excluded):
    """Inverting calculated measurements returns the albedo and optical thickness."""
    exp = iadc.Experiment()
    exp.illumination.num_spheres = num_spheres
    exp.illumination.specular_reflection_excluded = excluded
    exp.illumination.direct_transmission_excluded = direct_excluded
    exp.sample.bot_slide_index = 1.4

    measure = exp._as_measure()
    result = iadc.InvertType()
    iadc.libiad.Initialize_Result(measure, result, 1)
    result.slab.a, result.slab.b, result.slab.g = 0.9, 2.0, 0.0
    m_r, m_t = ctypes.c_double(), ctypes.c_double()
    iadc.libiad.Calculate_MR_MT(measure, result, 0, 1, m_r, m_t)

    exp.measurement.reflectance = m_r.value
    exp.measurement.transmittance = m_t.value
    a, b, g = exp.invert()
    assert a == pytest.approx(0.9, abs=0.002)
    assert b == pytest.approx(2.0, abs=0.02)
    assert g == 0


def test_experiment_with_lost_light():
    """Light lost through the ports means that the sample absorbs less."""
    exp = iadc.Experiment()
    exp.illumination.num_spheres = 1
    exp.sample.sample_thickness = 5
    exp.measurement.reflectance = 0.3
    exp.measurement.transmittance = 0.2
    a0, _, _ = exp.invert()
    exp.analysis.monte_carlo_runs = 3
    a1, _, _ = exp.invert()
    assert a0 < a1 < 1


def test_experiment_errors():
    """Impossible or unsupported experiments raise an exception."""
    exp = iadc.Experiment()
    exp.measurement.reflectance = 0.9
    exp.measurement.transmittance = 0.9
    with pytest.raises(RuntimeError, match="could not match"):
        exp.invert()
    # nothing that transmits 60% can reflect only 3%
    exp.sample.sample_index = 1.4
    exp.sample.top_slide_index = exp.sample.bot_slide_index = 1
    exp.measurement.reflectance = 0.03
    exp.measurement.transmittance = 0.6
    with pytest.raises(RuntimeError, match="error 40"):
        exp.invert()
    exp.illumination.diffuse_illumination = 1
    with pytest.raises(NotImplementedError):
        exp.invert()


def test_arrays():
    """Scalars and arrays can be mixed, but arrays must have the same length."""
    ur1, ut1, _, _ = np.array(iadc.rt(1.4, 1.5, [0.5, 0.9], 1.0, 0.0))
    assert (ur1[1], ut1[1]) == iadc.rt(1.4, 1.5, 0.9, 1.0, 0.0)[:2]
    a, b, _, error = np.array(iadc.rt_inverse(1.4, 1.5, ur1, ut1, 0))
    assert a == pytest.approx([0.5, 0.9], abs=0.002)
    assert b == pytest.approx([1.0, 1.0], abs=0.01)
    assert list(error) == [0, 0]
    assert iadc.rt_inverse(1.4, 1.5, ur1[0], ut1[:1], 0)[0] == a[:1]
    with pytest.raises(RuntimeError, match="same length"):
        iadc.rt(1.4, 1.5, [0.5, 0.9], [1, 2, 3], 0)


def test_impossible_measurements():
    """The closest sample is not an answer."""
    assert iadc.rt_inverse(1.4, 1.0, 0.03, 0.6, 0)[3] == 40
    assert iadc.rt_inverse(1.4, 1.0, 0.3, 0.2, 0)[3] == 0
