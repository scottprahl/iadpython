# pylint: disable=protected-access
"""Tests that the structures in iadc match the installed libiad."""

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
