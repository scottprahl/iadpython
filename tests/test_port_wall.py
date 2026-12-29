"""Tests for the walls of the sample ports, which do not need the `mc_lost` program."""

# pylint: disable=protected-access

import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
import iadpython
from iadpython import iadcommand
from iadpython.mc_lost import WallEffect, iad_lost_light, iad_wall_effect

EFFECT = WallEffect(0.95, 0.93, 0.13, 0.12, 0.24, 0.23, 0.75)


def _experiment(**kwargs):
    """Return an experiment with spheres that have different walls."""
    exp = iadpython.Experiment(r=0.4, t=0.3, sample=iadpython.Sample(a=0.9, b=2, g=0, d=2, n=1.4, quad_pts=8))
    exp.num_spheres = 1
    exp.d_beam = 3
    exp.r_sphere = iadpython.Sphere(100, 20, d_third=10, r_wall=0.97, r_std=0.98)
    exp.t_sphere = iadpython.Sphere(100, 20, r_wall=0.95, refl=False)
    exp.mc_lost_path = "mc_lost"
    for name, value in kwargs.items():
        setattr(exp, name, value)
    return exp


@pytest.fixture(name="commands")
def fixture_commands(monkeypatch):
    """Replace `mc_lost` and return a list of the commands that would have run."""
    seen = []

    def run(cmd, **_kwargs):
        seen.append(dict(zip(cmd[1:], cmd[2:])))
        numbers = EFFECT if "-c" in cmd else (0.03, 0.02, -0.05, 0.1, -0.04)
        return SimpleNamespace(stdout=" ".join(str(x) for x in numbers))

    monkeypatch.setattr(subprocess, "run", run)
    iad_wall_effect.cache_clear()
    yield seen
    iad_wall_effect.cache_clear()


@pytest.mark.parametrize("baffle", [False, True])
@pytest.mark.parametrize("f_wall", [0, 0.2])
def test_calibration_measurements(baffle, f_wall):
    """Standards and empty ports measured as samples have the right values."""
    r_sphere = iadpython.Sphere(100, 20, d_third=10, d_detector=5, r_detector=0.1, r_wall=0.97, r_std=0.98)
    t_sphere = iadpython.Sphere(150, 20, d_third=0, d_detector=5, r_detector=0.1, r_wall=0.95, refl=False)
    r_sphere.baffle = t_sphere.baffle = baffle
    e = EFFECT
    assert r_sphere.MR(e.standard_direct, e.standard_diffuse, f_w=f_wall, wall_effect=e) == pytest.approx(0.98)
    assert r_sphere.MR(0, e.empty_r, f_w=f_wall, wall_effect=e) == pytest.approx(0)
    assert t_sphere.MT(1, e.empty_t, T_u=1, wall_effect=e) == pytest.approx(1)

    double = iadpython.DoubleSphere(r_sphere, t_sphere)
    double.f_r = f_wall
    m_r, _ = double.measured_rt(e.standard_direct, e.standard_diffuse, 0, 0, uru_t=e.empty_t, wall_effect=e)
    assert m_r == pytest.approx(0.98)
    _, m_t = double.measured_rt(0, e.joined_r, 1, e.joined_through, uru_t=e.joined_t, T_u=1, wall_effect=e)
    assert m_t == pytest.approx(1)


@pytest.mark.parametrize("spheres", [1, 2])
def test_no_effect(spheres):
    """The effect of a wall without any length changes nothing."""
    exp = _experiment(num_spheres=spheres)
    expected = exp.measured_rt()
    exp.wall_effect = WallEffect(0.98, 0.98)
    assert exp.measured_rt() == pytest.approx(expected, rel=1e-12)
    exp.wall_effect = EFFECT
    assert exp.measured_rt() != pytest.approx(expected, rel=1e-3)


def test_dual_beam():
    """The beam loses some of the light from the standard too, but M_T needs no standard."""
    exp = _experiment(method="comparison")
    m_r, m_t = exp.measured_rt()
    exp.wall_effect = EFFECT
    assert exp.measured_rt() == pytest.approx((m_r * 0.98 / 0.95, m_t))


def test_everything_is_passed_to_mc_lost(commands):
    """Each wall is like the inside of its own sphere unless its reflectance is given."""
    exp = _experiment(wall_length_r=2.0, wall_length_t=3.0)
    exp._update_lost_light(0.9, 2, 0)
    calibration, losses = commands
    for cmd in commands:
        assert [float(cmd[flag]) for flag in ("-y", "-Y", "-K", "-W", "-S")] == [2, 3, 0.97, 0.95, 1]
    assert float(calibration["-R"]) == 0.98
    assert "-L" in losses and "-L" not in calibration
    assert exp.wall_effect == EFFECT

    # walls can make a loss negative, and the calibration is only done once
    assert exp._get_losses() == pytest.approx((0.03, 0.02, -0.05, 0.1, -0.04))
    exp._update_lost_light(0.8, 2, 0)
    assert ["-c" in cmd for cmd in commands] == [True, False, False]

    exp.wall_reflectance = 0.5
    exp._update_lost_light(0.8, 2, 0)
    assert (commands[-1]["-K"], commands[-1]["-W"]) == ("0.5", "0.5")


def test_no_walls(commands):
    """Nothing about walls is passed without them, and losses are not negative."""
    exp = _experiment(wall_effect=EFFECT)
    exp._update_lost_light(0.9, 2, 0)
    (cmd,) = commands
    assert not {"-y", "-Y", "-K", "-W", "-S", "-c"} & set(cmd)
    assert exp.wall_effect is None
    assert min(exp._get_losses()) == 0


def test_largest_m_r(commands, monkeypatch):
    """A white wall raises the largest possible M_R, and a dark one does not lower it."""
    exp = _experiment(wall_effect=EFFECT)
    exp.r_sphere.r_std = 0.8
    flat = exp.largest_m_r()
    assert flat > 1 and not commands

    def largest(white, standard):
        effects = {1.0: WallEffect(*white), 0.8: WallEffect(*standard)}
        monkeypatch.setattr(exp, "_wall_effect_for", effects.get)
        return exp.largest_m_r()

    exp.wall_length_r = 2
    exp.ur1_lost = 0.1
    before = exp._get_losses()
    assert largest((1, 1), (0.8, 0.8)) == pytest.approx(flat)
    assert largest((0.99, 0.99), (0.77, 0.77)) > flat + 0.01
    assert largest((0.5, 0.5), (0.45, 0.45)) == flat
    assert exp._get_losses() == before and exp.wall_effect == EFFECT


def test_largest_m_r_without_mc_lost(monkeypatch):
    """The limit without a wall is used when `mc_lost` is missing."""
    exp = _experiment()
    flat = exp.largest_m_r()
    exp.wall_length_r = 2
    exp.mc_lost_path = None
    assert exp.largest_m_r() == flat

    def missing(*_args, **_kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(exp, "_wall_effect_for", missing)
    exp.mc_lost_path = "nothing"
    assert exp.largest_m_r() == flat


def test_old_program(monkeypatch):
    """Say so when `mc_lost` prints the wrong number of values."""
    monkeypatch.setattr(subprocess, "run", lambda *_args, **_kwargs: SimpleNamespace(stdout="1 2 3"))
    with pytest.raises(RuntimeError, match="too old"):
        iad_lost_light(0.5, 1, 0, d_ports=(10, 10))


@pytest.mark.parametrize(
    "angle, spheres, walls, hits",
    [
        (0, 1, (50, 50), False),
        (45, 1, (8, 0), False),
        (45, 1, (9, 0), True),
        (45, 0, (9, 9), False),
        (45, 1, (0, 7), False),  # light moves 1.2 mm sideways in the sample
        (45, 1, (0, 8), True),
        (90, 1, (1, 0), True),
    ],
)
def test_tilted_beam(angle, spheres, walls, hits):
    """A beam that hits a wall is refused."""
    exp = _experiment(num_spheres=spheres, wall_length_r=walls[0], wall_length_t=walls[1])
    exp.sample.nu_0 = np.cos(np.radians(angle))
    assert bool(exp.beam_hits_port_wall()) == hits
    if angle < 90 and spheres:
        assert (iadcommand._input_error(exp) == iadcommand.InputError.BAD_PORTS) == hits


def test_columns(tmp_path):
    """The columns y, Y, and K describe the walls for each row."""
    header = "IAD1 1.4 1 2 0 3 0.98 1  100 20 13 2 0.95  100 20 13 2 0.95\n"
    path = tmp_path / "data.rxt"
    path.write_text(header + "r t y Y K\n0.3 0.2 1 2 0.9\n0.3 0.2 3 4 0.8\n", encoding="utf-8")
    exp = iadpython.read_rxt(path)
    for point in (exp.point_at(1), iadcommand._point_experiment(exp, 1)):
        assert (point.wall_length_r, point.wall_length_t, point.wall_reflectance) == (3, 4, 0.8)

    for letter, value in (("y", -1), ("Y", -1), ("K", 1.1)):
        with pytest.raises(ValueError, match=f"column '{letter}'"):
            iadpython.rxt.fill_in_data_variable(exp, np.array([[0.4, value]]), "r" + letter)


@pytest.mark.parametrize("option", ["-y=-1", "-Y=-1", "-y=nan", "-K=1.1"])
def test_bad_options(option):
    """Impossible walls are refused."""
    with pytest.raises(SystemExit):
        iadcommand.build_parser().parse_args([option])


@pytest.mark.parametrize("change, reason", [({"num_spheres": 0}, "no spheres"), ({"max_mc_iterations": 0}, "-M 0")])
def test_warning_when_ignored(change, reason, capsys):
    """Walls are part of the lost light, so say when they are ignored."""
    assert not iadcommand._warn_port_wall(_experiment(wall_length_r=2))
    assert not iadcommand._warn_port_wall(_experiment(**change))
    assert capsys.readouterr().err == ""
    assert iadcommand._warn_port_wall(_experiment(wall_length_r=2, **change))
    assert reason in capsys.readouterr().err
