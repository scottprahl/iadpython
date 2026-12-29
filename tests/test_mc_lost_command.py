"""Test how `mc_lost` is started and how its results are used, without the program."""

import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
from iadpython import mc_lost

PORTS = {"d_port_r": 20, "d_port_t": 20}


@pytest.fixture(name="commands")
def fixture_commands(monkeypatch):
    """Replace `mc_lost` with one that prints 1 to 12, plus its seed, and return the commands."""
    seen = []

    def run(cmd, **_kwargs):
        seen.append(cmd)
        seed = int(cmd[cmd.index("-s") + 1])
        return SimpleNamespace(stdout=" ".join(str(i + 1 + 100 * seed) for i in range(12)))

    monkeypatch.setattr(subprocess, "run", run)
    return seen


def _option(cmd, name):
    return cmd[cmd.index(name) + 1]


def test_seed():
    """Skipping photons is the same as taking them one at a time."""
    seed = 12345
    for _ in range(5):
        seed = seed * 1812433253 % 2**32
    assert mc_lost.advance_photon_seed(12345, 5) == seed
    assert mc_lost.advance_photon_seed(12345, 0) == mc_lost.advance_photon_seed(12345, -1) == 12345


def test_equal_ports(commands):
    """One run is enough when the ports are the same size."""
    lost = mc_lost.run_mc_lost(0.9, 2, 0.5, n_sample=1.4, n_slide=1.5, t_slide=2, n_photons=1000, seed=0, **PORTS)
    assert lost == (9, 10, 11, 12)
    (cmd,) = commands
    values = [_option(cmd, name) for name in ("-a", "-b", "-g", "-n", "-N", "-P", "-T", "-p")]
    assert values == ["0.9", "2", "0.5", "1.4", "1.5", "20", "2", "500"]
    assert "-C" not in cmd and "-D" not in cmd


def test_different_ports(commands):
    """The beam uses one port and diffuse light the other, with different photons."""
    lost = mc_lost.run_mc_lost(0.9, 2, 0.5, d_port_r=20, d_port_t=10, n_photons=2, t_slide=2, seed=1)
    beam, diffuse = commands
    seed = mc_lost.advance_photon_seed(1, 1)
    assert lost == (109, 110, 11 + 100 * seed, 12 + 100 * seed)
    assert "-C" in beam and "-D" in diffuse
    assert (_option(beam, "-P"), _option(diffuse, "-P")) == ("20", "10")
    assert _option(beam, "-T") == "0"  # there is no slide


def test_dual_beam(commands):
    """Diffuse light does not matter when the sample and standard are both in the sphere."""
    assert mc_lost.run_mc_lost(0.9, 2, 0.5, method="comparison", seed=0, **PORTS) == (9, 10, 0, 0)
    assert len(commands) == 1 and "-C" in commands[0]


def test_spread(commands):
    """Different seeds show how accurate the answer is, unless the time is the seed."""
    means, errors = mc_lost.run_mc_lost_with_stderr(0.9, 2, 0.5, n_photons=1000, n_repeats=4, initial_seed=5, **PORTS)
    assert [int(_option(cmd, "-s")) for cmd in commands] == [5, 6, 7, 8]
    assert {_option(cmd, "-p") for cmd in commands} == {"125"}
    assert means == pytest.approx([659, 660, 661, 662])
    assert errors == pytest.approx([np.std([500, 600, 700, 800], ddof=1) / 2] * 4)
    commands.clear()
    mc_lost.run_mc_lost_with_stderr(0.9, 2, 0.5, n_repeats=2, initial_seed=0, **PORTS)
    assert [_option(cmd, "-s") for cmd in commands] == ["0", "0"]


def test_repository(monkeypatch):
    """The C version is next to this repository unless the user says otherwise."""
    monkeypatch.setenv("IAD_REPO", "somewhere")
    assert mc_lost.iad_repository().name == "somewhere"
    monkeypatch.delenv("IAD_REPO")
    assert mc_lost.iad_repository().name == "iad"


def _raise(error):
    def run(*_args, **_kwargs):
        raise error

    return run


@pytest.mark.parametrize("start", ["run_mc_lost", "iad_lost_light"])
def test_failures(start, monkeypatch):
    """The reason for a failure is part of the message."""

    def lost():
        if start == "run_mc_lost":
            return mc_lost.run_mc_lost(0.9, 2, 0.5, binary_path="my_program", **PORTS)
        return mc_lost.iad_lost_light(0.9, 2, 0.5, d_ports=(20, 20), binary_path="my_program")

    monkeypatch.setattr(subprocess, "run", _raise(FileNotFoundError()))
    with pytest.raises(FileNotFoundError, match="my_program"):
        lost()
    monkeypatch.setattr(subprocess, "run", _raise(subprocess.CalledProcessError(3, "x", stderr=" bad value ")))
    with pytest.raises(RuntimeError, match="(?s)status 3.*bad value"):
        lost()
    monkeypatch.setattr(subprocess, "run", lambda *_args, **_kwargs: SimpleNamespace(stdout="1 2 3"))
    with pytest.raises(RuntimeError, match="got 3|too old"):
        lost()


def test_options(monkeypatch):
    """Turning over the sample and two beams are options of `mc_lost`."""
    seen = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **_kw: seen.append(cmd) or SimpleNamespace(stdout="1 2 3 4 5"))
    for flip, comparison in ((False, False), (True, False), (False, True)):
        mc_lost.iad_lost_light(0.9, 2, 0.5, d_ports=(20, 20), flip_sample=flip, comparison=comparison)
        assert ("-f" in seen[-1], "-X" in seen[-1]) == (flip, comparison)
