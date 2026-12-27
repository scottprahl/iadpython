"""Tests for finding the mc_lost program."""

import sys
from types import SimpleNamespace

from iadpython import mc_lost


def test_order_of_mc_lost(monkeypatch, tmp_path):
    """The repository is used before the installed package, and that before the PATH."""
    monkeypatch.setenv("IAD_REPO", str(tmp_path))
    monkeypatch.setattr(mc_lost.shutil, "which", lambda name: "on the path")

    monkeypatch.setitem(sys.modules, "iadpython_clib", None)  # not installed
    assert mc_lost.compiled_package() is None
    assert mc_lost.find_mc_lost() == "on the path"

    monkeypatch.setitem(sys.modules, "iadpython_clib", SimpleNamespace(mc_lost=lambda: "packaged"))
    assert mc_lost.find_mc_lost() == "packaged"

    monkeypatch.setitem(sys.modules, "iadpython_clib", SimpleNamespace(mc_lost=lambda: None))
    assert mc_lost.find_mc_lost() == "on the path"

    program = tmp_path / "mc_lost"
    program.touch()
    program.chmod(0o755)
    assert mc_lost.find_mc_lost() == str(program.resolve())
