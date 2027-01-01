"""Messages for optional parts and for names from 0.1.0."""

import os
import subprocess
import sys

import pytest

import im2sim.plot.data


def run(code):
    # MKL sets this in the running process, and it can stop a new one from importing numpy
    env = {k: v for k, v in os.environ.items() if k != "MKL_THREADING_LAYER"}
    return subprocess.run(
        [sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, env=env
    )


@pytest.mark.parametrize(
    "old, new", [("rasterise_mesh", "rasterize_mesh"), ("rasterise_nodes", "rasterize_nodes")]
)
def test_old_spelling_in_plot_names_the_new_one(old, new):
    with pytest.raises(ImportError, match=f"{old} is replaced by {new}"):
        getattr(im2sim.plot, old)


@pytest.mark.parametrize("name", ["lab", "mesh_ops"])
def test_optional_modules_say_how_to_import_them(name):
    result = run(f"import im2sim; im2sim.{name}")
    assert f"Import it with `import im2sim.{name}`" in result.stderr


@pytest.mark.parametrize("name", ["lab", "mesh_ops"])
def test_optional_modules_can_be_imported_in_both_ways(name):
    result = run(f"from im2sim import {name}; import im2sim.{name}; im2sim.{name}.__name__")
    assert result.returncode == 0, result.stderr


def test_unknown_names_are_still_attribute_errors():
    assert not hasattr(im2sim, "no_such_name")
    assert not hasattr(im2sim.plot, "no_such_name")


def test_missing_pyvista_gives_a_command_for_users(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyvista", None)
    with pytest.raises(ImportError, match=r'pip install "im2sim\[mesh\]"'):
        im2sim.plot.data._import_pyvista()
