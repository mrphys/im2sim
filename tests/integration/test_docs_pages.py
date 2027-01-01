"""The model that a tutorial builds works, and its notebook is complete."""

import json
import re
from pathlib import Path

import pytest
import torch

PAGES = Path(__file__).parents[2] / "tools" / "docs" / "tutorials"
NOTEBOOKS = sorted(PAGES.glob("*.ipynb"))


def code_cells(name):
    cells = json.loads((PAGES / f"{name}.ipynb").read_text())["cells"]
    return ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]


def test_the_custom_model_runs():
    cells = code_cells("custom_hybrid_model")
    imports = next(cell for cell in cells if "from im2sim.hybrid import sample_image" in cell)
    imports = "\n".join(re.findall(r"^(?:from|import) (?!synthetic).*$", imports, re.M))
    model = next(cell for cell in cells if "class LandmarkNet(" in cell)
    space = {"__name__": "custom_hybrid_model"}
    exec(imports + "\n" + model, space)

    network = space["LandmarkNet"]((48, 96))
    graph = network(torch.rand(2, 1, 48, 96))
    assert graph.coords.shape == (2 * 64, 2)
    graph.coords.sum().backward()
    assert all(p.grad is not None for p in network.parameters())


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda path: path.stem)
def test_a_notebook_was_run_without_errors(path):
    cells = [c for c in json.loads(path.read_text())["cells"] if c["cell_type"] == "code"]
    assert any(cell["outputs"] for cell in cells)
    assert not [o for cell in cells for o in cell["outputs"] if o["output_type"] == "error"]
