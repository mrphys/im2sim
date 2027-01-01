# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Commands

### Testing
- **Run all tests**: `pytest` or `pytest tests/`
- **Run unit tests only**: `pytest tests/unit/`
- **Run integration tests only**: `pytest tests/integration/`
- **Run specific test file**: `pytest tests/unit/layers/test_image_blocks.py`
- **Run single test**: `pytest tests/unit/layers/test_image_blocks.py::test_name`
- **Run with coverage**: `pytest --cov=im2sim tests/`
- **Run with verbose output**: `pytest -v tests/`

### Linting & Formatting
- **Check linting**: `ruff check im2sim/ tests/`
- **Fix linting and formatting issues**: `ruff check --fix im2sim/ tests/ && ruff format im2sim/ tests/`
- **Format only**: `ruff format im2sim/ tests/`

### Pre-commit
- **Run pre-commit on all files**: `pre-commit run --all-files`
- **Install pre-commit hooks**: `pre-commit install`

### Installation & Setup
- **Install in development mode**: `pip install -e ".[dev]"`
- **Install with mesh support**: `pip install -e ".[dev,mesh]"`
- **Install PyTorch Geometric addons** (after PyTorch/CUDA versions are installed): `im2sim-install-pyg-addons`

## Architecture Overview

### Core Components

Users import by the kind of model they build, and all losses from `im2sim.losses`. Image users should never meet graph concepts, and vice versa:

- `im2sim.cnn`: `UNet`, `HalfUNet`, `ReverseHalfUNet`, image layers
- `im2sim.gnn`: `SimpleGNN`, `VirtualNodeGNN`, `GraphPredictor`, graph layers
- `im2sim.hybrid`: `HybridModel`, published models (`Image2Flow`, `MeshDeformNet`, `HybridGNet`), `sample_image`, `TrilinearProjection`, rasterizers

These three only hold an `__init__.py` with imports, `__all__`, a `guide.rst` and diagrams. The code is in:

1. **Models** (`im2sim/models/`): `unet.py`, `halfunet.py`, `reverse_halfunet.py` (shared padding in `unet_base.py`), `simple_gnn.py`, `virtual_node_gnn.py`, `graph_predictor.py` (writes a prediction into the graph), `hybrid.py`, and the published models `image2flow.py`, `meshdeformnet.py` (both based on `HybridModel`) and `hybridgnet.py`
2. **Layers** (`im2sim/layers/`): `image_blocks.py`, `graph_blocks.py`, `custom_image_layers.py`, `custom_graph_layers.py`, `virtual_node_layers.py`, `projections.py` (image to graph), `rasterization.py` (graph to image)
3. **Losses** (`im2sim/losses/`): code and public imports. The docs have one page per type, from `LOSS_PAGES` in `tools/docs/create_documents.py` and `im2sim/losses/guides/`
4. **Configs** (`im2sim/configs/`): one config class per model or block (`published_hybrids.py` for the published models), attached to it as `Model.Config`

Importing a name from `models`, `layers` or `configs` directly (`from im2sim.models import UNet`) raises an error that names the new place.

**Data** (`im2sim/data/core.py`): `Operation`, `Transform`, `Pipeline`, `Dataset`, `DataLoader`

### Supporting Modules

- **Transforms** (`im2sim/transforms/`): Data transformations and augmentations. Scaling is in `ops.py` (operations) and `transforms.py` (the functions users call), and both parts of the random transforms are in `augmentations.py`. The docs have a page for each kind, from `TRANSFORM_PAGES` in `tools/docs/create_documents.py` and `im2sim/transforms/guides/`. `tools/docs/draw_augmentations.py` draws the figure of the augmentations, and `tools/docs/draw_guide_diagrams.py` all other pictures of the guides. Keep words out of them, except names from the code
- **Utils** (`im2sim/utils/`): Helper functions for layer creation, activation selection, etc.
- **Mesh Ops** (`im2sim/mesh_ops/`): Mesh processing operations (PyVista/VTK)
- **Plot** (`im2sim/plot/`): Visualization utilities
- **Lab** (`im2sim/lab/`): Experiments on what GNNs can do. Optional like Mesh Ops: needs the `lab` extra and is not imported by `import im2sim`

### Design Patterns

- **Early Errors**: `HybridModel` and `GraphPredictor` check channels and signatures when they are built, with messages that say what to change
- **Config-Driven Architecture**: Nearly all components accept configuration objects to ensure reproducibility and enable dynamic model composition
- **Modular Blocks**: Image and graph blocks are designed to be composable into larger models

## Code Conventions

- **Line length**: 100 characters (enforced by ruff)
- **Python version**: 3.10+
- **Import sorting**: Handled automatically by ruff
- **Quote style**: Double quotes
- **Formatting**: Automatic via ruff format

## Testing Strategy

- **Unit tests** (`tests/unit/`): Test individual layers, blocks, and utilities in isolation
- **Integration tests** (`tests/integration/`): Test full model pipelines and data flow
- **Key patterns**:
  - Use pytest parametrization for testing multiple configurations
  - Integration tests often test model instantiation and forward passes with synthetic data
  - Hypothesis library is available for property-based testing

## Key Dependencies

- **torch** (≥2.3): Core deep learning framework
- **torch_geometric**: Graph neural networks and PyTorch Geometric operations
- **numpy**: Numerical computing
- **pyvista** (optional, for mesh support): 3D data visualization and mesh operations
- **scikit-learn**: Additional ML utilities (preprocessing, etc.)

## Common Workflows

### Adding a new layer/block
1. Create module in `im2sim/layers/`
2. Add corresponding config in `im2sim/configs/`
3. Export both from `im2sim.cnn`, `im2sim.gnn` or `im2sim.hybrid`
4. Add unit test in `tests/unit/layers/`
5. Ensure it follows the expected forward signature for composition

### Adding a new model
1. Create model in `im2sim/models/`
2. Add config in `im2sim/configs/`, and attach it as `Config`
3. Export both, and for `HybridModel` add the model to `IMAGE_MODELS` or `GRAPH_MODELS` in `hybrid.py`
4. Add integration test in `tests/integration/models/`
5. Document expected input/output shapes

### Documentation versions
The website has one folder per release and `dev` for main, with a menu to choose. `tools/docs/docs_versions.py` explains how, and
`.github/workflows/docs.yml` runs it. Releases are added by `release.yml`. In tutorials, link to files and installs with `main`:
the build of a release replaces it with the tag.

### Adding a loss
1. Create it in `im2sim/losses/`, called as `loss(y_true, y_pred)`, and export it from `im2sim.losses`
2. Add it to `LOSS_PAGES` in `tools/docs/create_documents.py`, and to the guide of that page
3. Add a unit test in `tests/unit/losses/`

### Adding tests
1. Unit tests go in `tests/unit/` mirroring package structure
2. Integration tests go in `tests/integration/`
3. Run `pytest --cov=im2sim` to check coverage
4. Mark slow/GPU tests with `@pytest.mark.slow` or similar as appropriate
