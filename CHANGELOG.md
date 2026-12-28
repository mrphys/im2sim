# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

Some of these changes give different results from 0.1.0. They are marked **results change**.
See [MIGRATION.md](MIGRATION.md) for how to update your code.

### Changed

- **Results change:** graph decoders with `pred_feature_key="coords"` now scale the coordinates by
  default (`coord_scale="auto"`): they are divided by the largest absolute coordinate of each graph
  before they enter the network, and the output is scaled back. Models trained with 0.1.0 still load,
  but need `coord_scale=None` in their config to give the same predictions.
- **Breaking:** rasterizers return only their own channels, and `Im2SimBase` appends them to the image
  before every encoding, including the first. Pass only the image channels when calling the model,
  without reserving one for the rasterizer.
- **Results change:** rasterizers centre voxel `i` at `i * voxel_size`, as `TrilinearProjection` does.
- **Breaking:** `InversionLoss(cell_key, template, min_fraction)` compares each element with the same
  element of a template mesh. It replaces the absolute threshold `min_vol`, which depended on the units.
- **Results change:** `EdgeLengthDeviationLoss`, `AspectRatioLoss` and `FaceNormalLoss` are computed per
  graph and then averaged, so they no longer depend on which graphs share a batch.
- **Breaking:** `im2sim.lab` is optional, like `im2sim.mesh_ops`. It is no longer loaded by
  `import im2sim`, so import it explicitly with `import im2sim.lab`. Its dependencies are installed
  with `pip install "im2sim[lab]"`.
- `PowerScaling` preserves the sign by default (`preserve_sign=True`).
- `DiceLoss`, `IoULoss`, `TverskyLoss` and `FocalTverskyLoss` raise an error if `y_true` requires a gradient, which means that the
  arguments were swapped.
- Saving a pipeline that has not been fitted raises an error.
- `ImageConvBlock` warns about a ReLU directly before a sigmoid or softmax output.

### Added

- `TrilinearProjection(image_shape, voxel_size)`, which samples pooled feature maps at the right place
  and scales each axis separately.
- `zero_init` in the graph decoder configs, so that training starts exactly at the input graph.
- `im2sim.__version__`.
- Four tutorials on synthetic vessels: image to mask, image to mesh, mesh to FEM and mesh to CFD.
- `CHANGELOG.md` and `CITATION.cff`.
- New logo in the documentation.

### Deprecated

- `TrilinearProjection(image_dim=...)`. Use `image_shape` instead. On full resolution feature maps the
  results are the same. On pooled feature maps `image_dim` samples the wrong place, so models trained
  that way need retraining after the switch.

### Fixed

- Transforms keep gradients in `forward` and `inverse`, so losses can be computed in physical units.
- Fitting a pipeline again no longer keeps statistics from the previous data.
- `im2sim.lab` builds its graphs without the compiled PyTorch Geometric extensions.
- `TrilinearProjection` and the graph decoders work with mixed precision.
- `cluster_pool` no longer hangs on a GPU with `pyg-lib` when the graph contains self-loops.

### Removed

- The HVSMR segmentation tutorial.
- The unfinished modules `im2sim.data.pca` and `im2sim.data.scaling`, and the commented-out
  `im2sim.models.image_to_graph`. Use `FitPCA`, `FitZScore` and `FitNorm` from `im2sim.transforms`.
- The built documentation in `tools/docs/_build`, which is no longer tracked.

## [0.1.0] - 2026-11-04

First release on PyPI.

[Unreleased]: https://github.com/mrphys/im2sim/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/mrphys/im2sim/releases/tag/v0.1.0
