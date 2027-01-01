# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.2.0] - 2027-01-01

Some of these changes give different results from 0.1.0. They are marked **results change**.
See [MIGRATION.md](MIGRATION.md) for how to update your code.

### Changed

- **Breaking:** models, configs and layers are imported from `im2sim.cnn`, `im2sim.gnn` or `im2sim.hybrid`. Old imports raise
  an error that names the new place. Losses are still imported from `im2sim.losses`.
- **Breaking:** `HybridModel` replaces `Im2SimBase` and `Im2SimGen2`. It joins any image model with any graph model, given as
  configs or PyTorch modules, and works out the channels between them. Models trained with 0.1.0 need retraining.
- **Breaking:** `SimpleGNN` and `GraphPredictor` replace `SimpleGraphDecoder` and `StructVNDecoder`. What is predicted is set by
  `predict` and `mode` instead of `pred_feature_key` and `protocol`.
- **Breaking:** `VirtualNodeGNN` is the new name of `StructVN`, and `StructureVirtualNode` of the layer `StructVirtualNode`.
  The structures are set in the config, `structure_attrs`. Weights and configs saved with 0.1.0 still load.
- **Results change:** the network no longer gets the values that a graph already holds in the attribute it should
  predict, which in training could be the target.
- **Results change:** U-Nets return the size of the input for every image size. They pad inside and crop the output.
- **Results change:** models that predict coordinates scale them by default (`coord_scale="auto"`).
- **Results change:** `GraphConvBlock` applies its activation after every layer, including the last, as
  `ImageConvBlock` does. Models trained with 0.1.0 that use it give different predictions and need
  retraining.
- **Results change:** `GraphConvBlockConfig` defaults to `residual_type="add"`.
- **Results change:** `ChamferLoss` and `KnnFeatureLoss` are computed per graph and then averaged.
- **Results change:** `out_activation` always reaches the output block of the U-Nets.
- **Breaking:** many arguments have new names, so that the same thing has the same name everywhere. See the table
  in [MIGRATION.md](MIGRATION.md). Files saved with 0.1.0 still load.
- **Breaking:** `SSIMLoss` takes `(y_true, y_pred)`, like the other losses.
- **Breaking:** `Pipeline` raises an error when a sample lacks the keys of a transform, unless `allow_missing=True`.
- **Breaking:** `TrilinearProjection(image_shape, voxel_size)` replaces `image_dim`.
- `mod()` returns an independent copy, and changes to `block_cfg`, `out_activation` and the number of levels
  reach every block.
- Mistyped layer, activation and option names raise a `ValueError` that suggests the right name.
- **Breaking:** rasterizers return only their own channels, and the model appends them to the image
  before every encoding, including the first. Pass only the image channels when calling the model,
  without reserving one for the rasterizer.
- **Results change:** the rasterizers and `mesh_ops.rasterize` centre voxel `i` at `i * voxel_size`, as
  `TrilinearProjection` does.
- **Breaking:** `InversionLoss(cell_attr, template, min_fraction)` compares each element with the same
  element of a template mesh. It replaces the absolute threshold `min_vol`, which depended on the units. The predicted
  graphs no longer need the list of elements.
- **Breaking:** `CapAlignmentLoss` is the new name of `FaceNormalLoss`, because it is meant for flat faces such as an inlet.
- **Results change:** `EdgeLengthDeviationLoss`, `AspectRatioLoss` and `CapAlignmentLoss` are computed per
  graph and then averaged, so they no longer depend on which graphs share a batch.
- **Breaking:** `im2sim.lab` is optional, like `im2sim.mesh_ops`. It is no longer loaded by
  `import im2sim`, so import it explicitly with `import im2sim.lab`. Its dependencies are installed
  with `pip install "im2sim[lab]"`.
- `PowerScaling` preserves the sign by default (`preserve_sign=True`).
- `DiceLoss`, `IoULoss`, `TverskyLoss` and `FocalTverskyLoss` raise an error if `y_true` requires a gradient, which means that the
  arguments were swapped.
- Saving a pipeline that has not been fitted raises an error.
- `ImageConvBlock` and `GraphConvBlock` warn about a ReLU directly before a sigmoid or softmax output.

### Added

- The documentation website keeps one copy for each release and one for the main branch, with a menu to choose the version.
- `inplace=False` for config presets, to get a changed copy.
- Configs come with the models: `UNet.Config`, `UNet.BlockConfig`, `UNet.LayerConfig`. The config is optional.
- `return_levels=True` for the U-Nets, to get the features of every level.
- `image_levels` in `HybridModel`, to use several levels at once or from coarse to fine.
- `sample_image`, to read image features at the nodes in your own model.
- `UNet` deep supervision at the lowest level, and `in_channels`, `out_channels` and `rank` on every image model.
- `voxel_size` can be one number or one per axis.
- `TrilinearProjection(image_shape, voxel_size)`, which samples pooled feature maps at the right place
  and scales each axis separately.
- `zero_init` in `HybridModel` and `GraphPredictor`, so that training starts exactly at the input graph. It is on by default with
  `mode="add"`.
- Three published hybrid models: `Image2Flow`, `MeshDeformNet` and `HybridGNet`. The default settings are those of the papers.
- A page in the documentation that builds a hybrid model step by step.
- `HybridModel` can predict several attributes (`predict={"coords": 3, "pressure": 1}`), return an image such as a
  segmentation (`image_out_channels`), and use 2D images.
- `hidden_node_channels` in `HybridModel`, for the size of the node features at the start of every graph model.
- `return_levels="encoder"` for `UNet`, and an output beside the levels.
- 2D images in `sample_image`, `TrilinearProjection` and the rasterizers.
- `residual_position="before_activation"`, and activations with settings (`LayerConfig("LeakyReLU", {"negative_slope": 0.3})`).
- `input_layer` and `out_activation` in `SimpleGNN.Config`. Residual blocks work with any number of input channels.
- `im2sim.__version__`.
- Four tutorials on synthetic vessels: image to mask, image to mesh, mesh to FEM and mesh to CFD.
- `CHANGELOG.md` and `CITATION.cff`.
- New logo in the documentation.
- `mode` in `HybridModel` and `GraphPredictor` can be set for each attribute: `mode={"coords": "add", "flow": "replace"}`.
- `PerpendicularCapLoss`, which keeps an inlet or outlet at a right angle to the vessel without a target mesh.
- `SmoothDisplacementLoss`, which makes the nodes of a template move about as far as their neighbours.
- `dice_score` in `im2sim.losses`, to measure a segmentation.
- `structure_flags`, `mask_to_points`, `surface_distance` and `count_inverted` in `im2sim.mesh_ops`.
- Random changes for training. `RandomAffine` (rotation, translation and scale), `RandomElastic`, `RandomFlip` and `RandomCrop` change
  images, masks and meshes together. `RandomNoise`, `RandomContrast`, `RandomGamma`, `RandomBiasField`, `RandomBlur` and
  `RandomLowResolution` change images, and `RandomCoordNoise` changes meshes.
- `Pipeline.inverse_values`, to bring a prediction back to its original units.
- `save_pipeline` and `load_pipeline` can be imported from `im2sim.data`.
- `SSIMLoss` is much faster in 3D, with the same results.

### Fixed

- Transforms keep gradients in `forward` and `inverse`, so losses can be computed in physical units.
- Fitting a pipeline again no longer keeps statistics from the previous data.
- `im2sim.lab` builds its graphs without the compiled PyTorch Geometric extensions.
- `TrilinearProjection` and the graph models work with mixed precision.
- `cluster_pool` no longer hangs on a GPU with `pyg-lib` when the graph contains self-loops.
- `ChamferLoss`, `KnnFeatureLoss`, the rasterizers and `cluster_pool` no longer fail on an Apple GPU (`mps`) when the compiled
  PyTorch Geometric extensions are installed.
- `im2sim[mesh]` installs `imageio`, so that animations can be saved as GIFs.
- `rasterise_mesh`, `rasterise_nodes` and `im2sim.lab` without its own import raise an error that says what to use.
- The error for a missing PyVista gives a command that works outside a copy of the repository.

### Removed

- The unused `im2sim.utils.api_util` and `tools/build/create_api.py`.
- The HVSMR segmentation tutorial.
- The unfinished modules `im2sim.data.pca` and `im2sim.data.scaling`, and the commented-out
  `im2sim.models.image_to_graph`. Use `FitPCA`, `FitZScore` and `FitNorm` from `im2sim.transforms`.
- The built documentation in `tools/docs/_build`, which is no longer tracked.

## [0.1.0] - 2026-11-04

First release on PyPI.

[0.2.0]: https://github.com/mrphys/im2sim/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/mrphys/im2sim/releases/tag/v0.1.0
