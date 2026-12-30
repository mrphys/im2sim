# Migration guide

`im2sim` changes names and behaviour outright, without keeping the old versions as aliases. This guide
lists every change that can break or alter existing code, and how to update it.

## From 0.1.0 to the next release

### Models trained with 0.1.0

| Model | Weights from 0.1.0 |
| --- | --- |
| `UNet`, `HalfUNet`, `ReverseHalfUNet` | Give the same results |
| `StructVN`, now `VirtualNodeGNN` | Give the same results |
| Your own models with `GraphConvBlock` | **Load without an error but give different results.** Retrain them, or keep using 0.1.0 for them |
| `SimpleGraphDecoder`, `StructVNDecoder`, `Im2SimBase`, `Im2SimGen2` | Cannot be used: these classes are replaced. Retrain the new models, or keep using 0.1.0 |

### Import by the kind of model

Models, configs and layers are now imported together, from `im2sim.cnn`, `im2sim.gnn` or `im2sim.hybrid`. An old import raises
an `ImportError` that names the new place. All losses are still imported from `im2sim.losses`.

```python
# 0.1.0
from im2sim.configs import ImageConvBlockConfig, UNetConfig
from im2sim.losses import DiceLoss
from im2sim.models import UNet

# Now
from im2sim.cnn import UNet  # UNet.Config and UNet.BlockConfig come with it
from im2sim.losses import DiceLoss
```

| 0.1.0 | Now |
| --- | --- |
| U-Nets, `ImageConvBlock`, image layers | `im2sim.cnn` |
| `StructVN` (now `VirtualNodeGNN`), `GraphConvBlock`, graph layers | `im2sim.gnn` |
| `TrilinearProjection`, rasterizers | `im2sim.hybrid` |
| The config of a model or block | The same place as the model, or `Model.Config` |
| `im2sim.losses`, `im2sim.data`, `im2sim.transforms`, `im2sim.plot`, `im2sim.mesh_ops`, `im2sim.lab` | Unchanged |

### Hybrid models

`HybridModel` replaces `Im2SimGen2` and `Im2SimBase`. It takes the two configs and works out the channels between them:

```python
# 0.1.0
model = Im2SimGen2(
    image_shape=(128, 128, 128),
    image_channels=2,  # image + mask
    projection_channels=64,
    graph_channels=32,
    out_channels=3,
    encoder_cfg=HalfUNetConfig(hidden_channels=64),
    decoder_cfg=SimpleGraphDecoderConfig(
        n_blocks=2, block_cfg=block_cfg, protocol="update", pred_feature_key="coords"
    ),
    projection=TrilinearProjection(128),
    rasterizer=MaskRasterizer(voxel_sizes=(1.0, 1.0, 1.0)),
)
out_graph = model(torch.cat([image, torch.zeros_like(image)], dim=1), graph)

# Now
model = HybridModel(
    image_encoder=HalfUNet.Config(hidden_channels=64),
    graph_model=SimpleGNN.Config(n_blocks=2, block_cfg=block_cfg),
    image_shape=(128, 128, 128),
    input_image_channels=1,  # only the image
    input_graph_channels=32,
    out_channels=3,
    predict="coords",
    mode="add",
    rasterizer=MaskRasterizer(),
)
out_graph = model(image, graph)
```

| 0.1.0 | Now |
| --- | --- |
| `Im2SimGen2`, `Im2SimBase` | `HybridModel` |
| `SimpleGraphDecoder` | `SimpleGNN`, inside a `GraphPredictor` to predict something other than `graph.x` |
| `StructVN`, `StructVNConfig` | `VirtualNodeGNN`, `VirtualNodeGNN.Config` |
| `StructVNDecoder` | `VirtualNodeGNN`, inside a `GraphPredictor` |
| `SimpleGraphDecoderConfig` | `SimpleGNN.Config`, for `n_blocks` and `block_cfg` only |
| `pred_feature_key`, `pred_feature_channels` | `predict`, `predict_channels` of `HybridModel` and `GraphPredictor` |
| `protocol="predict"`, `protocol="update"` | `mode="replace"`, `mode="add"` |
| `include_ids`, `exclude_ids` in the config | The same names, on `HybridModel` and `GraphPredictor` |
| `image_channels` | `input_image_channels`, without the rasterizer |
| `graph_channels` | `input_graph_channels` |
| `projection_channels` | Not needed |
| `projection`, `projections` | Not needed, or `projection` for your own. Use `voxel_size` for other units, `image_levels` for several levels |

Check these differences:

- The default is to replace values, `mode="replace"`. Mesh deformation needs `mode="add"`.
- With `mode="replace"`, the network no longer gets the values that the graph already holds in the predicted attribute.
  In 0.1.0 it did. If a training graph held its target there, **the network was given the answer**, and its results
  were too good. Coordinates are still an input, because they are where the nodes start.
- `graph.x` of the returned graph is the original, unless you predict it.
- With `mode="add"`, a new model returns its input graph, so that training starts at the template. Use `zero_init=False` for random
  output layers.
- Coordinates are divided by the largest absolute coordinate of each graph before they enter the network, and the
  prediction is scaled back. Use `coord_scale=None` for raw coordinates.
- Your own graph model takes `(graph)` or `(x, edge_index, ...)`. The image features are already in `graph.x`, so there is no
  `projected_features` argument.

### Changes that raise no error

Check these first. Your code still runs, but gives different results.

#### Graph blocks apply the activation after every layer

`GraphConvBlock` used to skip `activation` on its last layer. It now applies it after every layer, as
`ImageConvBlock` always did. There is no setting for the old behaviour. If you use a `GraphConvBlock` as the
output of your own model, switch the activation off, or its output cannot be negative with a ReLU:

```python
# 0.1.0
out_block = GraphConvBlock(64, 3, GraphConvBlockConfig(depth=1))

# Now
out_block = GraphConvBlock(64, 3, GraphConvBlockConfig(depth=1, activation=None))
```

#### New defaults

| Setting | 0.1.0 | Now |
| --- | --- | --- |
| `GraphConvBlockConfig(residual_type=...)` | `"average"` | `"add"` |

If you relied on the old default, set it yourself.

#### U-Nets return the size of the input

An image whose size does not divide by the pooling used to give a smaller output, for example 24 for an input of 30. It is now
padded inside the model and the output is cropped back. Remove your own padding or cropping if it is no longer
needed. Sizes that already fitted give the same results.

#### Point and feature losses are averaged over graphs

`ChamferLoss` and `KnnFeatureLoss` are computed for each graph and then averaged. With a batch size of 1
nothing changes. With larger batches, large graphs no longer count more than small ones.

#### The output activation is always used

In 0.1.0, `out_activation` was ignored when you also gave an `out_block_cfg`, and by `mod(out_activation=...)`.
It now always reaches the output block. If the two disagree, you get an error.

#### Rasterizers draw points half a voxel differently

Voxel `i` is now centred at `i * voxel_size`, as in `TrilinearProjection`. Before, it covered `i` to
`i + 1` voxels. Models trained with a rasterizer should be retrained.

`mesh_ops.rasterize` changes in the same way: it measures distances from `i * voxel_size`, not from
`(i + 0.5) * voxel_size`. For the old result, shift the points: `rasterize(points - voxel_size / 2, ...)`.

#### Mesh losses are averaged over graphs

`EdgeLengthDeviationLoss`, `AspectRatioLoss` and `CapAlignmentLoss` are computed for each graph and then
averaged. With a batch size of 1 nothing changes. With larger batches the values differ, so check the
weights you give these losses. `CapAlignmentLoss`, for example, is now divided by the number of graphs.

### Changes that raise an error or a warning

#### Renamed arguments and functions

The old names raise a `TypeError` or `AttributeError`. Config and pipeline files saved with 0.1.0 still load.

| 0.1.0 | Now | Used in |
| --- | --- | --- |
| `feature_key`, `feature_channels` | `attr`, `channels` | `KnnFeatureLoss`, `FeatureRasterizer` |
| `id_key`, `cell_key`, `face_key` | `id_attr`, `cell_attr`, `face_attr` | `ChamferLoss` and the mesh losses |
| `structure_keys` | `structure_attrs` | `GraphContext`, and `VirtualNodeGNN` (see below) |
| `in_graph` | `graph` | `forward` of graph layers and models |
| `FaceNormalLoss` | `CapAlignmentLoss` | `im2sim.losses`. Only the name changed |
| `StructVirtualNode` | `StructureVirtualNode` | `im2sim.gnn`. Only the name changed |
| `epsilon` | `eps` | overlap losses |
| `voxel_sizes`, `vox_sizes` | `voxel_size` | rasterizers, `mesh_ops.rasterize` |
| `im_shape` | `image_shape` | `mesh_ops.rasterize` |
| `llim`, `hlim` | `low`, `high` | `RangeNorm`, `FitRangeNorm` |
| `a`, `b` | `low`, `high` | `normtorange`, `inv_normtorange` |
| `in_channels` | `channels` | `GraphECA`, `GraphSE` |
| `activation_name` | `activation` | `GraphActivation` |
| `add_residual()` | `add_input_residual()` | `HalfUNetConfig`, `ReverseHalfUNetConfig` |
| `rasterise_mesh`, `rasterise_nodes` | `rasterize_mesh`, `rasterize_nodes` | `plot` |
| `normalise`, `standardise`, `inv_normalise`, `inv_standardise` | `normalize`, `standardize`, `inv_normalize`, `inv_standardize` | `transforms.ops` |

#### `StructVN` is now `VirtualNodeGNN`, with the structures in its config

```python
# 0.1.0
model = StructVN(32, 4, StructVNConfig(hidden_channels=32), structure_keys=["wall_index", "inlet_index"])

# Now
model = VirtualNodeGNN(32, 4, VirtualNodeGNN.Config(["wall_index", "inlet_index"], hidden_channels=32))
```

A config file saved with 0.1.0 still loads. Add the structures with `cfg.mod(structure_attrs=[...])`. Settings for the
prediction, such as `protocol`, are dropped with a warning, because they moved to `GraphPredictor`.

#### `SSIMLoss` takes the target first

All losses are now called as `loss(y_true, y_pred)`. SSIM is symmetric, so the old order gives the same
value. Only keyword arguments and consistency are affected.

#### Pipelines report missing keys

A `Pipeline` used to skip transforms whose keys were not in the sample, which also hid mistyped keys. It now
raises a `KeyError`. To skip them on purpose:

```python
inputs = pipeline(inputs, allow_missing=True)
```

`Pipeline(transforms, allow_missing=True)` does this for every sample. `inverse()` still skips them, and
pipelines saved with 0.1.0 load with `allow_missing=True`.

#### Configs are checked when they are built

- Invalid settings raise a `ValueError`. Some raised an `AssertionError` before.
- Loading a config file with an unknown field raises a `ValueError` that names the field.
- Setting `cfg.block_cfg` on an existing U-Net config had no effect. It now raises an `AttributeError`.
  Use `cfg.mod(block_cfg=...)`.

#### Rasterizers return only their own channels

`MaskRasterizer` and `FeatureRasterizer` used to return the image with its last channels replaced.
Custom rasterizers must also return only the channels they draw.

```python
# 0.1.0
image = rasterizer(graph, image)

# Now, if you call the rasterizer yourself
image = torch.cat([image, rasterizer(graph, image)], dim=1)
```

#### `InversionLoss` needs a template

It compares each element with the same element of a template mesh, instead of with a fixed volume.
`min_fraction` is a fraction of the template volume, so an old `min_vol` cannot be reused.

```python
# 0.1.0
loss_fn = InversionLoss("volume_cell_index", min_vol=1e-3)

# Now
loss_fn = InversionLoss("volume_cell_index", template=template_graph, min_fraction=0.1)
```

The elements are taken from the template. The predicted graph only needs `coords`, with the nodes in the order of the template.

#### `TrilinearProjection` takes `image_shape`

`image_dim` is removed. Give the shape of the full resolution image. On full resolution feature maps the
results are the same. On pooled feature maps 0.1.0 sampled the wrong place, so retrain those models.

```python
# 0.1.0
projection = TrilinearProjection(128)

# Now
projection = TrilinearProjection(image_shape=(128, 128, 128))
```

#### Import `im2sim.lab` explicitly

`import im2sim` no longer loads it. Install its dependencies with `pip install "im2sim[lab]"`.

```python
# 0.1.0
import im2sim
im2sim.lab

# Now
import im2sim.lab
```

#### Removed modules

| Removed | Use instead |
| --- | --- |
| `im2sim.utils.api_util` | Nothing. It was an internal tool |
| `im2sim.data.pca` | `FitPCA` from `im2sim.transforms` |
| `im2sim.data.scaling` | `FitZScore` and `FitNorm` from `im2sim.transforms` |
| `im2sim.models.image_to_graph` | It only contained commented-out code |

#### New checks

- `DiceLoss`, `IoULoss`, `TverskyLoss` and `FocalTverskyLoss` raise an error if `y_true` requires a
  gradient, which means that the arguments were swapped. The order is
  `loss(y_true, y_pred)`.
- Saving a pipeline that has not been fitted raises an error. Call `pipeline.fit(dataset)` first.
