# Migration guide

`im2sim` changes names and behaviour outright, without keeping the old versions as aliases. This guide
lists every change that can break or alter existing code, and how to update it.

## From 0.1.0 to the next release

### Models trained with 0.1.0

| Model | Weights from 0.1.0 |
| --- | --- |
| `UNet`, `HalfUNet`, `ReverseHalfUNet` | Give the same results |
| `StructVN`, `StructVNDecoder` | Give the same results, with `coord_scale=None` if they predict coordinates |
| `SimpleGraphDecoder`, `Im2SimGen2`, your own models with `GraphConvBlock` | **Load without an error but give different results.** Retrain them, or keep using 0.1.0 for them |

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
| `SimpleGraphDecoderConfig(protocol=...)` | `"update"` | `"predict"` |
| `GraphConvBlockConfig(residual_type=...)` | `"average"` | `"add"` |

If you relied on the old defaults, set them yourself. This matters most for mesh deformation, which needs
`protocol="update"`:

```python
cfg = SimpleGraphDecoderConfig(protocol="update", pred_attr="coords")
```

#### Point and feature losses are averaged over graphs

`ChamferLoss` and `KnnFeatureLoss` are computed for each graph and then averaged. With a batch size of 1
nothing changes. With larger batches, large graphs no longer count more than small ones.

#### The output activation is always used

In 0.1.0, `out_activation` was ignored when you also gave an `out_block_cfg`, and by `mod(out_activation=...)`.
It now always reaches the output block. If the two disagree, you get an error.

#### Graph decoders scale the coordinates

Affects `SimpleGraphDecoder`, `StructVNDecoder` and `Im2SimGen2` with `pred_attr="coords"`.
In 0.1.0 this argument was called `pred_feature_key`. Coordinates are now divided by the largest absolute coordinate of each graph before they enter the
network, and the output is scaled back. Turn the scaling off to use `StructVNDecoder` weights from 0.1.0:

```python
cfg = StructVNConfig(pred_attr="coords", coord_scale=None)
```

For new models, keep the default, `coord_scale="auto"`.

A `StructVNConfig` file saved with 0.1.0 loads with `coord_scale=None`, so you do not need to change it.

#### Rasterizers draw points half a voxel differently

Voxel `i` is now centred at `i * voxel_size`, as in `TrilinearProjection`. Before, it covered `i` to
`i + 1` voxels. Models trained with a rasterizer should be retrained.

`mesh_ops.rasterize` changes in the same way: it measures distances from `i * voxel_size`, not from
`(i + 0.5) * voxel_size`. For the old result, shift the points: `rasterize(points - voxel_size / 2, ...)`.

#### Mesh losses are averaged over graphs

`EdgeLengthDeviationLoss`, `AspectRatioLoss` and `FaceNormalLoss` are computed for each graph and then
averaged. With a batch size of 1 nothing changes. With larger batches the values differ, so check the
weights you give these losses. `FaceNormalLoss`, for example, is now divided by the number of graphs.

### Changes that raise an error or a warning

#### Renamed arguments and functions

The old names raise a `TypeError` or `AttributeError`. Config and pipeline files saved with 0.1.0 still load.

| 0.1.0 | Now | Used in |
| --- | --- | --- |
| `pred_feature_key`, `pred_feature_channels` | `pred_attr`, `pred_channels` | `SimpleGraphDecoderConfig`, `StructVNConfig` |
| `feature_key`, `feature_channels` | `attr`, `channels` | `KnnFeatureLoss`, `FeatureRasterizer` |
| `id_key`, `cell_key`, `face_key` | `id_attr`, `cell_attr`, `face_attr` | `ChamferLoss` and the mesh losses |
| `structure_keys` | `structure_attrs` | `StructVN`, `StructVNDecoder`, `GraphContext` |
| `in_graph` | `graph` | `forward` of graph layers and models. Rename it in your own graph decoders too |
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

#### Pass only the image channels to models with a rasterizer

The model now adds the rasterized channels itself. Do not reserve a channel for them. `image_channels`
is unchanged: it still counts the image channels plus the rasterized ones.

```python
# 0.1.0: the last channel was a placeholder for the mask
out_graph = model(torch.cat([image, torch.zeros_like(image)], dim=1), graph)

# Now
out_graph = model(image, graph)
```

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
