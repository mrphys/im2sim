# Migration guide

`im2sim` changes names and behaviour outright, without keeping the old versions as aliases. This guide
lists every change that can break or alter existing code, and how to update it.

## From 0.1.0 to the next release

### Changes that raise no error

Check these first. Your code still runs, but gives different results.

#### Graph decoders scale the coordinates

Affects `SimpleGraphDecoder`, `StructVNDecoder` and `Im2SimGen2` with `pred_feature_key="coords"`.
Coordinates are now divided by the largest absolute coordinate of each graph before they enter the
network, and the output is scaled back. Weights from 0.1.0 load without an error but give different
predictions, unless you turn the scaling off:

```python
# 0.1.0
cfg = SimpleGraphDecoderConfig(pred_feature_key="coords")

# Now, to use weights trained with 0.1.0
cfg = SimpleGraphDecoderConfig(pred_feature_key="coords", coord_scale=None)
```

For new models, keep the default, `coord_scale="auto"`.

**Saved configs:** a `StructVNConfig` file saved with 0.1.0 has no `coord_scale`, so it loads as `"auto"`.
Set it after loading:

```python
cfg = StructVNConfig.load("my_config.json").mod(coord_scale=None)
```

#### Rasterizers draw points half a voxel differently

Voxel `i` is now centred at `i * voxel_size`, as in `TrilinearProjection`. Before, it covered `i` to
`i + 1` voxels. Models trained with a rasterizer should be retrained.

#### Mesh losses are averaged over graphs

`EdgeLengthDeviationLoss`, `AspectRatioLoss` and `FaceNormalLoss` are computed for each graph and then
averaged. With a batch size of 1 nothing changes. With larger batches the values differ, so check the
weights you give these losses. `FaceNormalLoss`, for example, is now divided by the number of graphs.

### Changes that raise an error or a warning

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

`image_dim` still works, with a warning. On full resolution feature maps the results are the same. On
pooled feature maps `image_dim` samples the wrong place, so retrain those models after switching.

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
| `im2sim.data.pca` | `FitPCA` from `im2sim.transforms` |
| `im2sim.data.scaling` | `FitZScore` and `FitNorm` from `im2sim.transforms` |
| `im2sim.models.image_to_graph` | It only contained commented-out code |

#### New checks

- `DiceLoss`, `IoULoss`, `TverskyLoss` and `FocalTverskyLoss` raise an error if `y_true` requires a
  gradient, which means that the arguments were swapped. The order is
  `loss(y_true, y_pred)`.
- Saving a pipeline that has not been fitted raises an error. Call `pipeline.fit(dataset)` first.
