# ==============================================================================
# Copyright 2026 University College London.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================


import torch
import torch.nn.functional as F

from im2sim.utils.layer_util import to_per_axis
from im2sim.utils.pyg_ops import knn_interpolate


def pointcloud_to_mask(points, image_shape, voxel_size):
    """
    Fast voxelization.

    A point is assigned to the nearest voxel, where voxel ``i`` is centred at ``i * voxel_size`` in
    the units of ``points``. This is the convention of `TrilinearProjection`, so a point is drawn
    where its image features are sampled. Points outside the image are drawn on its border.
    """
    device = points.device

    # Convert world coords → voxel indices
    rank = len(image_shape)
    voxel_size = torch.tensor(to_per_axis(voxel_size, rank), device=device)
    idx = torch.floor(points[:, :rank] / voxel_size + 0.5).long()

    # Clamp to valid range
    for d in range(rank):
        idx[:, d] = idx[:, d].clamp(0, image_shape[d] - 1)

    # Create mask
    mask = torch.zeros(image_shape, device=device)
    mask[idx.unbind(1)] = 1.0

    return mask


def dilate_mask(mask, kernel_size=3):
    """
    mask dilation to fill holes
    """
    conv = {2: F.conv2d, 3: F.conv3d}[mask.dim()]
    kernel = torch.ones(1, 1, *[kernel_size] * mask.dim(), device=mask.device)
    mask = mask.unsqueeze(0).unsqueeze(0)
    dilated = conv(mask, kernel, padding=kernel_size // 2)
    # only drop the batch and channel dims: spatial dims of size 1 must be kept
    return (dilated > 0).float().squeeze(0).squeeze(0)


def _graph_batch(graph, image_input):
    """Batch vector of the graph, and the number of images it must match."""
    n_images = image_input.shape[0]
    batch = graph.batch
    if batch is None:
        batch = torch.zeros(graph.coords.shape[0], dtype=torch.long, device=graph.coords.device)
    if batch.numel() > 0 and int(batch.max()) >= n_images:
        raise ValueError(
            f"The graph has {int(batch.max()) + 1} graphs but image_input has a batch size of "
            f"{n_images}."
        )
    return batch, n_images


def rasterize_feats(coords, feats, image_shape, voxel_size=1.0):
    device = coords.device
    rank = len(image_shape)
    coords = coords[:, :rank]
    axes = torch.meshgrid(*[torch.arange(n, device=device) for n in image_shape], indexing="ij")

    # voxel positions in the units of `coords`
    img_coords = torch.stack([axis.flatten() for axis in axes], dim=-1).to(torch.float32)
    img_coords = img_coords * torch.tensor(
        to_per_axis(voxel_size, rank), dtype=torch.float32, device=device
    )
    # create mask in global coordinates, flattened to index img_coords
    mask = dilate_mask(pointcloud_to_mask(coords, image_shape, voxel_size)).flatten().bool()

    # interpolate only active voxels
    rasterized_features = knn_interpolate(feats, coords, img_coords[mask], k=1)

    img = torch.zeros((*image_shape, feats.shape[-1]), device=feats.device, dtype=torch.float32)

    img.view(-1, feats.shape[-1])[mask] = rasterized_features.float()

    return img


class MaskRasterizer(torch.nn.Module):
    """
    Rasterizes a point cloud graph into a mask image, in 3D or 2D.

    Voxel ``i`` is centred at ``i * voxel_size``, as in `TrilinearProjection`. Points outside the
    image are drawn on its border. The mask is binary, so no gradient reaches ``graph.coords``.

    Args:
        voxel_size (float | tuple[float, float, float]): Size of a voxel in the units of `graph.coords`, as one
            number or one per axis. Default is 1.0 (coordinates in voxels).

    Examples:

        .. code-block:: python

            rasterizer = MaskRasterizer(voxel_size=1.0)
            mask = rasterizer(graph, image)  # [B, 1, X, Y, Z], image only gives the shape
    """

    def __init__(self, voxel_size=1.0):
        super().__init__()
        self.out_channels = 1
        self.voxel_size = voxel_size

    def forward(self, graph, image_input):
        """
        Rasterizes a point cloud graph into a 3D mask image.

        Args:
            graph (pyg.data.Data): Input graph data containing 'coords' and 'batch' attributes.
            image_input (torch.Tensor): Image tensor of shape (B, C, D, H, W). Only its batch size, spatial shape and
                data type are used.

        Returns:
            torch.Tensor: The mask, of shape (B, 1, D, H, W).
        """
        if "coords" not in graph:
            raise ValueError("Graph must have 'coords' attribute for rasterization.")

        # Determine the shape of the output mask from the input image
        image_shape = image_input.shape[2:]

        batch, n_images = _graph_batch(graph, image_input)

        masks = []
        for b in range(n_images):
            mask = dilate_mask(
                pointcloud_to_mask(
                    graph.coords[batch == b], image_shape, voxel_size=self.voxel_size
                )
            )
            masks.append(mask.unsqueeze(0))

        return torch.stack(masks, dim=0).to(image_input.dtype)


class FeatureRasterizer(torch.nn.Module):
    """
    Rasterizes a point cloud graph into a feature image, in 3D or 2D.

    Args:
        voxel_size (float | tuple[float, float, float]): Size of a voxel in the units of `graph.coords`, as one
            number or one per axis. Default is 1.0 (coordinates in voxels).
        attr (str): Key in the graph data where the features are stored. Default is 'x'.
        channels (list[int]): List of channel indices to rasterize. If None, all channels will be rasterized. Default is None.

    Examples:

        .. code-block:: python

            rasterizer = FeatureRasterizer(attr="x", channels=[0, 1])
            features = rasterizer(graph, image)  # [B, 2, X, Y, Z]
    """

    def __init__(self, voxel_size=1.0, attr="x", channels=None):
        super().__init__()
        self.voxel_size = voxel_size
        self.attr = attr
        self.channels = channels
        self.out_channels = None if channels is None else len(channels)

    def forward(self, graph, image_input):
        """
        Rasterizes a point cloud graph into a 3D feature image.

        Args:
            graph (pyg.data.Data): Input graph data containing 'coords', 'batch' and `attr` attributes.
            image_input (torch.Tensor): Image tensor of shape (B, C, D, H, W). Only its batch size, spatial shape and
                data type are used.

        Returns:
            torch.Tensor: The rasterized features, of shape (B, n_features, D, H, W).
        """
        if "coords" not in graph:
            raise ValueError("Graph must have 'coords' attribute for rasterization.")

        # Determine the shape of the output mask from the input image
        image_shape = image_input.shape[2:]

        feats = graph[self.attr]
        if self.channels is not None:
            feats = feats[:, self.channels]

        batch, n_images = _graph_batch(graph, image_input)

        rasterized_feats = []
        for b in range(n_images):
            rasterized_feat = rasterize_feats(
                graph.coords[batch == b], feats[batch == b], image_shape, self.voxel_size
            )
            # (D, H, W, C) -> (1, C, D, H, W)
            rasterized_feats.append(rasterized_feat.movedim(-1, 0).unsqueeze(0))

        return torch.cat(rasterized_feats, dim=0).to(image_input.dtype)
