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

import logging

import torch
from torch import nn

from im2sim.utils.layer_util import to_per_axis

logger = logging.getLogger(__name__)


class TrilinearProjection(nn.Module):
    """
    TrilinearProjection layer projects image features onto graph coordinates using trilinear interpolation.

    Args:
        image_shape (tuple[int, int, int]):
            Shape of the full resolution input image. Each axis is scaled separately, and the half voxel shift
            caused by pooling is corrected.
        voxel_size (float | tuple[float, float, float]): Size of a full resolution voxel in the units of the
            coordinates, as one number or one per axis. Default is 1.0 (coordinates in voxels).

    Examples:

        .. code-block:: python

            projection = TrilinearProjection(image_shape=(128, 128, 64), voxel_size=(1.0, 1.0, 2.5))
            node_features = projection(image_features, graph)  # [num_nodes, channels]
    """

    def __init__(self, image_shape, voxel_size=1.0):
        super().__init__()
        if isinstance(image_shape, int) or len(image_shape) != 3:
            raise ValueError(f"image_shape must have three values, (X, Y, Z), got {image_shape}.")
        self.image_shape = tuple(image_shape)
        self.voxel_size = to_per_axis(voxel_size)

    def forward(self, image_features, graph):
        """
        Projects image features onto graph coordinates using trilinear interpolation.

        Args:
            image_features (torch.Tensor):
                A tensor of shape [batch_size, channels, height, width, depth] representing the image features.

            graph (pyg.data.Data):
                A PyTorch Geometric Data object containing the graph data.
                It must have 'coords' and 'batch' attributes. Only the first 3 columns of 'coords' are used.

        Returns:
            torch.Tensor: The projected features of shape [num_nodes, channels], in the data type of `image_features`.
        """
        coords = graph.coords
        batch = graph.batch
        if batch is None:
            batch = torch.zeros(coords.shape[0], dtype=torch.long, device=coords.device)
        if batch.numel() > 0 and int(batch.max()) >= image_features.shape[0]:
            raise ValueError(
                f"The graph has {int(batch.max()) + 1} graphs but image_features has a batch size "
                f"of {image_features.shape[0]}."
            )
        projections = image_features.new_zeros(coords.shape[0], image_features.shape[1])
        for i in torch.unique(batch):
            # TensorFlow tf.shape equivalents
            h = image_features[i].shape[-3]
            w = image_features[i].shape[-2]
            d = image_features[i].shape[-1]

            # First 3 coords
            x = coords[batch == i, 0]
            y = coords[batch == i, 1]
            z = coords[batch == i, 2]

            # voxel i is centred at coordinate i * voxel_size, so voxel edges are at i - 0.5
            x, y, z = (
                (c / voxel + 0.5) * size / full - 0.5
                for c, voxel, size, full in zip(
                    (x, y, z), self.voxel_size, (h, w, d), self.image_shape, strict=True
                )
            )

            # Lower corner is floor(coord) and upper corner is lower + 1, both clamped to the grid.
            # Using ceil for the upper corner would give x1 == x2 for integer coordinates and
            # zero interpolation weights.
            def corners(c, size):
                c = torch.clamp(c, 0, size - 1)
                c1 = torch.floor(c)
                c2 = torch.clamp(c1 + 1, max=size - 1)
                return c, c1, c2

            x, x1, x2 = corners(x, h)
            y, y1, y2 = corners(y, w)
            z, z1, z2 = corners(z, d)

            # interpolation weights (computed before casting the corners to int)
            wx = (x - x1).unsqueeze(0)
            wx2 = 1 - wx
            wy = (y - y1).unsqueeze(0)
            wy2 = 1 - wy
            wz = (z - z1).unsqueeze(0)
            wz2 = 1 - wz

            # cast to int for indexing
            x1 = x1.long()
            x2 = x2.long()
            y1 = y1.long()
            y2 = y2.long()
            z1 = z1.long()
            z2 = z2.long()

            # mimic tf.gather_nd(image_features[0], ...)
            img0 = image_features[i]

            def gather(img, xi, yi, zi):
                return img[..., xi, yi, zi]

            # --- z1 plane ---
            q11 = gather(img0, x1, y1, z1)
            q21 = gather(img0, x2, y1, z1)
            q12 = gather(img0, x1, y2, z1)
            q22 = gather(img0, x2, y2, z1)

            lerp_x1 = q21 * wx + q11 * wx2
            lerp_x2 = q22 * wx + q12 * wx2

            lerp_y1 = lerp_x2 * wy + lerp_x1 * wy2

            # --- z2 plane ---
            q11 = gather(img0, x1, y1, z2)
            q21 = gather(img0, x2, y1, z2)
            q12 = gather(img0, x1, y2, z2)
            q22 = gather(img0, x2, y2, z2)

            lerp_x1 = q21 * wx + q11 * wx2
            lerp_x2 = q22 * wx + q12 * wx2

            lerp_y2 = lerp_x2 * wy + lerp_x1 * wy2

            # --- z interpolation ---
            lerp_z = lerp_y2 * wz + lerp_y1 * wz2
            # [C, N_i] -> [N_i, C], written back to this graph's nodes
            projections[batch == i] = lerp_z.permute(1, 0).to(projections.dtype)

        return projections


def sample_image(
    image_features: torch.Tensor | list[torch.Tensor],
    graph,
    image_shape: tuple[int, int, int],
    voxel_size: float | tuple[float, float, float] = 1.0,
) -> torch.Tensor:
    """
    Read image features at the nodes of a graph, by linear interpolation at `graph.coords`.

    Args:
        image_features (torch.Tensor | list[torch.Tensor]): Features of shape `(B, C, D, H, W)`, at any
            resolution. With a list, e.g. the levels of a U-Net, the results are concatenated.
        graph (pyg.data.Data): Graph with `coords`, and `batch` if there are several images.
        image_shape (tuple[int, int, int]): Size of the full resolution image that the features cover. For a
            U-Net with `return_levels=True`, use `unet.padded_shape(image.shape[2:])`.
        voxel_size (float | tuple[float, float, float]): Size of a full resolution voxel in the units of the
            coordinates. Default is 1.0 (coordinates in voxels).

    Returns:
        torch.Tensor: Features of shape `(N, C)`.

    Examples:

        .. code-block:: python

            features = sample_image(image, graph, image_shape=image.shape[2:])  # [N, C]
            graph.x = torch.cat([graph.x, features], dim=-1)
    """
    projection = TrilinearProjection(image_shape, voxel_size)
    if torch.is_tensor(image_features):
        return projection(image_features, graph)
    return torch.cat([projection(features, graph) for features in image_features], dim=-1)
