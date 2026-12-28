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

import itertools
import logging
import math

import torch
from torch import nn

from im2sim.utils.layer_util import to_per_axis

logger = logging.getLogger(__name__)


class TrilinearProjection(nn.Module):
    """
    TrilinearProjection layer projects image features onto graph coordinates using trilinear interpolation, or bilinear
    interpolation for 2D images.

    Args:
        image_shape (tuple[int, ...]):
            Shape of the full resolution input image. Each axis is scaled separately, and the half voxel shift
            caused by pooling is corrected.
        voxel_size (float | tuple[float, ...]): Size of a full resolution voxel in the units of the
            coordinates, as one number or one per axis. Default is 1.0 (coordinates in voxels).

    Examples:

        .. code-block:: python

            projection = TrilinearProjection(image_shape=(128, 128, 64), voxel_size=(1.0, 1.0, 2.5))
            node_features = projection(image_features, graph)  # [num_nodes, channels]
    """

    def __init__(self, image_shape, voxel_size=1.0):
        super().__init__()
        if isinstance(image_shape, int) or len(image_shape) not in (2, 3):
            raise ValueError(f"image_shape must have two or three values, got {image_shape}.")
        self.image_shape = tuple(image_shape)
        self.voxel_size = to_per_axis(voxel_size, len(self.image_shape))

    def forward(self, image_features, graph):
        """
        Projects image features onto graph coordinates using trilinear interpolation.

        Args:
            image_features (torch.Tensor):
                A tensor of shape [batch_size, channels, height, width, depth] representing the image features.

            graph (pyg.data.Data):
                A PyTorch Geometric Data object containing the graph data.
                It must have 'coords' and 'batch' attributes. One column of 'coords' is used for each image axis, in the same order.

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
        if image_features.dim() != len(self.image_shape) + 2:
            raise ValueError(
                f"image_features has shape {tuple(image_features.shape)}, but image_shape={self.image_shape} "
                f"has {len(self.image_shape)} axes."
            )
        for i in torch.unique(batch):
            features = image_features[i]  # [C, *spatial]
            nodes = batch == i

            # The two voxels next to the node along each axis, and how close it is to the upper one
            corners = []
            for axis, size in enumerate(features.shape[1:]):
                # voxel i is centred at coordinate i * voxel_size, so voxel edges are at i - 0.5
                c = coords[nodes, axis] / self.voxel_size[axis]
                c = (c + 0.5) * size / self.image_shape[axis] - 0.5
                c = torch.clamp(c, 0, size - 1)
                lower = torch.floor(c)
                upper = torch.clamp(lower + 1, max=size - 1)
                corners.append(((lower.long(), 1 - (c - lower)), (upper.long(), c - lower)))

            sampled = 0
            for corner in itertools.product(*corners):
                weight = math.prod(w for _, w in corner)
                sampled = (
                    sampled + features[(slice(None), *(index for index, _ in corner))] * weight
                )
            # [C, N_i] -> [N_i, C], written back to this graph's nodes
            projections[nodes] = sampled.permute(1, 0).to(projections.dtype)

        return projections


def sample_image(
    image_features: torch.Tensor | list[torch.Tensor],
    graph,
    image_shape: tuple[int, ...],
    voxel_size: float | tuple[float, ...] = 1.0,
) -> torch.Tensor:
    """
    Read image features at the nodes of a graph, by linear interpolation at `graph.coords`.

    Args:
        image_features (torch.Tensor | list[torch.Tensor]): Features of shape `(B, C, D, H, W)`, or `(B, C, H, W)` in
            2D, at any resolution. With a list, e.g. the levels of a U-Net, the results are concatenated.
        graph (pyg.data.Data): Graph with `coords`, and `batch` if there are several images.
        image_shape (tuple[int, ...]): Size of the full resolution image that the features cover. For a
            U-Net with `return_levels=True`, use `unet.padded_shape(image.shape[2:])`.
        voxel_size (float | tuple[float, ...]): Size of a full resolution voxel in the units of the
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
