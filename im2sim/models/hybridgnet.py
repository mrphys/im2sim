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
import torch_geometric as pyg

from im2sim.configs.core import LayerConfig
from im2sim.configs.graph_blocks import GraphConvBlockConfig
from im2sim.configs.published_hybrids import HybridGNetConfig
from im2sim.layers.graph_blocks import GraphConvBlock
from im2sim.layers.projections import sample_image
from im2sim.models.unet_base import resolve_config


def _contour_edges(sizes):
    """The edges of closed contours, whose nodes are numbered one after the other."""
    edges, start = [], 0
    for n in sizes:
        if n < 3:
            raise ValueError(f"A closed contour needs at least 3 nodes, got {n}.")
        i = torch.arange(n)
        ring = torch.stack([i, (i + 1) % n]) + start
        edges += [ring, ring.flip(0)]
        start += n
    return torch.cat(edges, dim=1)


def _repeat_graph(edge_index, num_nodes, batch_size):
    graph = pyg.data.Data(edge_index=edge_index, num_nodes=num_nodes)
    return pyg.data.Batch.from_data_list([graph] * batch_size)


class _ContourUnpool(torch.nn.Module):
    """
    Puts a new node between every two neighbours on closed contours, with the average of their features.

    `sizes` are the numbers of nodes afterwards. Before, a contour has half of them, rounded up.
    """

    def __init__(self, sizes):
        super().__init__()
        blocks = []
        for n, n_old in zip(sizes, self.coarse_sizes(sizes), strict=True):
            i = torch.arange(n)
            block = torch.zeros(n, n_old)
            block[i, i // 2] += 0.5
            block[i, (i + 1) // 2 % n_old] += 0.5
            blocks.append(block)
        self.register_buffer("weights", torch.block_diag(*blocks))  # (new nodes, old nodes)
        self.register_buffer("edge_index", _contour_edges(sizes))

    @staticmethod
    def coarse_sizes(sizes):
        return [(n + 1) // 2 for n in sizes]

    def forward(self, graph):
        n_new, n_old = self.weights.shape
        x = graph.x.unflatten(0, (-1, n_old))
        out = _repeat_graph(self.edge_index, n_new, len(x))
        out.x = (self.weights.to(x.dtype) @ x).flatten(0, 1)
        return out


class _ResidualBlock(torch.nn.Module):
    """Normalization, activation and convolution, twice, plus the input."""

    def __init__(self, in_channels, out_channels):
        super().__init__()

        def norm(channels):
            return torch.nn.BatchNorm2d(channels, track_running_stats=False)

        self.layers = torch.nn.Sequential(
            norm(in_channels),
            torch.nn.ReLU(),
            torch.nn.Conv2d(in_channels, out_channels, 3, padding=1),
            norm(out_channels),
            torch.nn.ReLU(),
            torch.nn.Conv2d(out_channels, out_channels, 3, padding=1),
        )
        self.shortcut = torch.nn.Identity()
        if in_channels != out_channels:
            self.shortcut = torch.nn.Sequential(
                torch.nn.Conv2d(in_channels, out_channels, 1, bias=False), norm(out_channels)
            )

    def forward(self, x):
        return torch.relu(self.layers(x) + self.shortcut(x))


class HybridGNet(torch.nn.Module):
    """
    HybridGNet: finds landmarks on contours in a 2D image.

    The model of Gaggion et al. [1]_ [2]_. There is no template. A variational image encoder makes a latent vector, from which the node features of a coarse
    graph are made. The graph reads image features at the predicted landmarks, gets twice as many nodes, and reads image features
    again.

    Args:
        image_shape (tuple[int, int]): Size of the images. Every axis must be divisible by 32 with the default settings, because
            of the pooling. Default is `(1024, 1024)`, as in the paper.
        input_image_channels (int): Channels of the image. Default is `1`.
        cfg (HybridGNetConfig, optional): Settings, also available as `HybridGNet.Config`. The defaults are those of the paper.
        return_intermediate_graphs (bool): Return a list with the coarse graph, the fine graph and the final graph. The paper uses
            all of them in the loss. Default is `False`.

    Examples:

        .. code-block:: python

            model = HybridGNet(image_shape=(256, 256))
            graph = model(torch.rand(2, 1, 256, 256))
            landmarks = graph.coords  # [2 * 120, 2], in pixels, in the order of the image axes

    Note:
        Written from the paper, and checked against the authors' code, with the same number of parameters. Differences: image features
        around a node are averaged and then interpolated, instead of with `RoIAlign`, and the last new node of every contour lies between
        its last and first node.

    References:
        .. [1] N. Gaggion et al., Improving anatomical plausibility in medical image segmentation via hybrid graph neural networks:
            applications to chest x-ray analysis, IEEE Trans. Med. Imaging, 2022, doi: 10.1109/TMI.2022.3224660.

        .. [2] N. Gaggion et al., Hybrid graph convolutional neural networks for landmark-based anatomical segmentation,
            MICCAI 2021, doi: 10.1007/978-3-030-87193-2_57.
    """

    Config = HybridGNetConfig
    LayerConfig = LayerConfig

    def __init__(
        self,
        image_shape: tuple[int, int] = (1024, 1024),
        input_image_channels: int = 1,
        cfg: HybridGNetConfig | None = None,
        return_intermediate_graphs: bool = False,
    ):
        super().__init__()
        cfg = resolve_config(type(self), cfg)
        factor = 2 ** (len(cfg.filters) - 1)
        if isinstance(image_shape, int) or len(image_shape) != 2:
            raise ValueError(f"image_shape must have two values, got {image_shape}.")
        if any(n % factor or n == 0 for n in image_shape):
            raise ValueError(
                f"Every axis of image_shape must be divisible by {factor}, got {tuple(image_shape)}."
            )
        self.cfg = cfg
        self.image_shape = tuple(image_shape)
        self.input_image_channels = input_image_channels
        self.return_intermediate_graphs = return_intermediate_graphs
        self.register_buffer("image_size", torch.tensor(image_shape).float(), persistent=False)

        # ---- image encoder ----
        channels = [input_image_channels, *cfg.filters]
        self.encoder = torch.nn.ModuleList(
            _ResidualBlock(a, b) for a, b in zip(channels[:-1], channels[1:], strict=True)
        )
        self.pool = torch.nn.MaxPool2d(2)
        flat = cfg.filters[-1] * (image_shape[0] // factor) * (image_shape[1] // factor)
        self.latent_mean = torch.nn.Linear(flat, cfg.latent_channels)
        self.latent_log_var = torch.nn.Linear(flat, cfg.latent_channels)

        # ---- graphs ----
        self.unpool = _ContourUnpool(cfg.contours)
        coarse_sizes = _ContourUnpool.coarse_sizes(cfg.contours)
        self.n_coarse = sum(coarse_sizes)
        self.register_buffer("coarse_edges", _contour_edges(coarse_sizes))
        self.to_nodes = torch.nn.Linear(cfg.latent_channels, self.n_coarse * cfg.coarse_channels)

        # ---- graph layers ----
        layer = GraphConvBlockConfig(
            activation=cfg.activation, conv_cfg=cfg.conv_cfg, norm_cfg=cfg.norm_cfg
        )
        coarse, fine = cfg.coarse_channels, cfg.fine_channels
        read = [cfg.filters[i] + 2 for i in cfg.image_levels]  # image features and position
        self.coarse_blocks = torch.nn.Sequential(
            GraphConvBlock(coarse, coarse, layer), GraphConvBlock(coarse, coarse, layer)
        )
        self.coarse_coords = torch.nn.Linear(coarse, 2, bias=False)
        self.coarse_refine = GraphConvBlock(coarse + read[0], fine, layer)
        self.fine_block = GraphConvBlock(fine, fine, layer)
        self.fine_coords = torch.nn.Linear(fine, 2, bias=False)
        self.fine_refine = GraphConvBlock(fine + read[1], fine, layer)
        self.output_layer = torch.nn.Linear(fine, 2, bias=False)

    def _with_coords(self, graph, layer):
        """A copy of the graph with landmarks predicted from the node features, in pixels."""
        graph = graph.clone()
        graph.coords = layer(graph.x) * self.image_size
        return graph

    def _add_image_features(self, graph, features):
        """Join the image features around every node, and its position, to the node features."""
        size = self.cfg.window_size
        features = torch.nn.functional.avg_pool2d(
            features, size, stride=1, padding=size // 2, count_include_pad=False
        )
        sampled = sample_image(features, graph, self.image_shape)
        graph = graph.clone()
        graph.x = torch.cat([graph.x, sampled, graph.coords / self.image_size], dim=1)
        return graph

    def forward(self, image: torch.Tensor) -> pyg.data.Batch | list[pyg.data.Batch]:
        """
        Args:
            image (torch.Tensor): Image of shape `(B, input_image_channels, *image_shape)`.

        Returns:
            pyg.data.Batch | list[pyg.data.Batch]: One graph per image, with the landmarks in `coords`, or a list with the coarse, fine
            and final graphs if `return_intermediate_graphs=True`. The final graph also has `latent_mean` and
            `latent_log_var`, of shape `(B, latent_channels)`, for the loss of the latent vector.
        """
        expected = (self.input_image_channels, *self.image_shape)
        if tuple(image.shape[1:]) != expected:
            raise ValueError(
                f"The image has shape {tuple(image.shape)}, but the model expects (B, "
                f"{', '.join(map(str, expected))})."
            )
        # ---- image encoder ----
        features = []
        x = image
        for i, block in enumerate(self.encoder):
            x = block(x if i == 0 else self.pool(x))
            features.append(x)
        mean, log_var = self.latent_mean(x.flatten(1)), self.latent_log_var(x.flatten(1))
        latent = mean
        if self.training:
            latent = mean + torch.randn_like(mean) * (0.5 * log_var).exp()

        # ---- coarse graph ----
        graph = _repeat_graph(self.coarse_edges, self.n_coarse, len(image))
        graph.x = torch.relu(self.to_nodes(latent)).view(-1, self.cfg.coarse_channels)
        coarse = self._with_coords(self.coarse_blocks(graph), self.coarse_coords)
        graph = self._add_image_features(coarse, features[self.cfg.image_levels[0]])

        # ---- fine graph ----
        graph = self.unpool(self.coarse_refine(graph))
        fine = self._with_coords(self.fine_block(graph), self.fine_coords)
        graph = self._add_image_features(fine, features[self.cfg.image_levels[1]])
        graph = self._with_coords(self.fine_refine(graph), self.output_layer)
        graph.latent_mean, graph.latent_log_var = mean, log_var
        return [coarse, fine, graph] if self.return_intermediate_graphs else graph
