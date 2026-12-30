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

import copy

import torch
import torch_geometric as pyg
from torch.utils.checkpoint import checkpoint

from im2sim.configs.core import LayerConfig
from im2sim.configs.virtual_node import VirtualNodeGNNConfig
from im2sim.layers.virtual_node_layers import (
    GraphContext,
    LocalBlock,
    StructureVirtualNode,
)
from im2sim.models.unet_base import resolve_config
from im2sim.utils.layer_util import get_activation


class VirtualNodeGNN(torch.nn.Module):
    """
    Graph network that propagates dense boundary conditions with one virtual node per structure.

    ``encode -> [local layers -> virtual-node exchange] x n_blocks -> decode``. The
    local layers are ``GATConv`` by default, and `cfg.conv_cfg` swaps in any other PyG graph
    convolution. ``DirectionalConv`` uses sparse-matmul layers on ``[h, mean, d_x h, d_y h, d_z h]``
    instead (see :class:`~im2sim.layers.virtual_node_layers.SparseOps`). It is worth trying when all
    meshes have a similar orientation: it sees differences along the x, y and z axes, so what it
    learns depends on how the meshes are aligned. Each virtual-node exchange pools
    the nodes of every structure (``cfg.structure_attrs``) into a virtual node, lets the virtual
    nodes interact, and broadcasts the result back with attention. Geometry enters through the
    node coordinates (``coords`` or ``pos``), normalised per graph and Fourier encoded, and, with
    ``DirectionalConv``, through the directional differences.

    Args:
        in_channels (int):
            Number of channels of `graph.x`, e.g. the dense boundary condition on the mesh.

        out_channels (int):
            Number of predicted channels per node.

        cfg (VirtualNodeGNNConfig):
            Configuration of the network, also available as `VirtualNodeGNN.Config`. It must have
            `structure_attrs`, the graph attributes with the nodes of each structure.

    Examples:

        .. code-block:: python

            model = VirtualNodeGNN(
                in_channels=32,
                out_channels=4,
                cfg=VirtualNodeGNN.Config(structure_attrs=["wall_index", "inlet_index", "outlet_index"]),
            )
            out_graph = model(graph)  # out_graph.x has shape (N, 4)

        The graph must have `x`, `edge_index`, `coords` (or `pos`) and one index attribute per
        entry of `cfg.structure_attrs`. Batches of graphs are supported.
    """

    Config = VirtualNodeGNNConfig
    LayerConfig = LayerConfig

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cfg: VirtualNodeGNNConfig,
    ):
        super().__init__()
        cfg = resolve_config(type(self), cfg)
        structure_attrs = cfg.structure_attrs
        if isinstance(structure_attrs, str) or not structure_attrs:
            raise ValueError(
                "VirtualNodeGNN needs the graph attributes with the nodes of each structure, e.g. "
                "VirtualNodeGNN.Config(structure_attrs=['wall_index', 'inlet_index']). "
                f"Got structure_attrs={structure_attrs!r}."
            )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.cfg = cfg
        self.structure_attrs = tuple(structure_attrs)

        c = cfg.hidden_channels
        pos_channels = 3 + 6 * cfg.n_fourier
        self.encode = torch.nn.Sequential(
            torch.nn.Linear(in_channels + pos_channels, c),
            get_activation(cfg.activation),
            torch.nn.Linear(c, c),
        )
        self.local = torch.nn.ModuleList(
            torch.nn.ModuleList(
                LocalBlock(c, cfg.conv_cfg, cfg.activation) for _ in range(cfg.n_local)
            )
            for _ in range(cfg.n_blocks)
        )
        self.uses_sparse_ops = LocalBlock.uses_sparse_ops(cfg.conv_cfg)
        self.far = torch.nn.ModuleList(
            StructureVirtualNode(c, len(self.structure_attrs), cfg.heads, cfg.activation)
            for _ in range(cfg.n_blocks)
        )
        self.decode = torch.nn.Sequential(
            torch.nn.Linear(c, c),
            get_activation(cfg.activation),
            torch.nn.Linear(c, out_channels),
        )

    @property
    def output_layer(self) -> torch.nn.Module:
        """The last layer, which gives the prediction."""
        return self.decode[-1]

    def forward(self, graph: pyg.data.Data) -> pyg.data.Data:
        """
        Args:
            graph (pyg.data.Data): The input graph.

        Returns:
            pyg.data.Data: A shallow copy of the graph with the prediction in `x`,
            of shape (N, out_channels).
        """
        if graph.coords.shape[-1] != 3:
            raise ValueError(
                f"VirtualNodeGNN needs 3D coords, got {graph.coords.shape[-1]} columns. For 2D, add a column of zeros."
            )
        ctx = GraphContext(graph, self.structure_attrs)
        h = self.encode(torch.cat([graph.x, ctx.pos_features(self.cfg.n_fourier)], dim=1))

        # Checkpointing keeps training memory small (a real mesh has ~10^4 nodes x 5C features)
        if self.training and torch.is_grad_enabled() and self.cfg.checkpointing:

            def run(f, *args):
                return checkpoint(f, *args, use_reentrant=False)

        else:

            def run(f, *args):
                return f(*args)

        # Built outside the checkpointed blocks, and only if the convolution needs it
        neighbours = ctx.ops if self.uses_sparse_ops else ctx.edge_index

        for local, far in zip(self.local, self.far, strict=True):
            for block in local:
                h = run(block, h, neighbours)
            h = run(far, h, ctx)

        graph = copy.copy(graph)
        graph.x = self.decode(h)
        return graph
