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
from collections.abc import Sequence

import torch
import torch_geometric as pyg
from torch.utils.checkpoint import checkpoint

from im2sim.configs.virtual_node import StructVNConfig
from im2sim.layers.virtual_node_layers import (
    GraphContext,
    LocalBlock,
    StructVirtualNode,
)
from im2sim.models.graph_decoders import SimpleGraphDecoder
from im2sim.utils.layer_util import get_activation


class StructVN(torch.nn.Module):
    """
    Graph network that propagates dense boundary conditions with one virtual node per structure.

    ``encode -> [local layers -> virtual-node exchange] x n_blocks -> decode``. The
    local layers are ``GATConv`` by default, and `cfg.conv_cfg` swaps in any other PyG graph
    convolution. ``DirectionalConv`` uses sparse-matmul layers on ``[h, mean, d_x h, d_y h, d_z h]``
    instead (see :class:`~im2sim.layers.virtual_node_layers.SparseOps`). It is worth trying when all
    meshes have a similar orientation: it sees differences along the x, y and z axes, so what it
    learns depends on how the meshes are aligned. Each virtual-node exchange pools
    the nodes of every structure (``structure_attrs``) into a virtual node, lets the virtual
    nodes interact, and broadcasts the result back with attention. Geometry enters through the
    node coordinates (``coords`` or ``pos``), normalised per graph and Fourier encoded, and, with
    ``DirectionalConv``, through the directional differences.

    Args:
        in_channels (int):
            Number of channels of `graph.x`, e.g. the dense boundary condition on the mesh.

        out_channels (int):
            Number of predicted channels per node.

        cfg (StructVNConfig):
            Configuration object that defines the parameters of the network.

        structure_attrs (Sequence[str]):
            Graph attributes holding the node indices of each structure, e.g. the wall and the
            caps. There is one virtual node per key. A node in several structures belongs to the
            last one.

    Examples:

        .. code-block:: python

            model = StructVN(
                in_channels=32,
                out_channels=4,
                cfg=StructVNConfig(),
                structure_attrs=["wall_index", "inlet_index", "outlet_index"],
            )
            out_graph = model(graph)  # out_graph.x has shape (N, 4)

        The graph must have `x`, `edge_index`, `coords` (or `pos`) and one index attribute per
        entry of `structure_attrs`. Batches of graphs are supported.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cfg: StructVNConfig,
        structure_attrs: Sequence[str],
    ):
        super().__init__()
        if isinstance(structure_attrs, str) or len(structure_attrs) == 0:
            raise ValueError(
                f"structure_attrs must be a non-empty sequence of graph attribute names, got {structure_attrs!r}."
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
            StructVirtualNode(c, len(self.structure_attrs), cfg.heads, cfg.activation)
            for _ in range(cfg.n_blocks)
        )
        self.decode = torch.nn.Sequential(
            torch.nn.Linear(c, c),
            get_activation(cfg.activation),
            torch.nn.Linear(c, out_channels),
        )

    def forward(self, graph: pyg.data.Data) -> pyg.data.Data:
        """
        Args:
            graph (pyg.data.Data): The input graph.

        Returns:
            pyg.data.Data: A shallow copy of the graph with the prediction in `x`,
            of shape (N, out_channels).
        """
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


class StructVNDecoder(SimpleGraphDecoder):
    """
    A graph decoder that uses a :class:`StructVN` in place of the graph convolution blocks of
    :class:`SimpleGraphDecoder`.

    It has the same forward signature, `(graph, projected_features)`, so it can be used as the
    `graph_decoder` of :class:`Im2SimBase`. The protocol options of the config
    (`protocol`, `pred_attr`, ...) work as for :class:`SimpleGraphDecoder`.

    Args:
        in_channels (int):
            Number of input channels for the network. This should match the number of channels in
            `graph.x` plus the number of channels in `projected_features`.
            If `cfg.pred_attr` is not `'x'`, `out_channels` is added automatically to account for the
            predicted/updated features that are concatenated to the input.

        out_channels (int):
            Number of output channels. This should match the number of channels in
            `graph.<pred_attr>` or `pred_channels` if they are specified.

        cfg (StructVNConfig):
            Configuration for the network and the protocol.

        structure_attrs (Sequence[str]):
            See :class:`StructVN`.

        graph_channels (int, optional):
            See :class:`SimpleGraphDecoder`.

    Examples:

        .. code-block:: python

            cfg = StructVNConfig(pred_attr="cfd")
            decoder = StructVNDecoder(
                in_channels=32,
                out_channels=4,
                cfg=cfg,
                structure_attrs=["wall_index", "inlet_index", "outlet_index"],
            )
            out_graph = decoder(graph)  # out_graph.cfd has shape (N, 4)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cfg: StructVNConfig,
        structure_attrs: Sequence[str],
        graph_channels: int | None = None,
    ):
        # Set first: the base class calls `_build_module` from its `__init__`
        self.structure_attrs = tuple(structure_attrs)
        super().__init__(in_channels, out_channels, cfg, graph_channels=graph_channels)

    def _build_module(
        self, in_channels: int, out_channels: int, cfg: StructVNConfig
    ) -> torch.nn.Module:
        return StructVN(in_channels, out_channels, cfg, self.structure_attrs)

    def _output_layer(self, module: StructVN) -> torch.nn.Module:
        return module.decode[-1]
