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
from im2sim.configs.simple_gnn import SimpleGNNConfig
from im2sim.layers.graph_blocks import GraphConvBlock
from im2sim.models.unet_base import resolve_config


class SimpleGNN(torch.nn.Module):
    """
    A graph network made of graph convolution blocks and an output layer.

    Args:
        in_channels (int): Number of channels of `graph.x`.
        out_channels (int): Number of predicted channels per node.
        cfg (SimpleGNNConfig): Configuration of the network, also available as `SimpleGNN.Config`.
            Default is `SimpleGNN.Config()`.

    Examples:

        .. code-block:: python

            cfg = SimpleGNN.Config(n_blocks=2, block_cfg=SimpleGNN.BlockConfig(hidden_channels=64))
            model = SimpleGNN(in_channels=32, out_channels=4, cfg=cfg)
            out_graph = model(graph)  # out_graph.x has shape (N, 4)
    """

    Config = SimpleGNNConfig
    BlockConfig = GraphConvBlockConfig
    LayerConfig = LayerConfig

    def __init__(self, in_channels: int, out_channels: int, cfg: SimpleGNNConfig | None = None):
        super().__init__()
        cfg = resolve_config(type(self), cfg)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.cfg = cfg

        hidden_channels = cfg.block_cfg.hidden_channels or in_channels
        input_layer = cfg.input_layer
        if input_layer is None:
            input_layer = cfg.n_blocks > 0 and self._adds_input(cfg.block_cfg, in_channels)
        self.input_layer = None
        if input_layer:
            self.input_layer = GraphConvBlock(
                in_channels, hidden_channels, cfg.block_cfg.to_single_block(inplace=False)
            )
            in_channels = hidden_channels
        self.blocks = torch.nn.Sequential(
            *(
                GraphConvBlock(
                    in_channels=in_channels if i == 0 else hidden_channels,
                    out_channels=hidden_channels,
                    cfg=cfg.block_cfg,
                )
                for i in range(cfg.n_blocks)
            )
        )
        self.output_layer = GraphConvBlock(
            in_channels=hidden_channels if cfg.n_blocks else in_channels,
            out_channels=out_channels,
            cfg=cfg.block_cfg.to_single_conv(inplace=False).mod(out_activation=cfg.out_activation),
        )

    @staticmethod
    def _adds_input(block_cfg, in_channels) -> bool:
        """Whether a block adds its input to layers with another number of channels."""
        if block_cfg.residual_type.lower().strip() == "concat":
            return False
        uses_input = any(
            0 in sources for sources in (block_cfg.residual_connections or {}).values()
        )
        return uses_input and in_channels != (block_cfg.hidden_channels or in_channels)

    def forward(self, graph: pyg.data.Data) -> pyg.data.Data:
        """
        Args:
            graph (pyg.data.Data): The input graph.

        Returns:
            pyg.data.Data: A copy of the graph with the prediction in `x`, of shape (N, out_channels).
        """
        if self.input_layer is not None:
            graph = self.input_layer(graph)
        return self.output_layer(self.blocks(graph))
