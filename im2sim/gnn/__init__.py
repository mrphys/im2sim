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

"""Graph and mesh models, and the layers to build them. The losses are in `im2sim.losses`."""

from im2sim.configs.core import LayerConfig
from im2sim.configs.graph_blocks import GraphConvBlockConfig
from im2sim.configs.simple_gnn import SimpleGNNConfig
from im2sim.configs.virtual_node import VirtualNodeGNNConfig
from im2sim.layers.custom_graph_layers import (
    ChannelDropout,
    DefaultGraphNorm,
    EdgeDropout,
    GraphActivation,
    GraphDropout,
    GraphECA,
    GraphSE,
    NodeDropout,
)
from im2sim.layers.graph_blocks import GraphConvBlock
from im2sim.layers.virtual_node_layers import (
    DirectionalBlock,
    DirectionalConv,
    GraphContext,
    LocalBlock,
    SparseOps,
    StructureVirtualNode,
)
from im2sim.models.graph_predictor import GraphPredictor
from im2sim.models.simple_gnn import SimpleGNN
from im2sim.models.virtual_node_gnn import VirtualNodeGNN

__all__ = [
    "ChannelDropout",
    "DefaultGraphNorm",
    "DirectionalBlock",
    "DirectionalConv",
    "EdgeDropout",
    "GraphActivation",
    "GraphContext",
    "GraphConvBlock",
    "GraphConvBlockConfig",
    "GraphDropout",
    "GraphECA",
    "GraphPredictor",
    "GraphSE",
    "LayerConfig",
    "LocalBlock",
    "NodeDropout",
    "SimpleGNN",
    "SimpleGNNConfig",
    "SparseOps",
    "StructureVirtualNode",
    "VirtualNodeGNN",
    "VirtualNodeGNNConfig",
]
