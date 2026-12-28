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

"""Graph and mesh models, and the layers and losses to build and train them."""

from im2sim.configs.core import LayerConfig
from im2sim.configs.graph_blocks import GraphConvBlockConfig
from im2sim.configs.simple_gnn import SimpleGNNConfig
from im2sim.configs.virtual_node import StructVNConfig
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
from im2sim.layers.graph_unpool import GraphUnpool, contour_edges, repeat_graph
from im2sim.layers.virtual_node_layers import (
    DirectionalBlock,
    DirectionalConv,
    GraphContext,
    LocalBlock,
    SparseOps,
    StructVirtualNode,
)
from im2sim.losses.feature import KnnFeatureLoss
from im2sim.losses.mesh import (
    AspectRatioLoss,
    EdgeLengthDeviationLoss,
    FaceNormalLoss,
    InversionLoss,
)
from im2sim.losses.pointcloud import ChamferLoss
from im2sim.models.graph_predictor import GraphPredictor
from im2sim.models.simple_gnn import SimpleGNN
from im2sim.models.struct_vn import StructVN

__all__ = [
    "AspectRatioLoss",
    "ChamferLoss",
    "ChannelDropout",
    "contour_edges",
    "DefaultGraphNorm",
    "DirectionalBlock",
    "DirectionalConv",
    "EdgeDropout",
    "EdgeLengthDeviationLoss",
    "FaceNormalLoss",
    "GraphActivation",
    "GraphContext",
    "GraphConvBlock",
    "GraphConvBlockConfig",
    "GraphDropout",
    "GraphECA",
    "GraphPredictor",
    "GraphSE",
    "GraphUnpool",
    "InversionLoss",
    "KnnFeatureLoss",
    "LayerConfig",
    "LocalBlock",
    "NodeDropout",
    "repeat_graph",
    "SimpleGNN",
    "SimpleGNNConfig",
    "SparseOps",
    "StructVirtualNode",
    "StructVN",
    "StructVNConfig",
]
