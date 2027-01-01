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

"""The code of the layers. Import them from `im2sim.cnn`, `im2sim.gnn` or `im2sim.hybrid`."""

from im2sim.utils.moved import moved_names

__getattr__ = moved_names(
    __name__,
    {
        "ChannelDropout": "im2sim.gnn",
        "ConditionedSqueezeExcite": "im2sim.cnn",
        "DefaultGraphNorm": "im2sim.gnn",
        "DepthwiseConv": "im2sim.cnn",
        "DepthwiseSeparableConv": "im2sim.cnn",
        "DirectionalBlock": "im2sim.gnn",
        "DirectionalConv": "im2sim.gnn",
        "EdgeDropout": "im2sim.gnn",
        "EfficientChannelAttn": "im2sim.cnn",
        "FeatureRasterizer": "im2sim.hybrid",
        "GhostConv": "im2sim.cnn",
        "GraphActivation": "im2sim.gnn",
        "GraphContext": "im2sim.gnn",
        "GraphConvBlock": "im2sim.gnn",
        "GraphDropout": "im2sim.gnn",
        "GraphECA": "im2sim.gnn",
        "GraphSE": "im2sim.gnn",
        "ImageConvBlock": "im2sim.cnn",
        "LocalBlock": "im2sim.gnn",
        "MaskRasterizer": "im2sim.hybrid",
        "NodeDropout": "im2sim.gnn",
        "SparseOps": "im2sim.gnn",
        "SqueezeExcite": "im2sim.cnn",
        "StructVirtualNode": "im2sim.gnn as StructureVirtualNode",
        "TrilinearProjection": "im2sim.hybrid",
    },
)
