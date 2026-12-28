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

"""The code of the layers. Import them from `im2sim.image`, `im2sim.graph` or `im2sim.hybrid`."""

from im2sim.utils.moved import moved_names

__getattr__ = moved_names(
    __name__,
    {
        "ChannelDropout": "im2sim.graph",
        "ConditionedSqueezeExcite": "im2sim.image",
        "DefaultGraphNorm": "im2sim.graph",
        "DepthwiseConv": "im2sim.image",
        "DepthwiseSeparableConv": "im2sim.image",
        "DirectionalBlock": "im2sim.graph",
        "DirectionalConv": "im2sim.graph",
        "EdgeDropout": "im2sim.graph",
        "EfficientChannelAttn": "im2sim.image",
        "FeatureRasterizer": "im2sim.hybrid",
        "GhostConv": "im2sim.image",
        "GraphActivation": "im2sim.graph",
        "GraphContext": "im2sim.graph",
        "GraphConvBlock": "im2sim.graph",
        "GraphDropout": "im2sim.graph",
        "GraphECA": "im2sim.graph",
        "GraphSE": "im2sim.graph",
        "ImageConvBlock": "im2sim.image",
        "LocalBlock": "im2sim.graph",
        "MaskRasterizer": "im2sim.hybrid",
        "NodeDropout": "im2sim.graph",
        "SparseOps": "im2sim.graph",
        "SqueezeExcite": "im2sim.image",
        "StructVirtualNode": "im2sim.graph",
        "TrilinearProjection": "im2sim.hybrid",
    },
)
