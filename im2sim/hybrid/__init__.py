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

"""Models that predict on a graph from an image, and the layers that connect the two."""

from im2sim.configs.published_hybrids import (
    HybridGNetConfig,
    Image2FlowConfig,
    MeshDeformNetConfig,
)
from im2sim.layers.projections import TrilinearProjection, sample_image
from im2sim.layers.rasterization import FeatureRasterizer, MaskRasterizer
from im2sim.models.hybrid import HybridModel
from im2sim.models.hybridgnet import HybridGNet
from im2sim.models.image2flow import Image2Flow
from im2sim.models.meshdeformnet import MeshDeformNet

__all__ = [
    "FeatureRasterizer",
    "HybridGNet",
    "HybridGNetConfig",
    "HybridModel",
    "Image2Flow",
    "Image2FlowConfig",
    "MaskRasterizer",
    "MeshDeformNet",
    "MeshDeformNetConfig",
    "sample_image",
    "TrilinearProjection",
]
