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

"""The code of the configs. Import them from `im2sim.cnn`, `im2sim.gnn` or `im2sim.hybrid`."""

from im2sim.utils.moved import moved_names

__getattr__ = moved_names(
    __name__,
    {
        "GraphConvBlockConfig": "im2sim.gnn",
        "HalfUNetConfig": "im2sim.cnn",
        "ImageConvBlockConfig": "im2sim.cnn",
        "LayerConfig": "im2sim.cnn or im2sim.gnn",
        "ReverseHalfUNetConfig": "im2sim.cnn",
        "SimpleGraphDecoderConfig": "im2sim.gnn as SimpleGNNConfig",
        "StructVNConfig": "im2sim.gnn as VirtualNodeGNNConfig",
        "UNetConfig": "im2sim.cnn",
    },
)
