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

"""The code of the models. Import them from `im2sim.cnn`, `im2sim.gnn` or `im2sim.hybrid`."""

from im2sim.utils.moved import moved_names

__getattr__ = moved_names(
    __name__,
    {
        "HalfUNet": "im2sim.cnn",
        "Im2SimBase": "im2sim.hybrid as HybridModel",
        "Im2SimGen2": "im2sim.hybrid as HybridModel",
        "ReverseHalfUNet": "im2sim.cnn",
        "SimpleGraphDecoder": "im2sim.gnn as SimpleGNN and GraphPredictor",
        "StructVN": "im2sim.gnn as VirtualNodeGNN",
        "StructVNDecoder": "im2sim.gnn as VirtualNodeGNN and GraphPredictor",
        "UNet": "im2sim.cnn",
    },
)
