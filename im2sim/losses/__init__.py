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

"""The code of the losses. Import them from `im2sim.image`, `im2sim.graph` or `im2sim.hybrid`."""

from im2sim.utils.moved import moved_names

__getattr__ = moved_names(
    __name__,
    {
        "AspectRatioLoss": "im2sim.graph",
        "ChamferLoss": "im2sim.graph",
        "ConfusionLoss": "im2sim.image",
        "DiceLoss": "im2sim.image",
        "EdgeLengthDeviationLoss": "im2sim.graph",
        "FaceNormalLoss": "im2sim.graph as CapAlignmentLoss",
        "FocalTverskyLoss": "im2sim.image",
        "InversionLoss": "im2sim.graph",
        "IoULoss": "im2sim.image",
        "KnnFeatureLoss": "im2sim.graph",
        "SSIMLoss": "im2sim.image",
        "TverskyLoss": "im2sim.image",
    },
)
