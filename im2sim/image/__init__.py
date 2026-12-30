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

"""Image models, and the layers and losses to build and train them."""

from im2sim.configs.core import LayerConfig
from im2sim.configs.halfunet import HalfUNetConfig
from im2sim.configs.image_blocks import ImageConvBlockConfig
from im2sim.configs.reverse_halfunet import ReverseHalfUNetConfig
from im2sim.configs.unet import UNetConfig
from im2sim.layers.custom_image_layers import (
    ConditionedSqueezeExcite,
    DepthwiseConv,
    DepthwiseSeparableConv,
    EfficientChannelAttn,
    GhostConv,
    SqueezeExcite,
)
from im2sim.layers.image_blocks import ImageConvBlock
from im2sim.losses.confusion_losses import (
    ConfusionLoss,
    DiceLoss,
    FocalTverskyLoss,
    IoULoss,
    TverskyLoss,
)
from im2sim.losses.scores import dice_score
from im2sim.losses.ssim import SSIMLoss
from im2sim.models.halfunet import HalfUNet
from im2sim.models.reverse_halfunet import ReverseHalfUNet
from im2sim.models.unet import UNet

__all__ = [
    "ConditionedSqueezeExcite",
    "ConfusionLoss",
    "DepthwiseConv",
    "DepthwiseSeparableConv",
    "DiceLoss",
    "EfficientChannelAttn",
    "FocalTverskyLoss",
    "GhostConv",
    "HalfUNet",
    "HalfUNetConfig",
    "ImageConvBlock",
    "ImageConvBlockConfig",
    "IoULoss",
    "LayerConfig",
    "ReverseHalfUNet",
    "ReverseHalfUNetConfig",
    "SqueezeExcite",
    "SSIMLoss",
    "TverskyLoss",
    "UNet",
    "UNetConfig",
    "dice_score",
]
