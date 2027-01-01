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

"""Scores to measure a result. They have no gradient, so they cannot be used as a loss."""

import torch


def dice_score(y_true: torch.Tensor, y_pred: torch.Tensor, threshold: float = 0.5) -> float:
    """
    Overlap of two masks: `1` if they are the same, and `0` if they do not overlap.

    Both are first turned into masks, so this is the score of the segmentation itself. `DiceLoss` works on the
    probabilities, so `1 - loss` is a different number.

    Args:
        y_true (torch.Tensor): The true mask.
        y_pred (torch.Tensor): The predicted mask or probabilities, of the same shape.
        threshold (float): Values above it are inside the mask. Default is `0.5`.

    Returns:
        float: The Dice score of all voxels together. Call it for each image and structure to get one score for each. It is `1`
        if both masks are empty.

    Example:

        .. code-block:: python

            score = dice_score(y_true, y_pred)
    """
    if y_true.shape != y_pred.shape:
        raise ValueError(
            "y_true and y_pred must have identical shapes. "
            f"Got {tuple(y_true.shape)} and {tuple(y_pred.shape)}."
        )
    true, pred = y_true > threshold, y_pred.to(y_true.device) > threshold
    size = (true.sum() + pred.sum()).item()
    return 2 * (true & pred).sum().item() / size if size else 1.0
