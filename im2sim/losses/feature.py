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

import torch

from im2sim.losses.mesh import _batch_vector, mean_per_graph
from im2sim.utils.pyg_ops import knn_interpolate


class KnnFeatureLoss(torch.nn.Module):
    """
    Computes the loss between features of two graphs using k-nearest neighbors interpolation based on their coordinates.
    This loss can be used to compare the features of a predicted graph against a ground truth graph when they are not in point-to-point correspondence.
    It is computed for each graph and averaged over the batch, so every graph counts the same.

    Args:
        mode (str): The type of loss to compute. Options are 'l1' for L1 loss and 'l2' for L2 loss. Default is 'l1'.
        k (int): The number of nearest neighbors to use for interpolation. Default is 3.
        attr (str): The attribute name in the graph data that contains the features to compare. Default is 'x'.
        channels (list or None): A list of channel indices to select from the features. If None, all channels are used. Default is None.

    Examples:

        .. code-block:: python

            loss_fn = KnnFeatureLoss(mode="l1", k=3, attr="pressure")
            loss = loss_fn(true_graph, pred_graph)
    """

    def __init__(self, mode="l1", k=3, attr="x", channels=None):
        super().__init__()
        if mode not in ["l1", "l2"]:
            raise ValueError("Mode must be either 'l1' or 'l2'.")
        self.mode = mode
        self.k = k
        self.attr = attr
        self.channels = channels

    def forward(self, true_graph, pred_graph):
        if not hasattr(true_graph, "coords") or not hasattr(pred_graph, "coords"):
            raise ValueError("Both true_graph and pred_graph must have 'coords' attribute.")

        if not hasattr(true_graph, self.attr) or not hasattr(pred_graph, self.attr):
            raise ValueError(f"Both true_graph and pred_graph must have '{self.attr}' attribute.")

        if getattr(true_graph, self.attr) is None or getattr(pred_graph, self.attr) is None:
            raise ValueError(
                f"Both true_graph and pred_graph must have non-None '{self.attr}' attribute."
            )

        c1 = true_graph.coords
        c2 = pred_graph.coords

        if self.channels is not None:
            f1 = getattr(true_graph, self.attr)[:, self.channels]
            f2 = getattr(pred_graph, self.attr)[:, self.channels]
        else:
            f1 = getattr(true_graph, self.attr)
            f2 = getattr(pred_graph, self.attr)

        b1, b2 = _batch_vector(true_graph), _batch_vector(pred_graph)

        f1_interp = knn_interpolate(f1, c1, c2, b1, b2, k=self.k)

        difference = f1_interp - f2
        error = difference.abs() if self.mode == "l1" else difference**2
        error = error.flatten(1).mean(dim=1)
        return mean_per_graph(error, b2, int(b2.max()) + 1).mean()
