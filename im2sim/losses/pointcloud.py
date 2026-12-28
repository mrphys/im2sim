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

from im2sim.losses.mesh import MeshLoss, _batch_vector, mean_per_graph
from im2sim.utils.pyg_ops import knn


def _compute_batch_chamfer(y1, y2, b1=None, b2=None):
    """
    Chamfer distance of each graph in the batch, averaged over the graphs. Graphs that have no points
    on one of the two sides are left out.
    """
    if b1 is None:
        b1 = torch.zeros(y1.shape[0], dtype=torch.long, device=y1.device)
    if b2 is None:
        b2 = torch.zeros(y2.shape[0], dtype=torch.long, device=y2.device)

    matched = torch.unique(b1)[torch.isin(torch.unique(b1), torch.unique(b2))]
    if matched.numel() == 0:
        return (y2 * 0).sum()

    def directed(source, target, batch_source, batch_target):
        # nearest target of every source point, within the same graph
        ids, nearest = knn(x=target, y=source, batch_x=batch_target, batch_y=batch_source, k=1)
        distances = torch.linalg.norm(source[ids] - target[nearest], dim=-1)
        return mean_per_graph(distances, batch_source[ids], int(matched.max()) + 1)[matched]

    return (directed(y1, y2, b1, b2) + directed(y2, y1, b2, b1)).mean()


class ChamferLoss(MeshLoss):
    """
    Computes the Chamfer loss between two point clouds represented as graphs.
    It is computed for each graph and averaged over the batch, so every graph counts the same.

    Args:
        id_attr (str, optional):
            The key in the graph data that contains ids for points corresponding a specific structure.
            Set this if you want to compute the loss only for the surface or inlet etc.
            If None, the loss will be computed for all points in both graphs. Default is None.

    Examples:

        .. code-block:: python

            loss_fn = ChamferLoss(id_attr="wall_index")  # only the wall nodes
            loss = loss_fn(true_graph, pred_graph)
    """

    def __init__(self, id_attr: str = None):
        required_attrs = ["coords"]
        if id_attr is not None:
            required_attrs.append(id_attr)
        super().__init__(required_attrs=required_attrs, supervised=True)
        self.id_attr = id_attr

    def _compute_loss(self, true_graph, pred_graph):
        if self.id_attr is not None:
            true_ids = true_graph[self.id_attr]
            pred_ids = pred_graph[self.id_attr]
        else:
            true_ids = torch.arange(true_graph.coords.shape[0], device=true_graph.coords.device)
            pred_ids = torch.arange(pred_graph.coords.shape[0], device=pred_graph.coords.device)

        return _compute_batch_chamfer(
            y1=true_graph.coords[true_ids],
            y2=pred_graph.coords[pred_ids],
            b1=_batch_vector(true_graph)[true_ids],
            b2=_batch_vector(pred_graph)[pred_ids],
        )
