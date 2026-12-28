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

"""Building blocks for models that make their own graphs."""

import torch
import torch_geometric as pyg


def repeat_graph(graph: pyg.data.Data, batch_size: int) -> pyg.data.Batch:
    """
    A batch with several copies of the same graph, e.g. of a template.

    Args:
        graph (pyg.data.Data): The graph to repeat.
        batch_size (int): Number of copies.

    Examples:

        .. code-block:: python

            batch = repeat_graph(template_graph, batch_size=4)
    """
    return pyg.data.Batch.from_data_list([graph] * batch_size)


def contour_edges(sizes: int | list[int]) -> torch.Tensor:
    """
    The `edge_index` of closed contours. Every node is connected to the one before and after it.

    Args:
        sizes (int | list[int]): Number of nodes of every contour, which are numbered one after the other.

    Examples:

        .. code-block:: python

            edge_index = contour_edges([44, 50, 26])  # two lungs and the heart
    """
    sizes = [sizes] if isinstance(sizes, int) else list(sizes)
    edges, start = [], 0
    for n in sizes:
        if n < 3:
            raise ValueError(f"A closed contour needs at least 3 nodes, got {n}.")
        i = torch.arange(n)
        ring = torch.stack([i, (i + 1) % n]) + start
        edges += [ring, ring.flip(0)]
        start += n
    return torch.cat(edges, dim=1)


class GraphUnpool(torch.nn.Module):
    """
    Adds nodes to a graph. The features of the new nodes are averages of those of the old ones.

    All graphs in a batch must have the same nodes and edges. `x`, and `coords` if the graph has them, are
    interpolated. Other attributes are left out.

    Args:
        weights (torch.Tensor): Matrix of shape `(new nodes, old nodes)`. Each row has the weights of the old nodes in a
            new node, and should sum to 1.
        edge_index (torch.Tensor): Edges of the new graph, of shape `(2, E)`.

    Examples:

        .. code-block:: python

            # Three contours, from 22, 25 and 13 nodes to 44, 50 and 26
            unpool = GraphUnpool.from_contours([44, 50, 26])
            coarse_graph = torch_geometric.data.Data(
                x=torch.rand(60, 8), edge_index=contour_edges([22, 25, 13])
            )
            fine_graph = unpool(coarse_graph)  # x has shape (120, 8)
    """

    def __init__(self, weights: torch.Tensor, edge_index: torch.Tensor):
        super().__init__()
        if weights.dim() != 2 or int(edge_index.max()) >= weights.shape[0]:
            raise ValueError(
                f"weights must have one row per node of the new graph, got shape {tuple(weights.shape)} and edges "
                f"up to node {int(edge_index.max())}."
            )
        self.register_buffer("weights", weights.float())
        self.register_buffer("edge_index", edge_index)

    @staticmethod
    def coarse_sizes(sizes: list[int]) -> list[int]:
        """Number of nodes of every contour before `from_contours(sizes)`."""
        return [(n + 1) // 2 for n in sizes]

    @classmethod
    def from_contours(cls, sizes: list[int]) -> "GraphUnpool":
        """
        Put a new node between every two neighbours on closed contours.

        Args:
            sizes (list[int]): Number of nodes of every contour afterwards. Before, a contour has half of them, rounded up.
        """
        blocks = []
        for n, n_old in zip(sizes, cls.coarse_sizes(sizes), strict=True):
            block = torch.zeros(n, n_old)
            for i in range(n):
                block[i, i // 2] += 0.5
                block[i, (i + 1) // 2 % n_old] += 0.5
            blocks.append(block)
        return cls(torch.block_diag(*blocks), contour_edges(sizes))

    def forward(self, graph: pyg.data.Data) -> pyg.data.Batch:
        """
        Args:
            graph (pyg.data.Data): Graph, or batch of graphs, with the old number of nodes each.

        Returns:
            pyg.data.Batch: The graphs with the new nodes and edges.
        """
        n_new, n_old = self.weights.shape
        if graph.x.shape[0] % n_old:
            raise ValueError(
                f"Every graph must have {n_old} nodes, but there are {graph.x.shape[0]} nodes in total."
            )
        batch_size = graph.x.shape[0] // n_old
        out = repeat_graph(pyg.data.Data(edge_index=self.edge_index, num_nodes=n_new), batch_size)
        for name in ("x", "coords"):
            values = graph.get(name, None)
            if values is not None:
                weights = self.weights.to(values.dtype)
                out[name] = (weights @ values.unflatten(0, (batch_size, n_old))).flatten(0, 1)
        return out
