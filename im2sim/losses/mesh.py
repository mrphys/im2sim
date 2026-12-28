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

from abc import ABC, abstractmethod
from itertools import combinations

import torch
import torch.nn.functional as F


def _batch_vector(graph) -> torch.Tensor:
    """The graph's batch vector, or zeros (a single graph) if it is not batched."""
    batch = getattr(graph, "batch", None)
    if batch is None:
        return torch.zeros(graph.coords.shape[0], dtype=torch.long, device=graph.coords.device)
    return batch


def compute_edge_lengths(points: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    """
    Computes the Euclidean length of each edge in a mesh.

    Args:
        points (torch.Tensor): Node coordinate tensor of shape (N, D) where N
            is the number of nodes and D is the spatial dimensionality
            (e.g. 3 for 3D meshes).
        edges (torch.Tensor): Edge index tensor of shape (2, E) where E is the
            number of edges. Each column represents an edge as a pair of node
            indices [src, dst].

    Returns:
        distances (torch.Tensor): A tensor of shape (E,) containing the
            length of each edge.

    Example:

        .. code-block:: python

            # 4 nodes in 3D space
            points = torch.tensor([[0.0, 0.0, 0.0],
                                   [1.0, 0.0, 0.0],
                                   [1.0, 1.0, 0.0],
                                   [0.0, 1.0, 1.0]])

            # 3 edges connecting the nodes
            edges = torch.tensor([[0, 1, 2],
                                  [1, 2, 3]])

            distances = compute_edge_lengths(points, edges)

            # distances will be a tensor of shape (3,) containing the lengths of the edges
    """
    coords = points[edges]
    distances = torch.linalg.norm(coords[0] - coords[1], dim=-1)
    return distances


class MeshLoss(torch.nn.Module, ABC):
    """
    Base class for mesh loss computation.

    Args:
        required_attrs (list[str] | None): List of attributes that must be present in the input graphs for loss computation. `coords` is always added. Default is `None`.
        supervised (bool): If `True`, both true and predicted graphs are required to have the specified attributes. If `False`, only the predicted graph is required to have the specified attributes. Default is `True`.
    """

    def __init__(self, required_attrs=None, supervised=True):
        super().__init__()
        self.supervised = supervised
        self.required_attrs = list(required_attrs or []) + ["coords"]

    def forward(self, true_graph, pred_graph):
        """
        Computes the loss between the ground truth and predicted graphs.

        Args:
            true_graph (torch_geometric.data.Data): The ground truth graph.
            pred_graph (torch_geometric.data.Data): The predicted graph.
        """
        self._prepare_graphs(true_graph, pred_graph)
        return self._compute_loss(true_graph, pred_graph)

    def _prepare_graphs(self, true_graph, pred_graph):
        """
        Prepares the input graphs for loss computation.
        This method can be overridden in subclasses to perform any necessary preprocessing on the graphs before computing the loss.

        Args:
            true_graph (torch_geometric.data.Data): The ground truth graph.
            pred_graph (torch_geometric.data.Data): The predicted graph.
        """
        for attr in self.required_attrs:
            if self.supervised and (not hasattr(true_graph, attr) or not hasattr(pred_graph, attr)):
                raise ValueError(
                    f"Both true_graph and pred_graph must have '{attr}' attribute for supervised loss computation."
                )
            elif not self.supervised and not hasattr(pred_graph, attr):
                raise ValueError(f"pred_graph must have '{attr}' attribute.")

            if self.supervised and (
                getattr(true_graph, attr) is None or getattr(pred_graph, attr) is None
            ):
                raise ValueError(
                    f"Both true_graph and pred_graph must have '{attr}' attribute for supervised loss computation."
                )
            elif not self.supervised and getattr(pred_graph, attr) is None:
                raise ValueError(f"pred_graph must have '{attr}' attribute.")

    @abstractmethod
    def _compute_loss(self, true_graph, pred_graph):
        """
        Computes the loss between the ground truth and predicted graphs.
        This method should be implemented in subclasses to define the specific loss computation.

        Args:
            true_graph (torch_geometric.data.Data): The ground truth graph.
            pred_graph (torch_geometric.data.Data): The predicted graph.
        """
        raise NotImplementedError("Subclasses must implement this method.")


class EdgeLengthDeviationLoss(MeshLoss):
    """
    Computes the edge length deviation loss between two graphs.
    The edge deviation is defined as the standard deviation of the edge lenghths divided by the mean edge length.

    The loss is calculated as the squared difference between the edge length deviations of the two graphs, with a ReLU activation to ensure non-negativity.
    It is computed for each graph and averaged over the batch.

    Args:
        supervised (bool):
            If `True`, the difference in edge length deviations between the true and predicted graphs is computed.
            If `False`, only the edge length deviation of the predicted graph is computed. Default is `True`.

    .. note:
        The forward() method accepts 2 PyG graphs: true graph and pred_graph (see `im2sim.losses.MeshLoss`).
        If supervised is False, the true graph is not used for loss computation.

        For the edge length deviation loss, the graph objects only need to have the `coords` and `edge_index` attributes.

    Example:

        For supervised training:

        .. code-block:: python

            edge_criterion = EdgeLengthDeviationLoss()
            edge_loss = edge_criterion(true_graph, pred_graph)

        For unsupervised training:

        .. code-block:: python

            edge_criterion = EdgeLengthDeviationLoss(supervised=False)
            edge_loss = edge_criterion(None, pred_graph)

    """

    def __init__(self, supervised=True):
        """"""
        super().__init__(required_attrs=["edge_index"], supervised=supervised)

    def _compute_loss(self, true_graph, pred_graph):
        if self.supervised:
            return edge_length_deviation_loss(true_graph, pred_graph)
        else:
            return _edge_length_deviation(
                pred_graph.coords, pred_graph.edge_index, getattr(pred_graph, "batch", None)
            ).mean()


def edge_length_deviation_loss(gr1, gr2):
    """
    Computes the edge length deviation loss between two graphs.
    The loss is calculated as the squared difference between the edge length deviations of the two graphs, with a ReLU activation to ensure non-negativity.

    Args:
        gr1 (torch_geometric.data.Data): The ground truth graph, containing `coords` and `edge_index`.
        gr2 (torch_geometric.data.Data): The predicted graph, containing `coords` and `edge_index`.

    Returns:
        torch.Tensor: `relu(ed2 - ed1) ** 2`, where `ed1` and `ed2` are the edge length deviations of `gr1` and `gr2`.
    """
    ed1 = _edge_length_deviation(gr1.coords, gr1.edge_index, getattr(gr1, "batch", None))
    ed2 = _edge_length_deviation(gr2.coords, gr2.edge_index, getattr(gr2, "batch", None))
    return (F.relu(ed2 - ed1) ** 2).mean()


def _edge_length_deviation(points, edges, batch=None):
    """Edge length deviation: a scalar, or one value per graph if `batch` is given."""
    if batch is None:
        lengths = compute_edge_lengths(points, edges)
        if lengths.numel() < 2:
            return points.sum() * 0.0  # no spread to measure: std() would be NaN
        return lengths.std() / (lengths.mean() + 1e-8)
    edge_batch = batch[edges[0]]
    return torch.stack(
        [
            _edge_length_deviation(points, edges[:, edge_batch == i])
            for i in range(int(batch.max()) + 1)
        ]
    )


class AspectRatioLoss(MeshLoss):
    """
    Computes the aspect ratio loss for tetrahedral meshes, which is a measure of skewness or distortion of the tetrahedra in the mesh.
    The aspect ratio is defined as the mean ratio of the maximum edge length to the mean edge length of all tetrahedra in the mesh.

    The loss is calculated as the squared difference between the aspect ratios of the true and predicted graphs, with a ReLU activation to ensure non-negativity.
    It is computed for each graph and averaged over the batch.

    Args:
        cell_attr (str): The key in the graph data object that corresponds to the tetrahedral cells.
                        This is used to select the appropriate cells for computing the aspect ratio loss.
                        The cell ids should be in the shape of [4, num_cells] for tetrahedral meshes.
        supervised (bool):
            If `True`, the difference in aspect ratios between the true and predicted graphs is computed.
            If `False`, only the aspect ratio of the predicted graph is computed. Default is `True`.

    .. note:
        The forward() method accepts 2 PyG graphs: true graph and pred_graph (see `im2sim.losses.MeshLoss`).
        If supervised is False, the loss is the mean aspect ratio of the predicted graph.

        For the aspect ratio loss, the graph objects need to have `coords` and a cell_index attribute corresponding to `cell_attr` of shape [4, n_cells] to store the ids of each tetrahedron.
        See `im2sim.mesh_ops.get_structure_cells` to generate the cell_index attribute from a tetrahedral mesh.

    Example:



        For supervised training:

        .. code-block:: python

            skewness_criterion = AspectRatioLoss(cell_attr = 'volume_cell_index')
            skew_loss = skewness_criterion(true_graph, pred_graph)

        For unsupervised training:

        .. code-block:: python

            skewness_criterion = AspectRatioLoss(cell_attr = 'volume_cell_index', supervised=False)
            skew_loss = skewness_criterion(None, pred_graph)
    """

    def __init__(self, cell_attr, supervised=True):
        super().__init__(required_attrs=[cell_attr], supervised=supervised)
        self.cell_attr = cell_attr

    def _compute_loss(self, true_graph, pred_graph):
        if self.supervised:
            return aspect_ratio_loss(true_graph, pred_graph, self.cell_attr)
        else:
            return _aspect_ratio(
                pred_graph.coords, pred_graph[self.cell_attr], _batch_vector(pred_graph)
            ).mean()


def aspect_ratio_loss(gr1, gr2, cell_attr):
    ar1 = _aspect_ratio(gr1.coords, gr1[cell_attr], _batch_vector(gr1))
    ar2 = _aspect_ratio(gr2.coords, gr2[cell_attr], _batch_vector(gr2))
    return (F.relu(ar2 - ar1) ** 2).mean()


def _aspect_ratio(x, cells, batch=None):
    """Mean aspect ratio: a scalar, or one value per graph (0 without cells) if `batch` is given."""
    tet_vertices = x[cells, :]
    vert_ids = list(combinations(range(4), 2))
    edge_coords = tet_vertices[vert_ids, :]
    distances = torch.linalg.norm(edge_coords[:, 0, :, :] - edge_coords[:, 1, :, :], dim=-1)
    # collapsed tetrahedra have a zero mean edge length
    aspect_ratio = distances.max(0).values / distances.mean(0).clamp(min=1e-8)
    if batch is None:
        return aspect_ratio.mean()
    n_graphs = int(batch.max()) + 1
    cell_batch = batch[cells[0]]
    total = aspect_ratio.new_zeros(n_graphs).index_add(0, cell_batch, aspect_ratio)
    return total / torch.bincount(cell_batch, minlength=n_graphs).clamp(min=1)


class FaceNormalLoss(MeshLoss):
    """
    Computes the face normal loss for triangular meshes. The loss is a combination of two components: consistency and similarity.
    The consistency component measures the standard deviation of the face normals within each graph to enforce a flat surface,
    while the similarity component measures the difference between the mean face normals of the true and predicted graphs.
    Both are averaged over the graphs in the batch.

    Args:
        face_attr (str): The key in the graph data object that corresponds to the triangular faces.
                        This is used to select the appropriate faces for computing the face normal loss.
                        The face ids should be in the shape of [3, num_faces] for triangular meshes.
        supervised (bool):
            If `True`, the difference in face normals between the true and predicted graphs is computed.
            If `False`, only the face normal consistency of the predicted graph is computed. Default is `True`.

    .. note:
        The forward() method accepts 2 PyG graphs: true graph and pred_graph (see `im2sim.losses.MeshLoss`).
        If supervised is False, the loss is the face normal consistency of the predicted graph.

        For the face normal loss, the graph objects need to have `coords` and a face_index attribute corresponding to `face_attr` of shape [3, n_faces] to store the ids of each triangle face.
        See `im2sim.mesh_ops.get_structure_cells` to generate the face_index attribute from a mesh.

    """

    def __init__(self, face_attr, supervised=True):
        super().__init__(required_attrs=[face_attr], supervised=supervised)
        self.face_attr = face_attr

    def _compute_loss(self, true_graph, pred_graph):
        if self.supervised:
            return face_norm_loss(true_graph, pred_graph, self.face_attr)
        else:
            return face_norm_consistency(pred_graph, self.face_attr)


def _face_norm(face_verts):
    side1 = face_verts[1] - face_verts[0]
    side2 = face_verts[2] - face_verts[0]

    norm_vec = torch.cross(side1, side2, dim=-1)
    unit_norm = norm_vec / (torch.norm(norm_vec, dim=-1, keepdim=True) + 1e-8)
    return unit_norm


def face_norm_consistency(graph, face_attr):
    norm = _face_norm(graph.coords[graph[face_attr], :])
    batch = _batch_vector(graph)[graph[face_attr][0]]
    consistency = torch.Tensor([0.0]).to(norm.device)
    for b in torch.unique(batch).tolist():
        mask = batch == b
        if mask.sum() < 2:  # the standard deviation of a single face normal is undefined
            continue
        consistency += torch.norm(norm[mask].std(0))
    return consistency / (int(_batch_vector(graph).max()) + 1)


def face_norm_loss(true_graph, pred_graph, face_attr):
    # x:[N,3], f:[3,M], norm: [3,M,3]
    norm1 = _face_norm(true_graph.coords[true_graph[face_attr], :])
    norm2 = _face_norm(pred_graph.coords[pred_graph[face_attr], :])

    batch1 = _batch_vector(true_graph)[true_graph[face_attr][0]]
    batch2 = _batch_vector(pred_graph)[pred_graph[face_attr][0]]

    consistency = torch.Tensor([0.0]).to(norm1.device)
    similarity = torch.Tensor([0.0]).to(norm1.device)

    for b in torch.unique(batch1).tolist():
        mask1 = batch1 == b
        mask2 = batch2 == b
        if mask1.sum() == 0 or mask2.sum() == 0:
            continue
        if mask2.sum() >= 2:  # the standard deviation of a single face normal is undefined
            consistency += torch.norm(norm2[mask2].std(0))
        similarity += torch.norm(norm1[mask1].mean(0) - norm2[mask2].mean(0))

    return (consistency + similarity) / (int(_batch_vector(pred_graph).max()) + 1)


class InversionLoss(MeshLoss):
    """
    Penalises tetrahedra that are nearly flat or inverted, compared with the template mesh.

    Each predicted tetrahedron is compared with the same tetrahedron of the template. The loss is the mean of
    `relu(min_fraction - V / V_template)`, where `V` is the signed volume. It is zero while every tetrahedron keeps at
    least `min_fraction` of its template volume, and has the same value in any units.

    Args:
        cell_attr (str): The key in the graph data object that corresponds to the tetrahedral cells.
                        This is used to select the appropriate cells for computing the inversion loss.
                        The cell ids should be in the shape of [4, num_cells] for tetrahedral meshes.
        template (torch_geometric.data.Data): The template graph, with `coords` and `cell_attr`. Its coordinates must be in
                        the same units as those of the predicted graphs.
        min_fraction (float): The fraction of its template volume below which a tetrahedron is penalised. `0` only
                        penalises inverted tetrahedra. Default is `0.1`.

    .. note:
        The forward() method accepts 2 PyG graphs: true graph and pred_graph (see `im2sim.losses.MeshLoss`) but only uses the pred_graph for this loss.

        The predicted graphs must have the connectivity of the template, with the tetrahedra in the same order. A batch can hold any number of them.
        See `im2sim.mesh_ops.get_structure_cells` to generate the cell_index attribute from a tetrahedral mesh.

    Example:

        .. code-block:: python

            inversion_criterion = InversionLoss("volume_cell_index", template_graph)
            inversion_loss = inversion_criterion(None, pred_graph)
    """

    def __init__(self, cell_attr: str, template, min_fraction: float = 0.1):
        super().__init__(required_attrs=[cell_attr], supervised=False)
        self._prepare_graphs(None, template)
        volumes = tet_det(template.coords.detach(), template[cell_attr]) / 6.0
        if volumes.numel() == 0 or not (volumes > 0).all():
            raise ValueError(
                f"All tetrahedra in template['{cell_attr}'] must have a positive volume, but "
                f"{int((~(volumes > 0)).sum())} of {volumes.numel()} do not."
            )
        self.cell_attr = cell_attr
        self.min_fraction = min_fraction
        # Not part of the state dict: it is derived from the template
        self.register_buffer("template_volumes", volumes.clone(), persistent=False)

    def _compute_loss(self, true_graph, pred_graph):
        return inversion_loss(
            pred_graph.coords, pred_graph[self.cell_attr], self.template_volumes, self.min_fraction
        )


def tet_det(x, cells):
    """Return signed 6*volume per tet (scalar triple product)."""

    a = x[cells[0]]
    b = x[cells[1]]
    c = x[cells[2]]
    d = x[cells[3]]

    e1 = b - a
    e2 = c - a
    e3 = d - a

    det = (torch.linalg.cross(e1, e2) * e3).sum(-1)  # signed det(D) = signed 6V
    return det


def inversion_loss(x, cells, template_volumes, min_fraction=0.1):
    """
    Mean of `relu(min_fraction - V / V_template)` over the tetrahedra.

    Args:
        x (torch.Tensor): Node coordinates of shape [n_nodes, 3].
        cells (torch.Tensor): Tetrahedra of shape [4, n_cells], for one or more copies of the template.
        template_volumes (torch.Tensor): Volumes of the template tetrahedra, in the same order as `cells`.
        min_fraction (float): The fraction of its template volume below which a tetrahedron is penalised.
    """
    n_cells, n_template = cells.shape[1], len(template_volumes)
    if n_cells == 0 or n_cells % n_template != 0:
        raise ValueError(
            f"The predicted graphs have {n_cells} tetrahedra, which is not a multiple of the "
            f"{n_template} in the template. They must have the connectivity of the template."
        )
    volumes = (tet_det(x, cells) / 6.0).reshape(-1, n_template)
    return F.relu(min_fraction - volumes / template_volumes.to(volumes)).mean()


if __name__ == "__main__":
    from torch_geometric.data import Data

    # Create a simple tetrahedral mesh graph
    coords = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.5, 0.5, 1.0]], dtype=torch.float32
    )
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)
    cells = torch.tensor([[0, 1, 2, 3]], dtype=torch.long).T

    graph = Data(coords=coords, edge_index=edge_index, cells=cells)

    # Create a predicted graph with inverted tetrahedron
    pred_coords = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, -1.0, 0.0], [0.5, -0.5, -1.0]], dtype=torch.float32
    )
    pred_graph = Data(coords=pred_coords, edge_index=edge_index, cells=cells)

    # Compute inversion loss
    inv_loss = EdgeLengthDeviationLoss(supervised=True)
    loss_value = inv_loss(graph, pred_graph=pred_graph)
