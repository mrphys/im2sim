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

import warnings
from abc import ABC, abstractmethod

import torch
import torch_geometric as pyg


def _warn_if_not_offset_in_batch(graph: pyg.data.Data, key: str) -> None:
    """
    PyG only offsets the node ids of a batch for attributes whose name contains ``index``. Ids stored
    under other names silently point at the nodes of the first graph.
    """
    if (getattr(graph, "num_graphs", None) or 1) > 1 and "index" not in key:
        warnings.warn(
            f"'{key}' holds node ids in a batch of graphs, but PyG only offsets the ids of "
            f"attributes with 'index' in their name. Rename it, e.g. '{key}_index'.",
            stacklevel=3,
        )


def _get_selected_nodes(
    graph: pyg.data.Data, include_ids: list[str] = None, exclude_ids: list[str] = None
) -> torch.Tensor:
    """
    Helper function to get the selected nodes based on include_ids and exclude_ids.

    Args:
        graph (pyg.data.Data): The input graph data.
        include_ids (list[str], optional): List of keys in the graph to include. If provided, only nodes corresponding to these keys will be selected.
        exclude_ids (list[str], optional): List of keys in the graph to exclude. If provided, nodes corresponding to these keys will be excluded.
            Ignored when ``include_ids`` is provided.

    Returns:
        torch.Tensor: Indices of the selected nodes.
    """

    def get_ids_from_keys(keys):
        ids = []
        for id_key in keys:
            if id_key in graph:
                _warn_if_not_offset_in_batch(graph, id_key)
                ids.append(graph[id_key])
            else:
                raise ValueError(f"ID key '{id_key}' not found in graph.")
        return torch.cat(ids, dim=0).unique()

    if include_ids is not None:
        ids = get_ids_from_keys(include_ids)

    elif exclude_ids is not None:
        excluded = get_ids_from_keys(exclude_ids)
        keep = torch.ones(graph.num_nodes, dtype=torch.bool, device=excluded.device)
        keep[excluded] = False
        ids = keep.nonzero().squeeze(1)

    else:
        ids = torch.arange(graph.num_nodes)

    return ids


class _GraphFeatureWrapper(torch.nn.Module, ABC):
    """
    Base class for graph feature wrappers.

    The wrapped module is applied to a graph and its output is written to
    ``graph.<pred_feature_key>`` for the selected nodes and channels.

    Subclasses define how the predicted values are written.
    """

    def __init__(
        self,
        module: torch.nn.Module,
        in_channels: int,
        out_channels: int,
        pred_feature_key: str = "x",
        pred_feature_channels: list[int] | None = None,
        include_ids: list[str] | None = None,
        exclude_ids: list[str] | None = None,
        coord_scale: float | str | None = "auto",
    ):
        super().__init__()

        if coord_scale == "auto":
            if pred_feature_key != "coords":
                coord_scale = None  # nothing to scale
        elif coord_scale is not None:
            if isinstance(coord_scale, str):
                raise ValueError(
                    f"coord_scale must be a number, 'auto' or None, got '{coord_scale}'."
                )
            if pred_feature_key != "coords":
                raise ValueError(
                    f"coord_scale needs pred_feature_key='coords', got '{pred_feature_key}'."
                )
            if not coord_scale > 0:
                raise ValueError(f"coord_scale must be positive, got {coord_scale}.")

        if include_ids is not None and exclude_ids is not None:
            print(
                "Warning: Both include_ids and exclude_ids are provided. "
                "Only include_ids will be used."
            )

        self.module = module
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.pred_feature_key = pred_feature_key
        self.pred_feature_channels = pred_feature_channels
        self.include_ids = include_ids
        self.exclude_ids = exclude_ids
        self.coord_scale = coord_scale

    def _get_coord_scale(self, graph: pyg.data.Data) -> torch.Tensor | float | None:
        """The value to divide the coordinates by: `None`, a number, or one value per node."""
        if self.coord_scale != "auto":
            return self.coord_scale

        # Largest absolute coordinate of each graph, so the result does not depend on the batch
        size = graph.coords.detach().abs().amax(dim=-1)
        batch = graph.batch
        if batch is None:
            batch = torch.zeros(size.shape[0], dtype=torch.long, device=size.device)
        n_graphs = int(batch.max()) + 1 if batch.numel() > 0 else 0
        scale = size.new_zeros(n_graphs).scatter_reduce(0, batch, size, "amax")
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        return scale[batch, None]

    def _prepare_graph(
        self,
        in_graph: pyg.data.Data,
    ) -> tuple[pyg.data.Data, pyg.data.Data, torch.Tensor, list[int], torch.Tensor | float | None]:
        """
        Prepare the input and output graphs before applying the module.

        Returns:
            graph:
                Graph passed to the wrapped module.
            out_graph:
                Clone of the input graph that will receive the result.
            selected_nodes:
                Node indices to update.
            pred_feature_channels:
                Channels to update.
            coord_scale:
                Scale of the coordinates, or `None`.
        """
        graph = in_graph.clone()
        out_graph = in_graph.clone()

        # Create the prediction feature if it does not already exist.
        if self.pred_feature_key not in graph:
            graph[self.pred_feature_key] = torch.zeros(
                (graph.num_nodes, self.out_channels),
                device=graph.x.device,
                dtype=graph.x.dtype,
            )

            out_graph[self.pred_feature_key] = torch.zeros(
                (graph.num_nodes, self.out_channels),
                device=graph.x.device,
                dtype=graph.x.dtype,
            )

        # Determine which prediction channels are being operated on.
        if self.pred_feature_channels is None:
            pred_feature_channels = list(range(self.out_channels))
        else:
            pred_feature_channels = self.pred_feature_channels

        # Determine which nodes are being operated on.
        selected_nodes = _get_selected_nodes(
            graph,
            self.include_ids,
            self.exclude_ids,
        )

        coord_scale = self._get_coord_scale(graph)

        # If predicting/updating a feature other than x, provide the
        # selected existing feature channels as input to the module.
        if self.pred_feature_key != "x":
            features = graph[self.pred_feature_key][:, pred_feature_channels]
            if coord_scale is not None:
                features = features / coord_scale
            graph.x = torch.cat([graph.x, features], dim=-1)

        return (
            graph,
            out_graph,
            selected_nodes,
            pred_feature_channels,
            coord_scale,
        )

    @abstractmethod
    def _write_output(
        self,
        out_graph: pyg.data.Data,
        output: torch.Tensor,
        selected_nodes: torch.Tensor,
        pred_feature_channels: list[int],
    ) -> pyg.data.Data:
        """Write the module output into the output graph."""

    def forward(self, in_graph: pyg.data.Data) -> pyg.data.Data:
        graph, out_graph, selected_nodes, pred_feature_channels, coord_scale = self._prepare_graph(
            in_graph
        )

        output = self.module(graph)
        # under autocast the module can return half precision
        output.x = output.x.to(out_graph[self.pred_feature_key].dtype)
        if coord_scale is not None:
            output.x = output.x * coord_scale

        return self._write_output(
            out_graph,
            output,
            selected_nodes,
            pred_feature_channels,
        )


class GraphUpdater(_GraphFeatureWrapper):
    """
    Apply a graph module to update existing graph features.

    The update is:

        graph.<pred_feature_key>[selected_nodes, pred_feature_channels] += module(graph).x[selected_nodes]

    If ``pred_feature_key`` does not exist, it is initialized to zeros. If ``pred_feature_key`` is not
    ``'x'``, the current values of the updated channels are concatenated to ``graph.x`` before it is
    passed to the module.

    Args:
        module:
            Graph module used to generate the update. Must take and return a graph.

        in_channels:
            Number of input channels of the module.

        out_channels:
            Number of output channels of the module.

        pred_feature_key:
            Graph attribute containing the features to update.

        pred_feature_channels:
            Channels of the feature to update. If ``None``, all channels
            are used.

        include_ids:
            Graph keys identifying nodes to include.

        exclude_ids:
            Graph keys identifying nodes to exclude. Ignored when
            ``include_ids`` is provided.

        coord_scale:
            Coordinates are divided by it before they enter the module, and the module's output is
            multiplied by it. ``"auto"`` uses the largest absolute coordinate of each graph, and
            ``None`` turns scaling off. Only used with ``pred_feature_key="coords"``.
    """

    def _write_output(
        self,
        out_graph: pyg.data.Data,
        output: torch.Tensor,
        selected_nodes: torch.Tensor,
        pred_feature_channels: list[int],
    ) -> pyg.data.Data:

        out_graph[self.pred_feature_key][
            selected_nodes[:, None],
            pred_feature_channels,
        ] += output.x[selected_nodes]

        return out_graph


class GraphPredictor(_GraphFeatureWrapper):
    """
    Apply a graph module to predict graph features.

    The prediction is:

        graph.<pred_feature_key>[selected_nodes, pred_feature_channels] = module(graph).x[selected_nodes]

    If ``pred_feature_key`` does not exist, it is initialized to zeros. If ``pred_feature_key`` is not
    ``'x'``, the current values of the predicted channels are concatenated to ``graph.x`` before it is
    passed to the module.

    Args:
        module:
            Graph module used to predict the features. Must take and return a graph.

        in_channels:
            Number of input channels of the module.

        out_channels:
            Number of output channels of the module.

        pred_feature_key:
            Graph attribute containing the features to predict.

        pred_feature_channels:
            Channels of the feature to predict. If ``None``, all channels
            are used.

        include_ids:
            Graph keys identifying nodes to include.

        exclude_ids:
            Graph keys identifying nodes to exclude. Ignored when
            ``include_ids`` is provided.

        coord_scale:
            Coordinates are divided by it before they enter the module, and the module's output is
            multiplied by it. ``"auto"`` uses the largest absolute coordinate of each graph, and
            ``None`` turns scaling off. Only used with ``pred_feature_key="coords"``.
    """

    def _write_output(
        self,
        out_graph: pyg.data.Data,
        output: torch.Tensor,
        selected_nodes: torch.Tensor,
        pred_feature_channels: list[int],
    ) -> pyg.data.Data:

        out_graph[self.pred_feature_key][
            selected_nodes[:, None],
            pred_feature_channels,
        ] = output.x[selected_nodes]

        return out_graph


GNN_PROTOCOLS = {"update": GraphUpdater, "predict": GraphPredictor}
