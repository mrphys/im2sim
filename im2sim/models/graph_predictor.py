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

"""Running any graph network on a graph, and writing its prediction into the graph."""

import copy
import inspect
import warnings

import torch
import torch_geometric as pyg
from torch.nn.parameter import UninitializedParameter

from im2sim.utils.layer_util import unknown_name_message

MODES = ("replace", "add")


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
    graph: pyg.data.Data,
    include_ids: list[str] = None,
    exclude_ids: list[str] = None,
    num_nodes: int | None = None,
) -> torch.Tensor:
    """
    Indices of the nodes to predict.

    Args:
        graph (pyg.data.Data): The input graph data.
        include_ids (list[str], optional): Graph attributes with the ids of the nodes to predict.
        exclude_ids (list[str], optional): Graph attributes with the ids of the nodes to leave alone.
            Ignored when ``include_ids`` is provided.
        num_nodes (int, optional): Number of nodes. PyG can only guess it for graphs without `x`.
    """
    num_nodes = graph.num_nodes if num_nodes is None else num_nodes

    def get_ids_from_keys(keys):
        ids = []
        for id_attr in keys:
            if id_attr not in graph:
                raise ValueError(f"ID key '{id_attr}' not found in graph.")
            _warn_if_not_offset_in_batch(graph, id_attr)
            ids.append(graph[id_attr])
        return torch.cat(ids, dim=0).unique()

    if include_ids is not None:
        return get_ids_from_keys(include_ids)

    if exclude_ids is not None:
        excluded = get_ids_from_keys(exclude_ids)
        keep = torch.ones(num_nodes, dtype=torch.bool, device=excluded.device)
        keep[excluded] = False
        return keep.nonzero().squeeze(1)

    return torch.arange(num_nodes)


def takes_graph(module: torch.nn.Module) -> bool:
    """Whether a network is called as `module(graph)`, and not as `module(x, edge_index, ...)`."""
    parameters = list(inspect.signature(module.forward).parameters)
    if parameters and parameters[0] in ("graph", "data"):
        return True
    if parameters and parameters[0] == "x":
        return False
    raise ValueError(
        f"Cannot tell how to call the graph model {type(module).__name__}: its forward takes "
        f"{parameters}. The first argument must be `graph` (a PyG Data object) or `x` (node features), "
        "followed by names of graph attributes, such as `edge_index`."
    )


def call_graph_model(module: torch.nn.Module, graph: pyg.data.Data) -> torch.Tensor:
    """
    Run a network on a graph and return its output for every node.

    It is called with the graph if its first argument is `graph` or `data`. If that is `x`, the other
    arguments are taken from the graph attributes with the same names. `pos` and `coords` are the same.
    """
    if takes_graph(module):
        out = module(graph)
    else:
        arguments = {}
        for name, parameter in list(inspect.signature(module.forward).parameters.items())[1:]:
            source = {"pos": "coords", "coords": "pos"}.get(name) if name not in graph else name
            if source is not None and source in graph and graph[source] is not None:
                arguments[name] = graph[source]
            elif parameter.default is parameter.empty and parameter.kind in (
                parameter.POSITIONAL_OR_KEYWORD,
                parameter.KEYWORD_ONLY,
            ):
                raise ValueError(
                    f"The graph model {type(module).__name__} needs '{name}', but the graph only has "
                    f"{list(graph.keys())}."
                )
        out = module(graph.x, **arguments)
    if isinstance(out, pyg.data.Data):
        out = out.x
    if not torch.is_tensor(out):
        raise ValueError(
            f"The graph model {type(module).__name__} must return a graph or a tensor, got "
            f"{type(out).__name__}."
        )
    return out


def _materialize(module: torch.nn.Module, in_channels: int) -> None:
    """Give networks built with `in_channels=-1` their size, so that an optimizer can use them."""
    if not any(isinstance(p, UninitializedParameter) for p in module.parameters()):
        return
    parameter = next(module.parameters())
    dummy = pyg.data.Data(
        x=torch.zeros(4, in_channels, device=parameter.device),
        coords=torch.rand(4, 3, device=parameter.device),
        edge_index=torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], device=parameter.device),
        batch=torch.zeros(4, dtype=torch.long, device=parameter.device),
    )
    try:
        with torch.no_grad():
            call_graph_model(module, dummy)
    except Exception as error:
        raise ValueError(
            f"Could not work out the size of the graph model {type(module).__name__}. Build it with "
            f"in_channels={in_channels} instead of -1."
        ) from error


class GraphPredictor(torch.nn.Module):
    """
    Runs a graph network and writes its prediction into the graph.

    Use it to predict a named attribute, only some nodes or channels, or a correction to values that are
    already there. `HybridModel` uses it for its graph model.

    Args:
        graph_model (torch.nn.Module): A graph network from im2sim, PyTorch Geometric or your own. Its first
            argument must be `graph`, or `x` followed by names of graph attributes (e.g. `edge_index`).
        in_channels (int): Number of channels of `graph.x`.
        out_channels (int): Number of predicted channels per node.
        predict (str): The graph attribute to predict. It is created if it does not exist. Default is `"x"`.
        mode (str): `"replace"` writes the prediction. `"add"` adds it to the current values, e.g. to move the
            nodes of a template. Default is `"replace"`.
        predict_channels (list[int], optional): Predict only these channels of the attribute, and keep the others.
        include_ids (list[str], optional): Predict only the nodes listed in these graph attributes.
        exclude_ids (list[str], optional): Predict all nodes except those listed in these graph attributes.
        use_current (bool, optional): Give the current values of the attribute to the network, after `graph.x`.
            The network then needs `out_channels` more input channels. By default this is done for
            `mode="add"` and for `predict="coords"`. With `"replace"` it is not, because a training graph
            may already hold the target.
        coord_scale (float | str | None): Only used for `predict="coords"`. The coordinates are divided by it before
            they enter the network, and the prediction is multiplied by it. `"auto"` uses the largest absolute
            coordinate of each graph. `None` uses raw coordinates. Default is `"auto"`.
        zero_init (bool): Start with the output layer at zero, so that `mode="add"` first returns the graph
            unchanged. The network needs an `output_layer` attribute, as `SimpleGNN` and `StructVN` have.
            Default is `False`.

    Examples:

        .. code-block:: python

            # Predict graph.pressure with a PyTorch Geometric network, but not on the wall
            model = GraphPredictor(
                graph_model=torch_geometric.nn.GCN(32, 64, num_layers=3, out_channels=1),
                in_channels=32,
                out_channels=1,
                predict="pressure",
                exclude_ids=["wall_index"],
            )
            out_graph = model(graph)
    """

    def __init__(
        self,
        graph_model: torch.nn.Module,
        in_channels: int,
        out_channels: int,
        predict: str = "x",
        mode: str = "replace",
        predict_channels: list[int] | None = None,
        include_ids: list[str] | None = None,
        exclude_ids: list[str] | None = None,
        use_current: bool | None = None,
        coord_scale: float | str | None = "auto",
        zero_init: bool = False,
    ):
        super().__init__()
        if mode not in MODES:
            raise ValueError(unknown_name_message("mode", mode, MODES))
        if predict_channels is not None and len(predict_channels) != out_channels:
            raise ValueError(
                f"out_channels={out_channels} must be the number of predict_channels, {predict_channels}."
            )
        if include_ids is not None and exclude_ids is not None:
            warnings.warn(
                "Both include_ids and exclude_ids are given. Only include_ids is used.",
                stacklevel=2,
            )

        self.predict = predict
        self.mode = mode
        self.predict_channels = predict_channels
        self.include_ids = include_ids
        self.exclude_ids = exclude_ids
        self.coord_scale = self._check_coord_scale(coord_scale)
        self.in_channels = in_channels
        self.out_channels = out_channels
        # The current values of `x` are already an input
        self.use_current = predict != "x" and (
            use_current if use_current is not None else mode == "add" or predict == "coords"
        )

        self._check_model(graph_model)
        self.graph_model = graph_model
        if zero_init:
            if not hasattr(graph_model, "output_layer"):
                raise ValueError(
                    f"zero_init needs a graph model with an `output_layer`, but {type(graph_model).__name__} "
                    "has none. Set its last layer to zero yourself, with zero_init=False."
                )
            for parameter in graph_model.output_layer.parameters():
                torch.nn.init.zeros_(parameter)

    def _check_coord_scale(self, coord_scale):
        if coord_scale == "auto":
            return "auto" if self.predict == "coords" else None  # else there is nothing to scale
        if coord_scale is not None:
            if isinstance(coord_scale, str):
                raise ValueError(
                    f"coord_scale must be a number, 'auto' or None, got '{coord_scale}'."
                )
            if self.predict != "coords":
                raise ValueError(f"coord_scale needs predict='coords', got '{self.predict}'.")
            if not coord_scale > 0:
                raise ValueError(f"coord_scale must be positive, got {coord_scale}.")
        return coord_scale

    def _check_model(self, graph_model):
        name = type(graph_model).__name__
        takes_graph(graph_model)  # raises an error if it cannot be called
        needed = self.in_channels + (self.out_channels if self.use_current else 0)
        _materialize(graph_model, needed)

        given = getattr(graph_model, "in_channels", None)
        if isinstance(given, int) and given not in (-1, needed):
            current = f" + {self.out_channels} from the current '{self.predict}'"
            raise ValueError(
                f"The graph model {name} has in_channels={given}, but it gets {needed} channels: "
                f"{self.in_channels} node features{current if self.use_current else ''}."
            )
        given = getattr(graph_model, "out_channels", None)
        if isinstance(given, int) and given != self.out_channels:
            raise ValueError(
                f"The graph model {name} has out_channels={given}, but out_channels={self.out_channels}."
            )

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

    def forward(
        self,
        graph: pyg.data.Data,
        features: torch.Tensor | None = None,
        current: torch.Tensor | None = None,
    ) -> pyg.data.Data:
        """
        Args:
            graph (pyg.data.Data): The input graph.
            features (torch.Tensor, optional): Input of the network, if it is not `graph.x`.
            current (torch.Tensor, optional): Current values of the attribute that the network sees, if they
                are not those in the graph.

        Returns:
            pyg.data.Data: A copy of the graph with the prediction.
        """
        out_graph = graph.clone()
        features = graph.x if features is None else features
        if features is None:
            raise ValueError("The graph has no 'x', which holds the node features.")
        if features.shape[-1] != self.in_channels:
            raise ValueError(
                f"The nodes have {features.shape[-1]} features, but in_channels={self.in_channels}."
            )

        n_nodes = features.shape[0]
        columns = self.predict_channels or list(range(self.out_channels))
        target = graph.get(self.predict, None)
        scale = self._get_coord_scale(graph)

        if self.use_current:
            if current is None:
                current = (
                    features.new_zeros(n_nodes, self.out_channels)
                    if target is None
                    else self._columns(target, columns)
                )
            current = current if scale is None else current / scale
            features = torch.cat([features, current.to(features.dtype)], dim=-1)

        model_input = copy.copy(graph)
        model_input.x = features
        output = call_graph_model(self.graph_model, model_input)
        # under autocast the network can return half precision
        dtype = (
            target.dtype if target is not None and target.is_floating_point() else features.dtype
        )
        output = output.to(dtype)
        if scale is not None:
            output = output * scale

        partial = (self.predict_channels, self.include_ids, self.exclude_ids) != (None, None, None)
        if self.mode == "replace" and not partial:
            out_graph[self.predict] = output
            return out_graph

        if target is None:
            target = output.new_zeros(n_nodes, max(columns) + 1)
        old = self._columns(target, columns)
        if self.predict_channels is None and target.shape[-1] != self.out_channels:
            raise ValueError(
                f"graph.{self.predict} has {target.shape[-1]} channels, but out_channels={self.out_channels}. "
                "Use predict_channels to choose which channels to predict."
            )
        nodes = _get_selected_nodes(graph, self.include_ids, self.exclude_ids, n_nodes).to(
            output.device
        )
        new = output + old if self.mode == "add" else output
        written = target.clone()
        written[nodes[:, None], torch.tensor(columns, device=output.device)] = new[nodes]
        out_graph[self.predict] = written
        return out_graph

    def _columns(self, target, columns):
        if max(columns) >= target.shape[-1]:
            raise ValueError(
                f"graph.{self.predict} has {target.shape[-1]} channels, so channel {max(columns)} cannot be "
                "predicted."
            )
        return target[:, columns]
