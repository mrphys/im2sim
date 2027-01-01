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
from contextlib import contextmanager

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


def output_layer_channels(module: torch.nn.Module) -> int | None:
    """Number of hidden features that enter `module.output_layer`, or `None` if it is not known."""
    layer = getattr(module, "output_layer", None)
    channels = getattr(layer, "in_channels", getattr(layer, "in_features", None))
    return channels if isinstance(channels, int) and channels > 0 else None


@contextmanager
def _record_hidden(module: torch.nn.Module):
    """Collect the features that enter `module.output_layer`."""
    inputs = []

    def record(_module, args):
        inputs.append(args[0].x if isinstance(args[0], pyg.data.Data) else args[0])

    handle = module.output_layer.register_forward_pre_hook(record)
    try:
        yield inputs
    finally:
        handle.remove()


def resolve_predictions(predict: str | dict[str, int], out_channels: int | None) -> dict[str, int]:
    """The number of channels of every predicted attribute."""
    if isinstance(predict, str):
        if out_channels is None:
            raise ValueError(
                f"out_channels is needed with predict='{predict}'. Or use predict={{'{predict}': channels}}."
            )
        return {predict: out_channels}
    if not isinstance(predict, dict) or not predict:
        raise ValueError(
            "predict must be the name of a graph attribute, or a dictionary with the channels of "
            f"several, e.g. {{'coords': 3, 'pressure': 1}}, got {predict!r}."
        )
    if out_channels not in (None, sum(predict.values())):
        raise ValueError(
            f"out_channels={out_channels} does not match predict={predict}. Leave out_channels out."
        )
    return dict(predict)


def resolve_modes(mode: str | dict[str, str], predictions: dict[str, int]) -> dict[str, str]:
    """The mode of every predicted attribute."""
    if isinstance(mode, dict):
        if set(mode) != set(predictions):
            raise ValueError(
                f"mode must have one entry for each predicted attribute, {list(predictions)}, got {list(mode)}."
            )
        modes = {name: mode[name] for name in predictions}
    else:
        modes = dict.fromkeys(predictions, mode)
    for value in modes.values():
        if value not in MODES:
            raise ValueError(unknown_name_message("mode", value, MODES))
    return modes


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
        out_channels (int, optional): Number of predicted channels per node. Not needed if `predict` is a dictionary.
        predict (str | dict[str, int]): The graph attribute to predict, or a dictionary with the channels of several, e.g.
            `{"coords": 3, "pressure": 1}`. They are created if they do not exist. Default is `"x"`.
        mode (str | dict[str, str]): `"replace"` writes the prediction. `"add"` adds it to the current values, e.g. to move the
            nodes of a template. Use a dictionary to set it for each attribute, e.g.
            `{"coords": "add", "pressure": "replace"}`. Default is `"replace"`.
        predict_channels (list[int], optional): Predict only these channels of the attribute, and keep the others. Only
            for a single attribute.
        include_ids (list[str], optional): Predict only the nodes listed in these graph attributes.
        exclude_ids (list[str], optional): Predict all nodes except those listed in these graph attributes.
        use_current (bool | list[str], optional): Give the current values of the predicted attributes, or only of those
            listed, to the network, after `graph.x`. The network then needs that many more input channels. By
            default this is done for `mode="add"` and for `"coords"`. With `"replace"` it is not, because a
            training graph may already hold the target.
        coord_scale (float | str | None): Only used to predict `"coords"`. The coordinates are divided by it before
            they enter the network, and the prediction is multiplied by it. `"auto"` uses the largest absolute
            coordinate of each graph. `None` uses raw coordinates. Default is `"auto"`.
        zero_init (bool, optional): Start with the output layer at zero, so that `mode="add"` first returns the graph
            unchanged. The network needs an `output_layer` attribute, as `SimpleGNN` and `VirtualNodeGNN` have.
            By default this is done if any attribute has `mode="add"` and the network has one. Attributes with `"replace"`
            then start at zero.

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
        out_channels: int | None = None,
        predict: str | dict[str, int] = "x",
        mode: str | dict[str, str] = "replace",
        predict_channels: list[int] | None = None,
        include_ids: list[str] | None = None,
        exclude_ids: list[str] | None = None,
        use_current: bool | list[str] | None = None,
        coord_scale: float | str | None = "auto",
        zero_init: bool | None = None,
    ):
        super().__init__()
        self.predictions = resolve_predictions(predict, out_channels)
        self.modes = resolve_modes(mode, self.predictions)
        out_channels = sum(self.predictions.values())
        if predict_channels is not None and len(self.predictions) > 1:
            raise ValueError("predict_channels can only be used with a single predicted attribute.")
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
        # The attributes whose current values are an input
        self.use_current = self._resolve_use_current(use_current)

        self._check_model(graph_model)
        self.graph_model = graph_model
        if zero_init is None:
            zero_init = "add" in self.modes.values() and hasattr(graph_model, "output_layer")
        if zero_init:
            if not hasattr(graph_model, "output_layer"):
                raise ValueError(
                    f"zero_init needs a graph model with an `output_layer`, but {type(graph_model).__name__} "
                    "has none. Set its last layer to zero yourself, with zero_init=False."
                )
            for parameter in graph_model.output_layer.parameters():
                torch.nn.init.zeros_(parameter)

    def _resolve_use_current(self, use_current) -> list[str]:
        # The current values of `x` are already an input, unless they are asked for
        names = [name for name in self.predictions if name != "x"]
        if use_current is None:
            return [name for name in names if self.modes[name] == "add" or name == "coords"]
        if isinstance(use_current, bool):
            return names if use_current else []
        unknown = [name for name in use_current if name not in self.predictions]
        if isinstance(use_current, str) or unknown:
            raise ValueError(
                f"use_current must be True, False or a list of predicted attributes, got {use_current!r}."
            )
        return [name for name in self.predictions if name in use_current]

    def _check_coord_scale(self, coord_scale):
        if coord_scale == "auto":
            return (
                "auto" if "coords" in self.predictions else None
            )  # else there is nothing to scale
        if coord_scale is not None:
            if isinstance(coord_scale, str):
                raise ValueError(
                    f"coord_scale must be a number, 'auto' or None, got '{coord_scale}'."
                )
            if "coords" not in self.predictions:
                raise ValueError(
                    f"coord_scale needs 'coords' to be predicted, got {list(self.predictions)}."
                )
            if not coord_scale > 0:
                raise ValueError(f"coord_scale must be positive, got {coord_scale}.")
        return coord_scale

    def _check_model(self, graph_model):
        name = type(graph_model).__name__
        takes_graph(graph_model)  # raises an error if it cannot be called
        current_channels = sum(self.predictions[name] for name in self.use_current)
        needed = self.in_channels + current_channels
        _materialize(graph_model, needed)

        given = getattr(graph_model, "in_channels", None)
        if isinstance(given, int) and given not in (-1, needed):
            current = f" + {current_channels} from the current {', '.join(self.use_current)}"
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
        current: dict[str, torch.Tensor] | None = None,
        return_hidden: bool = False,
    ) -> pyg.data.Data | tuple[pyg.data.Data, torch.Tensor]:
        """
        Args:
            graph (pyg.data.Data): The input graph.
            features (torch.Tensor, optional): Input of the network, if it is not `graph.x`.
            current (dict[str, torch.Tensor], optional): Current values of attributes that the network sees, if they
                are not those in the graph.
            return_hidden (bool): Also return what enters the `output_layer` of the network, e.g. to pass it to
                another network. Default is `False`.

        Returns:
            pyg.data.Data: A copy of the graph with the prediction, or `(graph, hidden)` with `return_hidden=True`.
        """
        features = graph.x if features is None else features
        if features is None:
            raise ValueError("The graph has no 'x', which holds the node features.")
        if features.shape[-1] != self.in_channels:
            raise ValueError(
                f"The nodes have {features.shape[-1]} features, but in_channels={self.in_channels}."
            )
        scale = self._get_coord_scale(graph)

        inputs = [features]
        for name in self.use_current:
            if current is not None and name in current:
                values = current[name]
            elif graph.get(name, None) is None:
                values = features.new_zeros(features.shape[0], self.predictions[name])
            else:
                values = self._columns(graph[name], name)
            if name == "coords" and scale is not None:
                values = values / scale
            inputs.append(values.to(features.dtype))

        model_input = copy.copy(graph)
        model_input.x = torch.cat(inputs, dim=-1)
        if return_hidden:
            with _record_hidden(self.graph_model) as hidden:
                output = call_graph_model(self.graph_model, model_input)
        else:
            output = call_graph_model(self.graph_model, model_input)

        out_graph = graph.clone()
        outputs = output.split(list(self.predictions.values()), dim=-1)
        for name, values in zip(self.predictions, outputs, strict=True):
            target = graph.get(name, None)
            # under autocast the network can return half precision
            has_float = target is not None and target.is_floating_point()
            values = values.to(target.dtype if has_float else features.dtype)
            if name == "coords" and scale is not None:
                values = values * scale
            out_graph[name] = self._write(graph, name, values)
        return (out_graph, hidden[-1]) if return_hidden else out_graph

    def _write(self, graph, name, output) -> torch.Tensor:
        """The new values of an attribute, from the output of the network."""
        partial = (self.predict_channels, self.include_ids, self.exclude_ids) != (None, None, None)
        if self.modes[name] == "replace" and not partial:
            return output

        columns = self._column_ids(name)
        target = graph.get(name, None)
        if target is None:
            target = output.new_zeros(output.shape[0], max(columns) + 1)
        old = self._columns(target, name)
        if self.predict_channels is None and target.shape[-1] != output.shape[-1]:
            raise ValueError(
                f"graph.{name} has {target.shape[-1]} channels, but {output.shape[-1]} are predicted. "
                "Use predict_channels to choose which channels to predict."
            )
        nodes = _get_selected_nodes(graph, self.include_ids, self.exclude_ids, output.shape[0]).to(
            output.device
        )
        new = output + old if self.modes[name] == "add" else output
        written = target.clone()
        written[nodes[:, None], torch.tensor(columns, device=output.device)] = new[nodes]
        return written

    def _column_ids(self, name) -> list[int]:
        return self.predict_channels or list(range(self.predictions[name]))

    def _columns(self, target, name) -> torch.Tensor:
        columns = self._column_ids(name)
        if max(columns) >= target.shape[-1]:
            raise ValueError(
                f"graph.{name} has {target.shape[-1]} channels, so channel {max(columns)} cannot be "
                "predicted."
            )
        return target[:, columns]
