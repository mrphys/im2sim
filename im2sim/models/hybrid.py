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

from contextlib import contextmanager

import torch
import torch_geometric as pyg

from im2sim.configs.core import Config, LayerConfig
from im2sim.layers.graph_blocks import GraphConvBlock
from im2sim.layers.projections import TrilinearProjection
from im2sim.models.graph_predictor import (
    GraphPredictor,
    output_layer_channels,
    resolve_modes,
    resolve_predictions,
)
from im2sim.models.halfunet import HalfUNet
from im2sim.models.reverse_halfunet import ReverseHalfUNet
from im2sim.models.simple_gnn import SimpleGNN
from im2sim.models.unet import UNet
from im2sim.models.virtual_node_gnn import VirtualNodeGNN
from im2sim.utils.layer_util import to_per_axis

IMAGE_MODELS = {model.Config: model for model in (UNet, HalfUNet, ReverseHalfUNet)}
GRAPH_MODELS = {model.Config: model for model in (VirtualNodeGNN, SimpleGNN)}


def _model_for(cfg: Config, models: dict, argument: str) -> type:
    if type(cfg) not in models:
        names = ", ".join(f"{model.__name__}.Config" for model in models.values())
        raise TypeError(
            f"{argument} cannot be built from a {type(cfg).__name__}. Use {names}, or a PyTorch module."
        )
    return models[type(cfg)]


@contextmanager
def _evaluating(module: torch.nn.Module):
    """Eval mode, restoring the mode of every submodule afterwards."""
    modes = {m: m.training for m in module.modules()}
    module.eval()
    try:
        yield
    finally:
        for m, training in modes.items():
            m.training = training


def _known_hidden_channels(model: Config | torch.nn.Module) -> int | None:
    """Hidden size of a graph model, if it is known before the model is built."""
    channels = getattr(model, "hidden_channels", None)
    if isinstance(model, SimpleGNN.Config):
        channels = model.block_cfg.hidden_channels
    elif isinstance(model, torch.nn.Module):
        channels = output_layer_channels(model) or channels
    return channels if isinstance(channels, int) else None


def _as_list(features) -> list[torch.Tensor]:
    return list(features) if isinstance(features, list | tuple) else [features]


def image_size(image_shape, voxel_size) -> float:
    """Length of the longest axis of a 3D image, in the units of the coordinates."""
    if isinstance(image_shape, int) or len(image_shape) != 3:
        raise ValueError(f"image_shape must have three values, got {image_shape}.")
    sizes = to_per_axis(voxel_size, len(image_shape))
    return float(max(n * size for n, size in zip(image_shape, sizes, strict=True)))


class HybridModel(torch.nn.Module):
    """
    Predicts values on a graph from an image and the graph.

    The image model turns the image into features, which are read at the position of every node and joined
    to `graph.x`. The graph model then predicts `graph.<predict>`. The channels between the parts are
    worked out for you.

    Args:
        image_encoder (Config | torch.nn.Module): `UNet.Config(...)`, the config of another U-Net, or any module that
            maps an image `(B, C, *image_shape)` to features `(B, C', ...)` at any resolution, or to a list of them.
        graph_model (Config | torch.nn.Module | list): `VirtualNodeGNN.Config(...)`, `SimpleGNN.Config(...)`, or
            any module that takes `(graph)` or `(x, edge_index, ...)`, such as those of PyTorch Geometric. Build
            those with `in_channels=-1` to have it worked out.
        image_shape (tuple[int, ...]): Size of the images, with three values, or two for 2D images.
        input_image_channels (int): Channels of the image. Do not count those of the rasterizer.
        input_graph_channels (int): Channels of `graph.x`. `0` if the graph has no `x`.
        out_channels (int, optional): Predicted channels per node. Not needed if `predict` is a dictionary.
        predict (str | dict[str, int]): The graph attribute to predict, e.g. `"pressure"`, or `"coords"` to move the nodes.
            Use a dictionary with the channels of each to predict several, e.g. `{"coords": 3, "pressure": 1}`.
            They are created if they do not exist. Default is `"x"`.
        mode (str | dict[str, str]): `"replace"` writes the prediction. `"add"` adds it to the current values, e.g. to deform a
            template mesh. Use a dictionary to set it for each attribute, e.g. `{"coords": "add", "pressure": "replace"}`
            to deform a template and predict the pressure on it. Default is `"replace"`.
        image_levels (str | list[int] | list[list[int]], optional): Which levels of the image model to use, where `0` is
            the finest. By default this is its output. `"all"` or e.g. `[0, 2]` gives these levels to every
            node. `[[2], [1, 2], [0, 1]]` builds one graph model per entry. Each has its own levels, and
            improves the prediction of the one before. The levels are not resized.
        hidden_node_channels (int | list[int], optional): Size of the node features at the start of every graph model, as one
            number or one per entry of `image_levels`. A layer converts the features to this size. By default,
            each graph model gets the hidden features of the one before as they are.
        image_out_channels (int, optional): Also return an image with this many channels, e.g. a segmentation. If
            `image_encoder` is a module, it must then return `(image_output, list_of_features)`.
        rasterizer (torch.nn.Module, optional): Draws the current graph as extra image channels before every step, e.g.
            `MaskRasterizer()`.
        voxel_size (float | tuple[float, float, float]): Size of a voxel in the units of `graph.coords`. Default is `1.0`
            (coordinates in voxels). The rasterizer has its own.
        n_iters (int): How many times the graph model is applied, with the same weights. Default is `1`.
        predict_channels (list[int], optional): Predict only these channels of the attribute.
        include_ids (list[str], optional): Predict only the nodes listed in these graph attributes.
        exclude_ids (list[str], optional): Predict all nodes except those listed in these graph attributes.
        coord_scale (float | str | None): See `im2sim.gnn.GraphPredictor`. Default is `"auto"`.
        use_current (bool | list[str], optional): Whether the graph model sees the current values of the predicted
            attributes, or which. By default it does for `mode="add"` and `"coords"`. With several steps in
            `"replace"` mode it sees its own previous prediction.
        zero_init (bool, optional): Start with the output layer at zero, so that `mode="add"` first returns the graph
            unchanged. By default this is done if any attribute has `mode="add"` and the graph model has an `output_layer`.
            Attributes with `"replace"` then start at zero.
        projection (torch.nn.Module, optional): Replaces the way features are read at the nodes. Its forward takes
            `(image_features, graph)`. Default is a `TrilinearProjection`.
        return_intermediate_graphs (bool): Return a list with the graph after every step. Default is `False`.

    Examples:

        .. code-block:: python

            # Deform a template mesh to fit an image
            model = HybridModel(
                image_encoder=UNet.Config(filters=[8, 16, 32]),
                graph_model=SimpleGNN.Config(n_blocks=2),
                image_shape=(16, 16, 16),
                input_image_channels=1,
                input_graph_channels=32,
                out_channels=3,
                predict="coords",
                mode="add",
            )
            out_graph = model(image, graph)  # image: [B, 1, 16, 16, 16]

        Any PyTorch or PyTorch Geometric model can be used instead of a config:

        .. code-block:: python

            model = HybridModel(
                image_encoder=torch.nn.Conv3d(1, 8, kernel_size=3, padding=1),
                graph_model=torch_geometric.nn.GCN(-1, 64, num_layers=3, out_channels=1),
                image_shape=(16, 16, 16),
                input_image_channels=1,
                input_graph_channels=32,
                out_channels=1,
                predict="pressure",
            )
    """

    # Node features that a subclass adds to `graph.x` at the start, see `_start_features`
    extra_node_channels = 0

    def __init__(
        self,
        image_encoder: Config | torch.nn.Module,
        graph_model: Config | torch.nn.Module | list[Config | torch.nn.Module],
        image_shape: tuple[int, ...],
        input_image_channels: int,
        input_graph_channels: int,
        out_channels: int | None = None,
        predict: str | dict[str, int] = "x",
        mode: str | dict[str, str] = "replace",
        image_levels: str | list[int] | list[list[int]] | None = None,
        hidden_node_channels: int | list[int] | None = None,
        image_out_channels: int | None = None,
        rasterizer: torch.nn.Module | None = None,
        voxel_size: float | tuple[float, ...] = 1.0,
        n_iters: int = 1,
        predict_channels: list[int] | None = None,
        include_ids: list[str] | None = None,
        exclude_ids: list[str] | None = None,
        coord_scale: float | str | None = "auto",
        use_current: bool | list[str] | None = None,
        zero_init: bool | None = None,
        projection: torch.nn.Module | None = None,
        return_intermediate_graphs: bool = False,
    ):
        super().__init__()
        if isinstance(image_shape, int) or len(image_shape) not in (2, 3):
            raise ValueError(f"image_shape must have two or three values, got {image_shape}.")
        if n_iters < 1:
            raise ValueError(f"n_iters must be at least 1, got {n_iters}.")

        self.image_shape = tuple(image_shape)
        self.input_image_channels = input_image_channels
        self.input_graph_channels = input_graph_channels
        self.predictions = resolve_predictions(predict, out_channels)
        modes = resolve_modes(mode, self.predictions)
        self.out_channels = sum(self.predictions.values())
        self.predict = predict
        self.n_iters = n_iters
        self.image_out_channels = image_out_channels
        self.return_intermediate_graphs = return_intermediate_graphs
        self.rasterizer = rasterizer

        # ---- image model ----
        encoder_channels = input_image_channels + self._rasterized_channels()
        if image_levels is None and image_out_channels and isinstance(image_encoder, Config):
            image_levels = [0]
        self.image_encoder = self._build_encoder(image_encoder, encoder_channels, image_levels)
        level_channels = self._feature_channels(encoder_channels)
        self.levels = self._resolve_levels(image_levels, len(level_channels))

        if projection is None:
            covered = self.image_shape
            if getattr(self.image_encoder, "return_levels", False):
                covered = self.image_encoder.padded_shape(self.image_shape)
            projection = TrilinearProjection(covered, voxel_size)
        self.projection = projection

        # ---- graph models, one per entry of `levels` ----
        n_stages = len(self.levels)
        self.n_steps = n_stages * n_iters
        self._check_drawn_x(predict_channels)

        # In replace mode the network sees its own previous prediction, but not values that are in the
        # graph at the start: in training these can be the target.
        self.use_previous = []
        if use_current is None and self.n_steps > 1:
            self.use_previous = [
                name for name in self.predictions if modes[name] == "replace" and name != "coords"
            ]
        if use_current is None:
            use_current = [
                name
                for name in self.predictions
                if modes[name] == "add" or name == "coords" or name in self.use_previous
            ]
        elif isinstance(use_current, bool):
            use_current = list(self.predictions) if use_current else []

        graph_models = self._graph_model_list(graph_model, n_stages)
        node_channels = self._resolve_node_channels(hidden_node_channels, n_stages)
        channels = input_graph_channels + self.extra_node_channels
        self.start_layer = None
        if n_iters > 1:
            # The first graph model gets the start features, and later the features of the last one. Both
            # are converted to the same size.
            start = channels
            channels = _known_hidden_channels(graph_models[-1]) or (
                start + sum(level_channels[i] for i in self.levels[0])
            )
            self.start_layer = torch.nn.Linear(start, channels) if start else None
        self.first_channels = channels

        self.node_layers = torch.nn.ModuleList()
        self.predictors = torch.nn.ModuleList()
        self.node_updates = torch.nn.ModuleDict()
        for stage, (levels, model) in enumerate(zip(self.levels, graph_models, strict=True)):
            if node_channels is not None:
                self.node_layers.append(self._node_layer(model, channels, node_channels[stage]))
                channels = node_channels[stage]
            in_channels = channels + sum(level_channels[i] for i in levels)
            # The node features of the first step already hold `x`
            current = [name for name in use_current if name != "x" or stage > 0 or n_iters > 1]
            if isinstance(model, Config):
                network = _model_for(model, GRAPH_MODELS, "graph_model")
                current_channels = sum(self.predictions.get(name, 0) for name in current)
                model = network(in_channels + current_channels, self.out_channels, model)
            self.predictors.append(
                GraphPredictor(
                    graph_model=model,
                    in_channels=in_channels,
                    predict=self.predictions,
                    mode=mode,
                    predict_channels=predict_channels,
                    include_ids=include_ids,
                    exclude_ids=exclude_ids,
                    use_current=current,
                    coord_scale=coord_scale,
                    zero_init=zero_init,
                )
            )
            is_last = stage == n_stages - 1
            if is_last and n_iters == 1:
                continue

            # What the next graph model gets: the hidden features if they can be read, else a small
            # network makes them from the same inputs
            channels = output_layer_channels(model)
            if channels is None:
                channels = _known_hidden_channels(model) or in_channels
                self.node_updates[str(stage)] = torch.nn.Sequential(
                    torch.nn.Linear(in_channels, in_channels),
                    torch.nn.ReLU(),
                    torch.nn.Linear(in_channels, channels),
                )
        self.repeat_layer = None
        if n_iters > 1 and channels != self.first_channels:
            self.repeat_layer = torch.nn.Linear(channels, self.first_channels)

    # ---- building ----

    def _check_drawn_x(self, predict_channels):
        draws_x = getattr(self.rasterizer, "attr", None) == "x" and not self.rasterizer.channels
        changes = predict_channels is None and self.predictions.get("x") not in (
            None,
            self.input_graph_channels,
        )
        if self.n_steps > 1 and draws_x and changes:
            raise ValueError(
                f"The rasterizer draws graph.x, which has {self.input_graph_channels} channels at first and "
                f"{self.predictions['x']} after the first step. Set its `channels`, or predict another attribute."
            )

    @staticmethod
    def _resolve_node_channels(hidden_node_channels, n_stages) -> list[int] | None:
        if hidden_node_channels is None or isinstance(hidden_node_channels, int):
            return hidden_node_channels and [hidden_node_channels] * n_stages
        if len(hidden_node_channels) != n_stages:
            raise ValueError(
                f"hidden_node_channels has {len(hidden_node_channels)} values, but there are {n_stages} graph "
                "models, one per entry of image_levels."
            )
        return list(hidden_node_channels)

    @staticmethod
    def _node_layer(model, in_channels, out_channels) -> torch.nn.Module:
        """Converts the node features before a graph model, with the kind of layer that it has."""
        cfg = model.cfg if isinstance(model, SimpleGNN) else model
        if isinstance(cfg, SimpleGNN.Config):
            cfg = cfg.block_cfg.to_single_block(inplace=False).mod(norm_cfg=LayerConfig(None, {}))
            return GraphConvBlock(in_channels, out_channels, cfg)
        return torch.nn.Sequential(torch.nn.Linear(in_channels, out_channels), torch.nn.ReLU())

    def _rasterized_channels(self) -> int:
        if self.rasterizer is None:
            return 0
        channels = getattr(self.rasterizer, "out_channels", None)
        if channels is None and getattr(self.rasterizer, "attr", None) == "x":
            return self.input_graph_channels
        if channels is None:
            raise ValueError(
                f"The number of channels that {type(self.rasterizer).__name__} draws is not known. Set its "
                "`channels`, or give your own rasterizer an `out_channels` attribute."
            )
        return channels

    def _build_encoder(self, encoder, in_channels, image_levels) -> torch.nn.Module:
        rank = len(self.image_shape)
        if isinstance(encoder, Config):
            network = _model_for(encoder, IMAGE_MODELS, "image_encoder")
            if image_levels is not None:
                out_channels = self.image_out_channels
                return network(in_channels, out_channels, rank, cfg=encoder, return_levels=True)
            channels = encoder.filters[0] if network is UNet else encoder.hidden_channels
            return network(in_channels, channels, rank, cfg=encoder)
        if not isinstance(encoder, torch.nn.Module):
            raise TypeError(
                f"image_encoder must be a config or a PyTorch module, got {encoder!r}."
                + (" Use an instance, not the class." if isinstance(encoder, type) else "")
            )
        given = getattr(encoder, "in_channels", None)
        if isinstance(given, int) and given != in_channels:
            raise ValueError(
                f"The image encoder has in_channels={given}, but it gets {in_channels} channels: "
                f"{self.input_image_channels} from the image and {in_channels - self.input_image_channels} "
                "from the rasterizer."
            )
        return encoder

    def _feature_channels(self, in_channels) -> list[int]:
        """Channels of every feature map that the encoder returns."""
        encoder = self.image_encoder
        expected = self.image_out_channels
        if getattr(encoder, "return_levels", False):
            given = getattr(encoder, "out_channels", expected)
            if given != expected:
                raise ValueError(
                    f"The image encoder has out_channels={given}, but "
                    f"image_out_channels={expected}. They must be the same."
                )
            return encoder.level_channels
        if type(encoder) in IMAGE_MODELS.values() and expected is not None:
            raise ValueError("image_out_channels needs a U-Net with return_levels, or its config.")
        if type(encoder) in IMAGE_MODELS.values():
            return [encoder.out_channels] * len(getattr(encoder, "supervision_levels", [0]))

        # Unknown module: try it on a small image, or on a full one if it needs that
        parameter = next(encoder.parameters(), torch.zeros(1))
        small = tuple(min(n, 32) for n in self.image_shape)
        error = None
        for shape in dict.fromkeys((small, self.image_shape)):
            image = torch.zeros(1, in_channels, *shape, device=parameter.device)
            try:
                with torch.no_grad(), _evaluating(encoder):
                    output = encoder(image)
            except Exception as e:
                error = e
                continue
            image_output, features = self._split_output(output)
            if image_output is not None and image_output.shape[1] != expected:
                raise ValueError(
                    f"The image encoder returns an image with {image_output.shape[1]} channels, but "
                    f"image_out_channels={expected}."
                )
            return [f.shape[1] for f in features]
        raise ValueError(
            f"The image encoder {type(encoder).__name__} fails on an image of shape "
            f"{(1, in_channels, *self.image_shape)}: {error}"
        ) from error

    def _split_output(self, output) -> tuple[torch.Tensor | None, list[torch.Tensor]]:
        """The image output, if there is one, and the features."""
        has_image = (
            isinstance(output, list | tuple)
            and len(output) == 2
            and torch.is_tensor(output[0])
            and isinstance(output[1], list | tuple)
        )
        if has_image and self.image_out_channels is None:
            raise ValueError(
                "The image encoder returns an image and a list of features. Set image_out_channels to the "
                "channels of this image."
            )
        if self.image_out_channels is None:
            return None, _as_list(output)
        if not has_image:
            raise ValueError(
                "With image_out_channels, the image encoder must return (image_output, list_of_features)."
            )
        return output[0], list(output[1])

    def _resolve_levels(self, image_levels, n_available) -> list[list[int]]:
        """The levels of every graph model."""
        if image_levels is None or image_levels == "all":
            return [list(range(n_available))]
        if isinstance(image_levels, str) or not image_levels:
            raise ValueError(
                f"image_levels must be 'all', a list of levels or a list of lists, got {image_levels!r}."
            )
        nested = [isinstance(entry, list | tuple) for entry in image_levels]
        if any(nested) and not all(nested):
            raise ValueError(f"image_levels mixes levels and lists of levels: {image_levels}.")
        levels = [list(entry) for entry in image_levels] if nested[0] else [list(image_levels)]
        invalid = sorted({i for entry in levels for i in entry if not 0 <= i < n_available})
        if invalid:
            hint = ""
            if n_available == 1:
                hint = " To use several levels, pass a config, or a U-Net with return_levels=True."
            raise ValueError(
                f"image_levels has {invalid}, but the image encoder gives levels 0 to "
                f"{n_available - 1}.{hint}"
            )
        return levels

    @staticmethod
    def _graph_model_list(graph_model, n_stages) -> list:
        if isinstance(graph_model, Config):
            return [graph_model] * n_stages
        models = (
            list(graph_model)
            if isinstance(graph_model, list | tuple | torch.nn.ModuleList)
            else [graph_model]
        )
        for model in models:
            if not isinstance(model, Config | torch.nn.Module):
                raise TypeError(
                    f"graph_model must be a config or a PyTorch module, got {model!r}."
                    + (" Use an instance, not the class." if isinstance(model, type) else "")
                )
        if len(models) != n_stages:
            raise ValueError(
                f"image_levels has {n_stages} entries, so graph_model must be a config, or a list of "
                f"{n_stages} modules, got {len(models)}."
            )
        return models

    # ---- running ----

    def _check_inputs(self, image, graph):
        if "coords" not in graph:
            hint = " Rename 'pos' to 'coords'." if "pos" in graph else ""
            raise ValueError(f"The graph has no 'coords', the position of every node.{hint}")
        channels = 0 if graph.x is None else graph.x.shape[-1]
        if channels != self.input_graph_channels:
            raise ValueError(
                f"graph.x has {channels} channels, but input_graph_channels={self.input_graph_channels}."
            )
        if image is None:
            if self.rasterizer is None:
                raise ValueError("The image can only be None if the model has a rasterizer.")
            return
        expected = (self.input_image_channels, *self.image_shape)
        if tuple(image.shape[1:]) != expected:
            hint = ""
            if self.rasterizer is not None and image.shape[1] > self.input_image_channels:
                hint = " The model adds the channels of the rasterizer itself."
            raise ValueError(
                f"The image has shape {tuple(image.shape)}, but the model expects (B, "
                f"{', '.join(map(str, expected))}), from input_image_channels and image_shape.{hint}"
            )

    def _start_features(self, graph) -> torch.Tensor:
        """The node features at the start. A subclass that adds some must set `extra_node_channels`."""
        return graph.x if graph.x is not None else graph.coords.new_zeros(graph.coords.shape[0], 0)

    def _encode(self, image, graph) -> tuple[torch.Tensor | None, list[torch.Tensor]]:
        if self.rasterizer is not None:
            image = torch.cat([image, self.rasterizer(graph, image)], dim=1)
        image_output, features = self._split_output(self.image_encoder(image))
        # Deep supervision gives the lowest level first
        is_supervised = len(getattr(self.image_encoder, "supervision_levels", [])) > 1
        return image_output, features[::-1] if is_supervised else features

    def forward(self, image: torch.Tensor | None, graph: pyg.data.Data):
        """
        Args:
            image (torch.Tensor | None): Image of shape `(B, input_image_channels, *image_shape)`. With a rasterizer it
                can be `None`, for an empty image.
            graph (pyg.data.Data): Graph with `coords`, and `x` unless `input_graph_channels=0`. A batch of graphs
                needs one image per graph.

        Returns:
            pyg.data.Data | list[pyg.data.Data] | tuple: A copy of the graph with the prediction, or one for every step
            if `return_intermediate_graphs=True`. With `image_out_channels`, `(graph, image_output)`.
        """
        self._check_inputs(image, graph)
        coords = graph.coords
        if image is None:
            batch_size = int(graph.batch.max()) + 1 if graph.batch is not None else 1
            image = coords.new_zeros(batch_size, self.input_image_channels, *self.image_shape)

        x = self._start_features(graph)
        if self.start_layer is not None:
            x = self.start_layer(x)
        elif x.shape[-1] != self.first_channels:
            x = coords.new_zeros(coords.shape[0], self.first_channels)
        current = {
            name: x.new_zeros(coords.shape[0], self.predictions[name]) for name in self.use_previous
        }

        features = None
        graphs = []
        for step in range(self.n_steps):
            stage = step % len(self.levels)
            if features is None or self.rasterizer is not None:
                image_output, features = self._encode(image, graph)
            if len(self.node_layers) > 0:
                x = self._apply_node_layer(self.node_layers[stage], graph, x)
            sampled = [self.projection(features[i], graph) for i in self.levels[stage]]
            inputs = torch.cat([x, *sampled], dim=-1)

            predictor = self.predictors[stage]
            is_last = step == self.n_steps - 1
            if is_last or str(stage) in self.node_updates:
                graph = predictor(graph, features=inputs, current=current)
                x = None if is_last else self.node_updates[str(stage)](inputs)
            else:
                graph, x = predictor(graph, features=inputs, current=current, return_hidden=True)
            graphs.append(graph)

            if self.repeat_layer is not None and stage == len(self.levels) - 1 and not is_last:
                x = self.repeat_layer(x)
            for name in self.use_previous:
                current[name] = graph[name][:, predictor.predict_channels or slice(None)]

        out = graphs if self.return_intermediate_graphs else graph
        return out if self.image_out_channels is None else (out, image_output)

    @staticmethod
    def _apply_node_layer(layer, graph, x) -> torch.Tensor:
        if isinstance(layer, GraphConvBlock):
            graph = graph.clone()
            graph.x = x
            return layer(graph).x
        return layer(x)
