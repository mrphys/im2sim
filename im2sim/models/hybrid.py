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

from im2sim.configs.core import Config
from im2sim.layers.projections import TrilinearProjection
from im2sim.models.graph_predictor import GraphPredictor
from im2sim.models.halfunet import HalfUNet
from im2sim.models.reverse_halfunet import ReverseHalfUNet
from im2sim.models.simple_gnn import SimpleGNN
from im2sim.models.struct_vn import StructVN
from im2sim.models.unet import UNet

IMAGE_MODELS = {model.Config: model for model in (UNet, HalfUNet, ReverseHalfUNet)}
GRAPH_MODELS = {model.Config: model for model in (StructVN, SimpleGNN)}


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


def _as_list(features) -> list[torch.Tensor]:
    return list(features) if isinstance(features, list | tuple) else [features]


class HybridModel(torch.nn.Module):
    """
    Predicts values on a graph from an image and the graph.

    The image model turns the image into features, which are read at the position of every node and joined
    to `graph.x`. The graph model then predicts `graph.<predict>`. The channels between the parts are
    worked out for you.

    Args:
        image_encoder (Config | torch.nn.Module): `UNet.Config(...)`, the config of another U-Net, or any module that
            maps an image `(B, C, D, H, W)` to features `(B, C', D', H', W')`, or to a list of them.
        graph_model (Config | torch.nn.Module | list[torch.nn.Module]): `StructVN.Config(...)`, `SimpleGNN.Config(...)`, or
            any module that takes `(graph)` or `(x, edge_index, ...)`, such as those of PyTorch Geometric. Build
            those with `in_channels=-1` to have it worked out.
        image_shape (tuple[int, int, int]): Size of the images.
        input_image_channels (int): Channels of the image. Do not count those of the rasterizer.
        input_graph_channels (int): Channels of `graph.x`. `0` if the graph has no `x`.
        out_channels (int): Predicted channels per node.
        predict (str): The graph attribute to predict, e.g. `"pressure"`, or `"coords"` to move the nodes. It is
            created if it does not exist. Default is `"x"`.
        mode (str): `"replace"` writes the prediction. `"add"` adds it to the current values, e.g. to deform a
            template mesh. Default is `"replace"`.
        image_levels (str | list[int] | list[list[int]], optional): Which levels of the image model to use, where `0` is
            the finest. By default this is its output. `"all"` or e.g. `[0, 2]` gives these levels to every
            node. `[[2], [1, 2], [0, 1]]` builds one graph model per entry. Each has its own levels, and
            improves the prediction of the one before. The levels are not resized.
        rasterizer (torch.nn.Module, optional): Draws the current graph as extra image channels before every step, e.g.
            `MaskRasterizer()`.
        voxel_size (float | tuple[float, float, float]): Size of a voxel in the units of `graph.coords`. Default is `1.0`
            (coordinates in voxels). The rasterizer has its own.
        n_iters (int): How many times the graph model is applied, with the same weights. Default is `1`.
        predict_channels (list[int], optional): Predict only these channels of the attribute.
        include_ids (list[str], optional): Predict only the nodes listed in these graph attributes.
        exclude_ids (list[str], optional): Predict all nodes except those listed in these graph attributes.
        coord_scale (float | str | None): See `im2sim.graph.GraphPredictor`. Default is `"auto"`.
        zero_init (bool): Start with the output layer at zero, so that `mode="add"` first returns the graph unchanged.
            Default is `False`.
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

    def __init__(
        self,
        image_encoder: Config | torch.nn.Module,
        graph_model: Config | torch.nn.Module | list[torch.nn.Module],
        image_shape: tuple[int, int, int],
        input_image_channels: int,
        input_graph_channels: int,
        out_channels: int,
        predict: str = "x",
        mode: str = "replace",
        image_levels: str | list[int] | list[list[int]] | None = None,
        rasterizer: torch.nn.Module | None = None,
        voxel_size: float | tuple[float, float, float] = 1.0,
        n_iters: int = 1,
        predict_channels: list[int] | None = None,
        include_ids: list[str] | None = None,
        exclude_ids: list[str] | None = None,
        coord_scale: float | str | None = "auto",
        zero_init: bool = False,
        projection: torch.nn.Module | None = None,
        return_intermediate_graphs: bool = False,
    ):
        super().__init__()
        if isinstance(image_shape, int) or len(image_shape) != 3:
            raise ValueError(f"image_shape must have three values, (X, Y, Z), got {image_shape}.")
        if n_iters < 1:
            raise ValueError(f"n_iters must be at least 1, got {n_iters}.")

        self.image_shape = tuple(image_shape)
        self.input_image_channels = input_image_channels
        self.input_graph_channels = input_graph_channels
        self.out_channels = out_channels
        self.predict = predict
        self.n_iters = n_iters
        self.return_intermediate_graphs = return_intermediate_graphs
        self.rasterizer = rasterizer

        # ---- image model ----
        encoder_channels = input_image_channels + self._rasterized_channels()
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
        writes_all_of_x = predict == "x" and predict_channels is None
        if self.n_steps > 1 and writes_all_of_x and out_channels != input_graph_channels:
            raise ValueError(
                f"With several steps, each graph model gets the 'x' predicted by the one before, so "
                f"out_channels={out_channels} must equal input_graph_channels={input_graph_channels}. "
                "Or predict another attribute."
            )
        # In replace mode the network sees its own previous prediction, but not values that are in the
        # graph at the start: in training these can be the target.
        self.use_previous = (
            mode == "replace" and predict not in ("x", "coords") and self.n_steps > 1
        )

        self.predictors = torch.nn.ModuleList()
        # Carry node features from one step to the next
        self.node_updates = torch.nn.ModuleList()
        graph_models = self._graph_model_list(graph_model, n_stages)
        for stage, (levels, model) in enumerate(zip(self.levels, graph_models, strict=True)):
            in_channels = input_graph_channels + sum(level_channels[i] for i in levels)
            uses_current = predict != "x" and (
                mode == "add" or predict == "coords" or self.use_previous
            )
            if isinstance(model, Config):
                network = _model_for(model, GRAPH_MODELS, "graph_model")
                model = network(
                    in_channels + (out_channels if uses_current else 0), out_channels, model
                )
            self.predictors.append(
                GraphPredictor(
                    graph_model=model,
                    in_channels=in_channels,
                    out_channels=out_channels,
                    predict=predict,
                    mode=mode,
                    predict_channels=predict_channels,
                    include_ids=include_ids,
                    exclude_ids=exclude_ids,
                    use_current=uses_current,
                    coord_scale=coord_scale,
                    zero_init=zero_init,
                )
            )
            is_last_step = stage == n_stages - 1 and n_iters == 1
            if predict != "x" and input_graph_channels > 0 and not is_last_step:
                self.node_updates.append(
                    torch.nn.Sequential(
                        torch.nn.Linear(in_channels, in_channels),
                        torch.nn.ReLU(),
                        torch.nn.Linear(in_channels, input_graph_channels),
                    )
                )

    # ---- building ----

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
        if isinstance(encoder, Config):
            network = _model_for(encoder, IMAGE_MODELS, "image_encoder")
            if image_levels is not None:
                return network(in_channels, None, rank=3, cfg=encoder, return_levels=True)
            channels = encoder.filters[0] if network is UNet else encoder.hidden_channels
            return network(in_channels, channels, rank=3, cfg=encoder)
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
        if getattr(encoder, "return_levels", False):
            return encoder.level_channels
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
                    return [features.shape[1] for features in _as_list(encoder(image))]
            except Exception as e:
                error = e
        raise ValueError(
            f"The image encoder {type(encoder).__name__} fails on an image of shape "
            f"{(1, in_channels, *self.image_shape)}: {error}"
        ) from error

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

    def _encode(self, image, graph) -> list[torch.Tensor]:
        if self.rasterizer is not None:
            image = torch.cat([image, self.rasterizer(graph, image)], dim=1)
        features = _as_list(self.image_encoder(image))
        # Deep supervision gives the lowest level first
        is_supervised = len(getattr(self.image_encoder, "supervision_levels", [])) > 1
        return features[::-1] if is_supervised else features

    def forward(
        self, image: torch.Tensor | None, graph: pyg.data.Data
    ) -> pyg.data.Data | list[pyg.data.Data]:
        """
        Args:
            image (torch.Tensor | None): Image of shape `(B, input_image_channels, *image_shape)`. With a rasterizer it
                can be `None`, for an empty image.
            graph (pyg.data.Data): Graph with `coords`, and `x` unless `input_graph_channels=0`. A batch of graphs
                needs one image per graph.

        Returns:
            pyg.data.Data | list[pyg.data.Data]: A copy of the graph with the prediction in `graph.<predict>`,
            or one for every step if `return_intermediate_graphs=True`.
        """
        self._check_inputs(image, graph)
        coords = graph.coords
        if image is None:
            batch_size = int(graph.batch.max()) + 1 if graph.batch is not None else 1
            image = coords.new_zeros(batch_size, self.input_image_channels, *self.image_shape)

        x = graph.x if graph.x is not None else coords.new_zeros(coords.shape[0], 0)
        current = x.new_zeros(coords.shape[0], self.out_channels) if self.use_previous else None

        features = None
        graphs = []
        for step in range(self.n_steps):
            stage = step % len(self.levels)
            if features is None or self.rasterizer is not None:
                features = self._encode(image, graph)
            sampled = [self.projection(features[i], graph) for i in self.levels[stage]]
            inputs = torch.cat([x, *sampled], dim=-1)

            predictor = self.predictors[stage]
            graph = predictor(graph, features=inputs, current=current)
            graphs.append(graph)

            if step < self.n_steps - 1:
                if self.predict == "x":
                    x = graph.x
                elif self.input_graph_channels > 0:
                    x = self.node_updates[stage](inputs)
                if self.use_previous:
                    values = graph[self.predict]
                    current = values[:, predictor.predict_channels or slice(None)]

        return graphs if self.return_intermediate_graphs else graph
