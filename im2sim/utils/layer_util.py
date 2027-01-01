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

import difflib
import inspect
import re
import warnings
from collections.abc import Callable
from copy import copy
from typing import Any

import torch
import torch_geometric as pyg
import torch_geometric.nn as gnn


def make_registry(lib: Any, regex: Callable):
    if lib is None:
        registry = NormalizedDict({})
    else:
        registry = NormalizedDict(
            {name: getattr(lib, name) for name in dir(lib) if re.search(regex, name)}
        )

    def register(cls=None, *, name=None):
        def decorator(obj):
            registry[name or obj.__name__] = obj
            return obj

        return decorator(cls) if cls else decorator

    return registry, register


def normalize_key(key: str) -> str:
    return key.replace(" ", "").replace("_", "").lower()


class NormalizedDict:
    def __init__(self, data: dict):
        self._data = {}
        self._names = {}
        for key, val in data.items():
            self[key] = val

    def __setitem__(self, key, value):
        self._data[normalize_key(key)] = value
        self._names[normalize_key(key)] = key

    def __getitem__(self, key):
        return self._data[normalize_key(key)]

    def __contains__(self, key):
        return normalize_key(key) in self._data

    def names(self):
        """The keys as they were given."""
        return self._names.values()

    def keys(self):
        return self._data.keys()

    def values(self):
        return self._data.values()

    def items(self):
        return self._data.items()

    def __str__(self):
        return str(self._data)


activation_pattern = re.compile(
    r"(ReLU|ELU|LeakyReLU|PReLU|RReLU|GELU|SiLU|"
    r"Sigmoid|Tanh|Softmax|Softplus|SELU|CELU|"
    r"Threshold|Hardtanh|Hardswish|Mish)"
)
ACTIVATIONS, register_activation = make_registry(torch.nn, activation_pattern)


layer_pattern = r"(Conv|Pool|Norm|Upsample|PixelShuffle|Dropout)"


IMAGE_LAYERS, register_image_layer = make_registry(torch.nn, layer_pattern)

# PyG type graph layers input graph attributes separately and output graph attributes separately,
# so we need to wrap them in a class that takes a graph as input and outputs a graph.
# This works for layers that output a single tensor, but not for layers that output multiple tensors (like pooling layers).
# This is done in the PyG_Wrapper class below.
PYG_LAYERS, register_pyg_layer = make_registry(gnn, layer_pattern)

# For custom layers that operate directly on graphs and output graphs, we can register them directly in the GRAPH_LAYERS registry.
# For PyG layers that output multiple tensors (like pooling layers), we can wrap them in a PyG_Wrapper and register them in the GRAPH_LAYERS registry.
GRAPH_LAYERS, register_graph_layer = make_registry(None, None)

# Temporal (rank + 1)D image layers, registered in `im2sim.layers.temporal_layers`.
TEMPORAL_LAYERS, register_temporal_layer = make_registry(None, None)


class UnsupportedTemporalLayerError(ValueError):
    pass


class InvalidBlockConfigError(ValueError):
    """A block config is invalid."""


COMBINE_TYPES = ("add", "concat", "multiply", "average")


def unknown_name_message(kind: str, name: Any, valid) -> str:
    """Error message for a name that is not in `valid`, with the closest match or all valid names."""
    valid = sorted(set(valid))
    matches = difflib.get_close_matches(str(name).lower(), [v.lower() for v in valid], n=1)
    match = next((v for v in valid if matches and v.lower() == matches[0]), None)
    hint = f" Did you mean '{match}'?" if match else ""
    shown = f" Valid names: {', '.join(valid)}." if len(valid) <= 40 else ""
    return f"Unknown {kind} '{name}'.{hint}{shown}"


def check_combine_type(argument: str, value: str) -> str:
    """Check a `residual_type` or `fusion_type`, and return it in lower case."""
    normalized = str(value).strip().lower()
    if normalized not in COMBINE_TYPES:
        raise ValueError(unknown_name_message(argument, value, COMBINE_TYPES))
    return normalized


def warn_if_relu_before(cfg):
    """Warn if a block config applies a ReLU directly before a sigmoid or softmax."""
    if (
        isinstance(cfg.activation, str)
        and isinstance(cfg.out_activation, str)
        and cfg.activation.lower() == "relu"
        and cfg.out_activation.lower() in {"sigmoid", "softmax"}
    ):
        warnings.warn(
            f"activation='{cfg.activation}' is applied before "
            f"out_activation='{cfg.out_activation}', which then never sees negative values (a "
            "sigmoid cannot go below 0.5). Set activation=None for an output block.",
            UserWarning,
            stacklevel=3,
        )


RESIDUAL_POSITIONS = ("after_activation", "before_activation")


def check_residual_position(value: str) -> bool:
    """Whether residual connections are added before the activation. An error if `value` is not valid."""
    if value not in RESIDUAL_POSITIONS:
        raise ValueError(unknown_name_message("residual_position", value, RESIDUAL_POSITIONS))
    return value == "before_activation"


def to_per_axis(voxel_size: float | tuple[float, ...], n_axes: int = 3) -> tuple[float, ...]:
    """One value per axis, from a single number or a sequence with `n_axes` values."""
    if isinstance(voxel_size, int | float):
        return (float(voxel_size),) * n_axes
    voxel_size = tuple(float(v) for v in voxel_size)
    if len(voxel_size) != n_axes:
        raise ValueError(f"voxel_size must be one number or {n_axes}, got {len(voxel_size)}.")
    return voxel_size


def register_with_ranks(base_name, ranks=(1, 2, 3), register=register_image_layer):
    """
    Register a layer class that takes a `rank` argument once per rank, as `f"{base_name}{rank}d"`.

    Each registered layer is a subclass named `f"{cls.__name__}{rank}d"` with `rank` bound, so its
    signature only contains the remaining arguments. The decorated class itself is returned unchanged.
    """

    def decorator(cls):
        original_init = cls.__init__
        original_signature = inspect.signature(original_init)

        parameters = [
            p for name, p in original_signature.parameters.items() if name not in ("self", "rank")
        ]

        signature = original_signature.replace(parameters=parameters)

        for r in ranks:
            name = f"{base_name}{r}d"

            def __init__(self, *args, _rank=r, _init=original_init, **kwargs):
                _init(self, *args, rank=_rank, **kwargs)

            __init__.__signature__ = signature

            layer_cls = type(
                f"{cls.__name__}{r}d",
                (cls,),
                {"__init__": __init__},
            )
            layer_cls.__signature__ = signature

            register(name=name)(layer_cls)

        return cls

    return decorator


def get_image_layer(name: str, rank: int, temporal: bool = False) -> torch.nn.Module:
    """
    Get a PyTorch layer by name, optionally its temporal (rank + 1)D version.

    Args:
        name: Layer name (e.g., 'Conv', 'MaxPool', 'BatchNorm')
        rank: Spatial rank (1, 2, or 3)
        temporal: If True, return the temporal version of the layer from
            `im2sim.layers.temporal_layers`, which accepts inputs of shape (N, C, T, *spatial).

    Returns:
        Layer class

    Raises:
        UnsupportedTemporalLayerError: If `temporal` is True and the layer has no temporal version
            for the given rank.
    """

    if name is None:
        return torch.nn.Identity

    if temporal:
        return _get_temporal_layer(name, rank)

    rank_name = f"{name}{rank}d"

    layer_class = None
    try:
        layer_class = IMAGE_LAYERS[rank_name]
    except KeyError:
        try:
            layer_class = IMAGE_LAYERS[name]
        except KeyError:
            names = {re.sub(r"[123]d$", "", n) for n in IMAGE_LAYERS.names()}
            raise ValueError(
                unknown_name_message(f"rank {rank} image layer", name, names)
            ) from None

    return layer_class


def _get_temporal_layer(name: str, rank: int) -> torch.nn.Module:
    # Importing the module registers the temporal layers in TEMPORAL_LAYERS
    from im2sim.layers.temporal_layers import SUPPORTED_TEMPORAL_LAYERS, TEMPORAL_RANKS

    rank_name = f"{name}{rank}d"
    if rank_name not in TEMPORAL_LAYERS:
        raise UnsupportedTemporalLayerError(
            f"Layer {name} with rank {rank} has no temporal implementation. Temporal layers are "
            f"only available for ranks {list(TEMPORAL_RANKS)} and the layers "
            f"{list(SUPPORTED_TEMPORAL_LAYERS)}."
        )
    return TEMPORAL_LAYERS[rank_name]


def get_activation(name) -> torch.nn.Module:
    """An activation from its name, `None`, or a `LayerConfig` with a name and settings."""
    kwargs = getattr(name, "kwargs", {})
    name = getattr(name, "name", name)
    if name is None:
        return torch.nn.Identity()

    if name not in ACTIVATIONS:
        raise ValueError(unknown_name_message("activation", name, ACTIVATIONS.names()))
    activation = ACTIVATIONS[name]

    if activation is torch.nn.Softmax:
        return torch.nn.Softmax(**{"dim": 1, **kwargs})

    return activation(**kwargs)


class PyGParameterError(TypeError):
    pass


class PyGWrapperError(TypeError):
    pass


def _match_attrs_to_signature(graph, module):
    sig = inspect.signature(module.forward)

    attrs = []

    for name, _param in sig.parameters.items():
        if name == "self":
            continue

        if hasattr(graph, name):
            value = getattr(graph, name)

            # Ignore methods/functions
            if callable(value):
                continue

            attrs.append(name)

    return attrs


class PyG_Wrapper(torch.nn.Module):
    """
    A wrapper for PyG modules to make the forward method accept and return a PyG Data object instead of separated attributes
    Needs to be initialised with a pre-initialised PyG Module.
    """

    def __init__(self, pyg_module: torch.nn.Module):
        super().__init__()
        self.pyg_module = pyg_module

    def forward(self, graph):
        attrs = _match_attrs_to_signature(graph, self.pyg_module)
        out = self.pyg_module(**{attr: getattr(graph, attr) for attr in attrs})
        if not isinstance(out, torch.Tensor):
            raise PyGWrapperError(
                f"PyG layers that have multiple outputs like {self.pyg_module.__class__.__name__} are not currently supported. Consider changing PyG layer or writing a custom wrapper"
            )

        out_graph = copy(graph)
        out_graph.x = out
        return out_graph


@register_graph_layer(name="GraphIdentity")
class GraphIdentity(torch.nn.Module):
    def forward(self, graph: pyg.data.Data) -> pyg.data.Data:
        """
        Args:
            graph (pyg.data.Data): The input graph.

        Returns:
            pyg.data.Data: The same graph as input.
        """
        return graph


def get_graph_layer(
    name: str, args: list[Any] = None, kwargs: dict[str, Any] = None
) -> torch.nn.Module:
    if name is None:
        return GraphIdentity()

    if args is None:
        args = []
    if kwargs is None:
        kwargs = {}

    if name in GRAPH_LAYERS:
        module = GRAPH_LAYERS[name](*args, **kwargs)
    elif name in PYG_LAYERS:
        module = PyG_Wrapper(PYG_LAYERS[name](*args, **kwargs))
    else:
        raise ValueError(
            unknown_name_message("graph layer", name, [*GRAPH_LAYERS.names(), *PYG_LAYERS.names()])
        )

    return module


def standardize_spatial_factors(factors, rank):
    """
    Convert a sequence of spatial factors into a standardized list of tuples.
    """
    standardized = []

    for f in factors:
        if isinstance(f, int):
            standardized.append(tuple([f] * rank))
        elif isinstance(f, (tuple, list)):
            standardized.append(tuple(f))
        else:
            raise TypeError(f"Each factor must be an int, tuple, or list, got {type(f).__name__}")

    return standardized


def apply_residual_connection(*inputs, connection_type: str = "add"):
    if len(inputs) == 0:
        raise ValueError("At least one input tensor is required")

    if connection_type.lower().strip() == "add":
        return torch.stack(inputs, dim=0).sum(dim=0)

    elif connection_type.lower().strip() == "concat":
        return torch.cat(inputs, dim=1)

    elif connection_type.lower().strip() == "multiply":
        result = inputs[0]
        for x in inputs[1:]:
            result = result * x
        return result

    elif connection_type.lower().strip() == "average":
        return torch.stack(inputs, dim=0).mean(dim=0)

    else:
        raise ValueError(f"Unsupported residual connection type: {connection_type}")


def resize_nearest(x: torch.Tensor, size) -> torch.Tensor:
    """
    Nearest-neighbour resize of all dimensions after (N, C) to `size`.

    Equivalent to `torch.nn.functional.interpolate(x, size=size)`, which only supports up to 3
    spatial dimensions, but also works for inputs with more, e.g. (N, C, T, D, H, W) inputs of
    temporal 3D models.

    Args:
        x (torch.Tensor): Input of shape (N, C, *dims).
        size (Sequence[int]): Output size of the dimensions after (N, C).

    Returns:
        torch.Tensor: Resized tensor of shape (N, C, *size).
    """
    size = tuple(size)
    if x.ndim <= 5:
        return torch.nn.functional.interpolate(x, size=size)

    # Nearest interpolation is separable, so resize one dim at a time using the same index rule
    # as PyTorch: min(floor(i * in / out), in - 1), computed in float32.
    for dim, (in_size, out_size) in enumerate(zip(x.shape[2:], size, strict=True), start=2):
        if in_size == out_size:
            continue
        scale = torch.tensor(in_size / out_size, dtype=torch.float32)
        idx = torch.arange(out_size, dtype=torch.float32) * scale
        idx = idx.floor().long().clamp(max=in_size - 1).to(x.device)
        x = x.index_select(dim, idx)
    return x


def call_with_supported_kwargs(fn, kwargs):
    sig = inspect.signature(fn)
    supported = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(**supported)
