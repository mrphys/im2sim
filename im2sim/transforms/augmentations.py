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
"""Random changes of images, masks and graphs for training (augmentation)."""

import copy
import itertools
import math

import torch
from torch_geometric.data.data import BaseData

from im2sim.data.core import Operation, Transform, register_op
from im2sim.utils.layer_util import to_per_axis

POSITIONS = ("coords", "pos")  # the graph attributes that hold the positions of the nodes

# ------------------------------------------------------------------------------------
# SHARED PARTS
# ------------------------------------------------------------------------------------


def _uniform(low, high):
    return low + (high - low) * torch.rand(1).item()


def _check_p(p):
    if not 0 <= p <= 1:
        raise ValueError(f"p must be between 0 and 1, got {p}.")


def _check_not_negative(**settings):
    for name, value in settings.items():
        values = value if isinstance(value, (list, tuple)) else [value]
        if min(values) < 0:
            raise ValueError(f"{name} must not be negative, got {value}.")


def _check_range(name, value):
    if not isinstance(value, (list, tuple)) or len(value) != 2 or not 0 < value[0] <= value[1]:
        raise ValueError(f"{name} must be (low, high) with 0 < low <= high, got {value}.")


def _per_axis(name, value, rank):
    """One value per axis of an image, from a number or a list."""
    if isinstance(value, (list, tuple)):
        if len(value) != rank:
            raise ValueError(f"{name} must be one number or {rank} for {rank}D, got {value}.")
        return tuple(value)
    return (value,) * rank


def _position_attrs(graph):
    return [name for name in POSITIONS if name in graph and graph[name] is not None]


def _with_num_nodes(entry):
    """PyTorch Geometric cannot count the nodes of a graph that only has `coords`, and then cannot make batches."""
    if isinstance(entry, BaseData) and _position_attrs(entry) and entry.num_nodes is None:
        entry = copy.copy(entry)
        entry.num_nodes = len(entry[_position_attrs(entry)[0]])
    return entry


def _split_inputs(inputs, name):
    """The positions in `inputs` of the images and of the graphs."""
    images, graphs = [], []
    for i, entry in enumerate(inputs):
        if torch.is_tensor(entry):
            images.append(i)
        elif isinstance(entry, BaseData) and _position_attrs(entry):
            graphs.append(i)
        else:
            kind = type(entry).__name__
            missing = f"{kind} without them" if isinstance(entry, BaseData) else kind
            raise TypeError(
                f"{name} needs tensors, or graphs with `coords` or `pos`, got {missing}."
            )
    return images, graphs


def _spatial_shape(images, graphs):
    """The size of the images, or `None` without images, and the number of axes. Everything has to match."""
    shapes = {tuple(image.shape[1:]) for image in images}
    if len(shapes) > 1:
        raise ValueError(
            f"The images need the same size, with the channels first, got {sorted(shapes)}."
        )
    ranks = {graph[name].shape[-1] for graph in graphs for name in _position_attrs(graph)}
    ranks |= {len(shape) for shape in shapes}
    if len(ranks) > 1 or not ranks <= {2, 3}:
        raise ValueError(
            "The columns of `coords` and the axes of the images must match, and there must be two or three. "
            f"The images, without the channels, have the size {sorted(shapes)}, and the graphs "
            f"{[graph[name].shape[-1] for graph in graphs for name in _position_attrs(graph)]} columns."
        )
    return (shapes.pop() if shapes else None), ranks.pop()


def _check_vectors(vectors, graphs, rank):
    for name, columns in (vectors or {}).items():
        if not any(name in graph for graph in graphs):
            raise KeyError(f"vectors names '{name}', but no graph has this attribute.")
        if len(columns) != rank:
            raise ValueError(f"vectors needs {rank} columns for '{name}', got {list(columns)}.")


def _change_vectors(graph, vectors, change):
    for name, columns in (vectors or {}).items():
        if name in graph:
            values = graph[name].clone()
            values[..., list(columns)] = change(values[..., list(columns)])
            graph[name] = values


def _move(graph, function):
    """Apply a function to the node positions."""
    for name in _position_attrs(graph):
        graph[name] = function(graph[name]).to(graph[name].dtype)


def _voxel_positions(shape, voxel_size):
    """The position of every voxel, shape (*shape, rank)."""
    axes = [
        torch.arange(n, dtype=torch.float32) * v for n, v in zip(shape, voxel_size, strict=True)
    ]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)


def _resample_image(image, voxels, fill):
    """Read an image of shape (C, *spatial) at `voxels`, shape (*spatial, rank), by linear interpolation."""
    x = image if image.dtype in (torch.float32, torch.float64) else image.float()
    if fill is None:
        fill = x.flatten(1).amin(1)
    fill = torch.as_tensor(fill, dtype=x.dtype, device=x.device).expand(len(x))
    fill = fill.view(-1, *[1] * (x.ndim - 1))
    last = torch.tensor([max(n - 1, 1) for n in x.shape[1:]])
    grid = (2 * voxels / last - 1).flip(-1)  # grid_sample wants the last axis first
    out = torch.nn.functional.grid_sample(
        (x - fill)[None],
        grid[None].to(x),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    return (out[0] + fill).to(image.dtype)


def _resample_mask(mask, voxels):
    """Read a mask of shape (C, *spatial) at the nearest voxels. It is 0 outside."""
    index = torch.floor(voxels + 0.5).long()
    size = torch.tensor(mask.shape[1:])
    inside = ((index >= 0) & (index < size)).all(-1).to(mask.device)
    index = torch.minimum(index.clamp(min=0), size - 1).to(mask.device)
    values = mask[(slice(None), *index.unbind(-1))]
    return torch.where(inside, values, torch.zeros((), dtype=mask.dtype, device=mask.device))


def _spline_weights(t):
    """The four weights of a uniform cubic B-spline, for the fraction `t` of a cell. Their sum is 1."""
    return torch.stack(
        [(1 - t) ** 3, 3 * t**3 - 6 * t**2 + 4, -3 * t**3 + 3 * t**2 + 3 * t + 1, t**3], dim=-1
    ).div(6)


class _SmoothField:
    """
    A smooth random field: a cubic B-spline through random values on a coarse grid of points.

    Its values stay between the smallest and largest random value, and each of its derivatives below
    `1.5 * magnitude / spacing`.
    """

    def __init__(self, low, high, spacing, magnitude, n_values):
        self.low = torch.as_tensor(low, dtype=torch.float64)
        self.spacing = torch.as_tensor(spacing, dtype=torch.float64)
        high = torch.as_tensor(high, dtype=torch.float64)
        self.n_cells = (torch.floor((high - self.low) / self.spacing).long() + 1).tolist()
        size = (*(n + 3 for n in self.n_cells), n_values)
        self.points = magnitude * (2 * torch.rand(size, dtype=torch.float64) - 1)

    def _cell(self, x, axis):
        t = (x - self.low[axis]) / self.spacing[axis]
        cell = torch.floor(t).long().clamp(0, self.n_cells[axis] - 1)
        return cell, _spline_weights((t - cell).clamp(0, 1))

    def on_grid(self, axes):
        """The field on a regular grid, given by the positions along each axis."""
        out = self.points
        for axis, x in enumerate(axes):
            cell, weights = self._cell(x.double(), axis)
            basis = torch.zeros(len(x), self.n_cells[axis] + 3, dtype=torch.float64)
            basis.scatter_(1, cell[:, None] + torch.arange(4), weights)
            out = torch.movedim(torch.tensordot(basis, out, dims=([1], [axis])), 0, axis)
        return out

    def at(self, positions):
        """The field at any positions, shape (N, rank)."""
        cells, weights = zip(
            *(self._cell(positions[:, a], a) for a in range(positions.shape[1])), strict=True
        )
        out = 0
        for corner in itertools.product(range(4), repeat=len(cells)):
            weight = math.prod(w[:, k] for w, k in zip(weights, corner, strict=True))
            index = tuple(cell + k for cell, k in zip(cells, corner, strict=True))
            out = out + weight[:, None] * self.points[index]
        return out


# ------------------------------------------------------------------------------------
# OPERATIONS ON IMAGES, MASKS AND GRAPHS TOGETHER
# ------------------------------------------------------------------------------------


class _WarpOp(Operation):
    """Moves images, masks and graphs in the same way. A subclass makes the random movement."""

    name = "The transform"

    def __init__(self, masks, vectors, voxel_size, fill, p):
        _check_p(p)
        self.masks = list(masks or [])
        self.vectors = vectors
        self.voxel_size = voxel_size
        self.fill = fill
        self.p = p

    def forward(self, *inputs):
        image_ids, graph_ids = _split_inputs(inputs, self.name)
        for i in image_ids:
            if i not in self.masks and not inputs[i].is_floating_point():
                raise ValueError(
                    f"{self.name} got an image with whole numbers ({inputs[i].dtype}). If it is a mask or has "
                    "labels, add its key to mask_keys. Otherwise convert it with .float()."
                )
        graphs = [inputs[i] for i in graph_ids]
        shape, rank = _spatial_shape([inputs[i] for i in image_ids], graphs)
        voxel_size = to_per_axis(self.voxel_size, rank)
        _check_vectors(self.vectors, graphs, rank)
        self.check(rank)
        inputs = [_with_num_nodes(entry) for entry in inputs]
        outputs = list(inputs)
        if torch.rand(1).item() >= self.p:
            return outputs

        positions = [graph[name] for graph in graphs for name in _position_attrs(graph)]
        positions = [p.detach().double().cpu() for p in positions]
        voxels, move, turn = self.make(shape, rank, voxel_size, positions)
        for i in image_ids:
            if i in self.masks:
                outputs[i] = _resample_mask(inputs[i], voxels)
            else:
                outputs[i] = _resample_image(inputs[i], voxels, self.fill)
        for i in graph_ids:
            outputs[i] = copy.copy(inputs[i])
            _move(outputs[i], lambda x: move(x.double().cpu()).to(x.device))
            _change_vectors(outputs[i], self.vectors, turn)
        return outputs

    def check(self, rank):
        """Raise an error if the settings do not fit the number of axes."""

    def make(self, shape, rank, voxel_size, positions):
        """
        Make a random movement.

        Returns:
            tuple: Where to read each voxel of the new image, in voxels; the function that moves node positions;
            and the function that turns vectors.
        """
        raise NotImplementedError


@register_op
class RandomAffineOp(_WarpOp):
    """
    Rotates, moves and scales all its inputs in the same random way. See `im2sim.transforms.RandomAffine`.

    Args:
        rotation (float | list[float]): The largest angle in degrees, for all axes or one per axis.
        translation (float | list[float]): The largest movement along each axis, in the units of `voxel_size`.
        scale (tuple[float, float]): The smallest and largest scale.
        masks (list[int], optional): Which of the inputs are masks.
        vectors (dict[str, list[int]], optional): The columns of graph attributes that hold a vector.
        voxel_size (float | tuple[float, ...]): Size of a voxel in the units of the node positions.
        fill (float, optional): Value outside of the image. By default the smallest value of each channel.
        p (float): The probability of changing a sample.
    """

    name = "RandomAffine"

    def __init__(
        self,
        rotation=15.0,
        translation=0.0,
        scale=(1.0, 1.0),
        masks=None,
        vectors=None,
        voxel_size=1.0,
        fill=None,
        p=1.0,
    ):
        super().__init__(masks, vectors, voxel_size, fill, p)
        _check_not_negative(rotation=rotation, translation=translation)
        _check_range("scale", scale)
        self.rotation = rotation
        self.translation = translation
        self.scale = tuple(scale)

    def check(self, rank):
        _per_axis("rotation", self.rotation, 3 if rank == 3 else 1)
        _per_axis("translation", self.translation, rank)

    def _random_rotation(self, rank):
        largest = _per_axis("rotation", self.rotation, 3 if rank == 3 else 1)
        rotation = torch.eye(rank, dtype=torch.float64)
        for axis, angle in enumerate(largest):
            angle = math.radians(_uniform(-angle, angle))
            i, j = ((axis + 1) % 3, (axis + 2) % 3) if rank == 3 else (0, 1)
            step = torch.eye(rank, dtype=torch.float64)
            step[i, i] = step[j, j] = math.cos(angle)
            step[i, j], step[j, i] = -math.sin(angle), math.sin(angle)
            rotation = step @ rotation
        return rotation

    def make(self, shape, rank, voxel_size, positions):
        rotation = self._random_rotation(rank)
        scale = _uniform(*self.scale)
        largest = _per_axis("translation", self.translation, rank)
        shift = torch.tensor([_uniform(-t, t) for t in largest], dtype=torch.float64)
        voxel = torch.tensor(voxel_size, dtype=torch.float64)
        voxels = None
        if shape is None:
            centre = torch.cat(positions).mean(0)
        else:
            centre = (torch.tensor(shape) - 1) / 2 * voxel
            # new = centre + shift + scale * R (old - centre), so old = centre + R^T (new - centre - shift) / scale
            new = _voxel_positions(shape, voxel_size)
            back = (rotation / scale).float()  # row vectors times R are R^T times column vectors
            voxels = ((new - (centre + shift).float()) @ back + centre.float()) / voxel.float()

        def move(x):
            return (x - centre) @ rotation.T * scale + centre + shift

        return voxels, move, lambda v: v @ rotation.T.to(v)


@register_op
class RandomElasticOp(_WarpOp):
    """
    Deforms all its inputs in the same smooth, random way. See `im2sim.transforms.RandomElastic`.

    Args:
        magnitude (float): The largest movement along each axis, in the units of `voxel_size`.
        spacing (float): Distance between the random movements that are joined smoothly, in the same units.
        masks (list[int], optional): Which of the inputs are masks.
        voxel_size (float | tuple[float, ...]): Size of a voxel in the units of the node positions.
        fill (float, optional): Value outside of the image. By default the smallest value of each channel.
        p (float): The probability of changing a sample.
    """

    name = "RandomElastic"

    def __init__(self, magnitude=3.0, spacing=20.0, masks=None, voxel_size=1.0, fill=None, p=1.0):
        super().__init__(masks, None, voxel_size, fill, p)
        _check_not_negative(magnitude=magnitude)
        # With this limit, two points can never swap places: over 3 axes, the change of the movement is at most
        # 3 * 1.5 * 0.2 = 0.9 of the distance between them. See _SmoothField.
        if magnitude > 0.2 * spacing * (1 + 1e-9):
            raise ValueError(
                f"magnitude={magnitude} is too large for spacing={spacing}: the image could fold over itself. "
                f"Use a magnitude of at most {0.2 * spacing:g}, or a spacing of at least {5 * magnitude:g}."
            )
        self.magnitude = magnitude
        self.spacing = spacing

    def make(self, shape, rank, voxel_size, positions):
        corners = [torch.stack([p.amin(0), p.amax(0)]) for p in positions if len(p)]
        if shape is not None:
            size = (torch.tensor(shape) - 1) * torch.tensor(voxel_size, dtype=torch.float64)
            corners.append(torch.stack([torch.zeros(rank, dtype=torch.float64), size]))
        corners = torch.cat(corners) if corners else torch.zeros(1, rank, dtype=torch.float64)
        spacing = [max(self.spacing, 1e-12)] * rank
        low, high = corners.amin(0) - self.magnitude, corners.amax(0) + self.magnitude
        field = _SmoothField(low, high, spacing, self.magnitude, rank)

        voxels = None
        if shape is not None:
            axes = [torch.arange(n) * v for n, v in zip(shape, voxel_size, strict=True)]
            new = _voxel_positions(shape, voxel_size)
            voxels = (new + field.on_grid(axes).float()) / torch.tensor(voxel_size)

        def move(x):
            # The new image at y shows the old image at y + field(y). So a node at x moves to the y with
            # y + field(y) = x. The field changes slowly enough that these steps always converge.
            y = x
            for _ in range(200):
                previous, y = y, x - field.at(y)
                if (y - previous).abs().max() < 1e-6 * self.spacing:
                    break
            return y

        return voxels, (lambda x: move(x) if len(x) else x), None


@register_op
class RandomFlipOp(Operation):
    """
    Flips all its inputs along the same, randomly chosen axes. See `im2sim.transforms.RandomFlip`.

    Args:
        axes (list[int], optional): The axes that can be flipped. By default all except the first, which holds the channels.
        p (float, optional): The probability of flipping each axis. Default is 0.5.
        vectors (dict[str, list[int]], optional): The columns of graph attributes that hold a vector.
        voxel_size (float | tuple[float, ...]): Size of a voxel in the units of the node positions. Default is 1.0.
    """

    def __init__(self, axes=None, p=0.5, vectors=None, voxel_size=1.0):
        _check_p(p)
        self.axes = [axes] if isinstance(axes, int) else axes
        self.p = p
        self.vectors = vectors
        self.voxel_size = voxel_size

    def forward(self, *inputs):
        image_ids, graph_ids = _split_inputs(inputs, "RandomFlip")
        images, graphs = [inputs[i] for i in image_ids], [inputs[i] for i in graph_ids]
        axes = self.axes
        if axes is None and len({image.ndim for image in images}) > 1:
            raise ValueError(
                "The images have different numbers of dimensions. Set the axes, counted from the end, "
                "e.g. axes=(-2, -1)."
            )
        shape = rank = None
        if graphs:
            shape, rank = _spatial_shape(images, graphs)
            _check_vectors(self.vectors, graphs, rank)
        elif self.vectors:
            _check_vectors(self.vectors, graphs, 0)
        if axes is None:
            axes = range(1, images[0].ndim if images else rank + 1)
        chosen = [axis for axis in axes if torch.rand(1).item() < self.p]

        inputs = [_with_num_nodes(entry) for entry in inputs]
        outputs = list(inputs)
        for i in image_ids:
            outputs[i] = inputs[i].flip(chosen)
        if not graphs or not chosen:
            return outputs

        if any(not (1 <= axis <= rank or -rank <= axis <= -1) for axis in chosen):
            raise ValueError(
                f"axes must be between 1 and {rank}, or -{rank} and -1, got {self.axes}."
            )
        columns = [axis - 1 if axis > 0 else rank + axis for axis in chosen]
        sign = torch.ones(rank, dtype=torch.float64)
        sign[columns] = -1
        if shape is None:
            positions = [graph[name] for graph in graphs for name in _position_attrs(graph)]
            centre = torch.cat([p.detach().double().cpu() for p in positions]).mean(0)
        else:
            voxel_size = torch.tensor(to_per_axis(self.voxel_size, rank), dtype=torch.float64)
            centre = (torch.tensor(shape) - 1) / 2 * voxel_size
        for i in graph_ids:
            graph = outputs[i] = copy.copy(inputs[i])
            _move(
                graph,
                lambda x: (x.double() - centre.to(x.device)) * sign.to(x.device)
                + centre.to(x.device),
            )
            _change_vectors(graph, self.vectors, lambda v: v * sign.to(v))
            if len(set(columns)) % 2:
                self._turn_cells(graph)
        return outputs

    @staticmethod
    def _turn_cells(graph):
        """A mirror image turns triangles and tetrahedra inside out. Swapping two of their nodes corrects this."""
        for name in graph.keys():  # noqa: SIM118, a graph is not a dictionary
            is_cells = name == "face" or name.endswith("cell_index")
            if is_cells and torch.is_tensor(graph[name]) and graph[name].shape[0] in (3, 4):
                cells = graph[name].clone()
                cells[:2] = graph[name][:2].flip(0)
                graph[name] = cells


@register_op
class RandomCropOp(Operation):
    """
    Takes the same random part of all its inputs. See `im2sim.transforms.RandomCrop`.

    Args:
        size (int | list[int | None]): Size of the part in voxels, for all axes or one per axis.
        voxel_size (float | tuple[float, ...]): Size of a voxel in the units of the node positions. Default is 1.0.
    """

    def __init__(self, size, voxel_size=1.0):
        sizes = size if isinstance(size, (list, tuple)) else [size]
        if any(s is not None and s < 1 for s in sizes):
            raise ValueError(f"size must be at least 1, got {size}.")
        self.size = size
        self.voxel_size = voxel_size

    def forward(self, *inputs):
        image_ids, graph_ids = _split_inputs(inputs, "RandomCrop")
        if not image_ids:
            raise ValueError("RandomCrop needs an image, which sets the area to choose from.")
        shape, rank = _spatial_shape([inputs[i] for i in image_ids], [inputs[i] for i in graph_ids])
        voxel_size = to_per_axis(self.voxel_size, rank)
        size = [
            n if s is None else s
            for s, n in zip(_per_axis("size", self.size, rank), shape, strict=True)
        ]
        if any(s > n for s, n in zip(size, shape, strict=True)):
            raise ValueError(
                f"size {tuple(size)} is larger than the image, which has {shape} voxels."
            )
        start = [int(torch.randint(n - s + 1, (1,))) for s, n in zip(size, shape, strict=True)]

        inputs = [_with_num_nodes(entry) for entry in inputs]
        outputs = list(inputs)
        part = (slice(None), *(slice(a, a + s) for a, s in zip(start, size, strict=True)))
        for i in image_ids:
            outputs[i] = inputs[i][part].clone()
        corner = torch.tensor(
            [a * v for a, v in zip(start, voxel_size, strict=True)], dtype=torch.float64
        )
        for i in graph_ids:
            outputs[i] = copy.copy(inputs[i])
            _move(outputs[i], lambda x: x.double() - corner.to(x.device))
        return outputs


# ------------------------------------------------------------------------------------
# OPERATIONS ON THE VALUES OF AN IMAGE
# ------------------------------------------------------------------------------------


class _IntensityOp(Operation):
    """Changes the values of an image with the channels first. A subclass has `change`."""

    def __init__(self, p):
        _check_p(p)
        self.p = p

    def forward(self, x):
        name = type(self).__name__.removesuffix("Op")
        if not torch.is_tensor(x) or not x.is_floating_point():
            kind = x.dtype if torch.is_tensor(x) else type(x).__name__
            raise TypeError(f"{name} needs an image with float values, got {kind}.")
        if torch.rand(1).item() >= self.p:
            return x
        return self.change(x).to(x.dtype)

    def change(self, x):
        raise NotImplementedError

    @staticmethod
    def per_channel(function, x):
        """A statistic of each channel, which can be broadcast to the image."""
        return function(x.flatten(1), 1).view(-1, *[1] * (x.ndim - 1))


@register_op
class RandomNoiseOp(_IntensityOp):
    """
    Adds Gaussian noise to an image. See `im2sim.transforms.RandomNoise`.

    Args:
        std (float): The largest standard deviation, as a part of the standard deviation of each channel.
        p (float): The probability of changing an image.
    """

    def __init__(self, std=0.1, p=1.0):
        super().__init__(p)
        _check_not_negative(std=std)
        self.std = std

    def change(self, x):
        return x + _uniform(0, self.std) * self.per_channel(torch.std, x) * torch.randn_like(x)


@register_op
class RandomContrastOp(_IntensityOp):
    """
    Changes the contrast and brightness of an image. See `im2sim.transforms.RandomContrast`.

    Args:
        contrast (float): The largest change of the contrast, between 0 and 1.
        brightness (float): The largest shift, as a part of the standard deviation of each channel.
        p (float): The probability of changing an image.
    """

    def __init__(self, contrast=0.2, brightness=0.0, p=1.0):
        super().__init__(p)
        _check_not_negative(contrast=contrast, brightness=brightness)
        if contrast > 1:
            raise ValueError(f"contrast must be between 0 and 1, got {contrast}.")
        self.contrast = contrast
        self.brightness = brightness

    def change(self, x):
        mean, std = self.per_channel(torch.mean, x), self.per_channel(torch.std, x)
        factor = _uniform(1 - self.contrast, 1 + self.contrast)
        return (x - mean) * factor + mean + _uniform(-self.brightness, self.brightness) * std


@register_op
class RandomGammaOp(_IntensityOp):
    """
    Makes the middle values of an image brighter or darker. See `im2sim.transforms.RandomGamma`.

    Args:
        gamma (tuple[float, float]): The smallest and largest exponent.
        p (float): The probability of changing an image.
    """

    def __init__(self, gamma=(0.7, 1.5), p=1.0):
        super().__init__(p)
        _check_range("gamma", gamma)
        self.gamma = tuple(gamma)

    def change(self, x):
        low, high = self.per_channel(torch.amin, x), self.per_channel(torch.amax, x)
        width = torch.where(high > low, high - low, torch.ones_like(low))
        gamma = math.exp(_uniform(*map(math.log, self.gamma)))
        return ((x - low) / width).clamp(0, 1) ** gamma * width + low


@register_op
class RandomBiasFieldOp(_IntensityOp):
    """
    Makes some regions of an image brighter and others darker. See `im2sim.transforms.RandomBiasField`.

    Args:
        strength (float): The largest logarithm of the factor.
        p (float): The probability of changing an image.
    """

    def __init__(self, strength=0.3, p=1.0):
        super().__init__(p)
        _check_not_negative(strength=strength)
        self.strength = strength

    def change(self, x):
        shape = x.shape[1:]
        size = [max(n - 1, 1) for n in shape]
        field = _SmoothField([0.0] * len(shape), size, [n / 2 for n in size], 1.0, 1)
        field = field.on_grid([torch.arange(n) for n in shape])[..., 0]
        field = field / field.abs().max() * _uniform(0, self.strength)
        low = self.per_channel(torch.amin, x)
        return (x - low) * torch.exp(field).to(x) + low


def _apply_along(x, matrix, axis):
    return torch.movedim(torch.tensordot(matrix.to(x), x, dims=([1], [axis])), 0, axis)


@register_op
class RandomBlurOp(_IntensityOp):
    """
    Blurs an image with a Gaussian filter. See `im2sim.transforms.RandomBlur`.

    Args:
        sigma (float | list[float]): The largest width in voxels, for all axes or one per axis.
        p (float): The probability of changing an image.
    """

    def __init__(self, sigma=1.0, p=1.0):
        super().__init__(p)
        _check_not_negative(sigma=sigma)
        self.sigma = sigma

    def change(self, x):
        part = _uniform(0, 1)
        for axis, sigma in enumerate(_per_axis("sigma", self.sigma, x.ndim - 1), start=1):
            sigma, n = sigma * part, x.shape[axis]
            if sigma == 0 or n == 1:
                continue
            radius = max(1, math.ceil(3 * sigma))
            offsets = torch.arange(-radius, radius + 1)
            weights = torch.exp(-((offsets / sigma) ** 2) / 2).double()
            source = (torch.arange(n)[:, None] + offsets).clamp(0, n - 1)  # repeats the edge
            matrix = torch.zeros(n, n, dtype=torch.float64)
            matrix.scatter_add_(1, source, (weights / weights.sum()).expand(n, -1).contiguous())
            x = _apply_along(x, matrix, axis)
        return x


@register_op
class RandomLowResolutionOp(_IntensityOp):
    """
    Lowers the resolution of an image, and keeps its size. See `im2sim.transforms.RandomLowResolution`.

    Args:
        factor (float | list[float]): The largest voxels, as a multiple of the present ones, for all axes or one per axis.
        p (float): The probability of changing an image.
    """

    def __init__(self, factor=2.0, p=1.0):
        super().__init__(p)
        if min(factor if isinstance(factor, (list, tuple)) else [factor]) < 1:
            raise ValueError(f"factor must be at least 1, got {factor}.")
        self.factor = factor

    def change(self, x):
        for axis, factor in enumerate(_per_axis("factor", self.factor, x.ndim - 1), start=1):
            n = x.shape[axis]
            m = max(1, round(n / _uniform(1, factor)))
            if m == n:
                continue
            width = n / m
            # Average over the large voxels: the part of each small voxel that lies in a large one
            start = torch.arange(m, dtype=torch.float64)[:, None] * width
            voxel = torch.arange(n, dtype=torch.float64)
            overlap = torch.minimum(start + width, voxel + 1) - torch.maximum(start, voxel)
            x = _apply_along(x, overlap.clamp(min=0) / width, axis)
            # Back to the first size, by linear interpolation between the centres of the large voxels
            t = ((voxel + 0.5) / width - 0.5).clamp(0, m - 1)
            lower = torch.floor(t).long()
            matrix = torch.zeros(n, m, dtype=torch.float64)
            matrix.scatter_add_(1, lower[:, None], (1 - (t - lower))[:, None])
            matrix.scatter_add_(1, (lower + 1).clamp(max=m - 1)[:, None], (t - lower)[:, None])
            x = _apply_along(x, matrix, axis)
        return x


@register_op
class RandomCoordNoiseOp(Operation):
    """
    Moves every node of a graph a little. See `im2sim.transforms.RandomCoordNoise`.

    Args:
        std (float): The largest standard deviation, in the units of the node positions.
        p (float): The probability of changing a graph.
    """

    def __init__(self, std, p=1.0):
        _check_p(p)
        _check_not_negative(std=std)
        self.std = std
        self.p = p

    def forward(self, graph):
        images, _ = _split_inputs([graph], "RandomCoordNoise")
        if images:
            raise TypeError("RandomCoordNoise needs graphs with `coords` or `pos`, got Tensor.")
        graph = _with_num_nodes(graph)
        if torch.rand(1).item() >= self.p:
            return graph
        graph = copy.copy(graph)
        positions = graph[_position_attrs(graph)[0]]
        noise = _uniform(0, self.std) * torch.randn_like(positions)
        _move(graph, lambda x: x + noise)
        return graph


# ------------------------------------------------------------------------------------
# TRANSFORMS
# ------------------------------------------------------------------------------------


def _mask_inputs(keys, mask_keys):
    """`keys` as a list, and which of them are masks."""
    keys = [keys] if isinstance(keys, str) else list(keys)
    mask_keys = [mask_keys] if isinstance(mask_keys, str) else list(mask_keys or [])
    unknown = [key for key in mask_keys if key not in keys]
    if unknown:
        raise ValueError(f"mask_keys has {unknown}, which must also be in keys. keys is {keys}.")
    return keys, [keys.index(key) for key in mask_keys]


def RandomAffine(
    keys: list[str],
    mask_keys: list[str] = None,
    rotation: float | list[float] = 15.0,
    translation: float | list[float] = 0.0,
    scale: tuple[float, float] = (1.0, 1.0),
    vectors: dict[str, list[int]] = None,
    voxel_size: float | tuple[float, ...] = 1.0,
    fill: float = None,
    p: float = 1.0,
    name: str = None,
) -> Transform:
    """
    Randomly rotates, moves and scales images, masks and graphs, all in the same way.

    It turns about the centre of the image, or about the mean node position if there is no image. The three changes are
    made in one step, so that an image is interpolated only once. Use it for training only.

    Rotating and moving a mesh keeps the results of a simulation true, as long as `vectors` names the ones with a
    direction and no direction is special, such as that of gravity. **Scaling does not**: a larger vessel has another flow.

    Args:
        keys (list): Keys of the images, masks and graphs that belong together. Images have the shape `(C, *spatial)`,
            and graphs need `coords` or `pos`.
        mask_keys (list, optional): Those of the `keys` that are masks. They get the value of the nearest voxel, so that
            labels are not mixed. Defaults to None.
        rotation (float | list, optional): Largest angle in degrees. In 3D, it is used about each axis, or give one per
            axis. Defaults to 15.
        translation (float | list, optional): Largest movement along each axis, or one per axis, in the units of
            `voxel_size`. Defaults to 0.
        scale (tuple, optional): Smallest and largest scale. Defaults to (1, 1), no change.
        vectors (dict, optional): Graph attributes with a direction, such as a velocity, which must turn with the mesh.
            For each, give the columns of its x, y and z components: `{"velocity": [0, 1, 2]}` turns `graph.velocity`.
            If `graph.y` holds a velocity and then a pressure, `{"y": [0, 1, 2]}` turns only the velocity. Their length does not change. Defaults to None.
        voxel_size (float | tuple, optional): Size of a voxel in the units of `coords`, as one number or one per axis.
            Defaults to 1.0 (coordinates in voxels).
        fill (float, optional): Value of an image where it had no data. Defaults to the smallest value of each channel.
            Masks get 0.
        p (float, optional): The probability of changing a sample. Defaults to 1.
        name (str, optional): Name of the transform. Defaults to None.

    Returns:
        Transform: An instance of `im2sim.data.Transform` configured with the random movement.

    Examples:

        .. code-block:: python

            sample["graph"].velocity = torch.rand(20, 3)  # a vector at each of the 20 nodes

            move = RandomAffine(
                keys=["image", "graph"],
                rotation=20,
                translation=2,
                vectors={"velocity": [0, 1, 2]},  # turn graph.velocity with the mesh
            )
            sample = move(sample)
    """
    keys, masks = _mask_inputs(keys, mask_keys)
    op = RandomAffineOp(rotation, translation, scale, masks, vectors, voxel_size, fill, p)
    return Transform(op=op, keys=keys, multikey=True, name=name)


def RandomElastic(
    keys: list[str],
    mask_keys: list[str] = None,
    magnitude: float = 3.0,
    spacing: float = 20.0,
    voxel_size: float | tuple[float, ...] = 1.0,
    fill: float = None,
    p: float = 1.0,
    name: str = None,
) -> Transform:
    """
    Randomly deforms images, masks and graphs, all in the same smooth way.

    Random movements on a coarse grid of points are joined smoothly. The image never folds over itself, and meshes with
    elements that are not much larger than `spacing` keep all elements the right way round. Use it for training only.

    **Do not use it on a graph with the results of a simulation.** The shape changes, so the results would no longer be true.

    Args:
        keys (list): Keys of the images, masks and graphs that belong together. Images have the shape `(C, *spatial)`,
            and graphs need `coords` or `pos`.
        mask_keys (list, optional): Those of the `keys` that are masks. They get the value of the nearest voxel, so that
            labels are not mixed. Defaults to None.
        magnitude (float, optional): Largest movement along each axis, in the units of `voxel_size`. Most movements are
            much smaller. It can be up to a fifth of `spacing`. Defaults to 3.
        spacing (float, optional): Distance between the random movements, in the same units. A larger one gives a smoother
            deformation. Defaults to 20.
        voxel_size (float | tuple, optional): Size of a voxel in the units of `coords`, as one number or one per axis.
            Defaults to 1.0 (coordinates in voxels).
        fill (float, optional): Value of an image where it had no data. Defaults to the smallest value of each channel.
            Masks get 0.
        p (float, optional): The probability of changing a sample. Defaults to 1.
        name (str, optional): Name of the transform. Defaults to None.

    Returns:
        Transform: An instance of `im2sim.data.Transform` configured with the random deformation.

    Examples:

        .. code-block:: python

            deform = RandomElastic(keys=["image", "graph"], magnitude=2, spacing=10)
            sample = deform(sample)
    """
    keys, masks = _mask_inputs(keys, mask_keys)
    op = RandomElasticOp(magnitude, spacing, masks, voxel_size, fill, p)
    return Transform(op=op, keys=keys, multikey=True, name=name)


def RandomFlip(
    keys: list[str],
    axes: list[int] = None,
    p: float = 0.5,
    name: str = None,
    vectors: dict[str, list[int]] = None,
    voxel_size: float | tuple[float, ...] = 1.0,
) -> Transform:
    """
    Randomly flips images, masks and graphs, all along the same axes.

    Use it for training only, and only along axes where the mirror image could be real.

    In a flipped graph, two nodes of each cell in `face` and in the attributes that end in `cell_index` are swapped, because
    a mirror image turns triangles and tetrahedra inside out. The nodes keep their order, but **a flipped mesh no longer
    corresponds to a template node by node**, for example for `im2sim.losses.InversionLoss`.

    Args:
        keys (list): Keys of the images, masks and graphs that belong together. Graphs need `coords` or `pos`.
        axes (list, optional): The axes that can be flipped, counted as in the image: 1 is the first after the channels, and
            the first column of `coords`. Defaults to all except the channels.
        p (float, optional): The probability of flipping each axis. Defaults to 0.5.
        name (str, optional): Name of the transform. Defaults to None.
        vectors (dict, optional): Graph attributes with a direction, such as a velocity, which must turn with the mesh.
            For each, give the columns of its x, y and z components: `{"velocity": [0, 1, 2]}` turns `graph.velocity`.
            If `graph.y` holds a velocity and then a pressure, `{"y": [0, 1, 2]}` turns only the velocity. Defaults to None.
        voxel_size (float | tuple, optional): Size of a voxel in the units of `coords`, as one number or one per axis.
            Defaults to 1.0 (coordinates in voxels).

    Returns:
        Transform: An instance of `im2sim.data.Transform` configured with the random flip.

    Examples:

        .. code-block:: python

            flip = RandomFlip(keys=["image", "mask"])
            sample = flip({"image": image[0], "mask": image[0] > 0.5})
    """
    op = RandomFlipOp(axes=axes, p=p, vectors=vectors, voxel_size=voxel_size)
    return Transform(op=op, keys=keys, multikey=True, name=name)


def RandomCrop(
    keys: list[str],
    size: int | list[int],
    voxel_size: float | tuple[float, ...] = 1.0,
    name: str = None,
) -> Transform:
    """
    Takes a random part of images and masks, the same for all, and moves graphs with it.

    A graph keeps all its nodes, also those outside of the part. Their image features are those of the nearest edge.

    Args:
        keys (list): Keys of the images, masks and graphs that belong together. At least one must be an image.
        size (int | list): Size of the part in voxels, for all axes or one per axis. `None` keeps the whole axis.
        voxel_size (float | tuple, optional): Size of a voxel in the units of `coords`, as one number or one per axis.
            Defaults to 1.0 (coordinates in voxels).
        name (str, optional): Name of the transform. Defaults to None.

    Returns:
        Transform: An instance of `im2sim.data.Transform` configured with the random crop.

    Examples:

        .. code-block:: python

            crop = RandomCrop(keys=["image", "graph"], size=(8, 8, None))
            sample = crop(sample)
    """
    op = RandomCropOp(size=size, voxel_size=voxel_size)
    return Transform(op=op, keys=keys, multikey=True, name=name)


def RandomNoise(keys: list[str], std: float = 0.1, p: float = 1.0, name: str = None) -> Transform:
    """
    Adds Gaussian noise to images. The strength is random, and each image gets its own noise.

    Args:
        keys (list): Keys of the images, with the shape `(C, *spatial)`.
        std (float, optional): Largest standard deviation of the noise, as a part of the standard deviation of each
            channel. Defaults to 0.1.
        p (float, optional): The probability of changing an image. Defaults to 1.
        name (str, optional): Name of the transform. Defaults to None.

    Returns:
        Transform: An instance of `im2sim.data.Transform` configured with the noise.

    Examples:

        .. code-block:: python

            sample = RandomNoise(keys=["image"], std=0.2)(sample)
    """
    return Transform(op=RandomNoiseOp(std, p), keys=keys, name=name)


def RandomContrast(
    keys: list[str],
    contrast: float = 0.2,
    brightness: float = 0.0,
    p: float = 1.0,
    name: str = None,
) -> Transform:
    """
    Randomly changes the contrast of images, and their brightness if you set it.

    `ZScore` and `Norm` undo this change completely. If your pipeline has one of them, put it **before** this
    transform, or use `RandomGamma`.

    Args:
        keys (list): Keys of the images, with the shape `(C, *spatial)`.
        contrast (float, optional): Largest change. With 0.2, the distance of each value from the mean of its channel is
            multiplied by a number between 0.8 and 1.2. Defaults to 0.2.
        brightness (float, optional): Largest shift of all values, as a part of the standard deviation of each channel.
            Defaults to 0.
        p (float, optional): The probability of changing an image. Defaults to 1.
        name (str, optional): Name of the transform. Defaults to None.

    Returns:
        Transform: An instance of `im2sim.data.Transform` configured with the change of contrast.

    Examples:

        .. code-block:: python

            sample = RandomContrast(keys=["image"], contrast=0.3, brightness=0.2)(sample)
    """
    return Transform(op=RandomContrastOp(contrast, brightness, p), keys=keys, name=name)


def RandomGamma(
    keys: list[str],
    gamma: tuple[float, float] = (0.7, 1.5),
    p: float = 1.0,
    name: str = None,
) -> Transform:
    """
    Randomly makes the middle values of images brighter or darker. The smallest and largest value of each channel stay.

    Args:
        keys (list): Keys of the images, with the shape `(C, *spatial)`.
        gamma (tuple, optional): Smallest and largest exponent, for values scaled to between 0 and 1. Below 1 is
            brighter, and above 1 darker. Defaults to (0.7, 1.5).
        p (float, optional): The probability of changing an image. Defaults to 1.
        name (str, optional): Name of the transform. Defaults to None.

    Returns:
        Transform: An instance of `im2sim.data.Transform` configured with the change of gamma.

    Examples:

        .. code-block:: python

            sample = RandomGamma(keys=["image"], gamma=(0.5, 2))(sample)
    """
    return Transform(op=RandomGammaOp(gamma, p), keys=keys, name=name)


def RandomBiasField(
    keys: list[str], strength: float = 0.3, p: float = 1.0, name: str = None
) -> Transform:
    """
    Makes some regions of images slowly brighter and others darker, like the bias field of an MR scanner.

    Args:
        keys (list): Keys of the images, with the shape `(C, *spatial)`.
        strength (float, optional): Largest strength. The distance of each value from the smallest of its channel is
            multiplied by a factor between `exp(-strength)` and `exp(strength)`. Defaults to 0.3.
        p (float, optional): The probability of changing an image. Defaults to 1.
        name (str, optional): Name of the transform. Defaults to None.

    Returns:
        Transform: An instance of `im2sim.data.Transform` configured with the bias field.

    Examples:

        .. code-block:: python

            sample = RandomBiasField(keys=["image"], strength=0.5)(sample)
    """
    return Transform(op=RandomBiasFieldOp(strength, p), keys=keys, name=name)


def RandomBlur(
    keys: list[str], sigma: float | list[float] = 1.0, p: float = 1.0, name: str = None
) -> Transform:
    """
    Randomly blurs images with a Gaussian filter.

    Args:
        keys (list): Keys of the images, with the shape `(C, *spatial)`.
        sigma (float | list, optional): Largest width of the filter in voxels, for all axes or one per axis. Defaults to 1.
        p (float, optional): The probability of changing an image. Defaults to 1.
        name (str, optional): Name of the transform. Defaults to None.

    Returns:
        Transform: An instance of `im2sim.data.Transform` configured with the blur.

    Examples:

        .. code-block:: python

            sample = RandomBlur(keys=["image"], sigma=1.5)(sample)
    """
    return Transform(op=RandomBlurOp(sigma, p), keys=keys, name=name)


def RandomLowResolution(
    keys: list[str], factor: float | list[float] = 2.0, p: float = 1.0, name: str = None
) -> Transform:
    """
    Randomly lowers the resolution of images. They are averaged over larger voxels, and brought back to their size.

    Args:
        keys (list): Keys of the images, with the shape `(C, *spatial)`.
        factor (float | list, optional): Largest size of the new voxels, as a multiple of the present ones. Each axis gets
            its own random size. Give one per axis for thick slices, e.g. `(1, 1, 4)`. Defaults to 2.
        p (float, optional): The probability of changing an image. Defaults to 1.
        name (str, optional): Name of the transform. Defaults to None.

    Returns:
        Transform: An instance of `im2sim.data.Transform` configured with the lower resolution.

    Examples:

        .. code-block:: python

            sample = RandomLowResolution(keys=["image"], factor=(1, 1, 4))(sample)
    """
    return Transform(op=RandomLowResolutionOp(factor, p), keys=keys, name=name)


def RandomCoordNoise(keys: list[str], std: float, p: float = 1.0, name: str = None) -> Transform:
    """
    Moves every node of a graph by a small random amount, so that a network learns to cope with imperfect meshes.

    Other attributes stay as they are, also features that were made from the positions.

    Args:
        keys (list): Keys of the graphs, which need `coords` or `pos`.
        std (float): Largest standard deviation of the movement, in the units of the positions. Keep it well below the
            length of an edge, or elements can turn inside out.
        p (float, optional): The probability of changing a graph. Defaults to 1.
        name (str, optional): Name of the transform. Defaults to None.

    Returns:
        Transform: An instance of `im2sim.data.Transform` configured with the movement.

    Examples:

        .. code-block:: python

            sample = RandomCoordNoise(keys=["graph"], std=0.05)(sample)
    """
    return Transform(op=RandomCoordNoiseOp(std, p), keys=keys, name=name)
