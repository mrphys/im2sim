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

import math

import torch

from im2sim.utils.layer_util import resize_nearest


def resolve_config(model: type, cfg):
    """The config to use for a model: its default if `cfg` is `None`, and an error if it is of another type."""
    if cfg is None:
        return model.Config()
    if not isinstance(cfg, model.Config):
        raise TypeError(
            f"{model.__name__} needs a {model.Config.__name__} ({model.__name__}.Config), "
            f"got {type(cfg).__name__}."
        )
    return cfg


def _strides(layer: torch.nn.Module, n_dims: int) -> tuple[int, ...]:
    """Stride of a pooling layer along each dimension after (N, C). It is 1 if it is not known."""
    if hasattr(layer, "spatial_op"):  # temporal layers, for inputs (N, C, T, *spatial)
        time = getattr(layer, "temporal_op", None)
        return (
            *(_strides(time.module, 1) if hasattr(time, "module") else (1,)),
            *_strides(getattr(layer.spatial_op, "module", layer.spatial_op), n_dims - 1),
        )
    stride = getattr(layer, "stride", 1)
    if isinstance(stride, int):
        return (stride,) * n_dims
    return tuple(stride) if len(stride) == n_dims else (1,) * n_dims


class UNetBase(torch.nn.Module):
    """
    Shared behaviour of the U-Nets: any image size works, and the features of every level can be
    returned. Subclasses fill `self.pools` and implement `_forward_padded`.
    """

    def _set_outputs(self, in_channels, out_channels, rank, level_channels, return_levels):
        if return_levels and out_channels is not None:
            raise ValueError(
                "out_channels is not used with return_levels=True, because there is no output layer. "
                "Set out_channels=None. The channels of each level are in `level_channels`."
            )
        if not return_levels and out_channels is None:
            raise ValueError("out_channels is needed, unless return_levels=True.")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.rank = rank
        self.return_levels = return_levels
        self.level_channels = list(level_channels)

    def padded_shape(self, image_shape) -> tuple[int, ...]:
        """
        The size the image is padded to inside the model: the next one that can be halved at every level.
        With `return_levels=True`, the features of every level cover an image of this size.
        """
        factors = [1] * len(image_shape)
        for pool in self.pools:
            strides = _strides(pool, len(image_shape))
            factors = [f * s for f, s in zip(factors, strides, strict=True)]
        return tuple(math.ceil(n / f) * f for n, f in zip(image_shape, factors, strict=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor | list[torch.Tensor]:
        """
        Args:
            x (torch.Tensor): Image of shape `(N, in_channels, *spatial)`. If its size does not divide evenly
                over the levels, it is padded at the end of each axis by repeating the border.

        Returns:
            torch.Tensor | list[torch.Tensor]: The output, with the same spatial size as `x`. A list of
            outputs, lowest level first, if there are several `supervision_levels`. With
            `return_levels=True`, a list with the features of every level at its own resolution,
            finest level first.
        """
        image_shape = tuple(x.shape[2:])
        padded_shape = self.padded_shape(image_shape)
        for dim, (size, padded) in enumerate(zip(image_shape, padded_shape, strict=True), start=2):
            if padded != size:
                index = torch.arange(padded, device=x.device).clamp(max=size - 1)
                x = x.index_select(dim, index)

        out = self._forward_padded(x)
        if self.return_levels:
            return out
        if isinstance(out, list):
            return [self._restore(o, image_shape, padded_shape) for o in out]
        return self._restore(out, image_shape, padded_shape)

    @staticmethod
    def _restore(out, image_shape, padded_shape):
        # Pooling that is not a plain division, e.g. kernel 3 with stride 2, can still lose voxels
        if tuple(out.shape[2:]) != padded_shape:
            out = resize_nearest(out, padded_shape)
        return out[(..., *(slice(n) for n in image_shape))]
