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

import torch

from im2sim.data.core import Operation, Transform, iter_samples
from im2sim.transforms.ops import (
    FitNormOp,
    FitPCAOp,
    FitRangeNormOp,
    FitZScoreOp,
    NormOp,
    PowerScaleOp,
    RandomFlipOp,
    RangeNormOp,
    ZScoreOp,
)


class FnOp(Operation):
    """Applies an arbitrary function. It cannot be saved, since functions are not serialisable."""

    serializable = False

    def __init__(self, fn):
        self.fn = fn

    def forward(self, x):
        return self.fn(x)


def transform_from_fn(
    fn,
    keys: list[str],
    attr: str = None,
    channels: list[int] = None,
    per_channel: bool = False,
    channel_dim: int = -1,
    name: str = None,
) -> Transform:
    """
    Factory function to create a transform from any function. It cannot be inverted or saved.

    Args:
        fn (Callable): Function that takes a tensor and returns a tensor.
        keys (list): List of keys to which the function will be applied.
        attr (str, optional): Object attribute to transform. For example in a `pyg.data.Data` object this could be `'x'`. Defaults to None.
        channels (list, optional): List of channels to which the function will be applied. Defaults to None.
        per_channel (bool, optional): Whether to apply the function per channel. Defaults to False.
        channel_dim (int, optional): Dimension of the channel axis. Defaults to -1.
        name (str, optional): Name of the transform. Defaults to None.

    Returns:
        Transform: An instance of `im2sim.data.Transform` that applies the function.

    Examples:

        .. code-block:: python

            transform = transform_from_fn(torch.log1p, keys=["graph"], attr="pressure")
            sample = transform(sample)
    """
    return Transform(
        op=FnOp(fn),
        keys=keys,
        attr=attr,
        channels=channels,
        per_channel=per_channel,
        channel_dim=channel_dim,
        name=name,
    )


# ------------------------------------------------------------------------------------
# SIMPLE TRANSFORM FACTORIES
# ------------------------------------------------------------------------------------


def Norm(
    keys: list[str],
    attr: str = None,
    channels: list[int] = None,
    per_channel: bool = False,
    channel_dim: int = -1,
    name: str = None,
) -> Transform:
    """
    Factory function to create a normalization transform using `im2sim.transforms.ops.NormOp`.

    Args:
        keys (list): List of keys to which the normalization will be applied.
        attr (str, optional): Object attribute to transform. For example in a `pyg.data.Data` object this could be `'x'`. Defaults to None.
        channels (list, optional): List of channels to which the normalization will be applied. Defaults to None.
        per_channel (bool, optional): Whether to apply normalization per channel. Defaults to False.
        channel_dim (int, optional): Dimension of the channel axis. Defaults to -1.
        name (str, optional): Name of the transform. Defaults to None.

    Returns:
        Transform: An instance of `im2sim.data.Transform` configured with the normalization operation.

    Examples:

        .. code-block:: python

            transform = Norm(keys=["image"])
            sample = transform(sample)  # sample["image"] is now in [0, 1]
    """
    return Transform(
        op=NormOp(),
        keys=keys,
        attr=attr,
        channels=channels,
        per_channel=per_channel,
        channel_dim=channel_dim,
        name=name,
    )


def RangeNorm(
    low: float,
    high: float,
    keys: list[str],
    attr: str = None,
    channels: list[int] = None,
    per_channel: bool = False,
    channel_dim: int = -1,
    name: str = None,
) -> Transform:
    """
    Factory function to create a range normalization transform using `im2sim.transforms.ops.RangeNormOp`.

    Args:
        low (float): Lower limit of the target range for normalization.
        high (float): Upper limit of the target range for normalization.
        keys (list): List of keys to which the normalization will be applied.
        attr (str, optional): Object attribute to transform. For example in a `pyg.data.Data` object this could be `'x'`. Defaults to None.
        channels (list, optional): List of channels to which the normalization will be applied. Defaults to None.
        per_channel (bool, optional): Whether to apply normalization per channel. Defaults to False.
        channel_dim (int, optional): Dimension of the channel axis. Defaults to -1.
        name (str, optional): Name of the transform. Defaults to None.

    Returns:
        Transform: An instance of `im2sim.data.Transform` configured with the RangeNorm operation.

    Examples:

        .. code-block:: python

            transform = RangeNorm(-1, 1, keys=["image"])
            sample = transform(sample)  # sample["image"] is now in [-1, 1]
    """
    return Transform(
        op=RangeNormOp(low=low, high=high),
        keys=keys,
        attr=attr,
        channels=channels,
        per_channel=per_channel,
        channel_dim=channel_dim,
        name=name,
    )


def ZScore(
    keys: list[str],
    attr: str = None,
    channels: list[int] = None,
    per_channel: bool = False,
    channel_dim: int = -1,
    name: str = None,
) -> Transform:
    """
    Factory function to create a z-score normalization transform using `im2sim.transforms.ops.ZScoreOp`.

    Args:
        keys (list): List of keys to which the z-score normalization will be applied.
        attr (str, optional): Object attribute to transform. For example in a `pyg.data.Data` object this could be `'x'`. Defaults to None.
        channels (list, optional): List of channels to which the z-score normalization will be applied. Defaults to None.
        per_channel (bool, optional): Whether to apply z-score normalization per channel. Defaults to False.
        channel_dim (int, optional): Dimension of the channel axis. Defaults to -1.
        name (str, optional): Name of the transform. Defaults to None.

    Returns:
        Transform: An instance of `im2sim.data.Transform` configured with the ZScore operation.

    Examples:

        .. code-block:: python

            transform = ZScore(keys=["graph"], attr="x", per_channel=True)
            sample = transform(sample)
    """
    return Transform(
        op=ZScoreOp(),
        keys=keys,
        attr=attr,
        channels=channels,
        per_channel=per_channel,
        channel_dim=channel_dim,
        name=name,
    )


def RandomFlip(
    keys: list[str],
    axes: list[int] = None,
    p: float = 0.5,
    name: str = None,
) -> Transform:
    """
    Factory function to create a random flip using `im2sim.transforms.ops.RandomFlipOp`.

    All keys are flipped **together**, along the same axes, so that an image and its mask still fit. Use it for training only.

    Args:
        keys (list): List of keys of the images to flip.
        axes (list, optional): The axes that can be flipped. Defaults to all except the first, which holds the channels.
        p (float, optional): The probability of flipping each axis. Defaults to 0.5.
        name (str, optional): Name of the transform. Defaults to None.

    Returns:
        Transform: An instance of `im2sim.data.Transform` configured with the random flip.

    Examples:

        .. code-block:: python

            flip = RandomFlip(keys=["image", "mask"])
            sample = flip({"image": image[0], "mask": image[0] > 0.5})
    """
    return Transform(op=RandomFlipOp(axes=axes, p=p), keys=keys, multikey=True, name=name)


# ------------------------------------------------------------------------------------
# INVERTIBLE TRANSFORM FACTORIES
# ------------------------------------------------------------------------------------


def PowerScaling(
    exp,
    preserve_sign: bool = True,
    keys: list[str] = None,
    attr: str = None,
    channels: list[int] = None,
    per_channel: bool = False,
    channel_dim: int = -1,
    name: str = None,
) -> Transform:
    """
    Factory function to create a power scaling transform using `im2sim.transforms.ops.PowerScaleOp`.

    Args:
        exp (float): The exponent to which the input tensor will be raised.
        preserve_sign (bool, optional): If True, preserves the sign of the input tensor. Defaults to True.
        keys (list): List of keys to which the power scaling will be applied. Required.
        attr (str, optional): Object attribute to transform. For example in a `pyg.data.Data` object this could be `'x'`. Defaults to None.
        channels (list, optional): List of channels to which the power scaling will be applied. Defaults to None.
        per_channel (bool, optional): Whether to apply power scaling per channel. Defaults to False.
        channel_dim (int, optional): Dimension of the channel axis. Defaults to -1.
        name (str, optional): Name of the transform. Defaults to None.

    Returns:
        Transform: An instance of `im2sim.data.Transform` configured with the PowerScale operation.

    Examples:

        .. code-block:: python

            transform = PowerScaling(0.5, keys=["graph"], attr="pressure")
            sample = transform(sample)
            sample = transform.inverse(sample)
    """
    if keys is None:  # it follows an argument with a default, so Python cannot require it
        raise TypeError("PowerScaling() missing required argument: 'keys'")

    return Transform(
        op=PowerScaleOp(exp=exp, preserve_sign=preserve_sign),
        keys=keys,
        attr=attr,
        channels=channels,
        per_channel=per_channel,
        channel_dim=channel_dim,
        name=name,
    )


# ------------------------------------------------------------------------------------
# FITTABLE TRANSFORM FACTORIES
# ------------------------------------------------------------------------------------


def FitNorm(
    keys: list[str],
    attr: str = None,
    channels: list[int] = None,
    per_channel: bool = False,
    channel_dim: int = -1,
    name: str = None,
) -> Transform:
    """
    Factory function to create a fit normalization transform using `im2sim.transforms.ops.FitNormOp`.

    Args:
        keys (list): List of keys to which the fit normalization will be applied.
        attr (str, optional): Object attribute to transform. For example in a `pyg.data.Data` object this could be `'x'`. Defaults to None.
        channels (list, optional): List of channels to which the fit normalization will be applied. Defaults to None.
        per_channel (bool, optional): Whether to apply fit normalization per channel. Defaults to False.
        channel_dim (int, optional): Dimension of the channel axis. Defaults to -1.
        name (str, optional): Name of the transform. Defaults to None.

    Returns:
        Transform: An instance of `im2sim.data.Transform` configured with the fittable normalization operation.

    Examples:

        .. code-block:: python

            pipeline = Pipeline([FitNorm(keys=["graph"], attr="x")])
            pipeline.fit(dataset)
            sample = pipeline(sample)
            sample = pipeline.inverse(sample)  # back to the original units
    """
    return Transform(
        op=FitNormOp(),
        keys=keys,
        attr=attr,
        channels=channels,
        per_channel=per_channel,
        channel_dim=channel_dim,
        name=name,
    )


def FitRangeNorm(
    low,
    high,
    keys: list[str],
    attr: str = None,
    channels: list[int] = None,
    per_channel: bool = False,
    channel_dim: int = -1,
    name: str = None,
) -> Transform:
    """
    Factory function to create a fit range normalization transform using `im2sim.transforms.ops.FitRangeNormOp`.

    Args:
        low (float): Lower limit of the target range for normalization.
        high (float): Upper limit of the target range for normalization.
        keys (list): List of keys to which the fit range normalization will be applied.
        attr (str, optional): Object attribute to transform. For example in a `pyg.data.Data` object this could be `'x'`. Defaults to None.
        channels (list, optional): List of channels to which the fit range normalization will be applied. Defaults to None.
        per_channel (bool, optional): Whether to apply fit range normalization per channel. Defaults to False.
        channel_dim (int, optional): Dimension of the channel axis. Defaults to -1.
        name (str, optional): Name of the transform. Defaults to None.

    Returns:
        Transform: An instance of `im2sim.data.Transform` configured with the fittable range normalization operation.

    Examples:

        .. code-block:: python

            pipeline = Pipeline([FitRangeNorm(-1, 1, keys=["graph"], attr="x")])
            pipeline.fit(dataset)
            sample = pipeline(sample)
            sample = pipeline.inverse(sample)  # back to the original units
    """
    return Transform(
        op=FitRangeNormOp(low=low, high=high),
        keys=keys,
        attr=attr,
        channels=channels,
        per_channel=per_channel,
        channel_dim=channel_dim,
        name=name,
    )


def FitZScore(
    keys: list[str],
    attr: str = None,
    channels: list[int] = None,
    per_channel: bool = False,
    channel_dim: int = -1,
    name: str = None,
) -> Transform:
    """
    Factory function to create a fit z-score normalization transform using `im2sim.transforms.ops.FitZScoreOp`.

    Args:
        keys (list): List of keys to which the fit z-score normalization will be applied.
        attr (str, optional): Object attribute to transform. For example in a `pyg.data.Data` object this could be `'x'`. Defaults to None.
        channels (list, optional): List of channels to which the fit z-score normalization will be applied. Defaults to None.
        per_channel (bool, optional): Whether to apply fit z-score normalization per channel. Defaults to False.
        channel_dim (int, optional): Dimension of the channel axis. Defaults to -1.
        name (str, optional): Name of the transform. Defaults to None.

    Returns:
        Transform: An instance of `im2sim.data.Transform` configured with the fittable z-score normalization operation.

    Examples:

        .. code-block:: python

            pipeline = Pipeline([FitZScore(keys=["graph"], attr="x")])
            pipeline.fit(dataset)
            sample = pipeline(sample)
            sample = pipeline.inverse(sample)  # back to the original units
    """
    return Transform(
        op=FitZScoreOp(),
        keys=keys,
        attr=attr,
        channels=channels,
        per_channel=per_channel,
        channel_dim=channel_dim,
        name=name,
    )


def FitPCA(
    n_components: int,
    keys: list[str],
    attr: str = None,
    channel_dim: int = -1,
    name: str = None,
) -> Transform:
    """
    Factory function to create a node-wise PCA transform using `im2sim.transforms.ops.FitPCAOp`.

    Every node is an observation and the channels are its features, so the channel axis changes
    from C to `n_components`. Use `explained_variance` to choose `n_components`.

    Args:
        n_components (int): Number of principal components to keep.
        keys (list): List of keys to which the PCA will be applied.
        attr (str, optional): Object attribute to transform. For example in a `pyg.data.Data` object this could be `'x'`. Defaults to None.
        channel_dim (int, optional): Dimension of the channel axis. Defaults to -1.
        name (str, optional): Name of the transform. Defaults to None.

    Returns:
        Transform: An instance of `im2sim.data.Transform` configured with the fittable PCA operation.

    Examples:

        .. code-block:: python

            pipeline = Pipeline([FitPCA(n_components=4, keys=["graph"], attr="x")])
            pipeline.fit(dataset)
            sample = pipeline(sample)
            sample = pipeline.inverse(sample)  # back to the original units
    """
    return Transform(
        op=FitPCAOp(n_components=n_components, channel_dim=channel_dim),
        keys=keys,
        attr=attr,
        name=name,
    )


def explained_variance(
    dataset,
    key: str,
    attr: str = None,
    channel_dim: int = -1,
) -> dict[str, torch.Tensor]:
    """
    Computes the node-wise PCA explained variance of every channel component, to help choosing
    `n_components` for `FitPCA`.

    Args:
        dataset (im2sim.data.Dataset): Dataset to fit on, normally the training set. Its own
            transforms are applied first.
        key (str): Key of the data to analyse.
        attr (str, optional): Object attribute to analyse. Defaults to None.
        channel_dim (int, optional): Dimension of the channel axis. Defaults to -1.

    Returns:
        dict: ``explained_variance``, ``explained_variance_ratio`` and ``cumulative_ratio``,
        each of length C and ordered by decreasing variance.

    Examples:

        .. code-block:: python

            result = explained_variance(dataset, key="graph", attr="x")
            print(result["cumulative_ratio"])
    """
    sample = dataset[0]
    target = sample[key] if attr is None else getattr(sample[key], attr)
    n_channels = target.shape[channel_dim]

    transform = FitPCA(n_channels, keys=[key], attr=attr, channel_dim=channel_dim)
    # unbatched samples, so `channel_dim` refers to the same axis as in `sample`
    transform.fit(iter_samples(dataset))

    ratio = transform.op.explained_variance_ratio
    return {
        "explained_variance": transform.op.explained_variance,
        "explained_variance_ratio": ratio,
        "cumulative_ratio": ratio.cumsum(0),
    }
