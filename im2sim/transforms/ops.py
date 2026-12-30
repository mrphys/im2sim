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

from im2sim.data.core import FittableOperation, InvertibleOperation, Operation, register_op

# ------------------------------------------------------------------------------------
# OP FUNCTION LIBRARY
# ------------------------------------------------------------------------------------
eps = 1e-8


def normtorange(x, max=None, min=None, low=0, high=1):
    """
    Normalizes the input tensor `x` to a specified range [low, high].

    Args:
        x (torch.Tensor) : Input tensor to be normalized.
        max (float, optional): Maximum value for normalization. If None, uses the maximum of `x`.
        min (float, optional): Minimum value for normalization. If None, uses the minimum of `x`.
        low (float, optional): Lower bound of the target range. Default is 0.
        high (float, optional): Upper bound of the target range. Default is 1.
    """
    if min is None:
        min = x.min()
    if max is None:
        max = x.max()
    return low + ((x - min) * (high - low)) / (max - min + eps)


def inv_normtorange(x, max=None, min=None, low=0, high=1):
    """
    Inverse normalization of the input tensor `x` from a specified range [low, high] back to its original range.

    Args:
        x (torch.Tensor) : Input tensor to be inverse normalized.
        max (float, optional): Maximum value of the original range. If None, uses the maximum of `x`.
        min (float, optional): Minimum value of the original range. If None, uses the minimum of `x`.
        low (float, optional): Lower bound of the normalized range. Default is 0.
        high (float, optional): Upper bound of the normalized range. Default is 1.
    """
    if min is None:
        min = x.min()
    if max is None:
        max = x.max()
    # exact inverse of `normtorange`, which divides by (max - min + eps)
    return min + ((x - low) * (max - min + eps)) / (high - low)


def normalize(x, max=None, min=None):
    """
    Normalizes the input tensor `x` to the range [0, 1].

    Args:
        x (torch.Tensor) : Input tensor to be normalized.
        max (float, optional): Maximum value for normalization. If None, uses the maximum of `x`.
        min (float, optional): Minimum value for normalization. If None, uses the minimum of `x`.
    """
    return normtorange(x, max, min)


def inv_normalize(x, max, min):
    """
    Inverse normalization of the input tensor `x` from the range [0, 1] back to its original range.

    Args:
        x (torch.Tensor) : Input tensor to be inverse normalized.
        max (float): Maximum value for inverse normalization.
        min (float): Minimum value for inverse normalization.
    """
    return inv_normtorange(x, max, min)


def standardize(x, mean=None, std=None):
    """
    Standardizes the input tensor `x` to have zero mean and unit variance.

    Args:
        x (torch.Tensor) : Input tensor to be standardized.
        mean (float, optional): Mean value for standardization. If None, uses the mean of `x`.
        std (float, optional): Standard deviation for standardization. If None, uses the standard deviation of `x`.
    """
    if mean is None:
        mean = x.mean()
    if std is None:
        std = x.std()
    return (x - mean) / (std + eps)


def inv_standardize(x, mean=None, std=None):
    """
    Inverse standardization of the input tensor `x` from zero mean and unit variance back to its original distribution.

    Args:
        x (torch.Tensor) : Input tensor to be inverse standardized.
        mean (float): Mean value for inverse standardization.
        std (float): Standard deviation for inverse standardization.
    """
    # exact inverse of `standardize`, which divides by (std + eps)
    return x * (std + eps) + mean


# ------------------------------------------------------------------------------------
# SIMPLE OPERATIONS LIBRARY
# ------------------------------------------------------------------------------------


@register_op
class NormOp(Operation):
    """
    Normalizes the input tensor to the range [0, 1].
    """

    def forward(self, x):
        return normalize(x)


@register_op
class RangeNormOp(Operation):
    """
    Normalizes the input tensor to a specified range [low, high].

    Args:
        low (float): Lower bound of the target range.
        high (float): Upper bound of the target range.
    """

    def __init__(self, low, high):
        self.low = low
        self.high = high

    def forward(self, x):
        return normtorange(x, low=self.low, high=self.high)


@register_op
class ZScoreOp(Operation):
    """
    Standardizes the input tensor to have zero mean and unit variance.
    """

    def forward(self, x):
        return standardize(x)


@register_op
class RandomFlipOp(Operation):
    """
    Flips all its inputs along the same, randomly chosen axes.

    Args:
        axes (list[int], optional): The axes that can be flipped. By default all except the first, which holds the channels.
        p (float, optional): The probability of flipping each axis. Default is 0.5.
    """

    def __init__(self, axes=None, p=0.5):
        if not 0 <= p <= 1:
            raise ValueError(f"p must be between 0 and 1, got {p}.")
        self.axes = [axes] if isinstance(axes, int) else axes
        self.p = p

    def forward(self, *images):
        for image in images:
            if not torch.is_tensor(image):
                raise TypeError(f"RandomFlip needs tensors, got {type(image).__name__}.")
        axes = self.axes
        if axes is None:
            if len({image.ndim for image in images}) > 1:
                raise ValueError(
                    "The images have different numbers of dimensions. Set the axes, counted from the end, "
                    "e.g. axes=(-2, -1)."
                )
            axes = range(1, images[0].ndim)
        chosen = [axis for axis in axes if torch.rand(1).item() < self.p]
        return [image.flip(chosen) for image in images]


# ------------------------------------------------------------------------------------
# INVERTIBLE OPERATIONS LIBRARY
# ------------------------------------------------------------------------------------


@register_op
class PowerScaleOp(InvertibleOperation):
    """
    Scales the input tensor by raising it to a specified power.

    Args:
        exp (float): The exponent to which the input tensor will be raised.
        preserve_sign (bool, optional): If True, preserves the sign of the input tensor. Default is True.
        eps (float, optional): A small value added to the absolute value of the input tensor to avoid numerical issues. Default is 1e-8.
    """

    def __init__(self, exp, preserve_sign=True, eps=1e-8):
        if exp == 0:
            raise ValueError("exp must not be 0")
        self.exp = exp
        self.preserve_sign = preserve_sign
        self.eps = eps

    def forward(self, x):
        if self.preserve_sign:
            return torch.sign(x) * torch.pow(torch.abs(x) + self.eps, self.exp)
        else:
            return torch.pow(x, self.exp)

    def inverse(self, x):
        if self.preserve_sign:
            # exact inverse of `forward`: remove the eps that was added before the power
            mag = torch.clamp(torch.pow(torch.abs(x), 1 / self.exp) - self.eps, min=0)
            return torch.sign(x) * mag
        else:
            return torch.pow(x, 1 / self.exp)


# ------------------------------------------------------------------------------------
# FITTABLE OPERATIONS LIBRARY
# ------------------------------------------------------------------------------------


@register_op
class FitNormOp(FittableOperation):
    """
    Normalizes the input tensor to the range [0, 1] based on the maximum and minimum values fitted from the data.
    """

    def __init__(self):
        self.max = torch.Tensor([-torch.inf])
        self.min = torch.Tensor([torch.inf])

    def forward(self, x):
        return normalize(x, self.max, self.min)

    def inverse(self, x):
        return inv_normalize(x, self.max, self.min)

    def fit_step(self, x):
        self.max = torch.maximum(self.max, x.max())
        self.min = torch.minimum(self.min, x.min())

    def complete_fit(self):
        pass


@register_op
class FitRangeNormOp(FittableOperation):
    """
    Normalizes the input tensor to a specified range [low, high] based on the fitted maximum and minimum values.

    Args:
        low (float): Lower bound of the target range.
        high (float): Upper bound of the target range.
    """

    def __init__(self, low, high):
        self.low = low
        self.high = high
        self.max = torch.Tensor([-torch.inf])
        self.min = torch.Tensor([torch.inf])

    def forward(self, x):
        return normtorange(x, self.max, self.min, self.low, self.high)

    def inverse(self, x):
        return inv_normtorange(x, self.max, self.min, self.low, self.high)

    def fit_step(self, x):
        self.max = torch.maximum(self.max, x.max())
        self.min = torch.minimum(self.min, x.min())

    def complete_fit(self):
        pass


@register_op
class FitZScoreOp(FittableOperation):
    """
    Standardizes the input tensor to have zero mean and unit variance based on the fitted mean and standard deviation.
    """

    def __init__(self):
        # Streaming mean / sum of squared deviations (Chan et al.), accumulated in float64. The
        # naive E[x^2] - mean^2 loses all precision for data with a large mean and small variance.
        self.numel = 0
        self.run_mean = None
        self.m2 = None

    def forward(self, data):
        return standardize(data, self.mean, self.std)

    def inverse(self, data):
        return inv_standardize(data, self.mean, self.std)

    def fit_step(self, data):
        d = data.detach().double()
        n_b = d.numel()
        if n_b == 0:
            return
        mean_b = d.mean()
        m2_b = ((d - mean_b) ** 2).sum()
        if self.numel == 0:
            self.run_mean, self.m2, self.numel = mean_b, m2_b, n_b
            return
        total = self.numel + n_b
        delta = mean_b - self.run_mean
        self.run_mean = self.run_mean + delta * n_b / total
        self.m2 = self.m2 + m2_b + delta**2 * self.numel * n_b / total
        self.numel = total

    def complete_fit(self):
        if self.numel == 0:
            raise RuntimeError("FitZScoreOp has not seen any data")
        self.mean = self.run_mean
        self.std = torch.sqrt(self.m2 / self.numel)


@register_op
class FitPCAOp(FittableOperation):
    """
    Node-wise PCA over the channel axis, fitted from the data.

    Every node (all non-channel positions of every sample) is treated as one observation and the
    channels as its features, so ``C`` channels are projected onto ``n_components`` principal axes.
    Statistics are accumulated in ``fit_step``, so fitting streams over the dataset.

    After fitting, ``explained_variance`` and ``explained_variance_ratio`` hold the values for all
    ``C`` components (not only the kept ones) to help choosing ``n_components``.

    Args:
        n_components (int): Number of principal components to keep.
        channel_dim (int, optional): Dimension of the channel axis. Default is -1.
    """

    def __init__(self, n_components, channel_dim=-1):
        if n_components < 1:
            raise ValueError("n_components must be at least 1")
        self.n_components = n_components
        self.channel_dim = channel_dim
        self.count = 0
        self.sum = None
        self.xtx = None

    def _flatten(self, x):
        x = torch.moveaxis(x, self.channel_dim, -1)
        return x.reshape(-1, x.shape[-1])

    def forward(self, x):
        x = torch.moveaxis(x, self.channel_dim, -1)
        mean = self.mean.to(x.dtype)
        comps = self.components.to(x.dtype)
        return torch.moveaxis((x - mean) @ comps.T, -1, self.channel_dim)

    def inverse(self, x):
        x = torch.moveaxis(x, self.channel_dim, -1)
        mean = self.mean.to(x.dtype)
        comps = self.components.to(x.dtype)
        return torch.moveaxis(x @ comps + mean, -1, self.channel_dim)

    def fit_step(self, x):
        x = self._flatten(x).double()
        if self.sum is None:
            self.sum = torch.zeros(x.shape[1], dtype=torch.float64, device=x.device)
            self.xtx = torch.zeros(x.shape[1], x.shape[1], dtype=torch.float64, device=x.device)
        self.count += x.shape[0]
        self.sum += x.sum(0)
        self.xtx += x.T @ x

    def complete_fit(self):
        if self.count < 2:
            raise RuntimeError("PCA needs at least 2 nodes to fit")
        n_channels = self.sum.shape[0]
        if self.n_components > n_channels:
            raise ValueError(f"n_components={self.n_components} exceeds {n_channels} channels")

        mean = self.sum / self.count
        cov = (self.xtx - self.count * torch.outer(mean, mean)) / (self.count - 1)
        evals, evecs = torch.linalg.eigh(cov)
        evals = evals.flip(0).clamp(min=0)
        evecs = evecs.flip(1)

        # deterministic sign: largest loading of each component is positive
        signs = torch.sign(evecs[evecs.abs().argmax(0), torch.arange(n_channels)])
        evecs = evecs * torch.where(signs == 0, torch.ones_like(signs), signs)

        self.mean = mean.float()
        self.components = evecs[:, : self.n_components].T.contiguous().float()
        self.explained_variance = evals.float()
        self.explained_variance_ratio = (evals / (evals.sum() + eps)).float()

        # free the accumulators
        self.count = 0
        self.sum = None
        self.xtx = None
