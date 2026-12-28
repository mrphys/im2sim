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

"""Settings of the published hybrid models. The defaults are those of the papers."""

from dataclasses import dataclass, field

from im2sim.configs.core import Config, LayerConfig, register_config


def _cheb(k):
    return lambda: LayerConfig("ChebConv", {"K": k})


def _instance_norm():
    return LayerConfig("InstanceNorm", {"affine": True})


def _check_stages(cfg):
    n_stages = len(cfg.image_levels)
    for name in ("hidden_node_channels", "hidden_channels"):
        if len(getattr(cfg, name)) != n_stages:
            raise ValueError(
                f"{name}={getattr(cfg, name)} must have one value per entry of image_levels, {n_stages}."
            )


@register_config
@dataclass
class Image2FlowConfig(Config):
    """
    Settings of `im2sim.hybrid.Image2Flow`. The defaults are those of the paper, or of the authors' code where the paper gives
    no value.

    Args:
        predict (dict[str, int]): Predicted graph attributes and their channels.
        filters (list[int]): Channels of every level of the image encoder.
        image_levels (list[list[int]]): Levels of the image encoder that every graph stage reads, where `0` is the finest.
        hidden_node_channels (list[int]): Size of the node features at the start of every stage.
        hidden_channels (list[int]): Size of the node features in the graph blocks of every stage.
        n_blocks (int): Residual graph blocks per stage.
        conv_cfg (LayerConfig): Graph convolution. The paper has first-order Chebyshev convolutions, which are `K=2` in PyTorch
            Geometric.
        norm_cfg (LayerConfig): Normalization of the graph blocks.
        image_norm_cfg (LayerConfig): Normalization of the image encoder.
        activation (str | LayerConfig | None): Activation of all layers.
        out_activation (str | LayerConfig | None): Activation of the output layer of every stage.
        dropout (float): Dropout probability in the image encoder.
        zero_init (bool): Start with output layers at zero, so that the untrained model returns the template. The paper does
            not do this, but it can make training much easier.

    Examples:

        .. code-block:: python

            cfg = Image2Flow.Config(predict={"coords": 3, "pressure": 1}, zero_init=True)
    """

    predict: dict[str, int] = field(
        default_factory=lambda: {"coords": 3, "pressure": 1, "velocity": 3}
    )
    filters: list[int] = field(default_factory=lambda: [16, 48, 96, 192, 384])
    image_levels: list[list[int]] = field(default_factory=lambda: [[3, 4], [1, 2], [0, 1]])
    hidden_node_channels: list[int] = field(default_factory=lambda: [384, 144, 64])
    hidden_channels: list[int] = field(default_factory=lambda: [288, 96, 32])
    n_blocks: int = 3
    conv_cfg: LayerConfig = field(default_factory=_cheb(2))
    norm_cfg: LayerConfig = field(default_factory=_instance_norm)
    image_norm_cfg: LayerConfig = field(default_factory=_instance_norm)
    activation: str | LayerConfig | None = field(
        default_factory=lambda: LayerConfig("LeakyReLU", {"negative_slope": 0.3})
    )
    out_activation: str | LayerConfig | None = field(
        default_factory=lambda: LayerConfig("LeakyReLU", {"negative_slope": 0.3})
    )
    dropout: float = 0.3
    zero_init: bool = False

    def __post_init__(self):
        _check_stages(self)


@register_config
@dataclass
class MeshDeformNetConfig(Config):
    """
    Settings of `im2sim.hybrid.MeshDeformNet`. The defaults are those of the paper, or of the authors' code where the paper
    gives no value.

    Args:
        n_classes (int | None): Channels of the segmentation, including the background. `None` for no segmentation.
        filters (list[int]): Channels of every level of the image encoder.
        decoder_filters (list[int]): Channels of every level of the segmentation decoder, lowest level first. One less than
            `filters`.
        image_levels (list[list[int]]): Levels of the image encoder that every graph stage reads, where `0` is the finest.
        hidden_node_channels (list[int]): Size of the node features at the start of every stage.
        hidden_channels (list[int]): Size of the node features in the graph blocks of every stage.
        n_blocks (int): Residual graph blocks per stage. The paper has 3, the authors' code 4.
        conv_cfg (LayerConfig): Graph convolution. The paper has first-order Chebyshev convolutions, which are `K=2` in PyTorch
            Geometric.
        norm_cfg (LayerConfig): Normalization of the graph blocks.
        image_norm_cfg (LayerConfig): Normalization of the image model.
        activation (str | LayerConfig | None): Activation of the graph layers.
        image_activation (str | LayerConfig | None): Activation of the image model.
        dropout (float): Dropout probability in the image encoder.
        amplify_factor (float): Multiplies the predicted displacements.
        zero_init (bool): Start with output layers at zero, so that the untrained model returns the template. The paper does
            not do this.

    Examples:

        .. code-block:: python

            cfg = MeshDeformNet.Config(n_classes=5, n_blocks=4)
    """

    n_classes: int | None = 8
    filters: list[int] = field(default_factory=lambda: [16, 48, 96, 192, 384])
    decoder_filters: list[int] = field(default_factory=lambda: [64, 32, 16, 4])
    image_levels: list[list[int]] = field(default_factory=lambda: [[3, 4], [1, 2], [0, 1]])
    hidden_node_channels: list[int] = field(default_factory=lambda: [384, 144, 64])
    hidden_channels: list[int] = field(default_factory=lambda: [288, 96, 32])
    n_blocks: int = 3
    conv_cfg: LayerConfig = field(default_factory=_cheb(2))
    norm_cfg: LayerConfig = field(default_factory=lambda: LayerConfig(None, {}))
    image_norm_cfg: LayerConfig = field(default_factory=_instance_norm)
    activation: str | LayerConfig | None = "ReLU"
    image_activation: str | LayerConfig | None = "LeakyReLU"
    dropout: float = 0.3
    amplify_factor: float = 1.0
    zero_init: bool = False

    def __post_init__(self):
        _check_stages(self)
        if self.n_classes is not None and len(self.decoder_filters) != len(self.filters) - 1:
            raise ValueError(
                f"decoder_filters={self.decoder_filters} must have one value less than filters={self.filters}."
            )


@register_config
@dataclass
class HybridGNetConfig(Config):
    """
    Settings of `im2sim.hybrid.HybridGNet`. The defaults are those of the paper with two image-to-graph skip connections, or of
    the authors' code where the paper gives no value.

    Args:
        contours (list[int]): Number of landmarks on every closed contour. The default is two lungs and the heart.
        filters (list[int]): Channels of every level of the image encoder.
        latent_channels (int): Size of the latent vector.
        coarse_channels (int): Size of the node features on the coarse graph.
        fine_channels (int): Size of the node features on the fine graph.
        image_levels (list[int]): Levels of the image encoder that the coarse and the fine graph read, where `0` is the finest.
        window_size (int): Width of the window around every node in which image features are averaged, in pixels of the level.
            Must be odd.
        conv_cfg (LayerConfig): Graph convolution.
        norm_cfg (LayerConfig): Normalization of the graph layers.
        activation (str | LayerConfig | None): Activation of the graph layers.

    Examples:

        .. code-block:: python

            cfg = HybridGNet.Config(contours=[44, 50])  # only the lungs
    """

    contours: list[int] = field(default_factory=lambda: [44, 50, 26])
    filters: list[int] = field(default_factory=lambda: [8, 16, 32, 64, 128, 128])
    latent_channels: int = 64
    coarse_channels: int = 16
    fine_channels: int = 32
    image_levels: list[int] = field(default_factory=lambda: [5, 4])
    window_size: int = 3
    conv_cfg: LayerConfig = field(default_factory=_cheb(6))
    norm_cfg: LayerConfig = field(
        default_factory=lambda: LayerConfig("LayerNorm", {"mode": "node", "affine": False})
    )
    activation: str | LayerConfig | None = "ReLU"

    def __post_init__(self):
        if len(self.image_levels) != 2 or not all(
            0 <= i < len(self.filters) for i in self.image_levels
        ):
            raise ValueError(
                f"image_levels={self.image_levels} must be two levels from 0 to {len(self.filters) - 1}."
            )
        if self.window_size % 2 == 0:
            raise ValueError(f"window_size must be odd, got {self.window_size}.")
