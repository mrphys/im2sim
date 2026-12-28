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

from im2sim.configs.core import LayerConfig
from im2sim.configs.published_hybrids import MeshDeformNetConfig
from im2sim.layers.image_blocks import ImageConvBlock
from im2sim.models.hybrid import HybridModel, image_size
from im2sim.models.simple_gnn import SimpleGNN
from im2sim.models.unet_base import UNetBase, resolve_config


class _ImageModel(UNetBase):
    """A U-Net with a light decoder. Returns the segmentation, and the encoder features, finest first."""

    def __init__(self, in_channels, cfg):
        super().__init__()
        self._set_outputs(in_channels, cfg.n_classes, 3, cfg.filters, return_levels=True)
        self.cfg = cfg
        residual = ImageConvBlock.Config(
            depth=2,
            activation=cfg.image_activation,
            norm_cfg=cfg.image_norm_cfg,
            dropout_cfg=LayerConfig("Dropout", {"p": cfg.dropout}),
            dropout_position=1,
        ).add_input_residual()
        self.encoder = torch.nn.ModuleList()
        for i, channels in enumerate(cfg.filters):
            self.encoder.append(
                torch.nn.Sequential(
                    self._conv(in_channels, channels, stride=1 if i == 0 else 2),
                    ImageConvBlock(channels, channels, 3, residual),
                )
            )
            in_channels = channels
        if cfg.n_classes is None:
            return

        self.up = torch.nn.Upsample(scale_factor=2)
        self.after_up, self.decoder, self.outputs = (torch.nn.ModuleList() for _ in range(3))
        skips = cfg.filters[-2::-1]
        for i, (skip, channels) in enumerate(zip(skips, cfg.decoder_filters, strict=True)):
            self.after_up.append(self._conv(in_channels, channels))
            layers = [self._conv(channels + skip, channels)]
            if i < len(skips) - 1:
                layers.append(self._conv(channels, channels, kernel_size=1))
            self.decoder.append(torch.nn.Sequential(*layers))
            # The segmentation is the sum of the outputs of the three finest levels
            if i >= len(skips) - 3:
                self.outputs.append(torch.nn.Conv3d(channels, cfg.n_classes, 1))
            in_channels = channels

    def _conv(self, in_channels, out_channels, kernel_size=3, stride=1):
        kwargs = {"kernel_size": kernel_size, "stride": stride, "padding": kernel_size // 2}
        cfg = ImageConvBlock.Config(
            activation=self.cfg.image_activation,
            conv_cfg=LayerConfig("Conv", kwargs),
            norm_cfg=self.cfg.image_norm_cfg,
        )
        return ImageConvBlock(in_channels, out_channels, 3, cfg)

    def padded_shape(self, image_shape):
        factor = 2 ** (len(self.encoder) - 1)  # from the strided convolutions
        return tuple(math.ceil(n / factor) * factor for n in image_shape)

    def _forward_padded(self, x):
        features = []
        for level in self.encoder:
            x = level(x)
            features.append(x)
        if self.cfg.n_classes is None:
            return None, features

        segmentation = None
        first_output = len(self.decoder) - len(self.outputs)
        for i, skip in enumerate(features[-2::-1]):
            x = self.decoder[i](torch.cat([self.after_up[i](self.up(x)), skip], dim=1))
            if i >= first_output:
                out = self.outputs[i - first_output](x)
                segmentation = out if segmentation is None else self.up(segmentation) + out
        return segmentation, features


class MeshDeformNet(HybridModel):
    """
    MeshDeformNet: deforms template meshes to the surfaces of organs, and segments the image.

    The model of Kong et al. [1]_. Three graph stages read image features at the nodes, from coarse to fine, and move the nodes. The segmentation shares the
    image encoder, and helps to train it.

    `graph` holds the templates of all structures, e.g. one sphere for each part of the heart. It only needs `coords`.

    Args:
        image_shape (tuple[int, int, int]): Size of the images. Any size works: images are padded inside the model.
        input_image_channels (int): Channels of the image. Default is `1`.
        input_graph_channels (int): Channels of `graph.x`. Default is `0`: the graph has no `x`.
        cfg (MeshDeformNetConfig, optional): Settings, also available as `MeshDeformNet.Config`. The defaults are those of the
            paper.
        voxel_size (float | tuple[float, float, float]): Size of a voxel in the units of `graph.coords`. Default is `1.0`.
        return_intermediate_graphs (bool): Return a list with the graph after every stage. The paper uses all of them in the
            loss. Default is `False`.

    Examples:

        .. code-block:: python

            model = MeshDeformNet(image_shape=(64, 64, 64))
            image = torch.rand(1, 1, 64, 64, 64)
            template_graph.x = None  # only the coords are used
            out_graph, segmentation = model(image, template_graph)
            probabilities = segmentation.softmax(dim=1)  # [1, 8, 64, 64, 64]

    Note:
        Written from the paper and the authors' code (Apache 2.0). With `n_blocks=4`, as in the code, it has the same number of
        parameters. Differences: image features are read with the half voxel shift of pooling corrected, the
        padding of strided convolutions is symmetric, and the initial weights are those of PyTorch.

    References:
        .. [1] F. Kong, N. Wilson, and S. Shadden, A deep-learning approach for direct whole-heart mesh reconstruction,
            Med. Image Anal., vol. 74, 2021, doi: 10.1016/j.media.2021.102222.
    """

    Config = MeshDeformNetConfig
    LayerConfig = LayerConfig
    extra_node_channels = 3

    def __init__(
        self,
        image_shape: tuple[int, int, int],
        input_image_channels: int = 1,
        input_graph_channels: int = 0,
        cfg: MeshDeformNetConfig | None = None,
        voxel_size: float | tuple[float, float, float] = 1.0,
        return_intermediate_graphs: bool = False,
    ):
        cfg = resolve_config(type(self), cfg)
        block = SimpleGNN.BlockConfig(
            depth=2,
            activation=cfg.activation,
            conv_cfg=cfg.conv_cfg,
            norm_cfg=cfg.norm_cfg,
            residual_connections={2: [0]},
            residual_type="average",
        )
        size = image_size(image_shape, voxel_size)
        super().__init__(
            image_encoder=_ImageModel(input_image_channels, cfg),
            graph_model=[
                SimpleGNN.Config(cfg.n_blocks, block.mod(hidden_channels=c), input_layer=True)
                for c in cfg.hidden_channels
            ],
            image_shape=image_shape,
            input_image_channels=input_image_channels,
            input_graph_channels=input_graph_channels,
            predict={"coords": 3},
            mode="add",
            image_levels=cfg.image_levels,
            hidden_node_channels=cfg.hidden_node_channels,
            image_out_channels=cfg.n_classes,
            voxel_size=voxel_size,
            coord_scale=size * cfg.amplify_factor / 256,
            use_current=[],
            zero_init=cfg.zero_init,
            return_intermediate_graphs=return_intermediate_graphs,
        )
        self.cfg = cfg
        self.image_size = size

    def _start_features(self, graph):
        return torch.cat([graph.coords / self.image_size, super()._start_features(graph)], dim=1)
