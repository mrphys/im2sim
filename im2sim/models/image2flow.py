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

from im2sim.configs.core import LayerConfig
from im2sim.configs.published_hybrids import Image2FlowConfig
from im2sim.layers.image_blocks import ImageConvBlock
from im2sim.models.hybrid import HybridModel, image_size
from im2sim.models.simple_gnn import SimpleGNN
from im2sim.models.unet_base import UNetBase, resolve_config
from im2sim.utils.layer_util import get_activation


class _ResidualBlock(torch.nn.Module):
    """Two convolutions, plus a third one of the input as shortcut."""

    def __init__(self, in_channels, out_channels, cfg):
        super().__init__()
        linear = ImageConvBlock.Config(activation=None, norm_cfg=cfg.image_norm_cfg)
        self.shortcut = ImageConvBlock(in_channels, out_channels, 3, linear)
        self.first = ImageConvBlock(
            in_channels, out_channels, 3, linear.mod(activation=cfg.activation)
        )
        self.dropout = torch.nn.Dropout3d(cfg.dropout)
        self.second = ImageConvBlock(out_channels, out_channels, 3, linear)
        self.activation = get_activation(cfg.activation)

    def forward(self, x):
        return self.activation(self.shortcut(x) + self.second(self.dropout(self.first(x))))


class _ImageEncoder(UNetBase):
    """Returns the features of every level after its pooling, finest first."""

    def __init__(self, in_channels, cfg):
        super().__init__()
        self._set_outputs(in_channels, None, 3, cfg.filters, return_levels=True)
        self.levels = torch.nn.ModuleList()
        self.pools = torch.nn.ModuleList()
        for channels in cfg.filters:
            self.levels.append(
                torch.nn.Sequential(
                    _ResidualBlock(in_channels, channels, cfg),
                    _ResidualBlock(channels, channels, cfg),
                )
            )
            self.pools.append(torch.nn.MaxPool3d(2))
            in_channels = channels

    def _forward_padded(self, x):
        features = []
        for level, pool in zip(self.levels, self.pools, strict=True):
            x = pool(level(x))
            features.append(x)
        return None, features


class Image2Flow(HybridModel):
    """
    Image2Flow: deforms a template mesh to fit an image, and predicts flow at every node.

    The model of Yao et al. [1]_. Three graph stages read image features at the nodes, from coarse to fine. Each corrects the position,
    pressure and velocity of the one before.

    `graph` needs `coords`, and `x` with e.g. the inlet velocity at every node. Values of the template are used as a start if the
    graph has `pressure` and `velocity`, else zeros. Do not leave the target in the graph under these names.

    Args:
        image_shape (tuple[int, int, int]): Size of the images. Any size works: images are padded inside the model.
        input_image_channels (int): Channels of the image. Default is `1`.
        input_graph_channels (int): Channels of `graph.x`. Default is `1`, the inlet velocity. `0` if the graph has no `x`.
        cfg (Image2FlowConfig, optional): Settings, also available as `Image2Flow.Config`. The defaults are those of the paper.
        voxel_size (float | tuple[float, float, float]): Size of a voxel in the units of `graph.coords`. Default is `1.0`.
        return_intermediate_graphs (bool): Return a list with the graph after every stage. The paper uses all of them in the
            loss. Default is `False`.

    Examples:

        .. code-block:: python

            model = Image2Flow(image_shape=(64, 64, 64))
            image = torch.rand(1, 1, 64, 64, 64)
            template_graph.x = torch.ones(template_graph.num_nodes, 1)  # inlet velocity
            out_graph = model(image, template_graph)  # with coords, pressure and velocity

    Note:
        Written from the paper and the authors' code, with the same number of parameters. Differences: the first layer of a
        residual graph block has an activation before it is added to the last. Image features are read with the half voxel
        shift of pooling corrected. The initial weights are those of PyTorch.

    References:
        .. [1] T. Yao et al., Image2Flow: A proof-of-concept hybrid image and graph convolutional neural network for rapid
            patient-specific pulmonary artery segmentation and CFD flow field calculation from 3D cardiac MRI data,
            PLoS Comput. Biol., vol. 20, no. 6, 2024, doi: 10.1371/journal.pcbi.1012231.
    """

    Config = Image2FlowConfig
    LayerConfig = LayerConfig
    extra_node_channels = 3

    def __init__(
        self,
        image_shape: tuple[int, int, int],
        input_image_channels: int = 1,
        input_graph_channels: int = 1,
        cfg: Image2FlowConfig | None = None,
        voxel_size: float | tuple[float, float, float] = 1.0,
        return_intermediate_graphs: bool = False,
    ):
        cfg = resolve_config(type(self), cfg)
        size = image_size(image_shape, voxel_size)
        block = SimpleGNN.BlockConfig(
            depth=3,
            activation=cfg.activation,
            conv_cfg=cfg.conv_cfg,
            norm_cfg=cfg.norm_cfg,
            residual_connections={3: [1]},
            residual_type="average",
            residual_position="before_activation",
        )
        super().__init__(
            image_encoder=_ImageEncoder(input_image_channels, cfg),
            graph_model=[
                SimpleGNN.Config(
                    cfg.n_blocks, block.mod(hidden_channels=c), out_activation=cfg.out_activation
                )
                for c in cfg.hidden_channels
            ],
            image_shape=image_shape,
            input_image_channels=input_image_channels,
            input_graph_channels=input_graph_channels,
            predict=cfg.predict,
            mode="add",
            image_levels=cfg.image_levels,
            hidden_node_channels=cfg.hidden_node_channels,
            voxel_size=voxel_size,
            coord_scale=size if "coords" in cfg.predict else None,
            use_current=["coords"] if "coords" in cfg.predict else [],
            zero_init=cfg.zero_init,
            return_intermediate_graphs=return_intermediate_graphs,
        )
        self.cfg = cfg
        self.image_size = size

    def _start_features(self, graph):
        return torch.cat([graph.coords / self.image_size, super()._start_features(graph)], dim=1)
