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

from dataclasses import dataclass, field

from im2sim.configs.core import Config, LayerConfig, register_config
from im2sim.configs.graph_blocks import GraphConvBlockConfig


@register_config
@dataclass
class SimpleGNNConfig(Config):
    """
    Configuration class for `im2sim.graph.SimpleGNN`.

    Args:
        n_blocks (int):
            Number of graph convolution blocks, before the output layer. Default is `1`.

        block_cfg (GraphConvBlockConfig):
            Configuration of the graph convolution blocks. The output layer uses the same convolution.

        input_layer (bool, optional):
            Start with a single convolution layer from the input channels to `hidden_channels`. By default it is only added if
            the blocks need it, because they add their input to their output and the two have different sizes.

        out_activation (str | LayerConfig | None):
            Activation of the output layer. Default is `None`, for unrestricted values.

    Examples:

        .. code-block:: python

            cfg = SimpleGNNConfig(
                n_blocks=3, block_cfg=GraphConvBlockConfig(depth=2, hidden_channels=64)
            )
            cfg.save("my_config.json")
            loaded_cfg = SimpleGNNConfig.load("my_config.json")
    """

    n_blocks: int = 1
    block_cfg: GraphConvBlockConfig = field(default_factory=GraphConvBlockConfig)
    input_layer: bool | None = None
    out_activation: str | LayerConfig | None = None
