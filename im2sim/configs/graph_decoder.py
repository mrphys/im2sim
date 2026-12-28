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

from im2sim.configs.core import Config, register_config
from im2sim.configs.graph_blocks import GraphConvBlockConfig


@register_config
@dataclass
class SimpleGraphDecoderConfig(Config):
    """
    Configuration class for defining the parameters of a graph decoder.

    Args:
        n_blocks (int):
            Number of graph convolution blocks to use in the decoder. Default is 1.

        block_cfg (GraphConvBlockConfig):
            Configuration for the graph convolution block.

        protocol (str):
            `'predict'` writes the output into the graph. `'update'` adds it to the values already there, e.g. to
            move a template mesh. Default is `'predict'`.

        pred_attr (str):
            The key in the graph data where the predicted features will be stored. Default is `'x'`.

        pred_channels (list[int]):
            List of channel indices to predict. If `None`, all channels will be predicted. Default is `None`.

        include_ids (list[str]):
            List of graph attributes that contain node IDs to include in the prediction. If `None`, all nodes will be included. Default is `None`.

        exclude_ids (list[str]):
            List of graph attributes that contain node IDs to exclude from the prediction. If `None`, no nodes will be excluded. Default is `None`.

        coord_scale (float | str | None):
            Only used for `pred_attr="coords"`. The coordinates are divided by this value before they enter the
            network, and its output is multiplied by it, so the network works with small numbers while `graph.coords`
            keeps its units. `"auto"` uses the largest absolute coordinate of each graph. Give a number, e.g. the image
            width in the units of `coords`, for a fixed scale. If `None`, raw coordinates are used, which can slow down
            training when they are large (e.g. voxels). Models trained with version 0.1.0 need `None`.
            Default is `"auto"`.

        zero_init (bool):
            Start with the weights of the output layer at zero, so an untrained decoder with the `'update'` protocol
            returns the graph unchanged. Useful for deforming a template, especially with `coord_scale`, which also
            scales the first random movements. Default is `False`.

    Examples:

        .. code-block:: python

            # Predict a new feature, graph.pressure
            cfg = SimpleGraphDecoderConfig(n_blocks=2, pred_attr="pressure")

            # Move the nodes of a template mesh
            cfg = SimpleGraphDecoderConfig(protocol="update", pred_attr="coords", zero_init=True)

            cfg.save("my_config.json")
            loaded_cfg = SimpleGraphDecoderConfig.load("my_config.json")
    """

    n_blocks: int = 1
    block_cfg: GraphConvBlockConfig = field(default_factory=GraphConvBlockConfig)
    protocol: str = "predict"
    pred_attr: str = "x"
    pred_channels: list[int] | None = None
    include_ids: list[str] | None = None
    exclude_ids: list[str] | None = None
    coord_scale: float | str | None = "auto"
    zero_init: bool = False
