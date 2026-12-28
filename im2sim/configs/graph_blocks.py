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

from im2sim.configs.core import Config, LayerConfig, preset, register_config


@register_config
@dataclass
class GraphConvBlockConfig(Config):
    """
    Configuration class for defining the parameters of a graph convolutional block.

    The default configuration consists of a single `GCNConv` layer with `im2sim.graph.DefaultGraphNorm` normalization, and no dropout or attention layers.
    The default `ReLU` activation is applied after every layer, including the last, as in `ImageConvBlockConfig`.

    Attributes can either be set directly when creating an instance of the class or modified later.
    Configuration presets can be applied to quickly set up common configurations for different use cases.

    The configuration can also be saved to and loaded from a JSON file.

    Args:

        depth (int):
            The number of convolutional layers in the block. Default is `1`.

        hidden_channels(int):
            The number of channels in the hidden layers.
            Default is `None`, which means that the number of channels will be the same as `in_channels`. The last layer always has `out_channels`.

        activation (str | LayerConfig | None):
            The activation function to use after each convolutional layer, including the last. Default is `"ReLU"`.
            Use a `LayerConfig` for its settings, e.g. `LayerConfig("LeakyReLU", {"negative_slope": 0.3})`.
            For blocks that must produce unrestricted values, set `activation=None` (or use `to_single_conv()`).

        out_activation (str | None):
            An additional activation function applied to the block output, after `activation` and any
            residual connection on the final layer. Default is `None`.

        conv_cfg (LayerConfig):
            Configuration for the graph convolutional layers.
            Default is `GCNConv` with default PyG parameters.

        norm_cfg (LayerConfig):
            Configuration for the normalization layers.
            Default is `im2sim.graph.DefaultGraphNorm`.

        dropout_cfg (LayerConfig):
            Configuration for the dropout layers. Default is no dropout.

        attn_cfg (LayerConfig):
            Configuration for the attention layers. Supported names are `"EfficientChannelAttn"`, `"SqueezeExcite"` or `None`. Default is no attention.
            Attention is applied before the residual connection if the layer is a target of a residual connection, or after the last layer if there are no residual connections.

        dropout_position (int | list[int]):
            Specifies the position(s) of the dropout layers within the block.
            Dropout will be applied after the specified layer(s), where the layer numbers start from `1` and must be less than `depth`.
            If a list is provided, dropout will be applied after each specified layer.
            Default is `1`. (only applied if dropout_cfg is not `None`)

        residual_connections ( dict [int, list[ int ]] | None):
            Specifies the residual connections within the block.
            The keys represent the target layers (numbered from `1` to `depth`), and the values are lists of source layers. Default is `None`.
            Example: `{1: [0]}` means that the input(0) to the block will be added to the output of layer 1.

        residual_type (str):
            The type of residual connection to use (`"add"`, `"concat"`, `"multiply"` or `"average"`). Default is `"add"`.

        residual_position (str):
            Whether residual connections are added `"after_activation"` of the target layer or `"before_activation"`, as in
            most ResNets. Default is `"after_activation"`.

    Examples:

        To create a highly customised configuration for a graph convolutional block, you can specify all attributes of the configuration:

        .. code-block:: python

            cfg = GraphConvBlockConfig(
                        depth=4,
                        activation="LeakyReLU",
                        out_activation=None,
                        conv_cfg=LayerConfig(name="GATConv", kwargs={}),
                        norm_cfg=LayerConfig(name="DefaultGraphNorm", kwargs={}),
                        dropout_cfg=LayerConfig(name="EdgeDropout", kwargs={"p": 0.1}),
                        attn_cfg=LayerConfig(name="SqueezeExcite", kwargs={}),
                        dropout_position=[1],
                        residual_connections={3: [1,0]},
                        residual_type="concat"
                    )


        To make simple modifications to the default configuration, you can modify a subset of attributes:

        .. code-block:: python

            cfg = GraphConvBlockConfig(depth=3, activation="ReLU", out_activation="softmax")

        To make modifications to an existing configuration, you can use the `mod()` method:

        .. code-block:: python

            block_cfg = GraphConvBlockConfig(
                                depth=4,
                                activation="LeakyReLU",
                                out_activation=None,
                                conv_cfg=LayerConfig(name="GATConv", kwargs={}),
                                norm_cfg=LayerConfig(name="DefaultGraphNorm", kwargs={}),
                                dropout_cfg=LayerConfig(name="EdgeDropout", kwargs={"p": 0.1}),
                                attn_cfg=LayerConfig(name="SqueezeExcite", kwargs={}),
                                dropout_position=[1],
                                residual_connections={3: [1,0]},
                                residual_type="concat"
                            )
            mini_block_cfg = block_cfg.mod(depth=2, dropout_position=[1], residual_connections={1: [0]})

        Different presets exist to perform common mods on the configuration.
        For example, to convert the block into a single convolutional layer with no normalization, dropout, or residual connections, you can use `to_single_conv()`
        or to add a residual connection from the input to the output of the last layer, you can use `add_input_residual()`:

        .. code-block:: python

            cfg = cfg.to_single_conv()
            cfg = cfg.add_input_residual()

        To save the configuration to a JSON file and load it back, you can use:

        .. code-block:: python

            cfg.save("my_config.json")
            loaded_cfg = GraphConvBlockConfig.load("my_config.json")

        Refer to the methods below to see all available transformations that can be applied to the configuration.

    """

    depth: int = 1
    hidden_channels: int | None = None
    activation: str | LayerConfig | None = "ReLU"
    out_activation: str | LayerConfig | None = None
    conv_cfg: LayerConfig = field(default_factory=lambda: LayerConfig(name="GCNConv", kwargs={}))
    norm_cfg: LayerConfig = field(
        default_factory=lambda: LayerConfig(name="DefaultGraphNorm", kwargs={})
    )
    dropout_cfg: LayerConfig = field(default_factory=lambda: LayerConfig(name=None, kwargs={}))
    attn_cfg: LayerConfig = field(default_factory=lambda: LayerConfig(name=None, kwargs={}))
    dropout_position: int | list[int] = 1
    residual_connections: dict[int, list[int]] = None
    residual_type: str = "add"
    residual_position: str = "after_activation"

    @preset
    def to_single_conv(self):
        """
        Converts the block into a single convolutional layer with no activation, normalization, dropout, attention, or residual connections.
        """
        self.depth = 1
        self.norm_cfg = LayerConfig(name=None, kwargs={})
        self.dropout_cfg = LayerConfig(name=None, kwargs={})
        self.attn_cfg = LayerConfig(name=None, kwargs={})
        self.residual_connections = None
        self.activation = None
        return self

    @preset
    def to_single_block(self):
        """
        Sets the block depth to 1 and removes dropout and residual connections, but keeps normalization and activation.
        """
        self.depth = 1
        self.dropout_cfg = LayerConfig(name=None, kwargs={})
        self.residual_connections = None
        return self

    @preset
    def add_input_residual(self):
        """
        Configures the block to have a residual connection from the input to the output of the last layer.
        """
        self.residual_connections = {self.depth: [0]}
        self.residual_type = "add"
        return self

    @preset
    def add_conv1_residual(self):
        """
        Configures the block to have a residual connection from the output of the first layer to the output of the last layer.
        """
        if self.depth <= 1:
            raise ValueError("Depth must be greater than 1 for 1-residual connections")
        self.residual_connections = {self.depth: [1]}
        self.residual_type = "add"
        return self

    @preset
    def add_input_concat_residual(self):
        """
        Configures the block to have a residual connection from the input to the input of the last layer, using concatenation instead of addition.

        The input is concatenated before the last layer rather than after it, so the output keeps `out_channels` channels.
        """
        self.residual_connections = {self.depth - 1: [0]}
        self.residual_type = "concat"
        return self

    @preset
    def add_eca(self):
        """
        Configures the block to use Efficient Channel Attention (ECA)
        """
        self.attn_cfg = LayerConfig(name="EfficientChannelAttn", kwargs={})
        return self

    @preset
    def add_se(self):
        """
        Configures the block to use Squeeze-and-Excitation (SE) attention
        """
        self.attn_cfg = LayerConfig(name="SqueezeExcite", kwargs={})
        return self

    @preset
    def nullify(self):
        """
        Configures the block to be a no-op: removes the convolution, activations, normalization, dropout, attention, and residual connections.
        """
        self.conv_cfg = LayerConfig(name=None, kwargs={})
        self.norm_cfg = LayerConfig(name=None, kwargs={})
        self.dropout_cfg = LayerConfig(name=None, kwargs={})
        self.attn_cfg = LayerConfig(name=None, kwargs={})
        self.residual_connections = None
        self.activation = None
        self.out_activation = None
        return self
