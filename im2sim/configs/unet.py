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

from im2sim.configs.core import LayerConfig, preset, register_config
from im2sim.configs.image_blocks import ImageConvBlockConfig
from im2sim.configs.unet_base import UNetConfigBase


@register_config
@dataclass
class UNetConfig(UNetConfigBase):
    """
    Configuration class for the UNet model (see `im2sim.models.UNet`).

    Args:
        filters (list[int]):
            Number of filters at each level of the UNet. If None, defaults to `[64, 128, 256]`.

        pool_cfg (LayerConfig | list[LayerConfig]):
            Configuration for pooling layers. Can be a single LayerConfig or a list of LayerConfigs for each level starting with the highest resolution.
            Default is `MaxPool` with kernel size `2`.

        upsample_cfg (LayerConfig | list[LayerConfig]):
            Configuration for upsampling layers. Can be a single LayerConfig or a list of LayerConfigs for each level starting with the lowest resolution.
            Default is `Upsample` with scale factor `2` and mode is adjusted based on rank (`bilinear` for 2D, `trilinear` for 3D).

        block_cfg (ImageConvBlockConfig):
            Configuration for convolutional blocks. Used as a default for encoder and decoder blocks.
            Default is `ImageConvBlockConfig()`: a single `3x3` convolution with `"same"` padding, `InstanceNorm` and `ReLU` activation.

        encoder_block_cfg (list[ImageConvBlockConfig] | ImageConvBlockConfig | None):
            Configuration for encoder blocks. Can be a single ImageConvBlockConfig or a list of ImageConvBlockConfigs for each level starting with the highest resolution.
            If None, uses block_cfg for all levels.

        decoder_block_cfg (list[ImageConvBlockConfig] | ImageConvBlockConfig | None):
            Configuration for decoder blocks. Can be a single ImageConvBlockConfig or a list of ImageConvBlockConfigs for each level starting with the lowest resolution.
            The list must have one entry per level, but the first (lowest resolution) entry is unused since the bottleneck is the last encoder block.
            If None, uses block_cfg for all levels.

        skip_connection_cfg (ImageConvBlockConfig | None):
            Configuration for skip connection blocks. Can only be a single ImageConvBlockConfig.
            If None, is set to `torch.nn.Identity()` (no operation).

        out_block_cfg (ImageConvBlockConfig | None):
            Configuration for the output block. Can only be a single ImageConvBlockConfig.
            If None, uses a single `1x1` convolution taken from block_cfg with `out_activation` as its output activation.

        encoder_blocks_per_level (int):
            Number of convolutional blocks per level in the encoder. Default is `1`.

        decoder_blocks_per_level (int):
            Number of convolutional blocks per level in the decoder. Default is `1`.

        fusion_type (str):
            Type of residual connection for skip connections. Options are `'add'` or `'concat'`. Default is `'concat'`.

        out_activation (str | None):
            Activation function for the output block. If None, no activation is applied.
            Only used when `out_block_cfg` is None.

        enable_temporal (bool):
            If True, the temporal versions of the layers (see `im2sim.layers.temporal_layers`) are used, so the model accepts inputs of shape `(N, C, T, *spatial)` with the time axis after channels.
            Only supported for rank `2` and `3` and the layers Conv, ConvTranspose, MaxPool, AvgPool, BatchNorm, InstanceNorm, Upsample and Dropout;
            other layers (e.g. GhostConv or SqueezeExcite) raise an `UnsupportedTemporalLayerError`.
            A scalar conv `kernel_size`/`padding` also applies to time, while pooling, upsampling and strides only resample the spatial dims
            unless a `(T, *spatial)` tuple is given.
            Default is `False`.

    Examples:

        To create a customised configuration for a UNet, you can create a preferred ImageConvBlockConfig and use it for the encoder and decoder blocks:

        .. code-block:: python

            block_cfg = ImageConvBlockConfig(
                depth=4,
                activation="LeakyReLU",
                out_activation="sigmoid",
                conv_cfg=LayerConfig(name="Conv", kwargs={"kernel_size": 5, "padding": "same"}),
                norm_cfg=LayerConfig(name="BatchNorm", kwargs={"affine": True}),
                dropout_cfg=LayerConfig(name="Dropout", kwargs={"p": 0.5}),
                attn_cfg=LayerConfig(name="SqueezeExcite", kwargs={}),
                dropout_position=[1, 3],
                residual_connections={3: [0, 1]},
                residual_type="concat"
            )
            cfg = UNetConfig(
                filters=[32, 64, 128, 256],
                pool_cfg=LayerConfig(name="MaxPool", kwargs={"kernel_size": 2}),
                upsample_cfg=LayerConfig(name="Upsample", kwargs={"scale_factor": 2, "mode": "bilinear"}),
                block_cfg=block_cfg)

        If you want more flexibility you can also specify different configurations for the encoder and decoder blocks:

        .. code-block:: python

            encoder_block_cfg = [
                ImageConvBlockConfig(depth=2, activation="ReLU", out_activation="sigmoid"),
                ImageConvBlockConfig(depth=3, activation="LeakyReLU", out_activation="sigmoid"),
                ImageConvBlockConfig(depth=4, activation="ELU", out_activation="sigmoid"),
                ImageConvBlockConfig(depth=5, activation="GELU", out_activation="sigmoid")
            ]
            decoder_block_cfg = [
                ImageConvBlockConfig(depth=5, activation="GELU", out_activation="sigmoid"),
                ImageConvBlockConfig(depth=4, activation="ELU", out_activation="sigmoid"),
                ImageConvBlockConfig(depth=3, activation="LeakyReLU", out_activation="sigmoid"),
                ImageConvBlockConfig(depth=2, activation="ReLU", out_activation="sigmoid")
            ]
            cfg = UNetConfig(
                filters=[32, 64, 128, 256],
                encoder_block_cfg=encoder_block_cfg,
                decoder_block_cfg=decoder_block_cfg
            )

        Similarly, if you want to specify different configurations for the skip connection blocks and the output block, you can do so:

        .. code-block:: python

            skip_connection_cfg = ImageConvBlockConfig(depth=1, activation="ReLU", out_activation="sigmoid")
            out_block_cfg = ImageConvBlockConfig(depth=1, activation=None, out_activation="sigmoid")
            cfg = UNetConfig(
                filters=[32, 64, 128, 256],
                skip_connection_cfg=skip_connection_cfg,
                out_block_cfg=out_block_cfg
            )


        The `mod()` method can be especially useful for making simple modifications to the block configurations for different types of blocks.

        .. code-block:: python

            block_cfg = ImageConvBlockConfig(depth=3, activation="ReLU", out_activation="sigmoid")
            encoder_block_cfg = [block_cfg.mod(depth=2) for _ in range(4)]
            decoder_block_cfg = [block_cfg.mod(depth=4) for _ in range(4)]
            cfg = UNetConfig(
                filters=[32, 64, 128, 256],
                encoder_block_cfg=encoder_block_cfg,
                decoder_block_cfg=decoder_block_cfg
            )

        You can also use the `mod()` method to modify a UNetConfig object directly, which will apply the modification to all blocks of that type:

        .. code-block:: python

            cfg = UNetConfig(filters=[32, 64, 128, 256])
            cfg = cfg.mod(encoder_block_cfg=ImageConvBlockConfig(depth=2), decoder_block_cfg=ImageConvBlockConfig(depth=4))

        For heterogeneous pooling and upsampling layers, you can specify a list of LayerConfig objects for each level:

        .. code-block:: python

            pool_cfg = [
                LayerConfig(name="MaxPool", kwargs={"kernel_size": (1,2)}),
                LayerConfig(name="AvgPool", kwargs={"kernel_size": 2}),
                LayerConfig(name="MaxPool", kwargs={"kernel_size": 2}),
            ]
            upsample_cfg = [
                LayerConfig(name="Upsample", kwargs={"scale_factor": 2, "mode": "bilinear"}),
                LayerConfig(name="Upsample", kwargs={"scale_factor": 2, "mode": "bilinear"}),
                LayerConfig(name="Upsample", kwargs={"scale_factor": (1,2), "mode": "bilinear"}),
            ]
            cfg = UNetConfig(
                filters=[32, 64, 128, 256],
                pool_cfg=pool_cfg,
                upsample_cfg=upsample_cfg
            )

        To make simple modifications to the default configuration, you can modify a subset of attributes:

        .. code-block:: python

            cfg = UNetConfig(filters=[32, 64, 128], fusion_type='add', out_activation='sigmoid')


        Different presets exist to perform common transformations on the configuration.
        For example, to convert the convolutional blocks to use depthwise separable convolutions and add residual connections to the input of each block, you can do:

        .. code-block:: python

            cfg = UNetConfig(filters=[32, 32, 32]).to_depthwise_separable().add_input_residual()

        To save the configuration to a JSON file and load it back, you can use:

        .. code-block:: python

            cfg.save("my_config.json")
            loaded_cfg = UNetConfig.load("my_config.json")

        Refer to the methods below to see all available transformations that can be applied to the configuration.

    """

    filters: list[int] | None = None

    pool_cfg: LayerConfig | list[LayerConfig] = field(
        default_factory=lambda: LayerConfig(name="MaxPool", kwargs={"kernel_size": 2})
    )
    upsample_cfg: LayerConfig | list[LayerConfig] = field(
        default_factory=lambda: LayerConfig(
            name="Upsample", kwargs={"scale_factor": 2, "mode": "trilinear"}
        )
    )

    block_cfg: ImageConvBlockConfig = field(default_factory=lambda: ImageConvBlockConfig())

    encoder_block_cfg: list[ImageConvBlockConfig] | ImageConvBlockConfig | None = None
    decoder_block_cfg: list[ImageConvBlockConfig] | ImageConvBlockConfig | None = None
    skip_connection_cfg: ImageConvBlockConfig | None = None

    out_block_cfg: ImageConvBlockConfig | None = None
    encoder_blocks_per_level: int = 1
    decoder_blocks_per_level: int = 1
    fusion_type: str = "concat"
    out_activation: str | None = None
    enable_temporal: bool = False

    _reversed_fields = ("decoder_block_cfg", "upsample_cfg")

    def _levels(self) -> int:
        return len(self.filters)

    def __post_init__(self):
        if self.filters is None:
            self.filters = [64, 128, 256]
        super().__post_init__()

    @preset
    def add_input_residual(self):
        """
        Apply an input residual connection (see `ImageConvBlockConfig.add_input_residual()`) to all encoder blocks except the first,
        and to all decoder blocks if `fusion_type` is `'add'`.

        The residual connection type is set to "add", so the input of each block is added to the output of the block.
        This can help with gradient flow and improve training stability.

        Note:
            This method requires all levels to have the same number of filters. If they do not, a `ValueError` is raised.
            With `'concat'` fusion the decoder blocks receive more channels than they output, so they are left unchanged.
        """
        if any(f != self.filters[0] for f in self.filters):
            raise ValueError("All filters must be the same for input residual connection")

        for e in self.encoder_block_cfg[1:]:
            e.add_input_residual()

        if self.fusion_type.strip().lower() == "add":
            for d in self.decoder_block_cfg:
                d.add_input_residual()

        return self

    @preset
    def add_conv1_residual(self):
        """
        Apply a residual connection from the first convolutional layer in all encoder and decoder blocks in the UNet configuration.

        The residual connection type is set to "add" for all encoder and decoder blocks,
        which means that the output of the first convolutional layer in each block will be added to the output of the last convolutional layer in that block.
        This can help with gradient flow and improve training stability.

        Note:
            This method requires all conv blocks to have at least 2 convolutional layers. If any block has less than 2 layers, it will be set to 2.
            This is because a residual connection requires at least one layer to add to the output of another layer.
        """

        for e, d in zip(self.encoder_block_cfg, self.decoder_block_cfg, strict=True):
            e.depth = max(2, e.depth)
            d.depth = max(2, d.depth)
            e = e.add_conv1_residual()
            d = d.add_conv1_residual()

        return self

    @preset
    def dilate_bottleneck(self, dilation: int = 2):
        """
        Apply dilated convolutions to the bottleneck (lowest resolution) block in the UNet configuration.

        This change modifies the last encoder block to use dilated convolutions, which can help increase the receptive field without increasing the number of parameters.

        Args:
            dilation (int):
                Dilation rate for the convolutions in the bottleneck block. Default is `2`.
        """
        self.encoder_block_cfg[-1] = self.encoder_block_cfg[-1].dilate_convs(dilation)
        return self

    @preset
    def double_bottleneck(self):
        """
        Apply a double bottleneck configuration to the UNet.

        This change doubles the depth (number of convolutional layers) of the last encoder block, which can help increase the capacity of the model.
        """
        self.encoder_block_cfg[-1].depth = self.encoder_block_cfg[-1].depth * 2
        return self

    @preset
    def reconstruction_mode(self):
        """
        Apply a reconstruction preset to all blocks in the UNet configuration.

        This preset is typically used for image reconstruction or superresolution tasks,
        where the output is expected to be a continuous value (e.g., pixel intensity).
        """
        self.out_activation = None
        self.out_block_cfg.out_activation = None
        self.out_block_cfg = self.out_block_cfg.reconstruction_mode()
        self.skip_connection_cfg = self.skip_connection_cfg.reconstruction_mode()
        for e, d in zip(self.encoder_block_cfg, self.decoder_block_cfg, strict=True):
            e = e.reconstruction_mode()
            d = d.reconstruction_mode()
        return self

    @preset
    def segmentation_mode(self):
        """
        Apply the parts of the segmentation presets that do not depend on the number of classes.

        The output block gives logits, without an activation. Use `single_class_segmentation_mode()` or
        `multiclass_segmentation_mode()` to get probabilities.
        """
        self.out_block_cfg.out_activation = None
        self.out_block_cfg = self.out_block_cfg.segmentation_mode()
        # The output block produces the logits: normalising them (per instance) forces a zero
        # mean logit map and prevents e.g. predicting an empty mask, so keep the norm off it.
        self.out_block_cfg.norm_cfg = LayerConfig(name=None, kwargs={})
        for e, d in zip(self.encoder_block_cfg, self.decoder_block_cfg, strict=True):
            e = e.segmentation_mode()
            d = d.segmentation_mode()
        return self

    @preset
    def single_class_segmentation_mode(self):
        """
        Apply a single-class segmentation preset to all blocks in the UNet configuration.

        Use this preset for binary segmentation tasks, where the output is expected to be a probability map for a single class.
        """
        self.segmentation_mode()
        self.out_activation = "sigmoid"
        self.out_block_cfg.out_activation = "sigmoid"
        return self

    @preset
    def multiclass_segmentation_mode(self):
        """
        Apply a multi-class segmentation preset to all blocks in the UNet configuration.

        Use this preset for multi-class segmentation tasks, where the output is expected to be a probability map for multiple classes.
        """
        self.segmentation_mode()
        self.out_activation = "softmax"
        self.out_block_cfg.out_activation = "softmax"
        return self

    @preset
    def to_depthwise_separable(self):
        """
        Apply a depthwise separable convolution (see `im2sim.layers.DepthwiseSeparableConv`) preset to all encoder and decoder blocks in the UNet configuration.
        """
        for e, d in zip(self.encoder_block_cfg, self.decoder_block_cfg, strict=True):
            e.conv_cfg.name = "DepthwiseSeparableConv"
            d.conv_cfg.name = "DepthwiseSeparableConv"
        return self

    @preset
    def to_ghost_depthwise(self):
        """
        Apply a ghost depthwise convolution (see `im2sim.layers.GhostConv`) preset to all encoder and decoder blocks in the UNet configuration.
        """
        for e, d in zip(self.encoder_block_cfg, self.decoder_block_cfg, strict=True):
            e.conv_cfg.name = "GhostConv"
            d.conv_cfg.name = "GhostConv"
        return self

    @preset
    def to_ghost_depthwise_separable(self):
        """
        Apply a ghost depthwise separable convolution (see `im2sim.layers.GhostConv`) preset to all encoder and decoder blocks in the UNet configuration.
        """
        for e, d in zip(self.encoder_block_cfg, self.decoder_block_cfg, strict=True):
            e.conv_cfg.name = "GhostConv"
            e.conv_cfg.kwargs["separable"] = True
            d.conv_cfg.name = "GhostConv"
            d.conv_cfg.kwargs["separable"] = True
        return self

    @preset
    def add_eca(self):
        """
        Apply an Efficient Channel Attention (ECA) (see `im2sim.layers.EfficientChannelAttn`) preset to all encoder and decoder blocks in the UNet configuration.
        """
        for e, d in zip(self.encoder_block_cfg, self.decoder_block_cfg, strict=True):
            e.add_eca()
            d.add_eca()
        return self

    @preset
    def add_se(self):
        """
        Apply a Squeeze-and-Excitation (SE) (see `im2sim.layers.SqueezeExcite`) preset to all encoder and decoder blocks in the UNet configuration.
        """
        for e, d in zip(self.encoder_block_cfg, self.decoder_block_cfg, strict=True):
            e.add_se()
            d.add_se()
        return self

    @preset
    def add_skip_eca(self):
        """
        Apply an Efficient Channel Attention (ECA) (see `im2sim.layers.EfficientChannelAttn`) preset to all skips in the UNet configuration.
        """
        self.skip_connection_cfg.add_eca()
        return self

    @preset
    def add_skip_se(self):
        """
        Apply a Squeeze-and-Excitation (SE) (see `im2sim.layers.SqueezeExcite`) preset to all skips in the UNet configuration.
        """
        self.skip_connection_cfg.add_se()
        return self
