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
from im2sim.configs.image_blocks import ImageConvBlockConfig
from im2sim.configs.unet import UNetConfig
from im2sim.layers.image_blocks import ImageConvBlock
from im2sim.models.unet_base import UNetBase, resolve_config
from im2sim.utils.layer_util import (
    apply_residual_connection,
    call_with_supported_kwargs,
    check_combine_type,
    get_image_layer,
    resize_nearest,
)


class UNet(UNetBase):
    """
    A flexible U-Net [1] implementation for image segmentation and reconstruction tasks.

    Args:
        in_channels (int):
            Number of input channels.

        out_channels (int):
            Number of output channels. Can be `None` with `return_levels`, for no output.

        rank (int):
            Spatial rank (1D, 2D, 3D). If `cfg.enable_temporal` is True, only ranks `2` and `3` are supported
            and inputs have shape `(N, C, T, *spatial)`.

        cfg (UNetConfig):
            Configuration object for the U-Net, also available as `UNet.Config`. Default is `UNet.Config()`.

        supervision_levels (int | list[int]):
            Levels at which to apply deep supervision. `0` corresponds to the highest resolution output, `1` to the next lower resolution, and so on.
            All outputs are resized to the size of the image, so they can be compared with the same target.
            Default is `0` (no deep supervision).

        return_levels (bool | str):
            Return the features of every level, as a list with the finest level first. `"decoder"` or `True` gives the decoder
            features and the bottleneck, `"encoder"` the encoder features. They keep their own resolution. Their channels are in
            `level_channels`. With `out_channels=None` only the levels are returned, otherwise `(output, levels)`. Default is `False`.

    The image can have any size: it is padded inside the model if needed, and the output is cropped back.

    Examples:

        To create a UNet model with a specific configuration, you can first create a UNetConfig object and then pass it to the UNet constructor.
        For example, to create a UNet with 3 levels of depth, ReLU activation, and softmax output activation:

        .. code-block:: python

            cfg = UNetConfig(filters=[32, 64, 128],
                encoder_block_cfg=ImageConvBlockConfig(depth=3, activation="ReLU"),
                decoder_block_cfg=ImageConvBlockConfig(depth=3, activation="ReLU"),
                out_block_cfg=ImageConvBlockConfig(depth=1, activation=None, out_activation="softmax"))

        Since the configs are rankless, you could use the same config for a 1D, 2D, or 3D convolutional block by changing the rank parameter when creating the UNet instance.

        .. code-block:: python

            model1D = UNet(
                rank=1,
                in_channels=32,
                out_channels=32,
                cfg=cfg,
            )
            model2D = UNet(
                rank=2,
                in_channels=32,
                out_channels=32,
                cfg=cfg,
            )
            model3D = UNet(
                rank=3,
                in_channels=32,
                out_channels=32,
                cfg=cfg,
            )

        The UNet model can be used for both segmentation and reconstruction tasks.
        For segmentation, you can use the `single_class_segmentation_mode()` or `multiclass_segmentation_mode()` methods of the UNetConfig to set the appropriate output activation function (sigmoid for single-class, softmax for multi-class).
        For reconstruction tasks, you can use the `reconstruction_mode()` method to set the output activation to None.

        .. code-block:: python

            cfg_segmentation = UNetConfig(filters=[32, 64, 128]).single_class_segmentation_mode()
            model_segmentation = UNet(
                rank=2,
                in_channels=32,
                out_channels=1,
                cfg=cfg_segmentation,
            )

        .. code-block:: python

            cfg_reconstruction = UNetConfig(filters=[32, 64, 128]).reconstruction_mode()
            model_reconstruction = UNet(
                rank=2,
                in_channels=32,
                out_channels=1,
                cfg=cfg_reconstruction,
            )

        If deep supervision is desired, you can specify the levels at which to apply it using the `supervision_levels` argument.

        .. code-block:: python

            model_deep_supervision = UNet(
                rank=2,
                in_channels=32,
                out_channels=32,
                cfg=cfg,
                supervision_levels=[0, 1],  # Apply deep supervision at top 2 levels
            )

        Models can be saved and loaded using the standard PyTorch methods:

        .. code-block:: python

            torch.save(model2D.state_dict(), "model.pth")
            model2D.load_state_dict(torch.load("model.pth"))

        Configs can also be saved and loaded using the methods provided in the `im2sim.image.UNetConfig` class:

        .. code-block:: python

            cfg.save("my_config.json")
            loaded_cfg = UNetConfig.load("my_config.json")
            model = UNet(
                rank=2,
                in_channels=32,
                out_channels=32,
                cfg=loaded_cfg,
            )


    References:
        .. [1] O. Ronneberger, P. Fischer, and T. Brox, U-Net: Convolutional Networks for Biomedical Image Segmentation,
            May 18, 2015, arXiv: arXiv:1505.04597. doi: 10.48550/arXiv.1505.04597.


    """

    Config = UNetConfig
    BlockConfig = ImageConvBlockConfig
    LayerConfig = LayerConfig
    level_sources = ("decoder", "encoder")

    def __init__(
        self,
        in_channels: int,
        out_channels: int | None,
        rank: int,
        cfg: UNetConfig | None = None,
        supervision_levels: int | list[int] = 0,
        return_levels: bool | str = False,
    ):
        super().__init__()
        cfg = resolve_config(type(self), cfg)
        fusion_type = check_combine_type("fusion_type", cfg.fusion_type)

        self._set_outputs(in_channels, out_channels, rank, cfg.filters, return_levels)

        filters = cfg.filters
        self.L = len(filters)
        self.fusion_type = fusion_type
        # Only the encoder is needed for its levels
        self.has_decoder = out_channels is not None or self.return_levels == "decoder"

        # ---- pooling / upsampling ----
        pool_cfg = cfg.pool_cfg
        upsample_cfg = cfg.upsample_cfg

        self.pools = torch.nn.ModuleList()
        self.ups = torch.nn.ModuleList()

        # ---- encoder ----
        self.encoders = torch.nn.ModuleList()
        self.skip_blocks = torch.nn.ModuleList()
        in_ch = in_channels
        for i in range(self.L):
            out_ch = filters[i]

            block = torch.nn.Sequential(
                *[
                    ImageConvBlock(
                        in_channels=in_ch if j == 0 else out_ch,
                        out_channels=out_ch,
                        rank=rank,
                        cfg=cfg.encoder_block_cfg[i],
                        temporal=cfg.enable_temporal,
                    )
                    for j in range(cfg.encoder_blocks_per_level)
                ]
            )

            self.encoders.append(block)

            if i < self.L - 1 and self.has_decoder:
                skip = ImageConvBlock(
                    in_channels=out_ch,
                    out_channels=out_ch,
                    rank=rank,
                    cfg=cfg.skip_connection_cfg,
                    temporal=cfg.enable_temporal,
                )
                self.skip_blocks.append(skip)

            if i < self.L - 1:
                # we need to pass in the in_channels and out_channels to the pooling layer, as some pooling layers (e.g., strided conv) require them
                pool = call_with_supported_kwargs(
                    get_image_layer(pool_cfg[i].name, rank, temporal=cfg.enable_temporal),
                    {"in_channels": out_ch, "out_channels": out_ch, **pool_cfg[i].kwargs},
                )
                self.pools.append(pool)

            in_ch = out_ch

        if isinstance(supervision_levels, int):
            supervision_levels = [supervision_levels]
        if return_levels and list(supervision_levels) != [0]:
            raise ValueError("Use either supervision_levels or return_levels, not both.")
        invalid = [i for i in supervision_levels if not 0 <= i < self.L]
        if invalid or not supervision_levels:
            raise ValueError(
                f"supervision_levels must be between 0 and {self.L - 1}, got {list(supervision_levels)}."
            )

        # Without output layers there is nothing to supervise
        supervision_levels = [] if out_channels is None else supervision_levels
        self.supervision_levels = supervision_levels

        # ---- decoder ----
        self.decoders = torch.nn.ModuleList()
        self.out_blocks = torch.nn.ModuleList()

        if not self.has_decoder:
            return

        # The lowest level has no decoder, so its output comes from the last encoder
        if self.L - 1 in supervision_levels:
            self.out_blocks.append(
                ImageConvBlock(
                    in_channels=filters[-1],
                    out_channels=out_channels,
                    rank=rank,
                    cfg=cfg.out_block_cfg,
                    temporal=cfg.enable_temporal,
                )
            )

        for i in reversed(range(self.L - 1)):
            in_ch = filters[i]

            # upsample layer needs to know the number of channels in the input and output, as some upsampling layers (e.g., transposed conv) require them
            up = call_with_supported_kwargs(
                get_image_layer(upsample_cfg[i].name, rank, temporal=cfg.enable_temporal),
                {
                    "in_channels": filters[i + 1],
                    "out_channels": filters[i + 1],
                    **upsample_cfg[i].kwargs,
                },
            )

            self.ups.append(up)

            if fusion_type == "concat":
                in_ch += filters[i + 1]

            out_ch = filters[i]

            block = torch.nn.Sequential(
                *[
                    ImageConvBlock(
                        in_channels=in_ch if j == 0 else out_ch,
                        out_channels=out_ch,
                        rank=rank,
                        cfg=cfg.decoder_block_cfg[i],
                        temporal=cfg.enable_temporal,
                    )
                    for j in range(cfg.decoder_blocks_per_level)
                ]
            )

            self.decoders.append(block)

            # We only add output blocks for the levels specified in supervision_levels
            if i in supervision_levels:
                self.out_blocks.append(
                    ImageConvBlock(
                        in_channels=out_ch,
                        out_channels=out_channels,
                        rank=rank,
                        cfg=cfg.out_block_cfg,
                        temporal=cfg.enable_temporal,
                    )
                )

    def _forward_padded(self, x):
        skips = []
        encoder_levels = []

        # ---- encoder ----
        for i, enc in enumerate(self.encoders):
            x = enc(x)
            encoder_levels.append(x)
            if i < len(self.pools):
                if self.has_decoder:
                    skips.append(self.skip_blocks[i](x))
                x = self.pools[i](x)

        if not self.has_decoder:
            return None, encoder_levels

        # ---- decoder ----
        decoder_outputs = []
        ctr = 0
        levels = [x]
        if self.L - 1 in self.supervision_levels:
            decoder_outputs.append(self.out_blocks[ctr](x))
            ctr += 1

        for i, (up, dec) in enumerate(zip(self.ups, self.decoders, strict=True)):
            x = up(x)
            skip = skips[-(i + 1)]

            # dynamic shape alignment
            if x.shape[2:] != skip.shape[2:]:
                skip = resize_nearest(skip, x.shape[2:])

            x = apply_residual_connection(x, skip, connection_type=self.fusion_type)
            x = dec(x)
            levels.append(x)

            if (self.L - i - 2) in self.supervision_levels:
                decoder_outputs.append(self.out_blocks[ctr](x))
                ctr += 1

        if self.return_levels:
            levels = encoder_levels if self.return_levels == "encoder" else levels[::-1]
            return (decoder_outputs[0] if decoder_outputs else None), levels

        # get deep supervision outputs and upsample if required
        out_shape = decoder_outputs[-1].shape[2:]
        for i in range(len(decoder_outputs)):
            if decoder_outputs[i].shape[2:] != out_shape:
                decoder_outputs[i] = resize_nearest(decoder_outputs[i], out_shape)

        if len(decoder_outputs) > 1:
            return decoder_outputs

        # if only one output, return it directly
        return decoder_outputs[-1]
