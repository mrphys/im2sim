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
from im2sim.configs.halfunet import HalfUNetConfig
from im2sim.configs.image_blocks import ImageConvBlockConfig
from im2sim.layers.image_blocks import ImageConvBlock
from im2sim.models.unet_base import UNetBase, resolve_config
from im2sim.utils.layer_util import (
    apply_residual_connection,
    call_with_supported_kwargs,
    check_combine_type,
    get_image_layer,
    resize_nearest,
)


class HalfUNet(UNetBase):
    """
    A flexible HalfUNet [1] implementation for image segmentation and reconstruction tasks.

    It has no decoder levels, so it has no deep supervision. Use `UNet` or `ReverseHalfUNet` for that.

    Args:
        in_channels (int):
            Number of input channels.

        out_channels (int):
            Number of output channels. Can be `None` with `return_levels`, for no output.

        rank (int):
            Spatial rank (1D, 2D, 3D). If `cfg.enable_temporal` is True, only ranks `2` and `3` are supported
            and inputs have shape `(N, C, T, *spatial)`.

        cfg (HalfUNetConfig):
            Configuration object for the HalfUNet, also available as `HalfUNet.Config`. Default is `HalfUNet.Config()`.

        return_levels (bool | str):
            Return the encoder features of every level, as a list with the finest level first. `True` and `"encoder"` mean the same.
            They keep their own resolution. Their channels are in `level_channels`. With `out_channels=None` only the levels are
            returned, otherwise `(output, levels)`. Default is `False`.

    The image can have any size: it is padded inside the model if needed, and the output is cropped back.

    Examples:

        To create a HalfUNet model with a specific configuration, you can first create a HalfUNetConfig object and then pass it to the HalfUNet constructor.
        For example, to create a HalfUNet with 3 levels of depth, ReLU activation, and softmax output activation:

        .. code-block:: python

            cfg = HalfUNetConfig(
                hidden_channels=32,
                n_levels=3,
                encoder_block_cfg=ImageConvBlockConfig(depth=3, activation="ReLU"),
                out_block_cfg=ImageConvBlockConfig(depth=1, activation=None, out_activation="softmax")
            )

        Since the configs are rankless, you could use the same config for a 1D, 2D, or 3D convolutional block by changing the rank parameter when creating the HalfUNet instance.

        .. code-block:: python

            model1D = HalfUNet(
                rank=1,
                in_channels=32,
                out_channels=32,
                cfg=cfg,
            )
            model2D = HalfUNet(
                rank=2,
                in_channels=32,
                out_channels=32,
                cfg=cfg,
            )
            model3D = HalfUNet(
                rank=3,
                in_channels=32,
                out_channels=32,
                cfg=cfg,
            )

        The HalfUNet model can be used for both segmentation and reconstruction tasks.
        For segmentation, you can use the `single_class_segmentation_mode()` or `multiclass_segmentation_mode()` methods of the HalfUNetConfig to set the appropriate output activation function (sigmoid for single-class, softmax for multi-class).
        For reconstruction tasks, you can use the `reconstruction_mode()` method to set the output activation to None.

        .. code-block:: python

            cfg_segmentation = HalfUNetConfig().single_class_segmentation_mode()
            model_segmentation = HalfUNet(
                rank=2,
                in_channels=32,
                out_channels=1,
                cfg=cfg_segmentation,
            )

        .. code-block:: python

            cfg_reconstruction = HalfUNetConfig().reconstruction_mode()
            model_reconstruction = HalfUNet(
                rank=2,
                in_channels=32,
                out_channels=1,
                cfg=cfg_reconstruction,
            )


        Models can be saved and loaded using the standard PyTorch methods:

        .. code-block:: python

            torch.save(model2D.state_dict(), "model.pth")
            model2D.load_state_dict(torch.load("model.pth"))

        Configs can also be saved and loaded using the methods provided in the `im2sim.image.HalfUNetConfig` class:

        .. code-block:: python

            cfg.save("my_config.json")
            loaded_cfg = HalfUNetConfig.load("my_config.json")
            model = HalfUNet(
                rank=2,
                in_channels=32,
                out_channels=32,
                cfg=loaded_cfg,
            )


    References:
        .. [1] H. Lu, Y. She, J. Tie, and S. Xu, Half-UNet: A Simplified U-Net Architecture for Medical Image Segmentation,
            Front. Neuroinformatics, vol. 16, Jun. 2022, doi: 10.3389/fninf.2022.911679.


    """

    Config = HalfUNetConfig
    BlockConfig = ImageConvBlockConfig
    LayerConfig = LayerConfig
    level_sources = ("encoder",)

    def __init__(
        self,
        in_channels: int,
        out_channels: int | None,
        rank: int,
        cfg: HalfUNetConfig | None = None,
        return_levels: bool | str = False,
    ):
        super().__init__()
        cfg = resolve_config(type(self), cfg)
        fusion_type = check_combine_type("fusion_type", cfg.fusion_type)

        self._set_outputs(
            in_channels, out_channels, rank, [cfg.hidden_channels] * cfg.n_levels, return_levels
        )
        self.n_levels = cfg.n_levels
        self.hidden_channels = cfg.hidden_channels

        # ---- pooling / upsampling ----
        pool_cfg = cfg.pool_cfg
        upsample_cfg = cfg.upsample_cfg

        self.pools = torch.nn.ModuleList()
        self.ups = torch.nn.ModuleList()

        # ---- stem ----

        self.stem = ImageConvBlock(
            in_channels=in_channels,
            out_channels=self.hidden_channels,
            rank=rank,
            cfg=cfg.stem_block_cfg,
            temporal=cfg.enable_temporal,
        )

        # ---- encoder ----
        self.encoders = torch.nn.ModuleList()
        for i in range(self.n_levels):
            block = torch.nn.Sequential(
                *[
                    ImageConvBlock(
                        in_channels=self.hidden_channels,
                        out_channels=self.hidden_channels,
                        rank=rank,
                        cfg=cfg.encoder_block_cfg[i],
                        temporal=cfg.enable_temporal,
                    )
                    for _ in range(cfg.encoder_blocks_per_level)
                ]
            )

            self.encoders.append(block)

            if i < self.n_levels - 1:
                # we need to pass in the in_channels and out_channels to the pooling layer, as some pooling layers (e.g., strided conv) require them
                pool = call_with_supported_kwargs(
                    get_image_layer(pool_cfg[i].name, rank, temporal=cfg.enable_temporal),
                    {
                        "in_channels": self.hidden_channels,
                        "out_channels": self.hidden_channels,
                        **pool_cfg[i].kwargs,
                    },
                )
                self.pools.append(pool)

        self.fusion_type = fusion_type
        if out_channels is None:
            return

        # ---- upsampling ----
        for i in reversed(range(self.n_levels - 1)):
            channels = (
                self.hidden_channels
                if fusion_type != "concat"
                else self.hidden_channels * (self.n_levels - i - 1)
            )
            up = call_with_supported_kwargs(
                get_image_layer(upsample_cfg[i].name, rank, temporal=cfg.enable_temporal),
                {"in_channels": channels, "out_channels": channels, **upsample_cfg[i].kwargs},
            )
            self.ups.append(up)

        # ---- out_conv ----
        self.out_block = ImageConvBlock(
            in_channels=self.hidden_channels
            if fusion_type != "concat"
            else self.hidden_channels * self.n_levels,
            out_channels=out_channels,
            rank=rank,
            cfg=cfg.out_block_cfg,
            temporal=cfg.enable_temporal,
        )

    def _forward_padded(self, x):
        x = self.stem(x)
        enc_outputs = []
        # ---- encoder ----
        for i, enc in enumerate(self.encoders):
            x = enc(x)
            enc_outputs.append(x)
            if i < len(self.pools):
                x = self.pools[i](x)

        if self.out_channels is None:
            return None, enc_outputs

        # ---- fusion ----
        for up, enc in zip(self.ups, reversed(enc_outputs[:-1]), strict=True):
            x = up(x)

            # dynamic shape alignment
            if x.shape[2:] != enc.shape[2:]:
                enc = resize_nearest(enc, x.shape[2:])

            x = apply_residual_connection(x, enc, connection_type=self.fusion_type)

        output = self.out_block(x)
        if self.return_levels:
            return output, enc_outputs
        return output
