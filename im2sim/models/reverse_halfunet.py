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
from im2sim.configs.reverse_halfunet import ReverseHalfUNetConfig
from im2sim.layers.image_blocks import ImageConvBlock
from im2sim.models.unet_base import UNetBase, resolve_config
from im2sim.utils.layer_util import (
    apply_residual_connection,
    call_with_supported_kwargs,
    check_combine_type,
    get_image_layer,
    resize_nearest,
)


class ReverseHalfUNet(UNetBase):
    """
    A flexible implementation of a 'Reverse HalfUNet', which is inspired by a HalfUNet[1] architecture but
    where the HalfUNet does away with the decoders of a conventional UNet[2], this model instead removes the encoders.
    Can be used for image segmentation and reconstruction tasks where blurring caused by additive fusion as in a HalfUNet is undesirable and/or deep supervision is required.

    Args:
        in_channels (int):
            Number of input channels.

        out_channels (int):
            Number of output channels. Can be `None` with `return_levels`, for no output.

        rank (int):
            Spatial rank (1D, 2D, 3D). If `cfg.enable_temporal` is True, only ranks `2` and `3` are supported
            and inputs have shape `(N, C, T, *spatial)`.

        cfg (ReverseHalfUNetConfig):
            Configuration object for the ReverseHalfUNet, also available as `ReverseHalfUNet.Config`. Default is `ReverseHalfUNet.Config()`.

        supervision_levels (int | list[int]):
            Levels at which to apply deep supervision. `0` corresponds to the highest resolution output, `1` to the next lower resolution, and so on.
            All outputs are resized to the size of the image, so they can be compared with the same target.
            Default is `0` (no deep supervision).

        return_levels (bool | str):
            Return the decoder features of every level, as a list with the finest level first. `True` and `"decoder"` mean the same.
            They keep their own resolution. Their channels are in `level_channels`. With `out_channels=None` only the levels are
            returned, otherwise `(output, levels)`. Default is `False`.

    The image can have any size: it is padded inside the model if needed, and the output is cropped back.

    Examples:

        To create a ReverseHalfUNet model with a specific configuration, you can first create a ReverseHalfUNetConfig object and then pass it to the ReverseHalfUNet constructor.
        For example, to create a ReverseHalfUNet with 3 levels of depth, ReLU activation, and softmax output activation:

        .. code-block:: python

            cfg = ReverseHalfUNetConfig(
                hidden_channels=32,
                n_levels=3,
                decoder_block_cfg=ImageConvBlockConfig(depth=3, activation="ReLU"),
                out_block_cfg=ImageConvBlockConfig(depth=1, activation=None, out_activation="softmax")
            )

        Since the configs are rankless, you could use the same config for a 1D, 2D, or 3D convolutional block by changing the rank parameter when creating the ReverseHalfUNet instance.

        .. code-block:: python

            model1D = ReverseHalfUNet(
                rank=1,
                in_channels=32,
                out_channels=32,
                cfg=cfg,
            )
            model2D = ReverseHalfUNet(
                rank=2,
                in_channels=32,
                out_channels=32,
                cfg=cfg,
            )
            model3D = ReverseHalfUNet(
                rank=3,
                in_channels=32,
                out_channels=32,
                cfg=cfg,
            )

        The ReverseHalfUNet model can be used for both segmentation and reconstruction tasks.
        For segmentation, you can use the `single_class_segmentation_mode()` or `multiclass_segmentation_mode()` methods of the ReverseHalfUNetConfig to set the appropriate output activation function (sigmoid for single-class, softmax for multi-class).
        For reconstruction tasks, you can use the `reconstruction_mode()` method to set the output activation to None.

        .. code-block:: python

            cfg_segmentation = ReverseHalfUNetConfig().single_class_segmentation_mode()
            model_segmentation = ReverseHalfUNet(
                rank=2,
                in_channels=32,
                out_channels=1,
                cfg=cfg_segmentation,
            )

        .. code-block:: python

            cfg_reconstruction = ReverseHalfUNetConfig().reconstruction_mode()
            model_reconstruction = ReverseHalfUNet(
                rank=2,
                in_channels=32,
                out_channels=1,
                cfg=cfg_reconstruction,
            )

        If deep supervision is desired, you can specify the levels at which to apply it using the `supervision_levels` argument.

        .. code-block:: python

            model_deep_supervision = ReverseHalfUNet(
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

        Configs can also be saved and loaded using the methods provided in the `im2sim.image.ReverseHalfUNetConfig` class:

        .. code-block:: python

            cfg.save("my_config.json")
            loaded_cfg = ReverseHalfUNetConfig.load("my_config.json")
            model = ReverseHalfUNet(
                rank=2,
                in_channels=32,
                out_channels=32,
                cfg=loaded_cfg,
            )

    References:
        .. [1] H. Lu, Y. She, J. Tie, and S. Xu, Half-UNet: A Simplified U-Net Architecture for Medical Image Segmentation,
            Front. Neuroinformatics, vol. 16, Jun. 2022, doi: 10.3389/fninf.2022.911679.

        .. [2] O. Ronneberger, P. Fischer, and T. Brox, U-Net: Convolutional Networks for Biomedical Image Segmentation,
            May 18, 2015, arXiv: arXiv:1505.04597. doi: 10.48550/arXiv.1505.04597.

    """

    Config = ReverseHalfUNetConfig
    BlockConfig = ImageConvBlockConfig
    LayerConfig = LayerConfig

    def __init__(
        self,
        in_channels: int,
        out_channels: int | None,
        rank: int,
        cfg: ReverseHalfUNetConfig | None = None,
        supervision_levels: int | list[int] = 0,
        return_levels: bool | str = False,
    ):
        super().__init__()
        cfg = resolve_config(type(self), cfg)
        fusion_type = check_combine_type("fusion_type", cfg.fusion_type)

        self._set_outputs(
            in_channels, out_channels, rank, [cfg.hidden_channels] * cfg.n_levels, return_levels
        )

        self.hidden_channels = cfg.hidden_channels
        self.n_levels = cfg.n_levels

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

        # ---- pooling ----
        for i in range(self.n_levels - 1):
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

        # ---- deep supervision ----
        if isinstance(supervision_levels, int):
            supervision_levels = [supervision_levels]
        if return_levels and list(supervision_levels) != [0]:
            raise ValueError("Use either supervision_levels or return_levels, not both.")
        invalid = [i for i in supervision_levels if not 0 <= i < self.n_levels]
        if invalid or not supervision_levels:
            raise ValueError(
                f"supervision_levels must be between 0 and {self.n_levels - 1}, got {list(supervision_levels)}."
            )

        # Without output layers there is nothing to supervise
        supervision_levels = [] if out_channels is None else supervision_levels
        self.supervision_levels = supervision_levels

        self.fusion_type = fusion_type

        # ---- decoder ----
        self.decoders = torch.nn.ModuleList()
        self.out_blocks = torch.nn.ModuleList()

        for i in reversed(range(self.n_levels)):
            # in channels is hidden_channels if fusion_type is 'add' or if we are at the last level, otherwise it is hidden_channels * 2 (for concatenation)
            in_ch = (
                self.hidden_channels
                if fusion_type != "concat" or i == (self.n_levels - 1)
                else self.hidden_channels * 2
            )

            # upsample layer needs to know the number of channels in the input and output, as some upsampling layers (e.g., transposed conv) require them
            if i > 0:
                up = call_with_supported_kwargs(
                    get_image_layer(upsample_cfg[i - 1].name, rank, temporal=cfg.enable_temporal),
                    {
                        "in_channels": self.hidden_channels,
                        "out_channels": self.hidden_channels,
                        **upsample_cfg[i - 1].kwargs,
                    },
                )
                self.ups.append(up)

            block = torch.nn.Sequential(
                *[
                    ImageConvBlock(
                        in_channels=in_ch if j == 0 else self.hidden_channels,
                        out_channels=self.hidden_channels,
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
                        in_channels=self.hidden_channels,
                        out_channels=out_channels,
                        rank=rank,
                        cfg=cfg.out_block_cfg,
                        temporal=cfg.enable_temporal,
                    )
                )

    def _forward_padded(self, x):
        x = self.stem(x)
        decoder_inputs = [x]

        # ---- pooling ----
        for pool in self.pools:
            x = pool(x)
            decoder_inputs.append(x)

        # ---- decoder ----
        decoder_outputs = []
        ctr = 0
        x = self.decoders[0](x)
        levels = [x]

        for i, (up, inp, dec) in enumerate(
            zip(self.ups, reversed(decoder_inputs[:-1]), self.decoders[1:], strict=True)
        ):
            if (self.n_levels - i - 1) in self.supervision_levels:
                decoder_outputs.append(self.out_blocks[ctr](x))
                ctr += 1

            x = up(x)

            # dynamic shape alignment
            if x.shape[2:] != inp.shape[2:]:
                inp = resize_nearest(inp, x.shape[2:])

            x = apply_residual_connection(x, inp, connection_type=self.fusion_type)
            x = dec(x)
            levels.append(x)

        if 0 in self.supervision_levels:
            decoder_outputs.append(self.out_blocks[ctr](x))

        if self.return_levels:
            return (decoder_outputs[0] if decoder_outputs else None), levels[::-1]

        # get deep supervision outputs and upsample if required
        out_shape = decoder_outputs[-1].shape[2:]
        for i in range(len(decoder_outputs)):
            if decoder_outputs[i].shape[2:] != out_shape:
                decoder_outputs[i] = resize_nearest(decoder_outputs[i], out_shape)

        if len(decoder_outputs) > 1:
            return decoder_outputs

        # if only one output, return it directly
        return decoder_outputs[-1]
