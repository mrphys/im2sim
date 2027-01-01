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

from copy import deepcopy
from dataclasses import fields

from im2sim.configs.core import Config
from im2sim.configs.image_blocks import ImageConvBlockConfig


class UNetConfigBase(Config):
    """
    Shared behaviour of the U-Net configs: filling in the parts that are not given, and keeping them
    up to date in `mod()`.
    """

    def _levels(self) -> int:
        """Number of resolution levels."""
        return self.n_levels

    def _default_block(self, name: str) -> ImageConvBlockConfig:
        """The block used for `name` when it is not given, made from `block_cfg`."""
        block = deepcopy(self.block_cfg)
        if name == "stem_block_cfg":
            return block.to_single_block()
        if name == "skip_connection_cfg":
            return block.nullify()
        if name == "out_block_cfg":
            block.to_single_conv()
            block.conv_cfg.kwargs.update({"kernel_size": 1, "stride": 1, "padding": 0})
            block.out_activation = None
        return block

    def _field_names(self, *names: str) -> list[str]:
        own = {f.name for f in fields(self)}
        return [name for name in names if name in own]

    def __post_init__(self):
        levels = self._levels()

        for name in self._field_names("stem_block_cfg", "skip_connection_cfg"):
            value = getattr(self, name)
            setattr(self, name, self._default_block(name) if value is None else deepcopy(value))

        for name in self._field_names("encoder_block_cfg", "decoder_block_cfg"):
            self._expand(name, levels, "number of levels")
        for name in ("pool_cfg", "upsample_cfg"):
            self._expand(name, levels - 1, "levels - 1")
        for name in self._reversed_fields:
            setattr(self, name, list(reversed(getattr(self, name))))

        out_block = self.out_block_cfg
        out_block = (
            self._default_block("out_block_cfg") if out_block is None else deepcopy(out_block)
        )
        if self.out_activation is not None:
            if out_block.out_activation not in (None, self.out_activation):
                raise ValueError(
                    f"out_activation='{self.out_activation}' does not match "
                    f"out_block_cfg.out_activation='{out_block.out_activation}'. Set only one of them."
                )
            out_block.out_activation = self.out_activation
        self.out_block_cfg = out_block
        self.out_activation = out_block.out_activation
        self._ready = True

    def _expand(self, name: str, length: int, description: str):
        """Store one independent config per level."""
        value = getattr(self, name)
        value = self.block_cfg if value is None else value
        if not isinstance(value, (list, tuple)):
            value = [value] * length
        elif len(value) != length:
            raise ValueError(
                f"Length of {name} ({len(value)}) must be equal to {description} ({length})"
            )
        setattr(self, name, [deepcopy(v) for v in value])

    def __setattr__(self, name, value):
        if getattr(self, "_ready", False):
            if name == "block_cfg":
                raise AttributeError(
                    "block_cfg is only a template for the other blocks, so setting it now has no "
                    "effect. Use cfg.mod(block_cfg=...), which updates them."
                )
            if name == "out_activation":
                self.out_block_cfg.out_activation = value
        super().__setattr__(name, value)

    def _input_value(self, name):
        if name == "out_activation":  # the output block is what the model uses
            return self.out_block_cfg.out_activation
        return super()._input_value(name)

    def mod(self, **kwargs):
        """
        Create a modified copy of the config with updated fields.

        Parts that were filled in from other fields follow the change: a new `block_cfg` reaches every
        block that was made from it, and a new number of levels extends the settings that are the same
        at every level. The copy is independent of the original.

        Args:
            **kwargs: Field names and their new values.

        Returns:
            Config: A new config instance with updated fields.
        """
        values = self.as_kwargs()

        for name in self._field_names("stem_block_cfg", "skip_connection_cfg"):
            if values[name] == self._default_block(name):
                values[name] = None

        customised = []
        for name in self._field_names("encoder_block_cfg", "decoder_block_cfg"):
            if all(block == self.block_cfg for block in values[name]):
                values[name] = None
            else:
                customised.append(name)
                values[name] = self._collapse(values[name])
        for name in ("pool_cfg", "upsample_cfg"):
            values[name] = self._collapse(values[name])
            if not values[name]:  # a single level has none: use the defaults
                del values[name]

        customised = [name for name in customised if name not in kwargs]
        if "block_cfg" in kwargs and customised:
            raise ValueError(
                f"block_cfg would not reach {' and '.join(customised)}, which has its own settings, "
                "e.g. from a preset. Change block_cfg before you apply presets, or also pass "
                f"{' and '.join(customised)}."
            )

        out_block = deepcopy(self.out_block_cfg)
        out_block.out_activation = None
        if out_block == self._default_block("out_block_cfg"):
            values["out_block_cfg"] = None
        elif "out_activation" in kwargs:
            values["out_block_cfg"] = out_block
        new_out_block = kwargs.get("out_block_cfg")
        if new_out_block is not None and new_out_block.out_activation is not None:
            values["out_activation"] = None

        return self.__class__(**deepcopy({**values, **kwargs}))

    @staticmethod
    def _collapse(value: list):
        """One config if all levels are the same, so that it fits any number of levels."""
        return value[0] if value and all(v == value[0] for v in value) else value
