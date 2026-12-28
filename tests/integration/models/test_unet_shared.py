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
"""What the three U-Nets share: any image size, the features of every level, and default configs."""

import pytest
import torch

from im2sim.image import HalfUNet, LayerConfig, ReverseHalfUNet, UNet

MODELS = [
    (UNet, {"filters": [4, 4, 4, 4]}),
    (HalfUNet, {"n_levels": 4, "hidden_channels": 4}),
    (ReverseHalfUNet, {"n_levels": 4, "hidden_channels": 4}),
]
ANISOTROPIC = [LayerConfig("MaxPool", {"kernel_size": k}) for k in ((1, 2), 2, 2)]


@pytest.mark.parametrize("size", [(32, 32), (30, 33), (36, 5), (1, 17)])
@pytest.mark.parametrize("model, kwargs", MODELS)
def test_output_has_the_size_of_the_image(model, kwargs, size):
    assert model(1, 2, 2, model.Config(**kwargs))(torch.rand(1, 1, *size)).shape == (1, 2, *size)


@pytest.mark.parametrize("model, kwargs", MODELS)
def test_padding_repeats_the_border_and_keeps_even_sizes(model, kwargs):
    net = model(1, 1, 2, model.Config(**kwargs)).eval()
    x = torch.rand(1, 1, 30, 32)
    padded = torch.cat([x, x[:, :, -1:], x[:, :, -1:]], dim=2)
    assert net.padded_shape((30, 32)) == (32, 32)
    assert torch.equal(net(x), net(padded)[:, :, :30])


def test_padding_follows_the_pooling_of_each_axis():
    net = UNet(1, 1, 2, UNet.Config(filters=[4] * 4, pool_cfg=ANISOTROPIC))
    assert net.padded_shape((30, 30)) == (32, 32)
    assert net.padded_shape((28, 24)) == (28, 24)


def test_pooling_that_loses_voxels_still_gives_the_right_size():
    pool = LayerConfig("MaxPool", {"kernel_size": 3, "stride": 2})
    net = UNet(1, 1, 2, UNet.Config(filters=[4] * 3, pool_cfg=pool))
    assert net(torch.rand(1, 1, 32, 32)).shape == (1, 1, 32, 32)


@pytest.mark.parametrize("model, kwargs", MODELS)
def test_temporal_models_accept_any_size(model, kwargs):
    net = model(1, 1, 2, model.Config(**kwargs, enable_temporal=True))
    assert net.padded_shape((5, 30, 32)) == (5, 32, 32)
    assert net(torch.rand(1, 1, 5, 30, 32)).shape == (1, 1, 5, 30, 32)


@pytest.mark.parametrize("model, kwargs", [MODELS[0], MODELS[2]])
def test_deep_supervision_is_cropped_too(model, kwargs):
    net = model(1, 1, 2, model.Config(**kwargs), supervision_levels=[0, 1, 3])
    assert [o.shape for o in net(torch.rand(1, 1, 30, 30))] == [(1, 1, 30, 30)] * 3
    with pytest.raises(ValueError, match="not both"):
        model(1, None, 2, supervision_levels=[1], return_levels=True)


@pytest.mark.parametrize("model, kwargs", MODELS)
def test_return_levels(model, kwargs):
    if model is UNet:
        kwargs = {"filters": [4, 5, 6, 7]}
    net = model(1, None, 2, model.Config(**kwargs), return_levels=True)
    levels = net(torch.rand(1, 1, 30, 32))
    assert [f.shape[2:] for f in levels] == [(32, 32), (16, 16), (8, 8), (4, 4)]
    assert [f.shape[1] for f in levels] == net.level_channels
    sum(f.sum() for f in levels).backward()
    assert all(p.grad is not None for p in net.parameters())

    both = model(1, 3, 2, model.Config(**kwargs), return_levels=True)
    output, levels = both(torch.rand(1, 1, 30, 32))
    assert output.shape == (1, 3, 30, 32)
    assert [f.shape[1] for f in levels] == both.level_channels
    with pytest.raises(ValueError, match="return_levels must be"):
        model(1, 1, 2, return_levels="decoders")
    with pytest.raises(ValueError, match="out_channels is needed"):
        model(1, None, 2)


@pytest.mark.parametrize("model", [UNet, HalfUNet, ReverseHalfUNet])
def test_config_is_optional_but_must_be_the_right_one(model):
    assert model(1, 1, 2)(torch.rand(1, 1, 16, 16)).shape == (1, 1, 16, 16)
    other = HalfUNet if model is UNet else UNet
    with pytest.raises(TypeError, match=rf"needs a {model.__name__}Config"):
        model(1, 1, 2, other.Config())
