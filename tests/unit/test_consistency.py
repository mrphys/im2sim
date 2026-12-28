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
"""The conventions that image, graph and hybrid code share. New classes must follow them too."""

import inspect

import pytest
import torch
from torch_geometric.data import Batch, Data

import im2sim
from im2sim import configs, layers, losses, models
from im2sim import transforms as T
from im2sim.configs import (
    GraphConvBlockConfig,
    HalfUNetConfig,
    ImageConvBlockConfig,
    LayerConfig,
    ReverseHalfUNetConfig,
    SimpleGraphDecoderConfig,
    StructVNConfig,
    UNetConfig,
)
from im2sim.configs.core import Config
from im2sim.data import Pipeline
from im2sim.layers import FeatureRasterizer, MaskRasterizer, TrilinearProjection
from im2sim.models import HalfUNet, Im2SimBase, ReverseHalfUNet, SimpleGraphDecoder, UNet

U_NETS = [
    (UNet, UNetConfig, {"filters": [4, 4, 4]}),
    (HalfUNet, HalfUNetConfig, {"hidden_channels": 4}),
    (ReverseHalfUNet, ReverseHalfUNetConfig, {"hidden_channels": 4}),
]
U_NET_CONFIGS = [(config, kwargs) for _, config, kwargs in U_NETS]


def public_classes(module):
    return [getattr(module, name) for name in module.__all__]


def level_blocks(cfg):
    return getattr(cfg, "encoder_block_cfg", None) or cfg.decoder_block_cfg


def make_graph(n=6, seed=0, **kwargs):
    gen = torch.Generator().manual_seed(seed)
    return Data(
        x=torch.randn(n, 4, generator=gen),
        coords=torch.rand(n, 3, generator=gen) * 7,
        edge_index=torch.randint(0, n, (2, 3 * n), generator=gen),
        **kwargs,
    )


# --- Names ---


@pytest.mark.parametrize("cls", public_classes(losses), ids=lambda c: c.__name__)
def test_losses_take_the_truth_first(cls):
    names = [p for p in inspect.signature(cls.forward).parameters if p != "self"]
    assert names in (["y_true", "y_pred"], ["true_graph", "pred_graph"])


OLD_NAMES = {
    *("pred_feature_key", "pred_feature_channels", "feature_key", "feature_channels"),
    *("id_key", "cell_key", "face_key", "structure_keys", "in_graph", "llim", "hlim", "epsilon"),
    *("vox_sizes", "voxel_sizes", "im_shape", "domain_size", "image_dim"),
}


@pytest.mark.parametrize("module", [configs, layers, losses, models, T], ids=lambda m: m.__name__)
def test_no_argument_uses_an_old_name(module):
    for obj in public_classes(module):
        functions = [obj, getattr(obj, "forward", None)]
        for function in filter(None, functions):
            assert not OLD_NAMES & set(inspect.signature(function).parameters), obj


def test_all_configs_can_be_saved_and_modified():
    assert all(issubclass(cls, Config) for cls in public_classes(configs))
    assert SimpleGraphDecoderConfig().protocol == StructVNConfig().protocol == "predict"
    assert ImageConvBlockConfig().residual_type == GraphConvBlockConfig().residual_type == "add"


def test_everything_public_is_loaded_and_documented():
    for name in im2sim.__all__:
        assert hasattr(im2sim, name)
    for module in (configs, layers, losses, models, T, im2sim.data):
        for obj in public_classes(module):
            assert obj.__doc__, obj


# --- Presets and mod() ---


def presets(cls):
    return [
        name
        for name, function in inspect.getmembers(cls, inspect.isfunction)
        if "inplace" in inspect.signature(function).parameters
    ]


CONFIGS = [
    *U_NET_CONFIGS,
    (ImageConvBlockConfig, {"depth": 2}),
    (GraphConvBlockConfig, {"depth": 2}),
]


@pytest.mark.parametrize(
    "cls, kwargs, name", [(cls, kwargs, name) for cls, kwargs in CONFIGS for name in presets(cls)]
)
def test_presets_change_in_place_unless_told_otherwise(cls, kwargs, name):
    cfg, original = cls(**kwargs), cls(**kwargs)

    changed = getattr(cfg, name)(inplace=False)
    assert cfg == original and changed is not cfg

    assert getattr(cfg, name)() is cfg
    assert cfg == changed


@pytest.mark.parametrize("cls, kwargs", CONFIGS)
def test_public_config_methods_are_presets(cls, kwargs):
    own = {
        name
        for name, function in vars(cls).items()
        if inspect.isfunction(function) and not name.startswith("_")
    }
    assert own == set(presets(cls))


@pytest.mark.parametrize("cls, kwargs", U_NET_CONFIGS)
def test_mod_updates_what_was_filled_in(cls, kwargs):
    cfg = cls(**kwargs)

    assert cfg.mod(out_activation="sigmoid").out_block_cfg.out_activation == "sigmoid"
    assert all(b.depth == 3 for b in level_blocks(cfg.mod(block_cfg=ImageConvBlockConfig(depth=3))))
    size = {"filters": [4] * 5} if "filters" in kwargs else {"n_levels": 5}
    larger = cfg.mod(**size)
    assert len(level_blocks(larger)) == 5 and len(larger.pool_cfg) == 4


@pytest.mark.parametrize("cls, kwargs", U_NET_CONFIGS)
def test_mod_keeps_presets(cls, kwargs):
    cfg = cls(**kwargs).add_se().single_class_segmentation_mode()

    size = {"filters": [4] * 5} if "filters" in kwargs else {"n_levels": 5}
    larger = cfg.mod(**size)
    assert all(b.attn_cfg.name == "SqueezeExcite" for b in level_blocks(larger))
    assert larger.out_block_cfg.out_activation == larger.out_activation == "sigmoid"
    assert cfg.mod(out_activation=None).out_block_cfg.out_activation is None

    with pytest.raises(ValueError, match="block_cfg would not reach"):
        cfg.mod(block_cfg=ImageConvBlockConfig(depth=3))


@pytest.mark.parametrize("cls, kwargs", U_NET_CONFIGS)
def test_mod_copies_are_independent(cls, kwargs):
    cfg = cls(**kwargs)
    cfg.mod(fusion_type="concat").add_se()
    assert all(b.attn_cfg.name is None for b in level_blocks(cfg))


@pytest.mark.parametrize("cls, kwargs", U_NET_CONFIGS)
def test_out_activation_always_reaches_the_output_block(cls, kwargs):
    block = ImageConvBlockConfig(activation=None)
    cfg = cls(**kwargs, out_block_cfg=block, out_activation="sigmoid")
    assert cfg.out_block_cfg.out_activation == "sigmoid"
    assert block.out_activation is None  # the config given by the user is not changed

    cfg.out_activation = "softmax"
    assert cfg.out_block_cfg.out_activation == "softmax"

    with pytest.raises(ValueError, match="does not match"):
        cls(**kwargs, out_block_cfg=block.mod(out_activation="softmax"), out_activation="sigmoid")
    with pytest.raises(AttributeError, match="mod"):
        cfg.block_cfg = block


# --- Files saved by version 0.1.0 ---


def test_struct_vn_config_from_0_1_0():
    data = {
        "__class__": "StructVNConfig",
        "pred_feature_key": "coords",
        "pred_feature_channels": [0],
    }
    cfg = StructVNConfig.from_dict(data)
    assert (cfg.pred_attr, cfg.pred_channels, cfg.coord_scale) == ("coords", [0], None)
    assert StructVNConfig.from_dict(StructVNConfig().to_dict()).coord_scale == "auto"


def test_pipeline_from_0_1_0():
    transform = {
        "op": "RangeNormOp",
        "op_args": {"args": (), "kwargs": {"a": -1, "b": 1}},
        **{"name": "norm", "keys": ["a"], "attr": None, "channels": None},
        **{"per_channel": False, "channel_dim": -1},
    }
    pipeline = Pipeline.from_config({"transforms": [transform]})
    out = pipeline({"a": torch.tensor([0.0, 10.0])})
    assert torch.allclose(out["a"], torch.tensor([-1.0, 1.0]))
    assert pipeline({"b": torch.zeros(1)})  # it skipped missing keys


def test_unknown_config_fields_are_reported():
    data = UNetConfig(filters=[4, 8]).to_dict()
    data["block_cfg"]["dept"] = 3
    with pytest.raises(ValueError, match="ImageConvBlockConfig has no fields named .'dept'."):
        UNetConfig.from_dict(data)
    data = HalfUNetConfig().to_dict()
    data["stem_block_cfg"]["dept"] = 3
    with pytest.raises(ValueError, match="dept"):
        HalfUNetConfig.from_dict(data)


# --- Error messages ---


@pytest.mark.parametrize(
    "build, match",
    [
        (
            lambda: layers.ImageConvBlock(1, 1, 2, ImageConvBlockConfig(activation="Rellu")),
            "'ReLU'",
        ),
        (lambda: layers.GraphConvBlock(1, 1, GraphConvBlockConfig(activation="Rellu")), "'ReLU'"),
        (
            lambda: layers.ImageConvBlock(
                1, 1, 2, ImageConvBlockConfig(conv_cfg=LayerConfig("Cnv"))
            ),
            "'Conv'",
        ),
        (
            lambda: layers.GraphConvBlock(
                1, 1, GraphConvBlockConfig(conv_cfg=LayerConfig("GATCnv"))
            ),
            "'GATConv'",
        ),
        (
            lambda: SimpleGraphDecoder(1, 1, SimpleGraphDecoderConfig(protocol="predct")),
            "'predict'",
        ),
        (
            lambda: layers.ImageConvBlock(1, 1, 2, ImageConvBlockConfig(residual_type="sum")),
            "average",
        ),
        (lambda: layers.GraphConvBlock(1, 1, GraphConvBlockConfig(residual_type="sum")), "average"),
        *(
            (lambda m=m, c=c, k=k: m(1, 1, 2, c(**k, fusion_type="sum")), "fusion_type")
            for m, c, k in U_NETS
        ),
    ],
)
def test_mistyped_names_raise_a_helpful_error_when_building(build, match):
    with pytest.raises(ValueError, match=match):
        build()


# --- Models and layers ---


@pytest.mark.parametrize("model, config, kwargs", U_NETS)
def test_image_models_expose_their_channels(model, config, kwargs):
    net = model(in_channels=2, out_channels=3, rank=2, cfg=config(**kwargs))
    assert (net.in_channels, net.out_channels, net.rank) == (2, 3, 2)


@pytest.mark.parametrize("fusion_type", ["add", "concat", "multiply", "average"])
@pytest.mark.parametrize("model, config, kwargs", U_NETS)
def test_every_fusion_type_works(model, config, kwargs, fusion_type):
    net = model(1, 2, 2, config(**kwargs, fusion_type=fusion_type))
    assert net(torch.rand(1, 1, 16, 16)).shape == (1, 2, 16, 16)


@pytest.mark.parametrize("model, config, kwargs", [U_NETS[0], U_NETS[2]])
def test_deep_supervision_accepts_every_level(model, config, kwargs):
    net = model(1, 1, 2, config(**kwargs), supervision_levels=[0, 1, 2])
    out = net(torch.rand(1, 1, 16, 16))
    assert [o.shape for o in out] == [(1, 1, 16, 16)] * 3
    sum(o.sum() for o in out).backward()
    assert model(1, 1, 2, config(**kwargs), supervision_levels=2)(
        torch.rand(1, 1, 16, 16)
    ).shape == (*(1, 1, 4, 4),)
    with pytest.raises(ValueError, match="between 0 and 2"):
        model(1, 1, 2, config(**kwargs), supervision_levels=3)


@pytest.mark.parametrize("model, config, kwargs", U_NETS)
def test_every_image_model_runs_from_a_rasterized_graph(model, config, kwargs):
    shape = (8, 8, 8)
    hybrid = Im2SimBase(
        image_shape=shape,
        image_encoder=model(1, 8, 3, config(**kwargs)),
        graph_decoder=SimpleGraphDecoder(
            12, 3, SimpleGraphDecoderConfig(protocol="update", pred_attr="coords"), graph_channels=4
        ),
        projections=TrilinearProjection(image_shape=shape),
        rasterizer=MaskRasterizer(),
    )
    assert hybrid(None, make_graph()).coords.shape == (6, 3)


@pytest.mark.parametrize("config", [ImageConvBlockConfig, GraphConvBlockConfig])
def test_activation_follows_every_layer(config):
    cfg = config(depth=2)
    if config is ImageConvBlockConfig:
        out = layers.ImageConvBlock(4, 32, 2, cfg)(torch.randn(2, 4, 8, 8))
    else:
        out = layers.GraphConvBlock(4, 32, cfg)(make_graph()).x
    assert out.min() == 0 and out.max() > 0


def test_voxel_size_takes_one_number_or_one_per_axis():
    graph, image = make_graph(), torch.rand(1, 1, 8, 8, 8)
    for layer in (
        lambda v: MaskRasterizer(voxel_size=v)(graph, image),
        lambda v: FeatureRasterizer(voxel_size=v)(graph, image),
        lambda v: TrilinearProjection((8, 8, 8), voxel_size=v)(image, graph),
    ):
        assert torch.equal(layer(0.5), layer((0.5, 0.5, 0.5)))
        assert not torch.equal(layer(0.5), layer((0.5, 0.5, 2.0)))
    with pytest.raises(ValueError, match="one number or 3"):
        MaskRasterizer(voxel_size=(1.0, 1.0))


def test_everything_puts_voxel_centres_in_the_same_place():
    pytest.importorskip("pyvista")
    from im2sim.mesh_ops import rasterize

    voxel, shape, size = (5, 2, 3), (8, 8, 8), (0.5, 1.0, 2.0)
    graph = Data(x=torch.ones(1, 1), coords=torch.tensor([[2.5, 2.0, 6.0]]))  # voxel * size
    image = torch.zeros(1, 1, *shape)

    assert rasterize(graph.coords, shape, size)[voxel] == 0
    assert FeatureRasterizer(voxel_size=size)(graph, image)[0, 0][voxel] == 1
    image[0, 0][voxel] = 1
    assert TrilinearProjection(shape, size)(image, graph).item() == pytest.approx(1)


# --- Losses ---


@pytest.mark.parametrize(
    "loss",
    [
        losses.ChamferLoss(),
        losses.KnnFeatureLoss(mode="l1"),
        losses.KnnFeatureLoss(mode="l2"),
        losses.EdgeLengthDeviationLoss(),
    ],
)
def test_graph_losses_count_every_graph_the_same(loss):
    true = [make_graph(5, seed=0), make_graph(40, seed=1)]
    pred = [make_graph(6, seed=2), make_graph(30, seed=3)]
    pred[1].coords = pred[1].coords * 3 + 5
    batched = loss(Batch.from_data_list(true), Batch.from_data_list(pred))
    single = torch.stack([loss(t, p) for t, p in zip(true, pred, strict=True)]).mean()
    assert batched.item() == pytest.approx(single.item(), rel=1e-4)


# --- Examples in the docstrings ---

EXAMPLE_MODULES = [layers, losses, models, im2sim.data, T]
# Base classes, internal parts and the operations behind the transforms
NO_EXAMPLE = {
    *("ConfusionLoss", "Operation", "InvertibleOperation", "FittableOperation"),
    *("DirectionalBlock", "LocalBlock", "StructVirtualNode", "GraphContext", "SparseOps"),
}


def example_namespace():
    """The names that the examples assume."""

    def graph():
        out = make_graph(20, pressure=torch.rand(20, 1), batch=torch.zeros(20, dtype=torch.long))
        out.x = torch.rand(20, 32)
        out.wall_index = torch.arange(10)
        out.inlet_index, out.outlet_index = torch.arange(10, 13), torch.arange(13, 16)
        out.wall_cell_index = torch.randint(0, 20, (3, 12))
        volume = torch.arange(20).reshape(4, 5)
        a, b, c, d = out.coords[volume]
        inverted = torch.linalg.det(torch.stack([b - a, c - a, d - a], dim=1)) < 0
        volume[:2, inverted] = volume[:2, inverted].flip(0)
        out.volume_cell_index = volume
        return out

    namespace = {"torch": torch, "im2sim": im2sim}
    for module in [configs, *EXAMPLE_MODULES]:
        namespace.update({name: getattr(module, name) for name in module.__all__})
    sample = {"image": torch.rand(1, 16, 16, 16), "graph": graph()}
    dataset = im2sim.data.Dataset(
        lambda case: {"image": torch.rand(1, 8, 8, 8), "graph": graph()}, ["a", "b", "c"]
    )
    return {
        **namespace,
        **{"sample": sample, "image": torch.rand(1, 1, 16, 16, 16), "graph": graph()},
        **{"true_graph": graph(), "pred_graph": graph(), "template_graph": graph()},
        "image_features": torch.rand(1, 8, 8, 8, 8),
        **{"y_true": torch.rand(2, 1, 8, 8).round(), "y_pred": torch.rand(2, 1, 8, 8)},
        **{"dataset": dataset, "train_dataset": dataset},
        **{"inputs": {"image": sample["image"]}, "prediction": {"graph": graph()}},
    }


def example_of(obj):
    """All code blocks of a docstring, as one script."""
    blocks = []
    for rest in inspect.getdoc(obj).split(".. code-block:: python\n")[1:]:
        lines = rest.strip("\n").split("\n")
        indent = len(lines[0]) - len(lines[0].lstrip())
        ends = (i for i, line in enumerate(lines) if line.strip() and line[:indent].strip())
        blocks.append("\n".join(line[indent:] for line in lines[: next(ends, len(lines))]))
    return "\n".join(blocks)


@pytest.mark.parametrize(
    "obj",
    [
        obj
        for module in EXAMPLE_MODULES
        for obj in public_classes(module)
        if obj.__name__ not in NO_EXAMPLE and not obj.__name__.endswith("Op")
    ],
    ids=lambda obj: obj.__name__,
)
def test_public_classes_have_an_example_that_runs(obj, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # some examples save files
    code = example_of(obj)
    assert code, f"{obj.__name__} has no example"
    exec(code, example_namespace())
