"""The published hybrid models, and the options that they need."""

import pytest
import torch
from torch_geometric.data import Batch, Data

from im2sim.graph import (
    GraphConvBlock,
    GraphPredictor,
    GraphUnpool,
    LayerConfig,
    SimpleGNN,
    StructVN,
    contour_edges,
    repeat_graph,
)
from im2sim.hybrid import (
    FeatureRasterizer,
    HybridGNet,
    HybridModel,
    Image2Flow,
    MaskRasterizer,
    MeshDeformNet,
    sample_image,
)
from im2sim.image import HalfUNet, ImageConvBlock, UNet


def make_graph(n=12, seed=0, dims=3, **attrs):
    gen = torch.Generator().manual_seed(seed)
    return Data(
        x=torch.rand(n, 4, generator=gen),
        coords=torch.rand(n, dims, generator=gen) * 15,
        edge_index=torch.randint(0, n, (2, 4 * n), generator=gen),
        **attrs,
    )


@pytest.fixture
def graph():
    return Batch.from_data_list([make_graph(seed=0), make_graph(seed=1)])


@pytest.fixture
def image():
    return torch.rand(2, 1, 16, 16, 16)


def hybrid(image_encoder=None, graph_model=None, **kwargs):
    block = SimpleGNN.BlockConfig(hidden_channels=8)
    return HybridModel(
        image_encoder or UNet.Config(filters=[4, 6, 8]),
        graph_model or SimpleGNN.Config(block_cfg=block),
        **{
            "image_shape": (16, 16, 16),
            "input_image_channels": 1,
            "input_graph_channels": 4,
            **kwargs,
        },
    )


def n_parameters(module):
    return sum(p.numel() for p in module.parameters())


def assert_all_trained(model, *outputs):
    sum(out.sum() for out in outputs).backward()
    assert [name for name, p in model.named_parameters() if p.grad is None] == []


# --- Several predictions ---

FIELDS = {"coords": 3, "pressure": 1, "velocity": 3}


@pytest.mark.parametrize("mode", ["add", "replace"])
@pytest.mark.parametrize("n_iters", [1, 2])
def test_several_attributes(mode, n_iters, image, graph):
    model = hybrid(predict=FIELDS, mode=mode, n_iters=n_iters)
    out = model(image, graph)
    assert {name: out[name].shape[1] for name in FIELDS} == FIELDS
    assert torch.equal(out.x, graph.x)
    assert "pressure" not in graph
    assert_all_trained(model, *(out[name] for name in FIELDS))


def test_only_coords_are_scaled(graph):
    class Ones(torch.nn.Module):
        def forward(self, x, edge_index):
            return torch.ones(len(x), 4)

    predictor = GraphPredictor(Ones(), 4, predict={"coords": 3, "pressure": 1}, coord_scale=10.0)
    out = predictor(graph)
    assert torch.equal(out.coords, torch.full((24, 3), 10.0))
    assert torch.equal(out.pressure, torch.ones(24, 1))


def test_targets_do_not_leak_with_several_attributes(image, graph):
    model = hybrid(predict={"pressure": 1, "velocity": 3}, n_iters=2).eval()
    expected = model(image, graph)
    graph.pressure, graph.velocity = torch.rand(24, 1), torch.rand(24, 3)
    assert torch.equal(model(image, graph).velocity, expected.velocity)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"predict": "pressure"}, "out_channels is needed"),
        ({"predict": {}}, "name of a graph attribute"),
        ({"predict": FIELDS, "out_channels": 3}, "does not match"),
        ({"predict": FIELDS, "predict_channels": [0]}, "single predicted attribute"),
        ({"predict": FIELDS, "use_current": ["area"]}, "use_current must be"),
        ({"predict": FIELDS, "hidden_node_channels": [8, 8]}, "one per entry of image_levels"),
        ({"predict": FIELDS, "image_shape": (16, 16, 16, 16)}, "two or three values"),
    ],
)
def test_mistakes_are_explained(kwargs, match):
    with pytest.raises(ValueError, match=match):
        hybrid(**kwargs)


# --- Node features between the graph models ---


def test_hidden_features_are_passed_on_as_they_are(image, graph):
    model = hybrid(predict={"y": 2}, image_levels=[[2], [1]])
    given = []
    model.predictors[0].graph_model.output_layer.register_forward_pre_hook(
        lambda _, args: given.append(args[0].x)
    )
    model.predictors[1].register_forward_pre_hook(
        lambda _, args, kwargs: given.append(kwargs["features"]), with_kwargs=True
    )
    model(image, graph)
    assert given[0].shape == (24, 8)
    assert torch.equal(given[1][:, :8], given[0])


@pytest.mark.parametrize("n_iters", [1, 2])
@pytest.mark.parametrize("input_graph_channels", [0, 4])
@pytest.mark.parametrize("graph_model", ["simple", "struct_vn", "own"])
def test_hidden_node_channels(graph_model, input_graph_channels, n_iters, image, graph):
    import torch_geometric.nn as gnn

    graph.wall_index = torch.arange(6)
    graph_models = {
        "simple": None,
        "struct_vn": StructVN.Config(["wall_index"], 8, n_blocks=1),
        "own": [gnn.GCN(-1, 8, num_layers=2, out_channels=3) for _ in range(2)],
    }
    if input_graph_channels == 0:
        graph.x = None
    model = hybrid(
        graph_model=graph_models[graph_model],
        input_graph_channels=input_graph_channels,
        predict={"coords": 3},
        image_levels=[[2], [0, 1]],
        hidden_node_channels=[20, 10],
        n_iters=n_iters,
    )
    assert [p.in_channels for p in model.predictors] == [20 + 8, 10 + 4 + 6]
    assert_all_trained(model, model(image, graph).coords)


def test_add_starts_at_the_template(image, graph):
    settings = dict(predict={"coords": 3}, mode="add", image_levels=[[2], [0]])
    assert torch.equal(hybrid(**settings)(image, graph).coords, graph.coords)
    changed = hybrid(**settings, zero_init=False)(image, graph).coords
    assert not torch.equal(changed, graph.coords)


# --- Image output ---


def test_image_output_beside_the_graph(image, graph):
    settings = dict(predict={"coords": 3}, image_out_channels=5)
    model = hybrid(**settings, image_levels=[[2], [0, 1]], return_intermediate_graphs=True)
    graphs, segmentation = model(image, graph)
    assert len(graphs) == 2
    assert segmentation.shape == (2, 5, 16, 16, 16)
    assert_all_trained(model, graphs[-1].coords, segmentation)

    out, segmentation = hybrid(**settings)(image, graph)
    assert out.coords.shape == (24, 3)
    assert segmentation.shape == (2, 5, 16, 16, 16)


def test_image_output_must_match_the_encoder():
    unet = UNet(1, 5, 3, UNet.Config(filters=[4, 6]), return_levels="encoder")
    assert hybrid(unet, predict={"y": 1}, image_out_channels=5).levels == [[0, 1]]
    with pytest.raises(ValueError, match="They must be the same"):
        hybrid(unet, predict={"y": 1})
    with pytest.raises(ValueError, match="needs a U-Net with return_levels"):
        hybrid(UNet(1, 5, 3), predict={"y": 1}, image_out_channels=5)

    class Both(torch.nn.Module):
        def forward(self, image):
            return image, [image]

    with pytest.raises(ValueError, match="Set image_out_channels"):
        hybrid(Both(), predict={"y": 1})
    with pytest.raises(ValueError, match="1 channels, but"):
        hybrid(Both(), predict={"y": 1}, image_out_channels=2)


def test_encoder_levels_of_a_unet(image):
    cfg = UNet.Config(filters=[4, 6, 8])
    unet = UNet(1, None, 3, cfg, return_levels="encoder")
    levels = unet(image)
    assert [f.shape[1:3] for f in levels] == [(4, 16), (6, 8), (8, 4)]
    assert_all_trained(unet, *levels)  # there is no unused decoder
    with pytest.raises(ValueError, match="return_levels must be"):
        HalfUNet(1, None, 3, return_levels="decoder")


# --- 2D images ---


@pytest.mark.parametrize("dims", [2, 3])
def test_2d_images(dims):
    graph = Batch.from_data_list([make_graph(dims=dims, seed=i) for i in range(2)])
    model = hybrid(
        image_shape=(16, 20),
        predict={"coords": dims},
        n_iters=2,
        rasterizer=MaskRasterizer(),
    )
    assert model(torch.rand(2, 1, 16, 20), graph).coords.shape == (24, dims)


def test_2d_layers_agree_with_3d(graph):
    flat = graph.clone()
    flat.coords = graph.coords[:, :2]
    deep = graph.clone()
    deep.coords = torch.cat([flat.coords, torch.zeros(24, 1)], dim=1)
    image = torch.rand(2, 3, 16, 20)
    expected = sample_image(image[..., None], deep, (16, 20, 1), voxel_size=(1.0, 0.7, 1.0))
    assert torch.allclose(sample_image(image, flat, (16, 20), (1.0, 0.7)), expected)
    for rasterizer in (MaskRasterizer(), FeatureRasterizer()):
        drawn = rasterizer(flat, image)
        assert torch.allclose(drawn, rasterizer(deep, image[..., None])[..., 0])
    with pytest.raises(ValueError, match="has 2 axes"):
        sample_image(image[..., None], flat, (16, 20))


# --- Blocks ---


def test_residual_before_the_activation():
    cfg = dict(depth=2, residual_connections={2: [0]}, norm_cfg=LayerConfig(None, {}))
    x, edges = torch.randn(10, 4), torch.randint(0, 10, (2, 30))
    for block_type, inputs in ((ImageConvBlock, torch.randn(2, 4, 8, 8)), (GraphConvBlock, x)):
        outputs = {}
        for position in ("after_activation", "before_activation"):
            torch.manual_seed(0)
            block_cfg = block_type.Config(**cfg, residual_position=position)
            if block_type is ImageConvBlock:
                block = block_type(4, 4, 2, block_cfg)
                outputs[position] = block(inputs)
            else:
                block = block_type(4, 4, block_cfg)
                outputs[position] = block(Data(x=inputs, edge_index=edges)).x
        assert outputs["before_activation"].min() == 0  # a ReLU is last
        assert outputs["after_activation"].min() < 0
        assert not torch.equal(*outputs.values())
        with pytest.raises(ValueError, match="residual_position"):
            block_type(
                4,
                4,
                *([2] if block_type is ImageConvBlock else []),
                block_type.Config(residual_position="before"),
            )


def test_activation_with_settings():
    leaky = LayerConfig("LeakyReLU", {"negative_slope": 0.3})
    cfg = ImageConvBlock.Config(activation=leaky)
    assert ImageConvBlock(1, 1, 2, cfg).activation.negative_slope == 0.3
    assert ImageConvBlock.Config.from_dict(cfg.to_dict()) == cfg


def test_input_layer_of_simple_gnn(graph):
    residual = SimpleGNN.BlockConfig(depth=2, hidden_channels=8, residual_connections={2: [0]})
    out = SimpleGNN(4, 3, SimpleGNN.Config(2, residual))(graph)
    assert out.x.shape == (24, 3)
    # Networks that do not need it stay as they were
    plain = SimpleGNN.BlockConfig(hidden_channels=8)
    assert SimpleGNN(4, 3, SimpleGNN.Config(2, plain)).input_layer is None
    assert SimpleGNN(8, 3, SimpleGNN.Config(2, residual)).input_layer is None
    assert SimpleGNN(4, 3, SimpleGNN.Config(2, plain, input_layer=True))(graph).x.shape == (24, 3)


def test_graph_unpool():
    unpool = GraphUnpool.from_contours([6, 5])
    angles = torch.arange(3) * 2 * torch.pi / 3
    circle = torch.stack([angles.cos(), angles.sin()], dim=1)
    coarse = Data(x=torch.rand(6, 4), coords=circle.repeat(2, 1), edge_index=contour_edges([3, 3]))
    out = unpool(repeat_graph(coarse, 2))
    assert out.num_nodes == 22
    assert out.edge_index.max() == 21
    assert out.batch.bincount().tolist() == [11, 11]
    # Old nodes stay, new ones are in the middle, also between the last and the first
    assert torch.allclose(out.coords[:6:2], circle)
    assert torch.allclose(out.coords[5], (circle[2] + circle[0]) / 2)
    assert torch.allclose(out.x[11:], out.x[:11])
    with pytest.raises(ValueError, match="must have 6 nodes"):
        unpool(make_graph(7))


# --- The published models ---


def test_published_sizes():
    """The numbers of parameters of the layers in the authors' code."""
    model = Image2Flow((32, 32, 32))
    assert n_parameters(model.image_encoder) == 26_459_424
    assert n_parameters(model) - n_parameters(model.image_encoder) == 2_225_861
    cfg = MeshDeformNet.Config(n_blocks=4)
    assert n_parameters(MeshDeformNet((32, 32, 32), cfg=cfg)) == 16_765_497
    assert n_parameters(HybridGNet()) == 17_511_090


SMALL = {
    "filters": [4, 5, 6],
    "image_levels": [[2], [0, 1]],
    "hidden_node_channels": [9, 8],
    "hidden_channels": [8, 7],
    "zero_init": True,
}


def test_image2flow(image, graph):
    cfg = Image2Flow.Config(**SMALL)
    model = Image2Flow((16,) * 3, 1, 4, cfg, voxel_size=0.5, return_intermediate_graphs=True)
    graph.pressure = torch.rand(24, 1)
    outs = model(image, graph)
    assert len(outs) == 2
    assert torch.equal(outs[-1].pressure, graph.pressure)
    assert torch.equal(outs[-1].velocity, torch.zeros(24, 3))
    assert torch.equal(outs[-1].x, graph.x)
    assert_all_trained(model, *(out[name] for out in outs for name in FIELDS))
    no_mesh = Image2Flow((16,) * 3, 1, 4, cfg.mod(predict={"pressure": 1}))
    assert torch.equal(no_mesh(image, graph).coords, graph.coords)


def test_published_3d_models_accept_any_size(graph):
    shape = (13, 16, 19)
    image = torch.rand(2, 1, *shape)
    assert Image2Flow(shape, 1, 4, Image2Flow.Config(**SMALL))(image, graph).coords.shape == (24, 3)
    cfg = MeshDeformNet.Config(**SMALL, decoder_filters=[4, 3])
    assert MeshDeformNet(shape, 1, 4, cfg)(image, graph)[1].shape == (2, 8, *shape)


@pytest.mark.parametrize("n_classes", [3, None])
def test_meshdeformnet(n_classes, image, graph):
    graph.x = None
    cfg = MeshDeformNet.Config(**SMALL, decoder_filters=[4, 3], n_classes=n_classes)
    model = MeshDeformNet((16,) * 3, cfg=cfg)
    out = model(image, graph)
    if n_classes is not None:
        out, segmentation = out
        assert segmentation.shape == (2, 3, 16, 16, 16)
    assert torch.equal(out.coords, graph.coords)
    assert_all_trained(model, out.coords, *([segmentation] if n_classes else []))


def test_hybridgnet():
    cfg = HybridGNet.Config(contours=[8, 5], filters=[4, 5, 6], image_levels=[2, 0])
    model = HybridGNet((16, 24), 2, cfg, return_intermediate_graphs=True)
    image = torch.rand(2, 2, 16, 24)
    graphs = model(image)
    assert [g.num_nodes for g in graphs] == [2 * 7, 2 * 13, 2 * 13]
    assert_all_trained(model, *(g.coords for g in graphs), graphs[-1].latent_log_var)
    model.eval()
    together = model(image)[-1].coords
    assert torch.equal(together, model(image)[-1].coords)
    with pytest.raises(ValueError, match="the model expects"):
        model(image[..., :16])
    with pytest.raises(ValueError, match="divisible by 32"):
        HybridGNet((30, 64))


@pytest.mark.parametrize("model", [Image2Flow, MeshDeformNet, HybridGNet])
def test_published_configs(model, tmp_path):
    cfg = model.Config()
    cfg.save(tmp_path / "cfg.json")
    assert model.Config.load(tmp_path / "cfg.json") == cfg
    with pytest.raises(ValueError, match="image_shape must have"):
        model((32,) * (3 if model is HybridGNet else 2))
    with pytest.raises(ValueError, match="image_levels"):
        cfg.mod(image_levels=[[0]] if model is not HybridGNet else [0])
