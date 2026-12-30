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
"""Hybrid models: any image model with any graph model."""

import pytest
import torch
import torch_geometric.nn as gnn
from torch_geometric.data import Batch, Data

from im2sim.cnn import HalfUNet, ReverseHalfUNet, UNet
from im2sim.gnn import SimpleGNN, VirtualNodeGNN
from im2sim.hybrid import FeatureRasterizer, HybridModel, MaskRasterizer, sample_image

SHAPE = (16, 16, 16)
COORDS = {"out_channels": 3, "predict": "coords", "mode": "add"}


def make_graph(n=12, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return Data(
        x=torch.rand(n, 4, generator=gen),
        coords=torch.rand(n, 3, generator=gen) * 15,
        edge_index=torch.randint(0, n, (2, 4 * n), generator=gen),
        wall_index=torch.arange(6),
    )


@pytest.fixture
def graph():
    return Batch.from_data_list([make_graph(seed=0), make_graph(seed=1)])


@pytest.fixture
def image():
    return torch.rand(2, 1, *SHAPE)


def hybrid(image_encoder=None, graph_model=None, **kwargs):
    kwargs = {
        **{"image_shape": SHAPE, "input_image_channels": 1, "input_graph_channels": 4},
        **{"out_channels": 2, "predict": "y", **kwargs},
    }
    return HybridModel(
        image_encoder or UNet.Config(filters=[4, 6, 8]), graph_model or SimpleGNN.Config(), **kwargs
    )


IMAGE_MODELS = {
    "unet": lambda: UNet.Config(filters=[4, 6]),
    "half_unet": lambda: HalfUNet.Config(n_levels=2, hidden_channels=4),
    "reverse": lambda: ReverseHalfUNet.Config(n_levels=2, hidden_channels=4),
    "own": lambda: torch.nn.Sequential(torch.nn.Conv3d(1, 5, 3, padding=1), torch.nn.ReLU()),
    "built": lambda: UNet(1, 7, 3, UNet.Config(filters=[4, 6])),
}
GRAPH_MODELS = {
    "simple": lambda: SimpleGNN.Config(),
    "virtual_node_gnn": lambda: VirtualNodeGNN.Config(["wall_index"], 8, n_blocks=1),
    "pyg_gcn": lambda: gnn.GCN(-1, 8, num_layers=2, out_channels=3),
    "pyg_gat": lambda: gnn.GAT(-1, 8, num_layers=2, out_channels=3),
}


@pytest.mark.parametrize("graph_model", GRAPH_MODELS)
@pytest.mark.parametrize("image_model", IMAGE_MODELS)
def test_any_image_model_works_with_any_graph_model(image_model, graph_model, image, graph):
    model = hybrid(IMAGE_MODELS[image_model](), GRAPH_MODELS[graph_model](), **COORDS)
    before = graph.clone()
    # the optimizer needs every size to be known before the first batch
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)

    out = model(image, graph)
    out.coords.pow(2).mean().backward()
    optimizer.step()

    assert out.coords.shape == graph.coords.shape
    assert torch.equal(out.x, graph.x)
    assert torch.equal(graph.coords, before.coords)
    assert all(p.grad is not None for p in model.parameters())


@pytest.mark.parametrize(
    "levels, n_models, in_channels",
    [
        (None, 1, [4 + 4]),
        ("all", 1, [4 + 4 + 6 + 8]),
        ([0, 2], 1, [4 + 4 + 8]),
        ([[2], [1, 2], [0, 1]], 3, [4 + 8, 4 + 6 + 8, 4 + 4 + 6]),
    ],
)
@pytest.mark.parametrize("n_iters", [1, 2])
def test_image_levels(levels, n_models, in_channels, n_iters, image, graph):
    cfg = SimpleGNN.Config(block_cfg=SimpleGNN.BlockConfig(hidden_channels=8))
    model = hybrid(
        graph_model=cfg, image_levels=levels, n_iters=n_iters, return_intermediate_graphs=True
    )
    # Later steps get the 8 hidden features of the graph model before, instead of the 4 of graph.x
    expected = [c + 4 for c in in_channels]
    if n_iters == 1:
        expected[0] = in_channels[0]
    assert [p.in_channels for p in model.predictors] == expected

    outs = model(image, graph)
    assert len(outs) == n_models * n_iters
    assert all(out.y.shape == (24, 2) for out in outs)
    outs[-1].y.sum().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_levels_are_sampled_at_their_own_resolution():
    """Each level is a ramp along x, in voxels of the full image, also if the size is padded."""

    class Ramps(torch.nn.Module):
        return_levels = True
        level_channels = [1, 1]

        def padded_shape(self, shape):
            return (12, 16, 16)

        def forward(self, image):
            return [
                (torch.arange(12 / s) * s + (s - 1) / 2)[None, None, :, None, None].expand(
                    1, 1, -1, 16 // s, 16 // s
                )
                for s in (1, 2)
            ]

    class Inputs(torch.nn.Module):
        def forward(self, x, edge_index):
            return x

    model = hybrid(Ramps(), Inputs(), image_shape=(11, 16, 16), input_graph_channels=0)
    graph = Data(
        coords=torch.tensor([[3.0, 2, 2], [7.0, 9, 9]]), edge_index=torch.zeros(2, 0).long()
    )
    out = model(torch.rand(1, 1, 11, 16, 16), graph)
    assert torch.allclose(out.y, graph.coords[:, :1].expand(-1, 2), atol=1e-4)


def test_deep_supervision_counts_levels_from_the_finest(image, graph):
    encoder = UNet(1, 5, 3, UNet.Config(filters=[4, 6, 8]), supervision_levels=[0, 1, 2]).eval()
    model = hybrid(encoder, image_levels=[0])
    assert torch.equal(model._encode(image, graph)[1][0], encoder(image)[-1])


def test_one_graph_model_per_entry(image, graph):
    models = [gnn.GCN(-1, 8, 2, out_channels=3) for _ in range(2)]
    out = hybrid(graph_model=models, image_levels=[[1], [0]], **COORDS)(image, graph)
    assert out.coords.shape == (24, 3)
    with pytest.raises(ValueError, match="list of 2 modules"):
        hybrid(graph_model=models[0], image_levels=[[1], [0]], **COORDS)


def test_values_already_in_the_graph_do_not_leak_into_the_prediction(image, graph):
    """A training graph can hold the target under the name that is predicted."""
    for n_iters in (1, 3):
        model = hybrid(n_iters=n_iters).eval()
        expected = model(image, graph).y
        with_target = graph.clone()
        with_target.y = torch.rand(24, 2)
        assert torch.equal(model(image, with_target).y, expected)


def test_the_batch_does_not_change_the_result(graph, image):
    model = hybrid(**COORDS, rasterizer=MaskRasterizer(), n_iters=2).eval()
    together = model(image, graph).coords.split(12)
    for i in range(2):
        alone = model(image[i : i + 1], make_graph(seed=i)).coords
        assert torch.allclose(together[i], alone, atol=1e-3)


def test_zero_init_starts_at_the_template(image, graph):
    model = hybrid(**COORDS, zero_init=True, image_levels=[[1], [0]])
    assert torch.equal(model(image, graph).coords, graph.coords)


@pytest.mark.parametrize("rasterizer", [MaskRasterizer(), FeatureRasterizer(channels=[0, 1])])
def test_rasterizer_channels_are_added_for_you(rasterizer, image, graph):
    model = hybrid(rasterizer=rasterizer)
    assert model.image_encoder.in_channels == 1 + rasterizer.out_channels
    assert model(image, graph).y.shape == (24, 2)
    assert model(None, graph).y.shape == (24, 2)


def test_predicting_x_replaces_it(image, graph):
    assert hybrid(predict="x")(image, graph).x.shape == (24, 2)
    assert hybrid(predict="x", n_iters=2)(image, graph).x.shape == (24, 2)
    drawn = {"rasterizer": FeatureRasterizer(attr="x"), "n_iters": 2}
    with pytest.raises(ValueError, match="The rasterizer draws graph.x"):
        hybrid(predict="x", **drawn)
    assert hybrid(predict="x", out_channels=4, **drawn)(image, graph).x.shape == (24, 4)


def test_graph_without_x(image, graph):
    del graph.x
    assert hybrid(input_graph_channels=0, n_iters=2)(image, graph).y.shape == (24, 2)


def test_state_dict_and_training_mode_survive(image, graph):
    encoder = torch.nn.Sequential(torch.nn.Conv3d(1, 4, 1), torch.nn.BatchNorm3d(4))
    encoder[1].eval()
    first, second = hybrid(encoder), hybrid(encoder)
    assert encoder.training and not encoder[1].training
    assert encoder[1].num_batches_tracked == 0
    second.load_state_dict(first.state_dict())
    assert torch.equal(first.eval()(image, graph).y, second.eval()(image, graph).y)


def _pos(graph):
    graph.pos = graph.coords
    del graph.coords
    return graph


def _no_x(graph):
    del graph.x
    return graph


@pytest.mark.parametrize(
    "size, change, match",
    [
        (24, lambda g: g, r"the model expects \(B, 1, 16, 16, 16\)"),
        (16, _pos, "Rename 'pos' to 'coords'"),
        (16, _no_x, "graph.x has 0 channels, but input_graph_channels=4"),
    ],
)
def test_wrong_inputs_are_explained(size, change, match, graph):
    with pytest.raises(ValueError, match=match):
        hybrid()(torch.rand(2, 1, size, size, size), change(graph))


@pytest.mark.parametrize(
    "kwargs, error, match",
    [
        ({"graph_model": gnn.GCN(4, 8, 2, out_channels=2)}, ValueError, "it gets 8 channels"),
        ({"graph_model": gnn.GCN(-1, 8, 2, out_channels=5)}, ValueError, "out_channels=5"),
        ({"graph_model": torch.nn.Linear(8, 2)}, ValueError, "Cannot tell how to call"),
        ({"graph_model": UNet.Config()}, TypeError, "VirtualNodeGNN.Config"),
        ({"image_encoder": SimpleGNN.Config()}, TypeError, "UNet.Config"),
        ({"image_encoder": UNet}, TypeError, "an instance, not the class"),
        ({"image_encoder": torch.nn.Conv3d(2, 4, 1)}, ValueError, "it gets 1 channels"),
        ({"image_levels": [3]}, ValueError, "gives levels 0 to 2"),
        ({"image_levels": [0, [1]]}, ValueError, "mixes"),
        ({"image_encoder": torch.nn.Conv3d(1, 4, 1), "image_levels": [1]}, ValueError, "config"),
        ({"mode": "update"}, ValueError, "replace"),
        ({"image_shape": (16,)}, ValueError, "two or three values"),
    ],
)
def test_mistakes_are_explained_when_building(kwargs, error, match):
    with pytest.raises(error, match=match):
        hybrid(**kwargs)


def test_sample_image_in_your_own_model(graph):
    unet = UNet(1, None, 3, UNet.Config(filters=[4, 6]), return_levels=True)
    image = torch.rand(2, 1, 15, 16, 16)
    features = sample_image(unet(image), graph, unet.padded_shape(image.shape[2:]))
    assert features.shape == (24, 4 + 6)


@pytest.mark.parametrize("settings", [{}, {"n_iters": 2}, {"image_levels": [[0, 1], [0]]}])
def test_mode_can_be_set_for_each_attribute(image, graph, settings):
    torch.manual_seed(0)
    model = hybrid(
        predict={"coords": 3, "flow": 2},
        out_channels=None,
        mode={"coords": "add", "flow": "replace"},
        **settings,
    )
    model.eval()
    out = model(image, graph)  # the graph has no flow
    assert torch.equal(out.coords, graph.coords)
    assert torch.equal(out.flow, torch.zeros(24, 2))

    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.1)
    out = model(image, graph)
    graph.flow = torch.full((24, 2), 1e6)  # as if a training graph held the target
    again = model(image, graph)
    assert torch.equal(out.flow, again.flow)
    assert torch.equal(out.coords, again.coords)


@pytest.mark.parametrize("mode", ["add", "replace"])
def test_a_dictionary_with_one_mode_is_the_same_as_the_mode(image, graph, mode):
    graph.flow = torch.rand(24, 2)
    outputs = []
    for value in (mode, {"coords": mode, "flow": mode}):
        torch.manual_seed(0)
        model = hybrid(
            predict={"coords": 3, "flow": 2},
            out_channels=None,
            mode=value,
            n_iters=2,
            zero_init=False,
        ).eval()
        outputs.append(model(image, graph))
    assert torch.equal(outputs[0].coords, outputs[1].coords)
    assert torch.equal(outputs[0].flow, outputs[1].flow)
