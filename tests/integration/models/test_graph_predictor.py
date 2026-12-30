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
"""`GraphPredictor`: running any graph network and writing its prediction into the graph."""

import pytest
import torch
import torch_geometric.nn as gnn
from torch_geometric.data import Data

from im2sim.graph import GraphConvBlockConfig, GraphPredictor, SimpleGNN


class Ones(torch.nn.Module):
    """Predicts 1 everywhere, and records its input."""

    def __init__(self, out_channels):
        super().__init__()
        self.out_channels = out_channels

    def forward(self, graph):
        self.seen = graph.x
        out = graph.clone()
        out.x = torch.ones(graph.num_nodes, self.out_channels)
        return out


@pytest.fixture
def graph():
    return Data(
        x=torch.rand(6, 4),
        y=torch.full((6, 3), 5.0),
        edge_index=torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]]),
        inlet_index=torch.tensor([0, 1]),
    )


@pytest.mark.parametrize("mode, value", [("replace", 1.0), ("add", 6.0)])
def test_modes(graph, mode, value):
    before = graph.clone()
    out = GraphPredictor(Ones(3), 4, 3, predict="y", mode=mode)(graph)
    assert torch.equal(out.y, torch.full((6, 3), value))
    assert torch.equal(out.x, graph.x) and torch.equal(graph.y, before.y)


@pytest.mark.parametrize("mode, value", [("replace", 1.0), ("add", 6.0)])
def test_selected_channels(graph, mode, value):
    out = GraphPredictor(Ones(2), 4, 2, predict="y", mode=mode, predict_channels=[2, 0])(graph)
    assert out.y[:, [0, 2]].eq(value).all() and out.y[:, 1].eq(5).all()


@pytest.mark.parametrize("which, nodes", [("include_ids", [0, 1]), ("exclude_ids", [2, 3, 4, 5])])
def test_selected_nodes(graph, which, nodes):
    out = GraphPredictor(Ones(3), 4, 3, predict="y", **{which: ["inlet_index"]})(graph)
    others = [i for i in range(6) if i not in nodes]
    assert out.y[nodes].eq(1).all() and out.y[others].eq(5).all()


def test_selected_nodes_of_a_new_attribute_are_zero_elsewhere(graph):
    out = GraphPredictor(Ones(1), 4, 1, predict="p", include_ids=["inlet_index"])(graph)
    assert out.p.squeeze().tolist() == [1, 1, 0, 0, 0, 0]


def test_include_takes_precedence_over_exclude(graph):
    graph.other_index = torch.tensor([0, 5])
    with pytest.warns(UserWarning, match="Only include_ids"):
        model = GraphPredictor(
            Ones(3), 4, 3, "y", include_ids=["inlet_index"], exclude_ids=["other_index"]
        )
    assert model(graph).y[0].eq(1).all()


def test_replacing_x_gives_the_channels_asked_for(graph):
    assert GraphPredictor(Ones(2), 4, 2)(graph).x.shape == (6, 2)
    assert GraphPredictor(Ones(8), 4, 8)(graph).x.shape == (6, 8)


def test_only_add_mode_sees_the_current_values(graph):
    model = GraphPredictor(Ones(3), 4, 3, predict="y")
    model(graph)
    assert torch.equal(model.graph_model.seen, graph.x)
    model = GraphPredictor(Ones(3), 4, 3, predict="y", mode="add")
    model(graph)
    assert torch.equal(model.graph_model.seen, torch.cat([graph.x, graph.y], dim=1))


def test_pyg_model_gets_named_attributes(graph):
    class Net(torch.nn.Module):
        def forward(self, x, edge_index, pos, weight=None):
            assert pos.shape == (6, 3) and weight is None
            return x[:, :1]

    model = GraphPredictor(Net(), 4, 1)
    with pytest.raises(ValueError, match="needs 'pos'"):
        model(graph)
    graph.coords = torch.rand(6, 3)
    assert model(graph).x.shape == (6, 1)


def test_attribute_models_from_pyg(graph):
    model = GraphPredictor(gnn.GraphSAGE(-1, 8, 2, out_channels=1), 4, 1, predict="pressure")
    assert model(graph).pressure.shape == (6, 1)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"predict_channels": [0]}, "number of predict_channels"),
        ({"mode": "ad"}, "'add'"),
        ({"zero_init": True}, "output_layer"),
    ],
)
def test_mistakes_are_explained(kwargs, match):
    with pytest.raises(ValueError, match=match):
        GraphPredictor(Ones(3), 4, 3, predict="y", **kwargs)


def test_wrong_sizes_are_explained(graph):
    with pytest.raises(ValueError, match="have 4 features"):
        GraphPredictor(Ones(3), 5, 3)(graph)
    with pytest.raises(ValueError, match="predict_channels"):
        GraphPredictor(Ones(2), 4, 2, predict="y", mode="add")(graph)


def test_simple_gnn(graph):
    block_cfg = GraphConvBlockConfig(hidden_channels=8, depth=2)
    cfg = SimpleGNN.Config(n_blocks=2, block_cfg=block_cfg)
    before = block_cfg.mod()
    model = SimpleGNN(4, 2, cfg)
    assert model(graph).x.shape == (6, 2)
    assert cfg.block_cfg == before
    assert SimpleGNN(4, 2)(graph).x.shape == (6, 2)
    assert SimpleGNN.Config.from_dict(cfg.to_dict()) == cfg


def test_mode_can_be_set_for_each_attribute():
    graph = make_mixed_graph()
    model = GraphPredictor(
        SimpleGNN(4 + 3, 5),
        4,
        predict={"coords": 3, "flow": 2},
        mode={"flow": "replace", "coords": "add"},
    )
    assert model.use_current == ["coords"]  # the flow in the graph may be the target
    out = model(graph)
    assert torch.equal(out.coords, graph.coords)  # starts at the template
    assert torch.equal(out.flow, torch.zeros(6, 2))  # and not at the flow in the graph

    torch.nn.init.ones_(next(p for p in model.graph_model.output_layer.parameters() if p.ndim == 1))
    out = model(graph)
    assert torch.allclose(out.coords, graph.coords + graph.coords.abs().max())
    assert torch.equal(out.flow, torch.ones(6, 2))


def test_mode_must_fit_the_predictions():
    for mode in ({"coords": "add"}, {"coords": "add", "flow": "add", "other": "add"}):
        with pytest.raises(ValueError, match="one entry for each"):
            GraphPredictor(SimpleGNN(7, 5), 4, predict={"coords": 3, "flow": 2}, mode=mode)
    with pytest.raises(ValueError, match="replace"):
        GraphPredictor(
            SimpleGNN(7, 5), 4, predict={"coords": 3, "flow": 2}, mode={"coords": "add", "flow": "set"}
        )


def make_mixed_graph():
    generator = torch.Generator().manual_seed(0)
    return Data(
        x=torch.rand(6, 4, generator=generator),
        coords=torch.rand(6, 3, generator=generator),
        flow=torch.full((6, 2), 7.0),
        edge_index=torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 0]]),
    )
