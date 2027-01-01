"""`PerpendicularCapLoss` and `SmoothDisplacementLoss`, which compare a prediction with a template."""

import math

import pytest
import torch
from torch_geometric.data import Batch, Data

from im2sim.losses import CapAlignmentLoss, PerpendicularCapLoss, SmoothDisplacementLoss

N_AROUND, N_ALONG, RADIUS, LENGTH = 16, 13, 1.0, 6.0


def tube():
    """A straight tube along z with a cap at the start, whose last node is the centre of the cap."""
    angle = torch.arange(N_AROUND) * 2 * math.pi / N_AROUND
    ring = torch.stack([angle.cos(), angle.sin()], dim=1) * RADIUS
    z = torch.linspace(0, LENGTH, N_ALONG)
    coords = torch.cat(
        [torch.cat([ring, torch.full((N_AROUND, 1), float(h))], dim=1) for h in z]
        + [torch.zeros(1, 3)]
    )
    wall, cap = [], []
    centre = len(coords) - 1
    for i in range(N_AROUND):
        j = (i + 1) % N_AROUND
        cap.append([centre, j, i])
        for k in range(N_ALONG - 1):
            a, b, c, d = (N_AROUND * k + i, N_AROUND * k + j, N_AROUND * k + N_AROUND + i, 0)
            d = N_AROUND * k + N_AROUND + j
            wall += [[a, b, c], [b, d, c]]
    faces = torch.tensor(wall + cap)
    edges = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = torch.cat([edges, edges.flip(1)]).unique(dim=0).T
    return Data(
        coords=coords,
        edge_index=edges,
        wall_cell_index=torch.tensor(wall).T,
        cap_cell_index=torch.tensor(cap).T,
        num_nodes=len(coords),
    )


def rotation(degrees):
    a = math.radians(degrees)
    return torch.tensor(
        [[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]]
    ).float()


def tilted(degrees):
    """The end of the tube is cut at an angle. The cap stays flat."""
    graph = tube()
    fade = (1 - graph.coords[:, 2] / LENGTH).clamp(0, 1)
    graph.coords[:, 2] += graph.coords[:, 1] * math.tan(math.radians(degrees)) * fade
    return graph


@pytest.fixture
def cap_loss():
    return PerpendicularCapLoss("cap_cell_index", "wall_cell_index", tube())


def test_a_perpendicular_cap_has_no_loss_in_any_direction_and_units(cap_loss):
    for degrees in (0, 20, 130):
        moved = Data(coords=tube().coords @ rotation(degrees).T * 25 + 3)
        assert cap_loss(None, moved).item() == pytest.approx(0, abs=1e-5)


@pytest.mark.parametrize("degrees", [10, 30])
def test_a_tilted_cap_has_the_loss_of_its_angle(cap_loss, degrees):
    expected = math.sin(math.radians(degrees)) ** 2
    assert cap_loss(None, tilted(degrees)).item() == pytest.approx(expected, rel=0.1)


def test_the_two_cap_losses_measure_different_things(cap_loss):
    turned = tube()
    turned.coords = turned.coords @ rotation(20).T
    alone = CapAlignmentLoss("cap_cell_index", supervised=False)
    # the whole vessel turned: only the comparison with a target sees it
    assert CapAlignmentLoss("cap_cell_index")(tube(), turned) > 0.3
    assert cap_loss(None, turned) < 1e-5
    # a flat but tilted cap: flatness alone does not see it
    assert alone(None, tilted(20)) < 1e-3
    assert cap_loss(None, tilted(20)) > 0.1


def test_cap_loss_is_averaged_over_the_batch(cap_loss):
    graphs = [tilted(30), tube(), tilted(10)]
    batched = cap_loss(None, Batch.from_data_list(graphs))
    assert torch.allclose(batched, sum(cap_loss(None, g) for g in graphs) / 3, atol=1e-6)


def test_cap_loss_trains_a_tilted_cap_back(cap_loss):
    coords = tilted(30).coords.requires_grad_(True)
    start = cap_loss(None, Data(coords=coords)).item()
    optimizer = torch.optim.Adam([coords], lr=0.01)
    for _ in range(100):
        optimizer.zero_grad()
        cap_loss(None, Data(coords=coords)).backward()
        optimizer.step()
    assert cap_loss(None, Data(coords=coords)).item() < 0.25 * start


def test_cap_loss_rejects_what_it_cannot_measure(cap_loss):
    with pytest.raises(ValueError, match="wall_distance"):
        PerpendicularCapLoss("cap_cell_index", "wall_cell_index", tube(), wall_distance=0.01)
    with pytest.raises(ValueError, match="CapAlignmentLoss"):
        PerpendicularCapLoss("cap_cell_index", "wall_cell_index", tilted(70))
    with pytest.raises(ValueError, match="other_index"):
        PerpendicularCapLoss("other_index", "wall_cell_index", tube())
    with pytest.raises(ValueError, match="triangles"):
        PerpendicularCapLoss("edge_index", "wall_cell_index", tube())
    with pytest.raises(ValueError, match="connectivity"):
        cap_loss(None, Data(coords=torch.rand(7, 3)))


def test_smooth_displacement_ignores_the_shape_of_the_template():
    loss_fn = SmoothDisplacementLoss(tube())
    assert loss_fn(None, tube()) == 0
    assert loss_fn(None, Data(coords=tube().coords + 5)) < 1e-9


def test_smooth_displacement_of_one_node():
    # a path 0 - 1 - 2, and node 3 without neighbours. Only node 1 moves, by 2.
    template = Data(coords=torch.zeros(4, 3), edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]))
    coords = torch.zeros(4, 3)
    coords[1, 0] = 2
    coords[3] = 100
    # each of the nodes 0, 1 and 2 differs by 2 from the mean of its neighbours
    assert SmoothDisplacementLoss(template)(None, Data(coords=coords)).item() == pytest.approx(4)


def test_smooth_displacement_is_averaged_over_the_batch():
    loss_fn = SmoothDisplacementLoss(tube())
    graphs = [tube(), tilted(30)]
    batched = loss_fn(None, Batch.from_data_list(graphs))
    assert torch.allclose(batched, sum(loss_fn(None, g) for g in graphs) / 2)


def test_template_losses_keep_no_state(cap_loss):
    assert cap_loss.state_dict() == {}
    assert SmoothDisplacementLoss(tube()).state_dict() == {}
    with pytest.raises(ValueError, match="edge_index"):
        SmoothDisplacementLoss(Data(coords=torch.zeros(2, 3)))


def test_old_name_of_the_cap_loss_points_to_the_new_one():
    with pytest.raises(ImportError, match="CapAlignmentLoss"):
        from im2sim.losses import FaceNormalLoss  # noqa: F401
