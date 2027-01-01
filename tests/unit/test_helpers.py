"""Small helpers for data and results: flags, points of a mask, scores, flips and `inverse_values`."""

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

import im2sim.mesh_ops as M
from im2sim.data import (
    Dataset,
    InvertibleOperation,
    Pipeline,
    Transform,
    load_pipeline,
    save_pipeline,
)
from im2sim.losses import dice_score
from im2sim.transforms import FitPCA, FitZScore, PowerScaling, RandomFlip, ZScore

pv = pytest.importorskip("pyvista")


def test_structure_flags():
    ids = {"wall_index": torch.tensor([0, 1, 2]), "inlet_index": torch.tensor([2, 3])}
    flags = M.structure_flags(ids, ["inlet", "wall"], n_nodes=5)
    assert flags.tolist() == [[0, 1], [0, 1], [1, 1], [1, 0], [0, 0]]
    with pytest.raises(ValueError, match="outlet.*'wall', 'inlet'"):
        M.structure_flags(ids, ["outlet"], n_nodes=5)


def ball(shape=(24, 26, 28), centre=(11, 12, 13), radius=8.0, voxel_size=(1.0, 1.0, 1.0)):
    grid = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), axis=-1)
    return np.linalg.norm((grid - centre) * voxel_size, axis=-1) <= radius


def test_mask_to_points_lie_on_the_surface():
    points = M.mask_to_points(ball())
    radius = (points - torch.tensor([11.0, 12.0, 13.0])).norm(dim=1)
    assert points.dtype == torch.float32
    assert radius.mean().item() == pytest.approx(8, abs=0.2)
    assert torch.equal(points, M.mask_to_points(torch.from_numpy(ball()).float()))


def test_mask_to_points_uses_the_voxel_size():
    size = (0.5, 1.0, 2.0)
    points = M.mask_to_points(ball(centre=(12, 12, 13), radius=5.0, voxel_size=size), size)
    radius = (points - torch.tensor([12.0, 12.0, 13.0]) * torch.tensor(size)).norm(dim=1)
    assert radius.mean().item() == pytest.approx(5, abs=0.2)


def test_mask_to_points_rejects_other_images():
    with pytest.raises(ValueError, match="labels == 2"):
        M.mask_to_points(ball() * 2)
    with pytest.raises(ValueError, match="no surface"):
        M.mask_to_points(np.zeros((4, 4, 4)))
    with pytest.raises(ValueError, match="three dimensions"):
        M.mask_to_points(np.zeros((4, 4)))


def test_dice_score():
    a, b = torch.zeros(1, 4, 4), torch.zeros(1, 4, 4)
    a[0, :2], b[0, 1:3] = 1, 0.7
    assert dice_score(a, a) == 1
    assert dice_score(a, b) == 0.5
    assert dice_score(a.bool(), b) == 0.5
    assert dice_score(a, 1 - a) == 0
    assert dice_score(a * 0, a * 0) == 1
    assert dice_score(a, b, threshold=0.8) == 0
    with pytest.raises(ValueError, match="identical shapes"):
        dice_score(a, b[None])


def test_surface_distance():
    cube = pv.Cube(x_length=2, y_length=2, z_length=2).triangulate()
    points = torch.tensor([[2.0, 0, 0], [0, 0.5, 0], [0, 0, 1.0]], requires_grad=True)
    assert M.surface_distance(points, cube) == pytest.approx((1 + 0.5 + 0) / 3, abs=1e-5)
    volume = cube.cast_to_unstructured_grid()
    assert M.surface_distance(points, volume) == pytest.approx(0.5, abs=1e-5)


def test_count_inverted():
    coords = torch.tensor([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]])
    cells = torch.tensor([[0, 1, 2, 3], [0, 2, 1, 3], [0, 1, 2, 4]]).T  # good, inverted, flat
    assert M.count_inverted(coords, cells) == 2
    assert M.count_inverted(coords.numpy(), cells.numpy()) == 2
    with pytest.raises(ValueError, match="tetrahedra"):
        M.count_inverted(coords, cells.T)


@pytest.mark.parametrize("shape", [(2, 5, 6), (2, 4, 5, 6)])
def test_random_flip_keeps_image_and_mask_together(shape):
    torch.manual_seed(0)
    image = torch.rand(shape)
    sample = {"image": image, "mask": image * 2, "other": image}
    seen = set()
    for _ in range(60):
        out = RandomFlip(keys=["image", "mask"])(sample)
        assert torch.equal(out["mask"], out["image"] * 2)
        assert torch.equal(out["other"], image)
        assert torch.equal(
            out["image"].flatten(1).sum(1), image.flatten(1).sum(1)
        ) or torch.allclose(
            out["image"].flatten(1).sum(1), image.flatten(1).sum(1)
        )  # the channels stay in place
        seen.add(tuple(out["image"].flatten()[:3].tolist()))
    assert len(seen) == 2 ** (len(shape) - 1)
    assert torch.equal(sample["image"], image)


def test_random_flip_settings(tmp_path):
    image = torch.rand(1, 4, 5)
    flip = RandomFlip(keys="image", axes=-1, p=1)
    assert torch.equal(flip({"image": image})["image"], image.flip(-1))
    save_pipeline(Pipeline([flip]), tmp_path / "flip.pt")
    loaded = load_pipeline(tmp_path / "flip.pt")
    assert torch.equal(loaded({"image": image})["image"], image.flip(-1))
    with pytest.raises(ValueError, match="between 0 and 1"):
        RandomFlip(keys="image", p=2)
    with pytest.raises(TypeError, match="Data"):
        RandomFlip(keys="image")({"image": Data(x=image)})
    with pytest.raises(ValueError, match="axes"):
        RandomFlip(keys=["image", "mask"])({"image": image, "mask": image[0]})


def make_graph(i):
    torch.manual_seed(i)
    return {
        "graph": Data(x=torch.rand(9, 2), y=torch.rand(9, 3) * torch.tensor([1.0, 10, 100]) + i)
    }


@pytest.mark.parametrize(
    "transforms",
    [
        lambda: [FitZScore(keys=["graph"], attr="y", per_channel=True)],
        lambda: [FitZScore(keys=["graph"], attr="y", channels=[0, 2])],
        lambda: [
            PowerScaling(0.5, keys=["graph"], attr="y"),
            ZScore(keys=["graph"], attr="x"),
            FitZScore(keys=["graph"], attr="y"),
            FitPCA(3, keys=["graph"], attr="y"),
        ],
    ],
)
def test_inverse_values_is_the_inverse_of_a_sample(transforms):
    pipeline = Pipeline(transforms()).fit(Dataset(make_graph, list(range(4))))
    sample = make_graph(7)
    values = pipeline(sample)["graph"].y
    before = values.clone()
    restored = pipeline.inverse_values(values, key="graph", attr="y")
    assert torch.allclose(restored, sample["graph"].y, rtol=1e-3, atol=1e-3)
    assert torch.equal(values, before)
    assert torch.equal(restored, pipeline.inverse(pipeline(sample))["graph"].y)


def test_inverse_values_of_a_tensor():
    data = [{"image": torch.rand(1, 4, 4) * 5 + i} for i in range(3)]
    pipeline = Pipeline([FitZScore(keys=["image"])]).fit(Dataset(data.__getitem__, [0, 1, 2]))
    restored = pipeline.inverse_values(pipeline(data[0])["image"], "image")
    assert torch.allclose(restored, data[0]["image"], atol=1e-4)


def test_inverse_values_reports_what_it_cannot_undo():
    class Whole(InvertibleOperation):
        def forward(self, x):
            return x

        inverse = forward

    pipeline = Pipeline([FitZScore(keys=["graph"], attr="y")])
    with pytest.raises(RuntimeError, match="not been fit"):
        pipeline.inverse_values(torch.rand(3), "graph", "y")
    with pytest.raises(ValueError, match="No transform changes 'x' of 'graph'"):
        pipeline.inverse_values(torch.rand(3), "graph", "x")
    whole = Pipeline([Transform(Whole(), keys=["graph"], attr="all")])
    with pytest.raises(ValueError, match="whole sample"):
        whole.inverse_values(torch.rand(3), "graph", "y")
