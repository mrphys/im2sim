"""Regression tests for the issues fixed before the 0.2.0 release."""

import io
import json
import warnings
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import torch_geometric.transforms as PygT
from torch_geometric.data import Batch, Data

from im2sim import transforms as T
from im2sim.configs import ImageConvBlockConfig
from im2sim.data import Pipeline
from im2sim.data.core import load_pipeline, save_pipeline
from im2sim.lab import graphs
from im2sim.layers import ImageConvBlock, TrilinearProjection
from im2sim.losses import DiceLoss, EdgeLengthDeviationLoss, TverskyLoss


def _ramp(shape, axis):
    """Image whose value at each voxel is its index along one axis."""
    return torch.meshgrid(*[torch.arange(float(n)) for n in shape], indexing="ij")[axis][None, None]


# --- 1. TrilinearProjection on pooled features ---


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("pool", [(1, 1, 1), (2, 2, 2), (8, 8, 8), (2, 4, 1)])
def test_projection_samples_pooled_features_at_the_right_place(pool, axis):
    shape, voxel_size = (32, 48, 64), 0.5
    voxels = torch.tensor([[15.0, 20.0, 40.0], [16.25, 24.0, 31.5]])
    projection = TrilinearProjection(image_shape=shape, voxel_size=voxel_size)
    out = projection(F.avg_pool3d(_ramp(shape, axis), pool), Data(coords=voxels * voxel_size))
    assert torch.allclose(out[:, 0], voxels[:, axis], atol=1e-4)


@pytest.mark.parametrize("kwargs", [{}, {"image_dim": 8, "image_shape": (8, 8, 8)}])
def test_projection_needs_exactly_one_image_size(kwargs):
    with pytest.raises(ValueError, match="either image_dim or image_shape"):
        TrilinearProjection(**kwargs)


# --- 2. Transforms and gradients, without changing the caller's data ---


@pytest.mark.parametrize("direction", ["forward", "inverse"])
@pytest.mark.parametrize("on_graph", [False, True])
def test_transforms_keep_gradients(direction, on_graph):
    weight = torch.ones(4, 3, requires_grad=True)
    value = weight * 2
    data = {"p": Data(x=value) if on_graph else value}
    transform = T.PowerScaling(
        0.5, preserve_sign=True, keys=["p"], attr="x" if on_graph else None, channels=[1]
    )
    out = getattr(transform, direction)(data)["p"]
    (out.x if on_graph else out).sum().backward()
    assert weight.grad is not None and weight.grad.isfinite().all()
    assert torch.equal(value, torch.full((4, 3), 2.0))


def test_in_place_augmentation_after_forward_does_not_reach_the_source():
    source = {
        "p": torch.ones(3),
        "img": torch.ones(3),
        "graph": Data(x=torch.ones(2, 1)),
        "nested": {"a": [torch.ones(2)]},
    }
    out = T.PowerScaling(0.5, preserve_sign=True, keys=["p"])(source)
    out["img"].mul_(2)
    out["graph"].x.mul_(2)
    out["nested"]["a"][0].mul_(2)
    assert source["img"].eq(1).all()
    assert source["graph"].x.eq(1).all()
    assert source["nested"]["a"][0].eq(1).all()


# --- 3. Fitting and saving pipelines ---


def test_saving_an_unfitted_pipeline_is_refused():
    pipeline = Pipeline([T.FitNorm(keys=["p"])])
    with pytest.raises(RuntimeError, match="Not fitted"):
        save_pipeline(pipeline, io.BytesIO())

    pipeline.transforms[0].fit([{"p": torch.linspace(0, 2, 5)}])
    buffer = io.BytesIO()
    save_pipeline(pipeline, buffer)
    buffer.seek(0)
    sample = {"p": torch.rand(3)}
    assert torch.allclose(load_pipeline(buffer)(sample)["p"], pipeline(sample)["p"])


@pytest.mark.parametrize("per_channel", [False, True])
@pytest.mark.parametrize("name", ["FitZScore", "FitNorm"])
def test_refitting_forgets_the_old_data(name, per_channel):
    def make():
        return getattr(T, name)(keys=["p"], per_channel=per_channel)

    old, new = torch.randn(20, 2), torch.randn(20, 2) * 3 + 10
    refitted, fresh = make(), make()
    refitted.fit([{"p": old}])
    refitted.fit([{"p": new}])
    fresh.fit([{"p": new}])
    assert torch.allclose(refitted({"p": new})["p"], fresh({"p": new})["p"])


# --- 4. Argument order of the overlap losses ---


@pytest.mark.parametrize("loss", [DiceLoss(), TverskyLoss()])
def test_swapped_arguments_raise(loss):
    truth = (torch.rand(1, 1, 8, 8) > 0.5).long()
    prediction = torch.rand(1, 1, 8, 8, requires_grad=True)
    with pytest.raises(ValueError, match="swapped"):
        loss(prediction, truth)
    loss(truth, prediction).backward()
    assert prediction.grad is not None


# --- 5. lab without the compiled add-ons ---


@pytest.mark.parametrize("connectivity", ["knn", "radius"])
def test_resample_does_not_use_the_compiled_graph_transforms(monkeypatch, connectivity):
    def unavailable(*args, **kwargs):
        raise ImportError("needs pyg-lib")

    monkeypatch.setattr(PygT, "KNNGraph", unavailable)
    monkeypatch.setattr(PygT, "RadiusGraph", unavailable)
    n = 30
    graph = Data(pos=torch.rand(n, 3), x=torch.rand(n, 2), edge_index=torch.randint(0, n, (2, 120)))
    out, _ = graphs.resample(graph, 0.5, connectivity=connectivity)
    assert out.edge_index.numel() > 0
    assert (out.edge_index[0] != out.edge_index[1]).all()


# --- 6. ReLU before a sigmoid or softmax ---


@pytest.mark.parametrize("out_activation", ["sigmoid", "softmax"])
def test_relu_before_out_activation_warns(out_activation):
    cfg = ImageConvBlockConfig(depth=1, activation="ReLU", out_activation=out_activation)
    with pytest.warns(UserWarning, match="activation=None"):
        ImageConvBlock(1, 2, 3, cfg)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ImageConvBlock(1, 2, 3, cfg.mod(activation=None))


def test_hvsmr_tutorial_output_blocks_have_no_relu():
    path = Path(__file__).parents[2] / "tools/docs/tutorials/seg_tutorial_hvsmr.ipynb"
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    heads = [
        "".join(c["source"]).split("out_block_cfg=")[1].split("out_activation")[0]
        for c in cells
        if c["cell_type"] == "code" and "out_block_cfg=" in "".join(c["source"])
    ]
    assert len(heads) == 2
    assert all("activation=None" in head for head in heads)


# --- 8. Edge length deviation per graph ---


def _triangle(scale=1.0, n_edges=3):
    coords = torch.tensor([[0.0, 0, 0], [1, 0, 0], [0.5, 0.9, 0]]) * scale
    edges = torch.tensor([[0, 1, 2], [1, 2, 0]])[:, :n_edges]
    return Data(coords=coords, edge_index=edges, num_nodes=3)


def test_edge_length_deviation_is_the_mean_over_graphs():
    loss = EdgeLengthDeviationLoss(supervised=False)
    a, b = _triangle(), _triangle(3.0)
    b.coords[2] += 1
    expected = (loss(None, a) + loss(None, b)) / 2
    assert torch.allclose(loss(None, Batch.from_data_list([a, b])), expected)


@pytest.mark.parametrize("supervised", [False, True])
@pytest.mark.parametrize("n_edges", [0, 1])
def test_edge_length_deviation_is_finite_with_too_few_edges(n_edges, supervised):
    batch = Batch.from_data_list([_triangle(), _triangle(n_edges=n_edges)])
    batch.coords.requires_grad_(True)
    value = EdgeLengthDeviationLoss(supervised=supervised)(batch.clone(), batch)
    value.backward()
    assert value.isfinite() and batch.coords.grad.isfinite().all()
