"""Regression tests for the issues fixed before the 0.2.0 release."""

import io
import warnings

import pytest
import torch
import torch.nn.functional as F
import torch_geometric.transforms as PygT
from torch_geometric.data import Batch, Data

from im2sim import transforms as T
from im2sim.configs import (
    GraphConvBlockConfig,
    ImageConvBlockConfig,
    LayerConfig,
    SimpleGraphDecoderConfig,
    StructVNConfig,
)
from im2sim.data import Pipeline
from im2sim.data.core import load_pipeline, save_pipeline
from im2sim.lab import graphs
from im2sim.layers import (
    FeatureRasterizer,
    ImageConvBlock,
    MaskRasterizer,
    TrilinearProjection,
)
from im2sim.losses import (
    AspectRatioLoss,
    DiceLoss,
    EdgeLengthDeviationLoss,
    FaceNormalLoss,
    TverskyLoss,
)
from im2sim.models import Im2SimBase, SimpleGraphDecoder, StructVNDecoder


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


def test_image_dim_is_deprecated():
    with pytest.warns(FutureWarning, match="image_shape"):
        old = TrilinearProjection(image_dim=8)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        new = TrilinearProjection(image_shape=(8, 8, 8))
    features, graph = torch.rand(1, 2, 8, 8, 8), Data(coords=torch.rand(5, 3) * 7)
    assert torch.allclose(old(features, graph), new(features, graph), atol=1e-5)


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


def test_power_scaling_preserves_sign_by_default():
    out = T.PowerScaling(0.5, keys=["p"])({"p": torch.tensor([-4.0, 9.0])})["p"]
    assert torch.allclose(out, torch.tensor([-2.0, 3.0]), atol=1e-3)
    with pytest.raises(TypeError, match="keys"):
        T.PowerScaling(0.5)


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


def _random_mesh(n, scale):
    cells = torch.stack([torch.randperm(n)[:4] for _ in range(2 * n)], dim=1)
    return Data(
        coords=torch.rand(n, 3) * scale,
        edge_index=torch.randint(0, n, (2, 4 * n)),
        cell_index=cells,
        face_index=cells[:3],
        num_nodes=n,
    )


@pytest.mark.parametrize("supervised", [False, True])
@pytest.mark.parametrize(
    "make_loss",
    [
        EdgeLengthDeviationLoss,
        lambda supervised: AspectRatioLoss("cell_index", supervised=supervised),
        lambda supervised: FaceNormalLoss("face_index", supervised=supervised),
    ],
    ids=["edge_length", "aspect_ratio", "face_normal"],
)
def test_mesh_losses_average_over_the_graphs(make_loss, supervised):
    torch.manual_seed(0)
    true = [_random_mesh(10, 1.0), _random_mesh(40, 5.0), _random_mesh(20, 0.1)]
    pred = [t.clone() for t in true]
    for p in pred:
        p.coords = p.coords * (torch.rand_like(p.coords) + 0.5)
    loss = make_loss(supervised=supervised)
    expected = torch.stack([loss(t, p).squeeze() for t, p in zip(true, pred, strict=True)]).mean()
    batched = loss(Batch.from_data_list(true), Batch.from_data_list(pred)).squeeze()
    assert torch.allclose(batched, expected)


def test_a_good_mesh_does_not_hide_a_bad_one():
    regular = torch.tensor([[1.0, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    stretched = regular * torch.tensor([1.0, 1, 5])
    cells = torch.arange(4)[:, None]
    good, bad = (Data(coords=c, cell_index=cells, num_nodes=4) for c in (regular, stretched))
    # one mesh improves on its target, the other gets worse by the same amount
    true, pred = Batch.from_data_list([bad, good]), Batch.from_data_list([good, bad])
    assert AspectRatioLoss("cell_index")(true, pred) > 0.01


# --- 7. The model appends the rasterized graph to the image ---


class _Encoder(torch.nn.Module):
    """Records what it is given."""

    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels
        self.seen = []

    def forward(self, image):
        self.seen.append(image)
        return image


class _Shift(torch.nn.Module):
    """Moves every node by 3 voxels."""

    def forward(self, in_graph, projected_features):
        out = in_graph.clone()
        out.coords = out.coords + 3
        return out


def _rasterizing_model(in_channels, rasterizer=None, n_iters=2):
    encoder = _Encoder(in_channels)
    model = Im2SimBase(
        image_shape=(8, 8, 8),
        image_encoder=encoder,
        graph_decoder=_Shift(),
        projections=TrilinearProjection(image_shape=(8, 8, 8)),
        rasterizer=rasterizer or MaskRasterizer(),
        n_iters=n_iters,
    )
    return model, encoder


@pytest.mark.parametrize("n_channels", [1, 2])
def test_image_channels_survive_every_iteration(n_channels):
    model, encoder = _rasterizing_model(n_channels + 1)
    image = torch.rand(1, n_channels, 8, 8, 8)
    model(image, Data(x=torch.rand(1, 1), coords=torch.full((1, 3), 2.0)))

    assert len(encoder.seen) == 2
    for i, seen in enumerate(encoder.seen):  # the mask follows the graph, from the first pass on
        assert torch.equal(seen[:, :-1], image)
        centre = 2 + 3 * i
        assert seen[0, -1].sum() == 27 and seen[0, -1, centre, centre, centre] == 1


def test_missing_image_is_empty_apart_from_the_rasterized_graph():
    graph = Data(x=torch.ones(1, 2), coords=torch.full((1, 3), 2.0))
    for rasterizer, n_drawn in ((MaskRasterizer(), 1), (FeatureRasterizer(), 2)):
        model, encoder = _rasterizing_model(3, rasterizer, n_iters=1)
        model(None, graph)
        assert encoder.seen[0].shape == (1, 3, 8, 8, 8)
        assert encoder.seen[0][:, :-n_drawn].eq(0).all()
        assert encoder.seen[0][:, -n_drawn:].eq(1).any()


def test_reserving_a_channel_for_the_rasterizer_raises():
    model, _ = _rasterizing_model(2)
    graph = Data(x=torch.rand(1, 1), coords=torch.full((1, 3), 2.0))
    with pytest.raises(ValueError, match="no channel should be reserved"):
        model(torch.rand(1, 2, 8, 8, 8), graph)


# --- 11. Scaled coordinates in the graph decoders ---


def _decoder(kind, protocol="update", conv="GATConv", **kwargs):
    kwargs = {"protocol": protocol, "pred_feature_key": "coords", **kwargs}
    if kind == "struct_vn":
        cfg = StructVNConfig(hidden_channels=16, n_blocks=1, conv_cfg=LayerConfig(conv), **kwargs)
        return StructVNDecoder(2, 3, cfg, ["wall_index"], graph_channels=2)
    block_cfg = GraphConvBlockConfig(depth=1, conv_cfg=LayerConfig(conv))
    cfg = SimpleGraphDecoderConfig(block_cfg=block_cfg, **kwargs)
    return SimpleGraphDecoder(2, 3, cfg, graph_channels=2)


def _decoder_graph(n=20, scale=100.0):
    return Data(
        x=torch.rand(n, 2),
        coords=torch.rand(n, 3) * scale,
        edge_index=torch.randint(0, n, (2, 60)),
        wall_index=torch.arange(10),
    )


@pytest.mark.parametrize("protocol", ["update", "predict"])
@pytest.mark.parametrize("kind", ["simple", "struct_vn"])
def test_coord_scale_matches_scaling_the_graph_by_hand(kind, protocol):
    plain = _decoder(kind, protocol, coord_scale=None).eval()
    scaled = _decoder(kind, protocol, coord_scale=50.0).eval()
    scaled.load_state_dict(plain.state_dict())

    graph = _decoder_graph()
    by_hand = graph.clone()
    by_hand.coords = by_hand.coords / 50.0
    out = scaled(graph)
    expected = plain(by_hand)
    assert torch.allclose(out.coords, expected.coords * 50.0, rtol=1e-4, atol=1e-3)
    assert torch.allclose(out.x, expected.x)


def test_coord_scale_is_checked():
    with pytest.raises(ValueError, match="pred_feature_key"):
        _decoder("simple", pred_feature_key="y", coord_scale=50.0)
    with pytest.raises(ValueError, match="positive"):
        _decoder("simple", coord_scale=0.0)
    with pytest.raises(ValueError, match="'auto'"):
        _decoder("simple", coord_scale="image")


@pytest.mark.parametrize("protocol", ["update", "predict"])
@pytest.mark.parametrize("kind", ["simple", "struct_vn"])
def test_coords_are_scaled_per_graph_by_default(kind, protocol):
    decoder = _decoder(kind, protocol).eval()
    small, large = _decoder_graph(scale=2.0), _decoder_graph(scale=100.0)
    batched = decoder(Batch.from_data_list([small, large])).coords.split(20)

    for graph, together in zip((small, large), batched, strict=True):
        by_hand = _decoder(kind, protocol, coord_scale=graph.coords.abs().max().item()).eval()
        by_hand.load_state_dict(decoder.state_dict())
        expected = by_hand(graph).coords
        assert torch.allclose(decoder(graph).coords, expected, rtol=1e-4, atol=1e-4)
        assert torch.allclose(together, expected, rtol=1e-4, atol=1e-3)

    # the units of the coordinates do not matter
    metres = large.clone()
    metres.coords = metres.coords / 1000
    assert torch.allclose(decoder(metres).coords * 1000, batched[1], rtol=1e-3, atol=1e-2)


def test_default_coord_scale_handles_zero_coords_and_other_features():
    graph = _decoder_graph()
    graph.coords = torch.zeros(20, 3)
    assert _decoder("simple")(graph).coords.isfinite().all()
    assert _decoder("simple", pred_feature_key="y")(graph).y.shape == (20, 3)


@pytest.mark.parametrize("conv", ["GATConv", "SAGEConv", "GCNConv"])
@pytest.mark.parametrize("kind", ["simple", "struct_vn"])
def test_zero_init_starts_at_the_input_graph_and_still_trains(kind, conv):
    torch.manual_seed(0)
    decoder = _decoder(kind, conv=conv, coord_scale=50.0, zero_init=True)
    graph = _decoder_graph()
    assert torch.equal(decoder(graph).coords, graph.coords)

    target = graph.coords + 5
    optimiser = torch.optim.Adam(decoder.parameters(), lr=1e-2)
    for _ in range(30):
        optimiser.zero_grad()
        loss = (decoder(graph).coords - target).pow(2).mean()
        loss.backward()
        optimiser.step()
    assert loss < 5  # 25 at the start


# --- 12. Mixed precision ---

AMP = [
    pytest.param("cpu", torch.bfloat16, id="cpu-bfloat16"),
    *(
        pytest.param(
            "cuda",
            dtype,
            id=f"cuda-{name}",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
        )
        for name, dtype in (("float16", torch.float16), ("bfloat16", torch.bfloat16))
    ),
]


@pytest.mark.parametrize(("device", "dtype"), AMP)
def test_projection_accepts_half_precision_features(device, dtype):
    features = torch.rand(1, 4, 8, 8, 8, device=device)
    graph = Data(coords=torch.rand(5, 3, device=device) * 7)
    projection = TrilinearProjection(image_shape=(8, 8, 8))
    out = projection(features.to(dtype), graph)
    assert torch.allclose(out.float(), projection(features, graph), atol=0.02)


@pytest.mark.parametrize("coord_scale", [None, 50.0, "auto"])
@pytest.mark.parametrize("kind", ["simple", "struct_vn"])
@pytest.mark.parametrize(("device", "dtype"), AMP)
def test_decoders_train_under_autocast(device, dtype, kind, coord_scale):
    decoder = _decoder(kind, coord_scale=coord_scale).to(device)
    graph = _decoder_graph().to(device)
    with torch.autocast(device, dtype=dtype):
        out = decoder(graph)
    assert out.coords.dtype == torch.float32
    (out.coords - graph.coords).mean().backward()
    grads = [p.grad for p in decoder.parameters() if p.grad is not None]
    assert grads and all(g.isfinite().all() for g in grads)
