"""Random transforms for training. Written before the transforms, from the behaviour that users should get."""

import itertools

import pytest
import torch
from torch_geometric.data import Data

from im2sim.data import DataLoader, Dataset, Pipeline, load_pipeline, save_pipeline
from im2sim.hybrid import sample_image
from im2sim.transforms import (
    RandomAffine,
    RandomBiasField,
    RandomBlur,
    RandomContrast,
    RandomCoordNoise,
    RandomCrop,
    RandomElastic,
    RandomFlip,
    RandomGamma,
    RandomLowResolution,
    RandomNoise,
)

SHAPES = {2: (40, 48), 3: (32, 36, 40)}
VOXEL_SIZES = {2: [1.0, (0.7, 1.6)], 3: [1.0, (0.8, 1.0, 2.5)]}
CASES = [(rank, voxel_size) for rank in SHAPES for voxel_size in VOXEL_SIZES[rank]]
TETRAHEDRA = ((0, 1, 3, 7), (0, 3, 2, 7), (0, 2, 6, 7), (0, 6, 4, 7), (0, 4, 5, 7), (0, 5, 1, 7))


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def per_axis(voxel_size, rank):
    return torch.tensor(voxel_size if isinstance(voxel_size, tuple) else (voxel_size,) * rank)


def position_image(shape, voxel_size=1.0):
    """An image with one channel per axis, whose values are the positions of the voxels."""
    axes = [
        torch.arange(n) * v for n, v in zip(shape, per_axis(voxel_size, len(shape)), strict=True)
    ]
    return torch.stack(torch.meshgrid(*axes, indexing="ij")).float()


def nodes_in(shape, voxel_size=1.0, n=200, part=0.35):
    """Random nodes in the middle part of an image."""
    size = torch.tensor(shape) * per_axis(voxel_size, len(shape))
    return (0.5 + part * (torch.rand(n, len(shape)) - 0.5)) * size


def read(image, coords, voxel_size=1.0):
    return sample_image(image[None], Data(coords=coords), image.shape[1:], voxel_size)


def smooth_image(shape):
    """A bright ball on a dark background, away from the centre, between 0 and 1."""
    grid = position_image(shape)
    centre = torch.tensor(shape).view(-1, *[1] * len(shape)) * 0.45
    distance = (grid - centre).norm(dim=0, keepdim=True)
    return torch.sigmoid((min(shape) * 0.22 - distance) / 1.5)


def box_mesh(shape, n=5, part=0.5):
    """Nodes of a regular tetrahedral mesh in the middle of an image, with its tetrahedra."""
    steps = torch.linspace(0.5 - part / 2, 0.5 + part / 2, n)
    grid = torch.stack(torch.meshgrid(steps, steps, steps, indexing="ij"), -1).view(-1, 3)
    index = torch.arange(n**3).view(n, n, n)
    corners = [
        index[i : n - 1 + i, j : n - 1 + j, k : n - 1 + k].flatten()
        for i, j, k in itertools.product((0, 1), repeat=3)
    ]
    cells = torch.cat([torch.stack([corners[c] for c in cell]) for cell in TETRAHEDRA], dim=1)
    return grid * torch.tensor(shape), cells


def volumes(coords, cells):
    a, b, c, d = coords[cells]
    return (torch.linalg.cross(b - a, c - a) * (d - a)).sum(-1) / 6


def spatial_transforms(keys, voxel_size=1.0, **options):
    return {
        "affine": RandomAffine(
            keys=keys,
            rotation=20,
            translation=2,
            scale=(0.9, 1.1),
            voxel_size=voxel_size,
            **options,
        ),
        "elastic": RandomElastic(
            keys=keys, magnitude=2.0, spacing=12.0, voxel_size=voxel_size, **options
        ),
    }


# --- The image, the mask and the mesh stay together ---


@pytest.mark.parametrize("rank, voxel_size", CASES)
@pytest.mark.parametrize("kind", ["affine", "elastic"])
def test_mesh_stays_on_the_image(kind, rank, voxel_size):
    image = position_image(SHAPES[rank], voxel_size)
    coords = nodes_in(SHAPES[rank], voxel_size)
    transform = spatial_transforms(["image", "graph"], voxel_size)[kind]
    for _ in range(5):
        out = transform({"image": image, "graph": Data(coords=coords)})
        assert out["image"].shape == image.shape
        assert (out["graph"].coords - coords).abs().max() > 0.05
        found = read(out["image"], out["graph"].coords, voxel_size)
        tolerance = 2e-3 if kind == "affine" else 0.15  # the elastic image is interpolated
        assert (found - coords).abs().max() < tolerance


@pytest.mark.parametrize("rank, voxel_size", CASES)
def test_flipped_and_cropped_mesh_stays_on_the_image(rank, voxel_size):
    image = position_image(SHAPES[rank], voxel_size)
    coords = nodes_in(SHAPES[rank], voxel_size, part=0.2)
    size = tuple(n - 8 for n in SHAPES[rank])
    flip = RandomFlip(keys=["image", "graph"], voxel_size=voxel_size)
    crop = RandomCrop(keys=["image", "graph"], size=size, voxel_size=voxel_size)
    moved = {"flip": 0, "crop": 0}
    for _ in range(12):
        for name, transform in (("flip", flip), ("crop", crop)):
            out = transform({"image": image, "graph": Data(coords=coords)})
            moved[name] += not torch.equal(out["graph"].coords, coords)
            found = read(out["image"], out["graph"].coords, voxel_size)
            assert torch.allclose(found, coords, atol=1e-3)
    assert min(moved.values()) > 0


@pytest.mark.parametrize("rank", [2, 3])
@pytest.mark.parametrize("kind", ["affine", "elastic"])
def test_mask_stays_on_the_image_and_keeps_its_labels(kind, rank):
    image = smooth_image(SHAPES[rank])
    labels = (image > 0.5).long() * 3 + (image > 0.9).long() * 4  # 0, 3 and 7
    sample = {"image": image, "labels": labels, "mask": (image > 0.5).float(), "bool": image > 0.5}
    transform = spatial_transforms(list(sample), mask_keys=["labels", "mask", "bool"])[kind]
    for _ in range(5):
        out = transform(sample)
        assert out["labels"].dtype == torch.long and out["bool"].dtype == torch.bool
        assert set(out["labels"].unique().tolist()) <= {0, 3, 7}
        assert set(out["mask"].unique().tolist()) <= {0.0, 1.0}
        assert torch.equal(out["mask"] > 0.5, out["bool"])
        expected = out["image"] > 0.5
        overlap = 2 * (expected & out["bool"]).sum() / (expected.sum() + out["bool"].sum())
        assert overlap > 0.93
        assert not torch.equal(out["bool"], sample["bool"])


# --- RandomAffine ---


def test_rotation_keeps_distances_and_turns_vectors():
    coords = nodes_in(SHAPES[3])
    start, end = torch.arange(0, 100), torch.arange(100, 200)
    vectors = torch.zeros(200, 3)
    vectors[start] = coords[end] - coords[start]
    pressure = torch.rand(200, 1)
    graph = Data(
        coords=coords, y=torch.cat([vectors, pressure], 1), force=vectors, x=coords.clone()
    )
    transform = RandomAffine(
        keys="graph", rotation=40, vectors={"y": [0, 1, 2], "force": [0, 1, 2]}
    )
    out = transform({"graph": graph})["graph"]
    assert torch.allclose(torch.pdist(out.coords), torch.pdist(coords), atol=1e-3)
    expected = out.coords[end] - out.coords[start]
    assert not torch.allclose(expected, vectors[start], atol=0.1)
    assert torch.allclose(out.y[start, :3], expected, atol=1e-3)
    assert torch.allclose(out.force[start], expected, atol=1e-3)
    assert torch.equal(out.y[:, 3:], pressure)
    assert torch.equal(out.x, coords)  # only what is named changes
    assert torch.allclose(out.coords.mean(0), coords.mean(0), atol=1e-3)  # about its own centre


def test_rotation_about_one_axis():
    coords = nodes_in(SHAPES[3]) - torch.tensor(SHAPES[3]) / 2
    angles = []
    for _ in range(40):
        out = RandomAffine(keys="graph", rotation=(0, 0, 20))({"graph": Data(coords=coords)})
        new = out["graph"].coords
        assert torch.allclose(new[:, 2], coords[:, 2], atol=1e-4)
        a, b = (coords - coords.mean(0))[:, :2], (new - new.mean(0))[:, :2]
        cross = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum()
        angles.append(torch.rad2deg(torch.atan2(cross, (a * b).sum())).item())
    assert max(map(abs, angles)) <= 20.01
    assert max(angles) > 10 and min(angles) < -10


def test_translation_and_scale_stay_in_their_range():
    coords = nodes_in(SHAPES[3])
    shifts, scales = [], []
    move = RandomAffine(keys="graph", rotation=0, translation=(0, 2, 5))
    zoom = RandomAffine(keys="graph", rotation=0, scale=(0.8, 1.1))
    for _ in range(60):
        shift = move({"graph": Data(coords=coords)})["graph"].coords - coords
        assert torch.allclose(shift, shift[:1].expand_as(shift), atol=1e-4)
        shifts.append(shift[0])
        new = zoom({"graph": Data(coords=coords)})["graph"].coords
        ratio = torch.cdist(new, new).sum() / torch.cdist(coords, coords).sum()
        scales.append(ratio.item())
    largest = torch.stack(shifts).abs().amax(0)
    assert largest[0] < 1e-4 and 1.2 < largest[1] < 2.001 and 3 < largest[2] < 5.001
    assert 0.799 < min(scales) < 0.87 and 1.03 < max(scales) < 1.101


def test_vectors_are_turned_but_not_scaled():
    vectors = torch.randn(200, 3)
    graph = Data(coords=nodes_in(SHAPES[3]), velocity=vectors)
    transform = RandomAffine(
        keys="graph", rotation=30, scale=(1.5, 1.6), vectors={"velocity": [0, 1, 2]}
    )
    out = transform({"graph": graph})["graph"].velocity
    assert torch.allclose(out.norm(dim=1), vectors.norm(dim=1), atol=1e-4)
    assert not torch.allclose(out, vectors, atol=0.05)


def test_image_turns_about_its_centre():
    shape = (31, 33, 35)
    image = position_image(shape)
    out = RandomAffine(keys="image", rotation=45)({"image": image})["image"]
    middle = tuple(n // 2 for n in shape)
    assert torch.allclose(out[(slice(None), *middle)], torch.tensor(middle).float(), atol=1e-3)
    assert not torch.allclose(out, image)


@pytest.mark.parametrize("kind", ["affine", "elastic"])
def test_outside_of_the_image_is_filled(kind):
    image = torch.stack([torch.full((20, 20), 5.0), torch.full((20, 20), 9.0)])
    image[0, 10, 10], image[1, 10, 10] = -3, 2
    sample = {"image": image, "mask": torch.ones(1, 20, 20)}
    transforms = {
        "affine": lambda **o: RandomAffine(rotation=0, translation=(15, 0), **o),
        "elastic": lambda **o: RandomElastic(magnitude=4, spacing=20, **o),
    }
    for fill, expected in ((None, [-3.0, 2.0]), (7.0, [7.0, 7.0])):
        transform = transforms[kind](keys=["image", "mask"], mask_keys=["mask"], fill=fill)
        n_checked = 0
        for _ in range(20):
            out = transform(sample)
            # two voxels away from the image, where nothing of it is mixed in
            far = -torch.nn.functional.max_pool2d(out["mask"], 5, 1, 2)[0] == 0
            n_checked += far.sum()
            for channel, value in enumerate(expected):
                assert torch.allclose(out["image"][channel][far], torch.tensor(value), atol=1e-4)
        assert n_checked > 0


# --- RandomElastic ---


@pytest.mark.parametrize("with_image", [True, False])
def test_elastic_deformation_never_folds_the_mesh(with_image):
    coords, cells = box_mesh(SHAPES[3])
    before = volumes(coords, cells)
    assert (before.sign() == before.sign()[0]).all()
    sample = {"graph": Data(coords=coords)}
    if with_image:
        sample["image"] = smooth_image(SHAPES[3])
    transform = RandomElastic(keys=list(sample), magnitude=2.4, spacing=12)
    for _ in range(20):
        after = volumes(transform(sample)["graph"].coords, cells)
        assert (after.sign() == before.sign()).all()


def test_elastic_deformation_has_the_right_size():
    coords = nodes_in(SHAPES[3], n=1000, part=1.2)  # some nodes are outside the image
    transform = RandomElastic(keys="graph", magnitude=3, spacing=16)
    largest = 0
    for _ in range(10):
        moved = transform({"graph": Data(coords=coords)})["graph"].coords - coords
        assert moved.isfinite().all()
        assert moved.abs().max() <= 3.001
        assert moved.std(0).min() > 0.05  # not one shift for all
        largest = max(largest, moved.abs().max().item())
    assert largest > 1


def test_elastic_deformation_is_smooth():
    line = torch.zeros(400, 3)
    line[:, 0] = torch.linspace(0, 40, 400)
    out = RandomElastic(keys="graph", magnitude=3, spacing=15)({"graph": Data(coords=line)})
    steps = (out["graph"].coords - line).diff(dim=0).abs().max()
    assert steps < 0.1  # the nodes are 0.1 apart


def test_elastic_deformation_that_could_fold_is_refused():
    with pytest.raises(ValueError, match="spacing"):
        RandomElastic(keys="image", magnitude=8, spacing=10)
    with pytest.raises(TypeError):  # results of a simulation would no longer be true
        RandomElastic(keys="graph", vectors={"y": [0, 1, 2]})


# --- RandomFlip on meshes ---


def test_flip_turns_vectors_and_keeps_the_cells_the_right_way_round():
    coords, cells = box_mesh(SHAPES[3])
    face = cells[:3]
    velocity = torch.randn(len(coords), 3)
    graph = Data(coords=coords, volume_cell_index=cells, wall_cell_index=face, face=face)
    graph.y = torch.cat([velocity, torch.rand(len(coords), 1)], 1)
    before = volumes(coords, cells)
    for axis in range(3):
        flip = RandomFlip(keys="graph", axes=axis + 1, p=1, vectors={"y": [0, 1, 2]})
        out = flip({"graph": graph})["graph"]
        sign = torch.ones(3)
        sign[axis] = -1
        assert torch.allclose(
            out.coords - out.coords.mean(0), (coords - coords.mean(0)) * sign, atol=1e-3
        )
        assert torch.allclose(out.y, graph.y * torch.cat([sign, torch.ones(1)]))
        assert torch.allclose(volumes(out.coords, out.volume_cell_index), before, rtol=1e-3)
        for name in ("wall_cell_index", "face"):
            a, b, c = coords[face]
            normal = torch.linalg.cross(b - a, c - a) * sign  # the mirror image of the normal
            a, b, c = out.coords[out[name]]
            assert torch.allclose(torch.linalg.cross(b - a, c - a), normal, atol=1e-2)
    twice = RandomFlip(keys="graph", axes=(1, 2), p=1)({"graph": graph})["graph"]
    assert torch.equal(twice.volume_cell_index, cells)  # two flips are a rotation


# --- RandomCrop ---


def test_crop_takes_the_same_part_of_everything():
    image = position_image(SHAPES[3])
    sample = {
        "image": image,
        "mask": (image[:1] > 15).long(),
        "graph": Data(coords=nodes_in(SHAPES[3])),
    }
    crop = RandomCrop(keys=["image", "mask", "graph"], size=(16, 20, None))
    corners = set()
    for _ in range(30):
        out = crop(sample)
        assert out["image"].shape == (3, 16, 20, 40)
        assert torch.equal(out["mask"], (out["image"][:1] > 15).long())
        assert out["graph"].num_nodes == 200
        corner = out["image"][:, 0, 0, 0]
        assert torch.allclose(out["graph"].coords + corner, sample["graph"].coords, atol=1e-4)
        assert corner[0] <= 16 and corner[1] <= 16 and corner[2] == 0
        corners.add(tuple(corner.tolist()))
    assert len(corners) > 15
    assert RandomCrop(keys="image", size=8)(sample)["image"].shape == (3, 8, 8, 8)
    assert torch.equal(RandomCrop(keys="image", size=SHAPES[3])(sample)["image"], image)


def test_crop_errors():
    with pytest.raises(ValueError, match="larger"):
        RandomCrop(keys="image", size=50)({"image": torch.rand(1, 40, 60)})
    with pytest.raises(ValueError, match="image"):
        RandomCrop(keys="graph", size=8)({"graph": Data(coords=torch.rand(4, 3))})
    with pytest.raises(ValueError, match="size"):
        RandomCrop(keys="image", size=0)


# --- Rules for all spatial transforms ---


def test_graphs_with_pos():
    points = nodes_in(SHAPES[3])
    sample = {"pos": Data(pos=points), "both": Data(pos=points, coords=points.clone())}
    for transform in (
        RandomAffine(keys=["pos", "both"], rotation=30),
        RandomElastic(keys=["pos", "both"]),
        RandomFlip(keys=["pos", "both"], p=1),
    ):
        out = transform(sample)
        assert "coords" not in out["pos"]
        assert not torch.allclose(out["pos"].pos, points, atol=0.01)
        assert torch.allclose(out["both"].pos, out["pos"].pos, atol=1e-4)
        assert torch.allclose(out["both"].coords, out["pos"].pos, atol=1e-4)


def test_vectors_may_be_in_some_of_the_graphs_only():
    coords = nodes_in(SHAPES[3])
    sample = {"a": Data(coords=coords, y=coords.clone()), "b": Data(coords=coords)}
    for make in (RandomAffine, RandomFlip):
        assert make(keys=["a", "b"], vectors={"y": [0, 1, 2]})(sample)["b"].num_nodes == 200
        with pytest.raises(KeyError, match="velocty"):
            make(keys=["a", "b"], vectors={"velocty": [0, 1, 2]})(sample)
        with pytest.raises(ValueError, match="vectors"):
            make(keys=["a", "b"], vectors={"y": [0, 1]})(sample)


@pytest.mark.parametrize("make", [RandomAffine, RandomElastic])
def test_mistakes_in_spatial_transforms_are_explained(make):
    image = torch.rand(1, 20, 20)
    with pytest.raises(ValueError, match="mask_keys"):
        make(keys=["image"], mask_keys=["mask"])
    with pytest.raises(ValueError, match="mask_keys"):  # labels must not be averaged
        make(keys=["labels"])({"labels": torch.ones(1, 20, 20, dtype=torch.long)})
    with pytest.raises(ValueError, match="size"):
        make(keys=["image", "other"])({"image": image, "other": torch.rand(1, 20, 24)})
    with pytest.raises(ValueError, match="coords"):
        make(keys=["image", "graph"])({"image": image, "graph": Data(coords=torch.rand(5, 3))})
    with pytest.raises(TypeError, match="Data"):
        make(keys=["graph"])({"graph": Data(x=torch.rand(5, 3))})
    with pytest.raises(ValueError, match="voxel_size"):
        make(keys=["image"], voxel_size=(1, 1, 2))({"image": image})


def test_wrong_settings_are_refused():
    for settings in ({"rotation": -5}, {"translation": -1}, {"scale": (0, 1)}, {"scale": (1.2, 1)}):
        with pytest.raises(ValueError, match=next(iter(settings))):
            RandomAffine(keys="image", **settings)
    with pytest.raises(ValueError, match="rotation"):  # a 2D image has one angle
        RandomAffine(keys="image", rotation=(5, 5, 5))({"image": torch.rand(1, 20, 20)})
    for make, name in (
        (RandomNoise, "std"),
        (RandomContrast, "contrast"),
        (RandomContrast, "brightness"),
        (RandomBiasField, "strength"),
        (RandomBlur, "sigma"),
        (RandomCoordNoise, "std"),
        (RandomElastic, "magnitude"),
    ):
        with pytest.raises(ValueError, match=name):
            make(keys="image", **{name: -0.1})
    with pytest.raises(ValueError, match="contrast"):
        RandomContrast(keys="image", contrast=1.5)
    with pytest.raises(ValueError, match="gamma"):
        RandomGamma(keys="image", gamma=(0, 1))
    with pytest.raises(ValueError, match="factor"):
        RandomLowResolution(keys="image", factor=0.5)


# --- Brightness and sharpness of images ---

INTENSITY = {
    "noise": lambda **o: RandomNoise(keys=["image"], std=0.3, **o),
    "contrast": lambda **o: RandomContrast(keys=["image"], contrast=0.4, brightness=0.3, **o),
    "gamma": lambda **o: RandomGamma(keys=["image"], gamma=(0.5, 2), **o),
    "bias": lambda **o: RandomBiasField(keys=["image"], strength=0.4, **o),
    "blur": lambda **o: RandomBlur(keys=["image"], sigma=2, **o),
    "resolution": lambda **o: RandomLowResolution(keys=["image"], factor=3, **o),
}


@pytest.mark.parametrize("rank", [2, 3])
@pytest.mark.parametrize("name", INTENSITY)
def test_intensity_transforms_only_change_the_values_of_the_image(name, rank):
    image = torch.cat([smooth_image(SHAPES[rank]), 100 * torch.rand(1, *SHAPES[rank]) - 50])
    sample = {"image": image, "mask": image > 0.5}
    out = INTENSITY[name]()(sample)
    assert out["image"].shape == image.shape and out["image"].dtype == torch.float32
    assert out["image"].isfinite().all()
    assert not torch.allclose(out["image"], image)
    assert torch.equal(out["mask"], sample["mask"])
    with pytest.raises(TypeError, match="float"):
        INTENSITY[name]()({"image": torch.ones(1, *SHAPES[rank], dtype=torch.long)})


@pytest.mark.parametrize("name", [name for name in INTENSITY if name != "contrast"])
def test_a_constant_image_stays_constant(name):
    image = torch.full((1, 16, 18), 3.0)
    assert torch.allclose(INTENSITY[name]()({"image": image})["image"], image, atol=1e-4)


@pytest.mark.parametrize("name", ["blur", "resolution"])
@pytest.mark.parametrize("rank", [2, 3])
def test_blurred_images_stay_in_place(name, rank):
    image = smooth_image(SHAPES[rank])
    grid = position_image(SHAPES[rank])
    centre = (grid * image).flatten(1).sum(1) / image.sum()
    detail = image.diff(dim=1).abs().sum()
    for _ in range(10):
        out = INTENSITY[name]()({"image": image})["image"]
        new_centre = (grid * out).flatten(1).sum(1) / out.sum()
        assert (new_centre - centre).abs().max() < 0.1
        assert out.max() <= image.max() + 1e-4 and out.min() >= image.min() - 1e-4
        assert out.diff(dim=1).abs().sum() <= detail * 1.001


def test_noise_is_relative_to_the_contrast_of_the_image():
    for size in (1.0, 500.0):
        image = size * torch.randn(1, 60, 60)
        levels = []
        for _ in range(60):
            noise = RandomNoise(keys="image", std=0.2)({"image": image})["image"] - image
            levels.append((noise.std() / image.std()).item())
            assert noise.mean().abs() < 0.02 * size
        assert max(levels) < 0.22 and max(levels) > 0.13 and min(levels) < 0.06


def test_contrast_and_brightness():
    image = 10 + 4 * torch.randn(1, 50, 50)
    ratios, shifts = [], []
    for _ in range(80):
        out = RandomContrast(keys="image", contrast=0.3)({"image": image})["image"]
        assert torch.allclose(out.mean(), image.mean(), atol=1e-3)
        ratios.append((out.std() / image.std()).item())
        out = RandomContrast(keys="image", contrast=0, brightness=0.5)({"image": image})["image"]
        assert torch.allclose(out.std(), image.std(), atol=1e-3)
        shifts.append(((out.mean() - image.mean()) / image.std()).item())
    assert 0.699 < min(ratios) < 0.8 and 1.2 < max(ratios) < 1.301
    assert -0.501 < min(shifts) < -0.3 and 0.3 < max(shifts) < 0.501


def test_gamma_keeps_the_range_and_the_order():
    image = 50 * torch.rand(1, 40, 40) - 20
    order = image.flatten().argsort()
    above = []
    for _ in range(40):
        out = RandomGamma(keys="image", gamma=(0.5, 2))({"image": image})["image"]
        assert torch.allclose(out.min(), image.min(), atol=1e-3)
        assert torch.allclose(out.max(), image.max(), atol=1e-3)
        assert (out.flatten()[order].diff() >= -1e-4).all()
        above.append((out.mean() > image.mean()).item())
    assert 8 < sum(above) < 32  # brighter as often as darker


def test_bias_field_is_smooth_and_limited():
    image = 1 + torch.rand(1, 48, 48)
    image[0, 0, 0] = 0  # the field multiplies the distance from the smallest value
    for _ in range(10):
        out = RandomBiasField(keys="image", strength=0.3)({"image": image})["image"]
        field = (out / image)[0, 1:, 1:]
        assert torch.exp(torch.tensor(-0.301)) < field.min()
        assert field.max() < torch.exp(torch.tensor(0.301))
        assert field.diff(dim=0).abs().max() < 0.06
    moved = RandomBiasField(keys="image", strength=0.3)({"image": image - 7})["image"] + 7
    assert (moved >= -1e-4).all()


def test_low_resolution_per_axis():
    image = torch.zeros(1, 32, 32)
    image[0, :, ::2] = 1  # stripes along the first axis
    out = RandomLowResolution(keys="image", factor=(4, 1))({"image": image})["image"]
    assert torch.allclose(out, image, atol=1e-4)
    softer = [
        RandomLowResolution(keys="image", factor=(1, 4))({"image": image})["image"].std()
        for _ in range(5)
    ]
    assert min(softer) < 0.8 * image.std()


def test_every_image_gets_its_own_noise():
    image = torch.rand(1, 20, 20)
    out = RandomNoise(keys=["a", "b"], std=0.5)({"a": image, "b": image})
    assert not torch.allclose(out["a"], out["b"])


# --- RandomCoordNoise ---


def test_coord_noise():
    coords = nodes_in(SHAPES[3], n=2000)
    graph = Data(coords=coords, x=coords.clone(), edge_index=torch.zeros(2, 3, dtype=torch.long))
    levels = []
    for _ in range(40):
        out = RandomCoordNoise(keys="graph", std=0.5)({"graph": graph})["graph"]
        levels.append((out.coords - coords).std().item())
        assert torch.equal(out.x, graph.x) and torch.equal(out.edge_index, graph.edge_index)
    assert max(levels) < 0.52 and max(levels) > 0.35 and min(levels) < 0.15
    points = RandomCoordNoise(keys="graph", std=0.5)({"graph": Data(pos=coords)})["graph"].pos
    assert not torch.equal(points, coords)
    with pytest.raises(TypeError, match="Data"):
        RandomCoordNoise(keys="graph", std=0.5)({"graph": Data(x=coords)})


# --- Rules for every random transform ---


def make_all(**options):
    both, only_image, only_graph = ["image", "mask", "graph"], ["image"], ["graph"]
    return {
        "affine": RandomAffine(
            keys=both,
            mask_keys=["mask"],
            rotation=20,
            translation=3,
            scale=(0.9, 1.1),
            vectors={"y": [0, 1, 2]},
            **options,
        ),
        "elastic": RandomElastic(keys=both, mask_keys=["mask"], **options),
        "noise": RandomNoise(keys=only_image, **options),
        "contrast": RandomContrast(keys=only_image, **options),
        "gamma": RandomGamma(keys=only_image, **options),
        "bias": RandomBiasField(keys=only_image, **options),
        "blur": RandomBlur(keys=only_image, **options),
        "resolution": RandomLowResolution(keys=only_image, **options),
        "coord_noise": RandomCoordNoise(keys=only_graph, std=0.2, **options),
    }


def make_sample():
    coords, cells = box_mesh(SHAPES[3])
    image = smooth_image(SHAPES[3])
    graph = Data(coords=coords, volume_cell_index=cells, y=torch.randn(len(coords), 4))
    return {"image": image, "mask": (image > 0.5).float(), "graph": graph}


def flat(sample):
    parts = [sample["image"], sample["mask"], sample["graph"].coords, sample["graph"].y]
    return torch.cat([part.flatten().float() for part in parts])


@pytest.mark.parametrize("name", make_all())
def test_every_random_transform(name, tmp_path):
    sample = make_sample()
    original = flat(sample)
    transform = make_all()[name]

    torch.manual_seed(1)
    first, second = flat(transform(sample)), flat(transform(sample))
    assert not torch.equal(first, original) and not torch.equal(first, second)
    assert torch.equal(flat(sample), original)  # the sample that is passed in does not change
    torch.manual_seed(1)
    assert torch.equal(flat(transform(sample)), first)

    save_pipeline(Pipeline([transform]), tmp_path / "pipeline.pt")
    torch.manual_seed(1)
    assert torch.equal(flat(load_pipeline(tmp_path / "pipeline.pt")(sample)), first)

    assert torch.equal(flat(make_all(p=0)[name](sample)), original)
    changed = [not torch.equal(flat(make_all(p=0.5)[name](sample)), original) for _ in range(30)]
    assert 5 < sum(changed) < 25
    with pytest.raises(ValueError, match="between 0 and 1"):
        make_all(p=1.5)[name]


def test_augmentation_in_a_dataset():
    augment = Pipeline(list(make_all().values()) + [RandomFlip(keys=["image", "mask", "graph"])])
    augment.transforms.append(RandomCrop(keys=["image", "mask", "graph"], size=24))
    dataset = Dataset(lambda case: make_sample(), cases=range(4), transforms=[augment])
    batch = next(iter(DataLoader(dataset, batch_size=4)))
    assert batch["image"].shape == (4, 1, 24, 24, 24)
    assert batch["mask"].shape == (4, 1, 24, 24, 24)
    assert batch["graph"].num_nodes == 4 * 125
    assert batch["graph"].coords.isfinite().all()
