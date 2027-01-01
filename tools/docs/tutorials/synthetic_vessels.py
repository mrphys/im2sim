"""
Synthetic vessels for the im2sim tutorials.

Every vessel is a straight tube with one or two random narrowings or bulges. A case consists of

- a 3D image: a bright vessel on a smooth random background with Gaussian noise,
- the matching segmentation mask,
- the matching tetrahedral mesh, in voxel coordinates.

All meshes are deformed copies of one template cylinder, so they share the same connectivity and
node ``i`` is the same anatomical location in every vessel.

Only numpy, scipy and pyvista are needed.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyvista as pv
from scipy.ndimage import map_coordinates
from scipy.spatial import Delaunay

IMAGE_SHAPE = (48, 48, 96)  # voxels
VOXELS_PER_UNIT = 8.0  # the template has a radius of 1 unit = 8 voxels
LENGTH = 10.0  # vessel length in units

# Values of the "CellEntityIds" array of the meshes
STRUCTURES = {1: "volume", 2: "wall", 3: "inlet", 4: "outlet"}


# ----------------------------------------------------------------------------------------
# Mesh
# ----------------------------------------------------------------------------------------


def unit_cylinder(n_rings: int = 4, n_slices: int = 33):
    """Nodes, tetrahedra and boundary triangles of a cylinder of radius 1 along the z axis."""
    disk = [[0.0, 0.0]]
    for k in range(1, n_rings + 1):
        angle = 2 * np.pi * np.arange(6 * k) / (6 * k)
        disk += list(np.c_[np.cos(angle), np.sin(angle)] * k / n_rings)
    disk = np.array(disk)
    n = len(disk)
    triangles = np.sort(Delaunay(disk).simplices, axis=1)

    z = np.linspace(0, LENGTH, n_slices)
    points = np.concatenate([np.c_[disk, np.full(n, zi)] for zi in z])

    # Extrude the disk and split every prism into three tetrahedra. Sorting the node ids makes
    # neighbouring prisms split their shared face along the same diagonal.
    tets = []
    for k in range(n_slices - 1):
        a, b, c = triangles.T + k * n
        tets += [
            np.c_[a, b, c, c + n],
            np.c_[a, b, b + n, c + n],
            np.c_[a, a + n, b + n, c + n],
        ]
    tets = np.concatenate(tets)
    edges = points[tets[:, 1:]] - points[tets[:, :1]]
    flipped = np.linalg.det(edges) < 0
    tets[flipped] = tets[flipped][:, [1, 0, 2, 3]]

    # Boundary triangles, oriented to point outwards
    first = n - 6 * n_rings
    i = np.arange(6 * n_rings)
    j = (i + 1) % (6 * n_rings)
    lo, hi = np.minimum(i, j) + first, np.maximum(i, j) + first
    wall = np.concatenate(
        [np.r_["1,2,0", lo, hi, hi + n] + k * n for k in range(n_slices - 1)]
        + [np.r_["1,2,0", lo, hi + n, lo + n] + k * n for k in range(n_slices - 1)]
    )
    centre = points[wall].mean(axis=1) * [1, 1, 0]
    wall = _orient(points, wall, centre)
    inlet = _orient(points, triangles, np.tile([0, 0, -1.0], (len(triangles), 1)))
    outlet = _orient(
        points, triangles + (n_slices - 1) * n, np.tile([0, 0, 1.0], (len(triangles), 1))
    )
    return points, tets, wall, inlet, outlet


def _orient(points, faces, outward):
    a, b, c = points[faces].transpose(1, 0, 2)
    flipped = (np.cross(b - a, c - a) * outward).sum(axis=1) < 0
    faces = faces.copy()
    faces[flipped] = faces[flipped][:, [0, 2, 1]]
    return faces


def _to_grid(points, tets, wall, inlet, outlet) -> pv.UnstructuredGrid:
    cells, types, ids = [], [], []
    for entity, block in zip(STRUCTURES, (tets, wall, inlet, outlet), strict=True):
        cells.append(np.c_[np.full(len(block), block.shape[1]), block].ravel())
        types.append(
            np.full(len(block), pv.CellType.TETRA if entity == 1 else pv.CellType.TRIANGLE)
        )
        ids.append(np.full(len(block), entity))
    grid = pv.UnstructuredGrid(np.concatenate(cells), np.concatenate(types), points)
    grid.cell_data["CellEntityIds"] = np.concatenate(ids)
    return grid


def _to_voxels(points: np.ndarray) -> np.ndarray:
    """Vessel units to voxel coordinates, with the vessel in the middle of the image."""
    return (points - [0, 0, LENGTH / 2]) * VOXELS_PER_UNIT + _image_centre()


def _image_centre() -> np.ndarray:
    return (np.array(IMAGE_SHAPE) - 1) / 2


def template_mesh() -> pv.UnstructuredGrid:
    """
    The template: a plain cylinder in the middle of the image, in voxel coordinates.

    ``mesh["CellEntityIds"]`` labels the tetrahedra (1) and the wall, inlet and outlet triangles
    (2, 3, 4), so the mesh works with ``im2sim.mesh_ops``. See ``STRUCTURES``.
    """
    points, *cells = unit_cylinder()
    return _to_grid(_to_voxels(points), *cells)


# ----------------------------------------------------------------------------------------
# Random vessels
# ----------------------------------------------------------------------------------------


@dataclass
class Vessel:
    """
    One synthetic case. ``mesh`` is in voxel coordinates, ``radius`` in vessel units. ``rotation``
    is the tilt that was applied to the vessel, which starts out along the z axis.
    """

    image: np.ndarray
    mask: np.ndarray
    mesh: pv.UnstructuredGrid
    radius: Callable[[np.ndarray], np.ndarray]
    rotation: np.ndarray


def _random_radius(rng):
    """Radius along the vessel: one or two narrowings or bulges on a slightly tapered tube."""
    if rng.integers(1, 3) == 1:
        centres, max_width = [rng.uniform(3, 7)], 1.8
    else:
        centres, max_width = [rng.uniform(2.3, 3.7), rng.uniform(6.3, 7.7)], 1.1
    changes = [
        (rng.choice([-1, 1]) * rng.uniform(0.2, 0.45), c, rng.uniform(0.8, max_width))
        for c in centres
    ]
    size, taper = rng.uniform(0.85, 1.15), rng.uniform(-0.15, 0.15)

    def radius(z):
        bumps = sum(a * np.exp(-(((z - c) / w) ** 2)) for a, c, w in changes)
        return size * (1 + taper * (z / LENGTH - 0.5)) * (1 + bumps)

    return radius


def _random_pose(rng, max_shift=3.0, max_tilt=4.0):
    """Small random rotation matrix and shift (in voxels)."""
    a, b = np.deg2rad(rng.uniform(-max_tilt, max_tilt, 2))
    rot_y = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rot_x = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return rot_y @ rot_x, rng.uniform(-max_shift, max_shift, 3)


def _random_background(rng):
    """Smooth blobs: a coarse grid of random values, interpolated to the image size."""
    coarse = (5, 5, 7)
    axes = [
        np.clip((np.arange(n) + 0.5) * k / n - 0.5, 0, k - 1)
        for n, k in zip(IMAGE_SHAPE, coarse, strict=True)
    ]
    values = rng.standard_normal(coarse)
    return 0.6 * map_coordinates(values, np.meshgrid(*axes, indexing="ij"), order=1)


def make_vessel(seed: int, noise: float = 0.2) -> Vessel:
    """Create one random vessel. The same seed always gives the same vessel."""
    rng = np.random.default_rng(seed)
    radius = _random_radius(rng)
    rotation, shift = _random_pose(rng)
    centre = _image_centre()

    # Mesh: scale the template cross-sections by the radius, then tilt and shift
    points, *cells = unit_cylinder()
    points[:, :2] *= radius(points[:, 2])[:, None]
    mesh = _to_grid((_to_voxels(points) - centre) @ rotation.T + centre + shift, *cells)

    # Mask: move the voxel centres back to vessel units and test if they are inside the radius
    voxels = np.stack(np.meshgrid(*map(np.arange, IMAGE_SHAPE), indexing="ij"), axis=-1)
    x, y, z = np.moveaxis((voxels - centre - shift) @ rotation / VOXELS_PER_UNIT, -1, 0)
    z = z + LENGTH / 2
    mask = (np.hypot(x, y) < radius(z)) & (z >= 0) & (z <= LENGTH)

    # Image: vessel on top of the background, then Gaussian noise
    image = np.where(mask, 1.0, _random_background(rng)) + rng.normal(0, noise, IMAGE_SHAPE)
    return Vessel(image.astype(np.float32), mask.astype(np.uint8), mesh, radius, rotation)


def make_dataset(folder, n_cases: int) -> list[str]:
    """
    Write ``n_cases`` vessels to ``folder`` and return their names. Existing cases are kept.

    Creates ``images/<case>.npy``, ``masks/<case>.npy`` and ``meshes/<case>.vtu``.
    """
    folder = Path(folder)
    for name in ("images", "masks", "meshes"):
        (folder / name).mkdir(parents=True, exist_ok=True)

    cases = [f"vessel_{i:03d}" for i in range(n_cases)]
    for seed, case in enumerate(cases):
        mesh_file = folder / "meshes" / f"{case}.vtu"
        if mesh_file.exists():  # written last, so the case is complete
            continue
        vessel = make_vessel(seed)
        np.save(folder / "images" / f"{case}.npy", vessel.image)
        np.save(folder / "masks" / f"{case}.npy", vessel.mask)
        vessel.mesh.save(mesh_file)
    return cases


# ----------------------------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------------------------


def render(mesh, zoom: float = 1.0, **options) -> np.ndarray:
    """
    Image of a vessel mesh, seen from the side with the inlet on the left. Show it with ``plt.imshow``.

    ``options`` go to ``pyvista.Plotter.add_mesh``, e.g. ``scalars``, ``clim``, ``cmap`` or ``show_edges``.
    """
    plotter = pv.Plotter(off_screen=True, window_size=(960, 360))
    plotter.set_background("white")
    plotter.add_mesh(mesh, show_scalar_bar=False, **options)
    plotter.enable_parallel_projection()
    plotter.camera_position = [(24, 220, 75), (23.5, 23.5, 47.5), (1, 0, 0)]
    plotter.camera.parallel_scale = 19 / zoom
    image = plotter.screenshot(return_img=True)
    plotter.close()
    return image
