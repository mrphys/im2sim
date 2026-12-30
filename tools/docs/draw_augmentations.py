"""
Draw the figure of the random transforms: `python draw_augmentations.py` writes it to the guide of im2sim.transforms.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
import torch
from torch_geometric.data import Data

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "tutorials"))

from synthetic_vessels import make_vessel  # noqa: E402

from im2sim import transforms as T  # noqa: E402

OUT = HERE.parent.parent / "im2sim" / "transforms" / "diagrams" / "augmentations.png"
KEYS = ["image", "graph"]

vessel = make_vessel(3, noise=0.1)
surface = vessel.mesh.extract_cells(np.where(vessel.mesh["CellEntityIds"] > 1)[0])
sample = {
    "image": torch.from_numpy(vessel.image)[None],
    "graph": Data(coords=torch.tensor(np.asarray(surface.points), dtype=torch.float32)),
}

pictures = {
    "Original": (0, lambda x: x),
    "RandomAffine": (5, T.RandomAffine(KEYS, rotation=20, translation=4)),
    "RandomElastic": (4, T.RandomElastic(KEYS, magnitude=5, spacing=25)),
    "RandomFlip": (0, T.RandomFlip(KEYS, axes=1, p=1)),
    "RandomCrop": (1, T.RandomCrop(KEYS, size=(32, None, 64))),
    "RandomCoordNoise": (0, T.RandomCoordNoise("graph", std=1.0)),
    "RandomNoise": (0, T.RandomNoise("image", std=1.0)),
    "RandomContrast": (3, T.RandomContrast("image", contrast=0.7)),
    "RandomGamma": (0, T.RandomGamma("image", gamma=(2.5, 3))),
    "RandomBiasField": (2, T.RandomBiasField("image", strength=1.0)),
    "RandomBlur": (0, T.RandomBlur("image", sigma=3)),
    "RandomLowResolution": (0, T.RandomLowResolution("image", factor=8)),
}

fig, axes = plt.subplots(3, 4, figsize=(12, 5.2), layout="constrained")
for ax, (title, (seed, transform)) in zip(axes.ravel(), pictures.items(), strict=True):
    torch.manual_seed(seed)
    out = transform(sample)
    image = out["image"][0].numpy()
    middle = image.shape[1] // 2
    ax.imshow(image[:, middle], cmap="gray", vmin=-0.9, vmax=1.4, origin="lower")
    mesh = surface.copy()
    mesh.points = out["graph"].coords.numpy()
    outline = mesh.extract_surface().slice(normal="y", origin=(0, middle, 0))
    lines = outline.lines.reshape(-1, 3)[:, 1:]
    for line in np.asarray(outline.points)[lines]:
        ax.plot(line[:, 2], line[:, 0], color="#e4572e", lw=1.3)
    ax.set_xlim(-0.5, image.shape[2] - 0.5)
    ax.set_ylim(-0.5, image.shape[0] - 0.5)
    ax.set_title(title, fontsize=11)
    ax.axis("off")
fig.savefig(OUT, dpi=110)
print(OUT, pv.__version__)
