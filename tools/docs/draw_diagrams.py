"""
Draw the diagrams of the tutorials: `python draw_diagrams.py` writes them to `tutorials/images`.

All diagrams share the colours and the vessel below, so that they look like one set.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

IMAGES = Path(__file__).parent / "tutorials" / "images"

INK = "#22303c"
GREY = "#a9b4bf"
PALE = "#e3e8ed"
ACCENT = "#d1495b"
INLET = "#1b998b"
OUTLET = "#e08e2b"
WALL = ["#a7c0ea", "#7899d4", "#4c70b5", "#2b4a87"]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "svg.hashsalt": "im2sim",  # the same drawing always gives the same file
    }
)


class Vessel:
    """Lengthwise section of a narrowed vessel, as a small mesh."""

    def __init__(self, n_x=17, n_y=5, length=10.0):
        x = np.linspace(0, length, n_x)
        radius = 1.15 - 0.55 * np.exp(-(((x - 6.0) / 1.3) ** 2))
        self.shape = (n_x, n_y)
        self.nodes = np.array(
            [[a, r * s] for a, r in zip(x, radius, strict=False) for s in np.linspace(-1, 1, n_y)]
        )
        edges = set()
        for i in range(n_x):
            for j in range(n_y):
                for di, dj in ((1, 0), (0, 1), (1, int(np.sign(n_y // 2 - j)))):
                    if i + di < n_x and 0 <= j + dj < n_y:
                        edges.add((self.index(i, j), self.index(i + di, j + dj)))
        self.edges = sorted(edges)

    def index(self, i, j):
        return i * self.shape[1] + j

    def neighbours(self, node):
        return [a if b == node else b for a, b in self.edges if node in (a, b)]

    def structure(self, node):
        """0 is the inlet, 1 to 4 are wall segments, 5 is the outlet and None is the inside."""
        (n_x, n_y), (i, j) = self.shape, divmod(node, self.shape[1])
        if i in (0, n_x - 1):
            return 0 if i == 0 else 5
        return 1 + min(4 * i // n_x, 3) if j in (0, n_y - 1) else None

    def draw(self, ax, colours=None, size=26):
        for a, b in self.edges:
            ax.plot(*self.nodes[[a, b]].T, color=PALE, lw=1.1, zorder=1)
        colours = colours or [GREY] * len(self.nodes)
        ax.scatter(*self.nodes.T, s=size, c=colours, edgecolors="white", linewidths=0.7, zorder=3)


def arrow(ax, start, end, colour=INK, lw=1.6, curve=0.0, gap=(4, 5), style="-|>", zorder=4):
    ax.add_patch(
        FancyArrowPatch(
            start, end, arrowstyle=style, mutation_scale=10, lw=lw, color=colour,
            connectionstyle=f"arc3,rad={curve}", shrinkA=gap[0], shrinkB=gap[1], zorder=zorder,
        )
    )  # fmt: skip


def panel(ax, number, title, text):
    ax.set_title(f"{number}  {title}", loc="left", fontsize=13, fontweight="bold", pad=22)
    ax.text(0, 1.03, text, transform=ax.transAxes, fontsize=10.5, color="#51606d", va="bottom")
    ax.set_aspect("equal")
    ax.axis("off")


def save(fig, name):
    IMAGES.mkdir(exist_ok=True)
    fig.savefig(IMAGES / f"{name}.svg", facecolor="white", metadata={"Date": None})
    plt.close(fig)


def virtual_node_gnn():
    """One block of VirtualNodeGNN."""
    vessel = Vessel()
    colours = [INLET, *WALL, OUTLET]
    names = ["inlet", "wall 1", "wall 2", "wall 3", "wall 4", "outlet"]
    centres = np.array([[x, 3.5] for x in np.linspace(0.2, 9.8, 6)])
    by_structure = [
        GREY if (s := vessel.structure(n)) is None else colours[s] for n in range(len(vessel.nodes))
    ]

    fig, axes = plt.subplots(2, 2, figsize=(9, 6.4))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.03, wspace=0.08, hspace=0.32)
    axes = axes.ravel()
    for ax in axes:
        ax.set_xlim(-0.7, 10.7)
        ax.set_ylim(-1.5, 4.5)

    def virtual_nodes(ax):
        ax.scatter(*centres.T, s=260, c=colours, edgecolors=INK, linewidths=1.3, zorder=5)
        for (x, y), name in zip(centres, names, strict=False):
            ax.text(x, y + 0.52, name, ha="center", va="bottom", fontsize=9.5)

    panel(axes[0], 1, "Neighbours", "Every node collects messages from those next to it.")
    vessel.draw(axes[0], size=110)
    axes[0].set_xlim(1.0, 6.7)  # zoomed in
    axes[0].set_ylim(-1.35, 1.65)
    node = vessel.index(6, 2)
    for other in vessel.neighbours(node):
        arrow(axes[0], vessel.nodes[other], vessel.nodes[node], ACCENT, 2.2, gap=(6, 9))
    axes[0].scatter(*vessel.nodes[node], s=230, c=ACCENT, edgecolors="white", zorder=6)

    panel(axes[1], 2, "Summarise", "Each structure is averaged into its own virtual node.")
    vessel.draw(axes[1], by_structure)
    virtual_nodes(axes[1])
    for n, point in enumerate(vessel.nodes):
        s = vessel.structure(n)
        if s is not None and (point[1] > 0 or s in (0, 5)):
            axes[1].plot(
                *zip(point, centres[s], strict=False),
                color=colours[s],
                lw=1.1,
                alpha=0.75,
                zorder=2,
            )

    panel(axes[2], 3, "Exchange", "The virtual nodes share what they know, in one step.")
    vessel.draw(axes[2], by_structure)
    virtual_nodes(axes[2])
    for a in range(6):
        for b in range(a + 1, 6):
            arrow(
                axes[2], centres[a], centres[b], INK, 1.1, curve=0.32, gap=(10, 10), style="<|-|>"
            )

    panel(axes[3], 4, "Send back", "Every node learns which virtual nodes to read from.")
    vessel.draw(axes[3], by_structure)
    virtual_nodes(axes[3])
    node = vessel.index(3, 2)
    for centre, colour, weight in zip(
        centres, colours, (1.4, 2.2, 1.1, 4.2, 1.1, 1.8), strict=False
    ):
        arrow(axes[3], centre, vessel.nodes[node], colour, weight, gap=(10, 6))
    axes[3].scatter(*vessel.nodes[node], s=95, c=ACCENT, edgecolors="white", zorder=6)
    save(fig, "virtual_node_gnn")


def mesh_to_graph():
    """How the cells, the structures and the edges of a mesh become a graph."""
    vessel = Vessel()
    keep = [n for n in range(len(vessel.nodes)) if n // vessel.shape[1] < 6]  # only the inlet end
    points, colours = vessel.nodes, [INLET, *[WALL[1]] * 4, OUTLET]
    colour = [GREY if (s := vessel.structure(n)) is None else colours[s] for n in keep]
    edges = [e for e in vessel.edges if e[0] in keep and e[1] in keep]

    fig, axes = plt.subplots(1, 3, figsize=(9, 3.5), width_ratios=[1, 1, 1.15])
    fig.subplots_adjust(left=0.02, right=0.98, top=0.78, bottom=0.04, wspace=0.1)
    for ax in axes[:2]:
        ax.set_xlim(-0.35, 3.45)
        ax.set_ylim(-1.75, 1.4)

    ax = axes[0]
    panel(ax, 1, "Mesh", "Points, joined by cells.")
    for a, b in edges:
        ax.plot(*points[[a, b]].T, color=INK, lw=1.0)
    corners = [vessel.index(2, 1), vessel.index(2, 2), vessel.index(3, 2)]
    ax.fill(*points[corners].T, color=ACCENT, alpha=0.55, lw=0)
    ax.text(1.55, -1.6, "one cell", color=ACCENT, ha="center", fontsize=10.5)

    ax = axes[1]
    panel(ax, 2, "Graph", "Sides of cells become edges.")
    for a, b in edges:
        ax.plot(*points[[a, b]].T, color=GREY, lw=1.2, zorder=1)
    ax.scatter(*points[keep].T, s=85, c=colour, edgecolors="white", zorder=3)
    node = vessel.index(3, 2)
    ax.scatter(*points[node], s=190, facecolors="none", edgecolors=ACCENT, linewidths=2.2, zorder=4)
    for x, name, c in ((0.0, "inlet", INLET), (1.55, "wall", WALL[2]), (3.1, "inside", "#7b8794")):
        ax.text(x, -1.6, name, color=c, ha="center", fontsize=10.5)

    ax = axes[2]
    panel(ax, 3, "Node features", "One row of numbers for every node.")
    ax.set_aspect("auto")
    ax.set_xlim(0, 7)
    ax.set_ylim(-3.1, 2.6)
    names = ["x", "y", "z", "inlet", "outlet", "wall"]
    rows = [("-0.2", "0.1", "-1.9", "1", "0", "0"), ("0.3", "0.0", "-1.6", "0", "0", "1"),
            ("0.0", "0.0", "-1.2", "0", "0", "0"), ("-0.1", "0.2", "-0.8", "0", "0", "0")]  # fmt: skip
    for j, name in enumerate(names):
        ax.text(1.15 + j, 1.9, name, ha="center", fontsize=9.5, color="#51606d")
    for i, (row, c) in enumerate(zip(rows, (INLET, WALL[1], GREY, GREY), strict=True)):
        y = 1.1 - 1.05 * i
        ax.scatter(0.25, y, s=75, c=c)
        if i == 2:
            ax.scatter(0.25, y, s=170, facecolors="none", edgecolors=ACCENT, linewidths=2.0)
        for j, value in enumerate(row):
            ax.add_patch(plt.Rectangle((0.67 + j, y - 0.45), 0.96, 0.9, fc=PALE, ec="white"))
            ax.text(1.15 + j, y, value, ha="center", va="center", fontsize=9)
    ax.text(3.65, -2.9, "position          flags", ha="center", fontsize=10, color="#51606d")
    save(fig, "mesh_to_graph")


def message_reach():
    """How far information travels with 1, 2 and 4 layers."""
    vessel = Vessel()
    start = vessel.index(3, 2)
    steps = {start: 0}
    for step in range(1, 5):
        for node in [n for n, s in steps.items() if s == step - 1]:
            for other in vessel.neighbours(node):
                steps.setdefault(other, step)
    shades = [ACCENT, "#e0798a", "#eaa3ae", "#f2c4cb", "#f8dde1"]

    fig, axes = plt.subplots(3, 1, figsize=(7.2, 6.0))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.02, hspace=0.5)
    texts = [
        "It knows its direct neighbours.",
        "It also knows their neighbours.",
        "The narrowing is still out of reach.",
    ]
    for ax, layers, text in zip(axes, (1, 2, 4), texts, strict=True):
        panel(ax, layers, f"layer{'s' if layers > 1 else ''}", text)
        ax.set_xlim(-0.3, 10.3)
        ax.set_ylim(-1.3, 1.3)
        reached = [steps.get(n, 99) for n in range(len(vessel.nodes))]
        vessel.draw(ax, [shades[s] if s <= layers else GREY for s in reached], size=44)
        ax.scatter(
            *vessel.nodes[start], s=130, facecolors="none", edgecolors=INK, linewidths=1.8, zorder=5
        )
    save(fig, "message_reach")


def boundary_condition():
    """The inlet velocity as an input, and how it reaches all nodes."""
    vessel = Vessel()
    colours = [INLET, *WALL, OUTLET]
    centres = np.array([[x, 3.3] for x in np.linspace(0.2, 9.8, 6)])
    inlet = [vessel.index(0, j) for j in range(vessel.shape[1])]

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.78, bottom=0.03, wspace=0.08)
    for ax in axes:
        ax.set_xlim(-2.0, 10.7)
        ax.set_ylim(-1.6, 4.1)

    ax = axes[0]
    panel(ax, 1, "Input", "A velocity at the inlet, and zero everywhere else.")
    vessel.draw(ax, [INLET if n in inlet else GREY for n in range(len(vessel.nodes))], size=26)
    for n in inlet:
        x, y = vessel.nodes[n]
        speed = 1.7 * (1 - (y / vessel.nodes[inlet[-1]][1]) ** 2)
        if speed > 0.01:
            arrow(ax, (x - speed, y), (x, y), INLET, 2.2, gap=(0, 5))
    ax.text(-0.1, 1.6, "velocity", color=INLET, ha="center", fontsize=10.5)
    ax.text(5.6, 1.6, "0", color="#7b8794", ha="center", fontsize=10.5)

    ax = axes[1]
    panel(ax, 2, "Spread", "The virtual nodes pass it on to every node.")
    vessel.draw(ax, size=26)
    ax.scatter(*vessel.nodes[inlet].T, s=26, c=INLET, edgecolors="white", linewidths=0.7, zorder=4)
    ax.scatter(*centres.T, s=260, c=colours, edgecolors=INK, linewidths=1.3, zorder=5)
    for n in inlet:
        ax.plot(*zip(vessel.nodes[n], centres[0], strict=True), color=INLET, lw=1.2, zorder=2)
    for b in range(1, 6):
        arrow(ax, centres[0], centres[b], INLET, 1.6, curve=0.3, gap=(10, 10))
        node = vessel.nodes[vessel.index(3 * b, 2)]
        arrow(ax, centres[b], node, INLET, 1.6, gap=(10, 5))
    save(fig, "boundary_condition")


def image_to_mesh():
    """How a hybrid model moves the nodes of a template onto the vessel in an image."""
    vessel = Vessel(n_x=13)
    template = vessel.nodes.copy()
    template[:, 1] = np.tile(np.linspace(-1.15, 1.15, vessel.shape[1]), vessel.shape[0])

    # The image: a bright vessel on a dark, noisy background
    rng = np.random.default_rng(1)
    size = 0.4  # width of a voxel
    x, y = np.meshgrid(np.arange(-0.8, 10.8, size) + size / 2, np.arange(-2, 2, size) + size / 2)
    inside = (np.abs(y) < 1.15 - 0.55 * np.exp(-(((x - 6.0) / 1.3) ** 2))) & (x > 0) & (x < 10)
    image = 0.25 + 0.6 * inside + rng.normal(0, 0.05, x.shape)
    extent = (-0.8, x.max() + size / 2, -2, 2)

    fig, axes = plt.subplots(2, 2, figsize=(9, 5.2))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.87, bottom=0.02, wspace=0.08, hspace=0.36)
    axes = axes.ravel()

    def mesh(ax, points, colour, size=24):
        for a, b in vessel.edges:
            ax.plot(*points[[a, b]].T, color=colour, lw=0.9, alpha=0.8, zorder=2)
        ax.scatter(*points.T, s=size, c=colour, edgecolors="white", linewidths=0.6, zorder=3)

    texts = [
        ("Image features", "The image model gives every voxel a list of features."),
        ("Template", "The same cylinder is placed in every image."),
        ("Read", "Every node reads the features where it is."),
        ("Move", "The graph model predicts how far each node moves."),
    ]
    for i, (ax, (title, text)) in enumerate(zip(axes, texts, strict=True)):
        panel(ax, i + 1, title, text)
        ax.imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=1,
            extent=extent,
            origin="lower",
            alpha=1 if i == 0 else 0.55,
        )
        ax.set_xlim(*extent[:2])
        ax.set_ylim(-2, 2)
    for ax in axes[1:3]:
        mesh(ax, template, WALL[2])

    chosen = [vessel.index(i, 4) for i in (2, 5, 7, 8, 10)]
    for node in chosen:
        px, py = template[node]
        corner = (np.floor((px + 0.8) / size) * size - 0.8, np.floor((py + 2) / size) * size - 2)
        axes[2].add_patch(
            plt.Rectangle(corner, size, size, fill=False, ec=ACCENT, lw=1.8, zorder=4)
        )
        axes[2].scatter(px, py, s=42, c=ACCENT, edgecolors="white", linewidths=0.6, zorder=5)

    mesh(axes[3], vessel.nodes, WALL[2])
    for i in range(5, 11):
        for j in (0, vessel.shape[1] - 1):
            start, end = template[vessel.index(i, j)], vessel.nodes[vessel.index(i, j)]
            if abs(start[1] - end[1]) > 0.15:
                arrow(axes[3], start, end, ACCENT, 1.8, gap=(0, 2))
    save(fig, "image_to_mesh")


def element_quality():
    """How moving one node makes the elements around it stretched, and then inverted."""
    angles = np.radians(np.arange(0, 360, 60))
    ring = np.c_[np.cos(angles), np.sin(angles)]
    texts = [
        ("Good", "All elements have a similar shape."),
        ("Stretched", "Some elements are nearly flat."),
        ("Inverted", "The node has crossed an edge."),
    ]
    middles = np.array([[0, 0], [0.52, 0.52], [0.95, 0.95]])

    fig, axes = plt.subplots(1, 3, figsize=(9, 3.4))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.8, bottom=0.02, wspace=0.1)
    for i, (ax, (title, text), middle) in enumerate(zip(axes, texts, middles, strict=True)):
        panel(ax, i + 1, title, text)
        for j in range(6):
            a, b = ring[j], ring[(j + 1) % 6]
            area = ((a - middle)[0] * (b - middle)[1] - (a - middle)[1] * (b - middle)[0]) / 2
            inverted = area < 0
            colour = ACCENT if inverted else WALL[2]
            ax.add_patch(
                plt.Polygon(
                    [middle, a, b],
                    fc=colour,
                    ec=colour,
                    alpha=0.3,
                    lw=0,
                    zorder=3 if inverted else 1,
                )
            )
            ax.plot(
                *np.array([middle, a, b, middle]).T,
                color=colour,
                lw=1.4,
                zorder=4 if inverted else 2,
            )
        ax.scatter(*ring.T, s=45, c=WALL[2], edgecolors="white", linewidths=0.8, zorder=5)
        ax.scatter(*middle, s=60, c=ACCENT, edgecolors="white", linewidths=0.8, zorder=6)
        if i:
            arrow(ax, np.zeros(2), middle, ACCENT, 1.6, gap=(0, 5))
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-1.15, 1.15)
        ax.set_aspect("equal")
    save(fig, "element_quality")


def image_to_flow():
    """Two routes from an image to the flow: one hybrid model, or a chain of two models."""
    vessel = Vessel(n_x=13)
    rng = np.random.default_rng(1)
    x, y = np.meshgrid(np.arange(-0.6, 10.6, 0.4) + 0.2, np.arange(-2, 2, 0.4) + 0.2)
    half_width = 1.15 - 0.55 * np.exp(-(((x - 6.0) / 1.3) ** 2))
    image = (
        0.25 + 0.6 * ((np.abs(y) < half_width) & (x > 0) & (x < 10)) + rng.normal(0, 0.05, x.shape)
    )

    fig = plt.figure(figsize=(9, 4.6))
    fig.text(0.02, 0.93, "1  One hybrid model", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.02, 0.47, "2  A chain of two models", fontsize=12, fontweight="bold", color=INK)

    def picture(left, bottom, kind, caption):
        ax = fig.add_axes((left, bottom, 0.2, 0.2))
        ax.set_xlim(-0.6, 10.6)
        ax.set_ylim(-2, 2)
        ax.axis("off")
        if kind == "image":
            ax.imshow(
                image,
                cmap="gray",
                vmin=0,
                vmax=1,
                extent=(-0.6, 10.6, -2, 2),
                origin="lower",
                aspect="auto",
            )
        else:
            points = vessel.nodes
            for a, b in vessel.edges:
                ax.plot(
                    *points[[a, b]].T, color=GREY if kind != "mesh" else WALL[2], lw=0.7, zorder=1
                )
            if kind == "mesh":
                ax.scatter(*points.T, s=9, c=WALL[2], zorder=2)
            else:  # fast in the middle, and in the narrowing
                across = np.tile(np.linspace(-1, 1, vessel.shape[1]), vessel.shape[0])
                width = 1.15 - 0.55 * np.exp(-(((points[:, 0] - 6.0) / 1.3) ** 2))
                ax.scatter(
                    *points.T,
                    s=20,
                    c=(1 - across**2) / width**2,
                    cmap="magma",
                    vmin=0,
                    vmax=3,
                    zorder=2,
                )
        fig.text(left + 0.1, bottom - 0.05, caption, ha="center", fontsize=9, color=INK)

    def step(left, right, y, name):
        ax = fig.add_axes((left, y - 0.06, right - left, 0.12))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        arrow(ax, np.array([0.05, 0.3]), np.array([0.95, 0.3]), ACCENT, 1.8)
        ax.text(0.5, 0.62, name, ha="center", fontsize=8.5, color=ACCENT)

    picture(0.02, 0.66, "image", "Image")
    picture(0.78, 0.66, "vessel", "Shape and flow, together")
    step(0.24, 0.76, 0.76, "HybridModel, with the flow rate")
    picture(0.02, 0.2, "image", "Image")
    picture(0.4, 0.2, "mesh", "Mesh")
    picture(0.78, 0.2, "vessel", "Flow, in the vessel")
    step(0.24, 0.38, 0.3, "HybridModel")
    step(0.62, 0.76, 0.3, "Mesh to CFD")
    fig.text(0.69, 0.23, "with the flow rate", ha="center", fontsize=7.5, color=ACCENT)
    save(fig, "image_to_flow")


def toy_image(noise=0.0, half_width=None, seed=1, size=0.25):
    """Lengthwise slice of a bright vessel on a smooth dark background."""
    rng = np.random.default_rng(seed)
    x, y = np.meshgrid(np.arange(-0.75, 10.75, size) + size / 2, np.arange(-2, 2, size) + size / 2)
    inside = (np.abs(y) < 1.15 - 0.55 * np.exp(-(((x - 6.0) / 1.3) ** 2))) & (x > 0) & (x < 10)
    background = 0.28 + 0.1 * np.sin(0.9 * x) * np.cos(1.3 * y)
    return np.where(inside, 0.85, background) + rng.normal(0, noise, x.shape), inside


def blocks(ax, network):
    """Draws a U-Net or a HalfUNet with three levels. Taller means a higher resolution."""
    heights, width = [2.4, 1.5, 0.9], 0.42
    left = [0.6, 1.9, 3.2]
    tops = [5.4, 3.7, 2.3]

    def block(x, level, colour, scale=1.0):
        ax.add_patch(
            plt.Rectangle(
                (x, tops[level] - heights[level] / 2),
                width * scale,
                heights[level],
                fc=colour,
                ec=INK,
                lw=0.8,
            )
        )

    for level in range(3):
        block(left[level], level, WALL[level])
        if level < 2:
            start = np.array([left[level] + width, tops[level] - heights[level] / 4])
            arrow(ax, start, np.array([left[level + 1], tops[level + 1] + 0.15]), INK, 1.4)
    if network == "unet":
        right = [6.0, 4.7]
        for level in (1, 0):
            block(right[level], level, WALL[level])
            arrow(
                ax,
                np.array([left[level] + width, tops[level] + 0.2]),
                np.array([right[level], tops[level] + 0.2]),
                INLET,
                1.4,
            )
        arrow(
            ax, np.array([left[2] + width, tops[2]]), np.array([right[1], tops[1] - 0.35]), INK, 1.4
        )
        arrow(
            ax,
            np.array([right[1] + width, tops[1]]),
            np.array([right[0], tops[0] - 0.55]),
            INK,
            1.4,
        )
        ax.text(3.3, tops[0] + 0.38, "skip connections", ha="center", fontsize=9, color=INLET)
        end = right[0] + width
    else:
        plus = np.array([5.0, tops[0]])
        for level in range(3):
            arrow(
                ax,
                np.array([left[level] + width, tops[level]]),
                plus - [0.2, 0.12 * level],
                INLET,
                1.4,
            )
        ax.scatter(*plus, s=230, c="white", edgecolors=INK, zorder=5)
        ax.text(*plus, "+", ha="center", va="center", fontsize=13, zorder=6)
        ax.text(
            3.0,
            tops[0] + 0.38,
            "resize, then add",
            ha="center",
            fontsize=9,
            color=INLET,
        )
        block(5.95, 0, WALL[0])
        arrow(ax, plus + [0.2, 0], np.array([5.95, tops[0]]), INK, 1.4)
        end = 5.95 + width
    arrow(ax, np.array([0.05, tops[0]]), np.array([left[0], tops[0]]), INK, 1.4)
    arrow(ax, np.array([end, tops[0]]), np.array([end + 0.55, tops[0]]), INK, 1.4)
    for level, label in enumerate(["full resolution", "half", "a quarter"]):
        ax.text(7.25, tops[level] - 0.05, label, fontsize=9, color="#5d6b78", va="center")
    ax.set_xlim(0, 9.0)
    ax.set_ylim(1.6, 7.0)


def unet_halfunet():
    """The U-Net next to the HalfUNet."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    fig.subplots_adjust(left=0.02, right=0.99, top=0.84, bottom=0.02, wspace=0.05)
    for i, (ax, name, title, text) in enumerate(
        zip(
            axes,
            ["unet", "halfunet"],
            ["UNet", "HalfUNet"],
            ["The decoder goes back up step by step.", "One block replaces the whole decoder."],
            strict=True,
        )
    ):
        panel(ax, i + 1, title, text)
        blocks(ax, name)
    save(fig, "unet_halfunet")


def unet():
    """What the levels and the skip connections of a U-Net are for."""
    fig = plt.figure(figsize=(9, 3.9))
    ax = fig.add_axes((0.2, 0.02, 0.6, 0.9))
    ax.axis("off")
    blocks(ax, "unet")
    ax.text(1.35, 1.75, "encoder: what is it?", ha="center", fontsize=9.5, color=INK)
    ax.text(6.0, 1.75, "decoder: where exactly?", ha="center", fontsize=9.5, color=INK)
    image, mask = toy_image(0.08)
    for left, picture, title in ((0.01, image, "Image"), (0.81, mask, "Mask")):
        small = fig.add_axes((left, 0.58, 0.18, 0.2))
        small.imshow(picture, cmap="gray", vmin=0, vmax=1, aspect="auto")
        small.axis("off")
        small.set_title(title, fontsize=11, fontweight="bold")
    save(fig, "unet")


def image_pipeline():
    """The way of an image from a file to a batch, with its histogram."""
    image = toy_image(0.06)[0]
    raw = image * 3 + 1.5
    prepared = (raw - raw.mean()) / raw.std()
    fig = plt.figure(figsize=(9, 3.5))
    texts = [
        ("File", "One scan, any format."),
        ("Load", "Your function."),
        ("Transform", "Mean 0, spread 1."),
        ("Batch", "Several images."),
    ]
    for i, (title, text) in enumerate(texts):
        left = 0.02 + 0.25 * i
        fig.text(left, 0.9, f"{i + 1}  {title}", fontsize=12, fontweight="bold", color=INK)
        fig.text(left, 0.82, text, fontsize=9.5, color="#5d6b78")
        if i == 0:
            ax = fig.add_axes((left, 0.4, 0.2, 0.36))
            ax.add_patch(
                plt.Polygon(
                    [[3, 0], [3, 10], [6, 10], [7.6, 8.2], [7.6, 0]], fc=PALE, ec=INK, lw=1.2
                )
            )
            ax.plot([6, 6, 7.6], [10, 8.2, 8.2], color=INK, lw=1.2)
            ax.text(5.3, 4, "scan_01", ha="center", fontsize=9)
            ax.set_xlim(0, 10)
            ax.set_ylim(-0.3, 10.3)
            ax.axis("off")
        elif i < 3:
            ax = fig.add_axes((left, 0.48, 0.2, 0.26))
            ax.imshow(raw, cmap="gray", vmin=raw.min(), vmax=raw.max(), aspect="auto")
            ax.axis("off")
            ax = fig.add_axes((left, 0.14, 0.2, 0.24))
            values = raw if i == 1 else prepared
            ax.hist(values.ravel(), bins=30, range=(-2.5, 5), color=WALL[2])
            ax.axvline(values.mean(), color=ACCENT, lw=1.6)
            ax.set_yticks([])
            ax.set_xticks([-2, 0, 2, 4])
            ax.tick_params(labelsize=8, colors="#5d6b78")
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.set_xlim(-2.5, 5)
        else:
            for j in range(3):
                ax = fig.add_axes((left + 0.02 * j, 0.52 - 0.09 * j, 0.17, 0.22), zorder=j + 1)
                ax.imshow(
                    toy_image(0.06, seed=j + 2)[0][:, :: 1 if j % 2 else -1],
                    cmap="gray",
                    vmin=0,
                    vmax=1,
                    aspect="auto",
                )
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_color("white")
                    spine.set_linewidth(2)
        if i < 3:
            ax = fig.add_axes((left + 0.2, 0.55, 0.05, 0.1))
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis("off")
            arrow(ax, np.array([0.05, 0.5]), np.array([0.95, 0.5]), INK, 1.6, gap=(0, 0))
    fig.text(0.27, 0.02, "brightness, with the mean in red", fontsize=8.5, color="#5d6b78")
    save(fig, "image_pipeline")


def remove_noise():
    """The brightness across an edge: noisy, smoothed, and as it should be."""
    x = np.arange(60)
    clean = np.where((x > 18) & (x < 42), 1.0, 0.2)
    noisy = clean + np.random.default_rng(3).normal(0, 0.17, len(x))
    kernel = np.exp(-(np.arange(-9, 10) ** 2) / (2 * 3.0**2))
    smooth = np.convolve(np.pad(noisy, 9, mode="edge"), kernel / kernel.sum(), mode="valid")
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.9))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.74, bottom=0.06, wspace=0.08)
    panels = [
        ("Noisy", "The edge is sharp, the values are not.", noisy, GREY),
        ("Smoothed", "Less noise, but the edge is blurred.", smooth, ACCENT),
        ("What we want", "No noise, and a sharp edge.", clean, INLET),
    ]
    for i, (ax, (title, text, values, colour)) in enumerate(zip(axes, panels, strict=True)):
        panel(ax, i + 1, title, text)
        if i:
            ax.step(x, clean, where="mid", color=PALE, lw=5)
        ax.step(x, values, where="mid", color=colour, lw=1.8)
        ax.set_aspect("auto")
        ax.set_ylim(-0.35, 1.5)
        ax.set_xlim(-1, 60)
    save(fig, "remove_noise")


def landmark_model():
    """From an image to a latent vector, a graph and landmarks."""
    image = toy_image(0.06)[0]
    x = np.linspace(0.1, 9.9, 9)
    half = 1.15 - 0.55 * np.exp(-(((x - 6.0) / 1.3) ** 2))
    outline = np.r_[np.c_[x, half], np.c_[x, -half][::-1]]
    rng = np.random.default_rng(4)
    first = outline + rng.normal(0, 0.28, outline.shape)
    fig = plt.figure(figsize=(9, 2.7))
    texts = [
        ("Latent vector", "The image, in 32 numbers."),
        ("Graph", "One node per landmark."),
        ("Read", "The image, at the nodes."),
        ("Correct", "The final landmarks."),
    ]
    for i, (title, text) in enumerate(texts):
        left = 0.02 + 0.25 * i
        fig.text(left, 0.88, f"{i + 1}  {title}", fontsize=12, fontweight="bold", color=INK)
        fig.text(left, 0.78, text, fontsize=9.5, color="#5d6b78")
        ax = fig.add_axes((left, 0.2, 0.2, 0.42))
        ax.axis("off")
        ax.set_xlim(-0.75, 10.75)
        ax.set_ylim(-2, 2)
        shown = {"cmap": "gray", "vmin": 0, "vmax": 1, "origin": "lower", "aspect": "auto"}
        if i == 0:
            ax.imshow(image, extent=(-0.75, 6.2, -1.3, 1.3), **shown)
            ax.set_xlim(-0.75, 10.75)
            ax.set_ylim(-2, 2)
            arrow(ax, np.array([6.4, 0]), np.array([8.8, 0]), INK, 1.6, gap=(0, 0))
            for k, value in enumerate(rng.uniform(0.15, 0.9, 7)):
                ax.add_patch(
                    plt.Rectangle(
                        (9.2, -1.75 + 0.5 * k), 0.9, 0.5, fc=plt.cm.Blues(value), ec=INK, lw=0.7
                    )
                )
            continue
        if i > 1:
            ax.imshow(image, extent=(-0.75, 10.75, -2, 2), alpha=0.55, **shown)
        points = {1: None, 2: first, 3: outline}[i]
        if points is None:  # the nodes have no position yet
            angle = np.linspace(0, 2 * np.pi, len(outline), endpoint=False)
            points = np.c_[5 + 3.2 * np.cos(angle), 1.7 * np.sin(angle)]
        closed = np.r_[points, points[:1]]
        colour = {1: WALL[2], 2: ACCENT, 3: INLET}[i]
        ax.plot(*closed.T, color=colour, lw=1.2)
        ax.scatter(*points.T, s=20, c=colour, zorder=3)
    for i in range(3):
        ax = fig.add_axes((0.222 + 0.25 * i, 0.36, 0.045, 0.1))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        arrow(ax, np.array([0.05, 0.5]), np.array([0.95, 0.5]), INK, 1.6, gap=(0, 0))
    save(fig, "landmark_model")


if __name__ == "__main__":
    landmark_model()
    unet()
    unet_halfunet()
    image_pipeline()
    remove_noise()
    image_to_flow()
    image_to_mesh()
    element_quality()
    boundary_condition()
    message_reach()
    mesh_to_graph()
    virtual_node_gnn()
