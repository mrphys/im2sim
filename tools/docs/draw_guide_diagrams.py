"""
Draw the diagrams of the API guides: `python draw_guide_diagrams.py` writes them to `im2sim/*/diagrams`.

The diagrams are pictures, not reference pages. The only words in them are names from the code. Everything else is
explained in the caption and the text of the guide.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from draw_diagrams import ACCENT, GREY, INK, INLET, OUTLET, PALE, WALL, Vessel, arrow, toy_image
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

PACKAGE = Path(__file__).parents[2] / "im2sim"
BLUE, LIGHT, TARGET = WALL[2], "#d6e0f2", INLET
CODE = {"family": "DejaVu Sans Mono", "fontsize": 11.5, "color": INK}
CENTRE = {"ha": "center", "va": "center"}


class Drawing:
    """A figure measured in inches, with one canvas on top for arrows and words."""

    def __init__(self, width, height):
        self.size = width, height
        self.fig = plt.figure(figsize=self.size)
        self.canvas = self.axes(0, 0, width, height, (0, width), (0, height))
        self.canvas.set_zorder(10)

    def axes(self, x, y, width, height, xlim=(-0.75, 10.75), ylim=(-2, 2)):
        w, h = self.size
        ax = self.fig.add_axes((x / w, y / h, width / w, height / h))
        ax.set(xlim=xlim, ylim=ylim)
        ax.patch.set_alpha(0)
        ax.axis("off")
        return ax

    def arrow(self, start, end, colour=INK, **options):
        arrow(self.canvas, start, end, colour, 1.8, gap=(0, 0), **options)

    def name(self, x, y, text, **options):
        self.canvas.text(x, y, text, **{**CODE, **CENTRE, **options})

    def save(self, module, name):
        path = PACKAGE / module / "diagrams" / f"{name}.svg"
        self.fig.savefig(path, facecolor="white", metadata={"Date": None})
        plt.close(self.fig)


def show(ax, values, cmap="gray", **options):
    extent = (-0.75, 10.75, -2, 2)
    options = {"vmin": 0, "vmax": 1, "extent": extent, "aspect": "auto", **options}
    ax.imshow(values, cmap=cmap, origin="lower", **options)


def tube(vessel):
    """The nodes of the same mesh without the narrowing."""
    points = vessel.nodes.copy()
    points[:, 1] = np.tile(np.linspace(-1.15, 1.15, vessel.shape[1]), vessel.shape[0])
    return points


def draw_mesh(ax, vessel, points=None, colours=BLUE, line=GREY, size=22):
    points = vessel.nodes if points is None else points
    for a, b in vessel.edges:
        ax.plot(*points[[a, b]].T, color=line, lw=1.0, zorder=2)
    ax.scatter(*points.T, s=size, c=colours, edgecolors="white", linewidths=0.6, zorder=3)


def structure_colours(vessel, wall=BLUE):
    colours = {None: GREY, 0: INLET, 5: OUTLET}
    return [colours.get(vessel.structure(n), wall) for n in range(len(vessel.nodes))]


def table(ax, n_rows, n_columns, colour):
    """A table of `n_rows` x `n_columns` cells. `colour(row, column)` gives the colour of each."""
    for i in range(n_rows):
        for j in range(n_columns):
            ax.add_patch(Rectangle((j, n_rows - 1 - i), 1, 1, fc=colour(i, j), ec="white", lw=2.0))
    ax.set(xlim=(-0.05, n_columns + 0.05), ylim=(-0.05, n_rows + 0.05))


def box(ax, x, y, width, height, colour, edge="none", **options):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), width, height, boxstyle="round,pad=0,rounding_size=0.08", fc=colour, ec=edge, **options
        )
    )  # fmt: skip


def configs():
    """A network is made of blocks, and a block of layers."""
    d = Drawing(9, 2.6)
    c = d.canvas
    # The network
    bars = [(0.35, 2.05, 1.5), (0.85, 1.35, 1.0), (1.35, 0.85, 0.6), (1.85, 1.35, 1.0), (2.35, 2.05, 1.5)]  # fmt: skip
    for i, (x, _, height) in enumerate(bars):
        box(c, x, 1.55 - height / 2, 0.3, height, ACCENT if i == 1 else BLUE)
    d.name(1.5, 0.35, "UNet.Config")
    # One block: two layers
    for i, x in enumerate((4.0, 4.85)):
        box(c, x, 0.9, 0.7, 1.3, ACCENT if i == 0 else "#eaa3ae")
    d.arrow((3.0, 1.55), (3.75, 1.55))
    d.name(4.78, 0.35, "UNet.BlockConfig")
    # The parts of one layer
    for i, text in enumerate(("Conv", "InstanceNorm", "Dropout")):
        box(c, 7.0, 1.85 - 0.5 * i, 1.6, 0.4, LIGHT)
        d.name(7.8, 2.05 - 0.5 * i, text, fontsize=10.5)
    d.arrow((5.85, 1.55), (6.7, 1.55))
    d.name(7.8, 0.35, "UNet.LayerConfig")
    d.save("cnn", "configs")


def residual_connections():
    """Where the three presets add the connection."""
    d = Drawing(9, 3.5)
    rows = [("add_input_residual()", 0, 4), ("add_conv1_residual()", 1, 4),
            ("add_input_concat_residual()", 0, 3)]  # fmt: skip
    for row, (name, source, target) in enumerate(rows):
        y = 2.65 - 1.12 * row
        d.name(0.1, y, name, ha="left")
        points = 3.9 + 1.18 * np.arange(5)
        d.canvas.plot([points[0] - 0.3, points[-1] + 0.35], [y, y], color=GREY, lw=1.8, zorder=0)
        for layer in range(1, 5):
            x = (points[layer - 1] + points[layer]) / 2
            box(d.canvas, x - 0.3, y - 0.2, 0.6, 0.4, BLUE, zorder=3)
            d.name(x, y, str(layer), color="white", zorder=5)
        a, b, top = points[source], points[target], y + 0.48
        d.canvas.plot([a, a, b], [y, top, top], color=ACCENT, lw=2.2, zorder=2)
        arrow(d.canvas, (b, top), (b, y + 0.02), ACCENT, 2.2, gap=(0, 0))
        d.canvas.scatter(a, y, s=34, color=ACCENT, zorder=4)
    d.save("cnn", "residual_connections")


def data_pipeline():
    """Files become samples, and samples become a batch."""
    d = Drawing(9, 2.6)
    vessel = Vessel(n_x=11, n_y=3)
    image = toy_image(0.07)[0]
    for i in range(3):  # files
        x, y = 0.25 + 0.16 * i, 1.35 - 0.16 * i
        d.canvas.add_patch(
            Polygon([[x, y], [x, y + 0.9], [x + 0.45, y + 0.9], [x + 0.65, y + 0.7], [x + 0.65, y]],
                    fc="white", ec=INK, lw=1.3, zorder=i)
        )  # fmt: skip

    def sample(x, y, values, colour, width=1.5):
        height = width * 4 / 11.5
        ax = d.axes(x, y + height + 0.1, width, height)
        show(ax, values)
        draw_mesh(d.axes(x, y, width, height), vessel, colours=colour, size=14)

    sample(2.45, 0.9, 0.3 + 0.35 * image, GREY)
    sample(5.0, 0.9, image, BLUE)
    for i in range(3):
        offset = 0.2 * i
        box(d.canvas, 7.25 + offset, 1.0 - offset, 1.15, 1.2, "white", edge=INK, lw=1.2, zorder=i)
    # the front sample of the batch, drawn above its card
    for i, kind in enumerate(("image", "mesh")):
        ax = d.axes(7.72, 1.22 - 0.48 * i, 1.0, 0.36)
        ax.set_zorder(20)
        if kind == "image":
            show(ax, image)
        else:
            draw_mesh(ax, vessel, size=7)
    for start, end, name in ((1.4, 2.3, "load_fn"), (4.05, 4.9, "transforms"), (6.6, 7.15, "DataLoader")):  # fmt: skip
        d.arrow((start, 1.5), (end, 1.5))
        d.name((start + end) / 2, 0.55, name)
    d.save("data", "data_pipeline")


def pipeline_inverse():
    """A pipeline runs forwards, and backwards."""
    d = Drawing(9, 2.3)
    shades = [WALL[0], WALL[1], WALL[2]]
    for i, colour in enumerate(shades):
        box(d.canvas, 3.1 + 1.0 * i, 0.75, 0.8, 0.8, colour)
        d.name(3.5 + 1.0 * i, 1.15, str(i + 1), color="white", fontsize=14)
    x = np.linspace(-3, 3, 60)
    for left, width, centre, colour in ((0.4, 0.28, 2.1, GREY), (7.0, 1.0, 0.0, BLUE)):
        ax = d.axes(left, 0.72, 1.6, 0.85, (-3.1, 3.1), (0, 1.1))
        ax.fill_between(x, np.exp(-(((x - centre) / width) ** 2)), color=colour, lw=0)
        ax.plot([-3.1, 3.1], [0, 0], color=INK, lw=1.4)
        ax.plot([0, 0], [0, 1.1], color=INK, lw=0.9, ls=":")
    d.arrow((2.3, 1.85), (6.7, 1.85), BLUE)
    d.arrow((6.7, 0.45), (2.3, 0.45), ACCENT)
    d.name(4.5, 2.1, "pipeline(sample)", color=BLUE)
    d.name(4.5, 0.2, "pipeline.inverse(sample)", color=ACCENT)
    d.save("data", "pipeline_inverse")


def node_channel_selection():
    """Only some nodes, and only some channels."""
    d = Drawing(9, 2.6)
    vessel = Vessel(n_x=11, n_y=3)
    chosen = [vessel.structure(n) in (0, 5) for n in range(len(vessel.nodes))]
    ax = d.axes(0.3, 0.75, 4.6, 1.6)
    draw_mesh(ax, vessel, colours=[ACCENT if c else GREY for c in chosen], size=85)
    d.name(2.6, 0.3, 'include_ids=["inlet_index", "outlet_index"]', fontsize=10)
    ax = d.axes(6.3, 0.65, 1.5, 1.6)
    table(ax, 9, 3, lambda i, j: ACCENT if i not in (3, 4, 5) and j != 1 else PALE)
    for j, name in enumerate("xyz"):
        d.name(6.55 + 0.5 * j, 2.42, name)
    d.name(7.05, 0.3, "predict_channels=[0, 2]", fontsize=10)
    d.save("gnn", "node_channel_selection")


def hybrid_model():
    """Image features, read at the nodes of a template, move the nodes."""
    d = Drawing(9, 3.0)
    vessel = Vessel(n_x=13, n_y=3)
    template, image = tube(vessel), toy_image(0.07)[0]
    features = toy_image(0.05, size=0.5, seed=3)[0]
    w, h = 2.1, 0.73
    show(d.axes(0.2, 1.85, w, h), image)
    draw_mesh(d.axes(0.2, 0.6, w, h), vessel, template)
    d.name(0.2 + w / 2, 2.8, "image")
    d.name(0.2 + w / 2, 0.4, "graph")
    ax = d.axes(3.55, 1.25, w, h)
    show(ax, features, "Blues", vmax=1.4)
    draw_mesh(ax, vessel, template, ACCENT, INK)
    ax = d.axes(6.75, 1.25, w, h)
    show(ax, image, alpha=0.55)
    draw_mesh(ax, vessel, colours=ACCENT, line=INK)
    d.name(6.75 + w / 2, 0.98, "out_graph")
    d.arrow((2.4, 2.2), (3.45, 1.8))
    d.arrow((2.4, 0.95), (3.45, 1.4))
    d.arrow((5.75, 1.6), (6.65, 1.6))
    d.name(3.15, 2.4, "image_encoder", ha="left")
    d.name(6.2, 2.15, "graph_model")
    d.save("hybrid", "hybrid_model")


def sample_image():
    """Every node gets the value of the image at its position."""
    d = Drawing(9, 2.0)
    vessel = Vessel(n_x=9, n_y=5)
    rows, columns = np.mgrid[0:8, 0:23]
    values = 0.5 + 0.5 * np.sin(columns / 3.2) * np.cos(rows / 3.0)
    points = tube(vessel) * [0.95, 1.3] + [0.25, 0]
    row, column = np.round((points[:, 1] + 1.75) / 0.5), np.round((points[:, 0] + 0.5) / 0.5)
    at_nodes = values[row.astype(int).clip(0, 7), column.astype(int).clip(0, 22)]
    left = d.axes(0.4, 0.4, 3.45, 1.2)
    show(left, values, "viridis")
    draw_mesh(left, vessel, points, "white", "#ffffff90", size=30)
    right = d.axes(5.15, 0.4, 3.45, 1.2)
    draw_mesh(right, vessel, points, plt.cm.viridis(at_nodes), GREY, size=75)
    d.arrow((4.1, 1.0), (4.95, 1.0))
    d.name(4.5, 1.8, "sample_image")
    d.save("hybrid", "sample_image")


def rasterizer():
    """The nodes are drawn into an image."""
    d = Drawing(9, 2.0)
    vessel = Vessel(n_x=17, n_y=5)
    drawn = np.zeros((16, 46))
    cell = np.array([11.5 / 46, 4 / 16])
    for x, y in vessel.nodes:
        column, row = ((np.array([x, y]) + [0.75, 2]) / cell).astype(int)
        drawn[row - 1 : row + 2, max(column - 1, 0) : column + 2] = 1
    left = d.axes(0.4, 0.4, 3.45, 1.2)
    draw_mesh(left, vessel, size=30)
    right = d.axes(5.15, 0.4, 3.45, 1.2)
    show(right, 0.12 + 0.8 * drawn)
    d.arrow((4.1, 1.0), (4.95, 1.0))
    d.name(4.5, 1.8, "MaskRasterizer")
    d.save("hybrid", "rasterizer")


def chamfer():
    """The distance to the nearest point, in both directions."""
    d = Drawing(9, 2.5)
    angle = np.linspace(0.12, 0.88, 9) * np.pi
    target = np.c_[-1.0 * np.cos(angle), np.sin(angle)] * [4.6, 2.6]
    angle = np.linspace(0.16, 0.8, 6) * np.pi
    predicted = np.c_[-1.0 * np.cos(angle), np.sin(angle)] * [4.0, 1.75]
    for left, start, end, colour in ((0.3, target, predicted, TARGET), (4.8, predicted, target, ACCENT)):  # fmt: skip
        ax = d.axes(left, 0.15, 3.9, 2.2, (-5, 5), (0.1, 3.1))
        for point in start:
            nearest = end[np.argmin(np.linalg.norm(end - point, axis=1))]
            arrow(ax, point, nearest, colour, 1.8, gap=(4, 5))
        ax.scatter(*target.T, s=75, c=TARGET, edgecolors="white", zorder=5)
        ax.scatter(*predicted.T, s=75, c=ACCENT, edgecolors="white", zorder=5)
    d.name(4.5, 1.1, "+", fontsize=22)
    d.save("losses", "chamfer")


def knn_feature_loss():
    """One predicted node, compared with the three nearest nodes of the target."""
    d = Drawing(9, 2.6)
    rng = np.random.default_rng(6)
    grid = np.stack(np.meshgrid(np.arange(9) * 1.3, np.arange(4) * 1.2), -1).reshape(-1, 2)
    target = grid + rng.uniform(-0.25, 0.25, grid.shape)
    node = np.array([5.75, 1.75])

    def colours(points):
        return plt.cm.viridis(0.05 + 0.085 * points[:, 0])

    ax = d.axes(1.5, 0.1, 6.0, 2.4, (-0.7, 11.1), (-0.6, 4.1))
    nearest = target[np.argsort(np.linalg.norm(target - node, axis=1))[:3]]
    for point in nearest:
        ax.plot(*np.c_[node, point], color=ACCENT, lw=2.4, zorder=1)
    ax.scatter(*target.T, s=130, c=colours(target), edgecolors="white", zorder=3)
    ax.scatter(*nearest.T, s=130, c=colours(nearest), edgecolors=ACCENT, linewidths=2, zorder=4)
    ax.scatter(*node, s=190, marker="s", color=ACCENT, edgecolors="white", zorder=5)
    d.save("losses", "knn_feature_loss")


def mesh_quality():
    """What each loss prefers (left, blue), and what it penalises (right, red)."""
    d = Drawing(9, 3.3)
    good, bad = (BLUE, LIGHT), (ACCENT, "#f6d5da")

    def cell(ax, points, style):
        ax.add_patch(Polygon(points, fc=style[1], ec=style[0], lw=1.7, joinstyle="round"))

    def strip(ax, x, style):
        points = np.c_[x, np.tile([0.1, 0.9], 4)[: len(x)]]
        for i in range(len(x) - 2):
            cell(ax, points[i : i + 3], style)

    def vessel_end(ax, cap, style):
        """The end of a vessel, seen from the side. `cap` is the line of its inlet, from bottom to top."""
        cap = np.asarray(cap, dtype=float)
        ax.add_patch(Polygon(np.r_[cap, [[2, 1], [2, 0]]], fc=style[1], ec="none"))
        for y, x in ((0, cap[0, 0]), (1, cap[-1, 0])):
            ax.plot([x, 2], [y, y], color=GREY, lw=2)
        ax.plot(*cap.T, color=style[0], lw=3, solid_capstyle="round")

    def moved(ax, heights, style):
        x = np.linspace(0.1, 1.9, len(heights))
        ax.plot(x, np.zeros_like(x), color=GREY, lw=1.5)
        for a, height in zip(x, heights, strict=True):
            arrow(ax, (a, 0), (a, height), style[0], 1.7, gap=(0, 2))
        ax.plot(x, heights, color=style[0], lw=1.5)
        ax.scatter(x, heights, s=32, color=style[0], zorder=5)

    panels = [
        ("EdgeLengthDeviationLoss", lambda ax: strip(ax, np.linspace(0.1, 1.9, 6), good),
         lambda ax: strip(ax, np.array([0.0, 0.2, 0.45, 1.5, 1.6, 2.0]), bad)),
        ("AspectRatioLoss", lambda ax: cell(ax, [[0.5, 0.05], [1.5, 0.05], [1, 0.92]], good),
         lambda ax: cell(ax, [[0, 0.4], [2, 0.4], [1.1, 0.58]], bad)),
        ("InversionLoss", lambda ax: fan(ax, (1, 0.5), good, good), lambda ax: fan(ax, (1.95, 0.88), good, bad)),
        ("CapAlignmentLoss", lambda ax: vessel_end(ax, [[0.4, 0], [0.4, 1]], good),
         lambda ax: vessel_end(ax, [[0.4, 0], [0.15, 0.25], [0.6, 0.5], [0.2, 0.75], [0.4, 1]], bad)),
        ("PerpendicularCapLoss", lambda ax: vessel_end(ax, [[0.4, 0], [0.4, 1]], good),
         lambda ax: vessel_end(ax, [[0.05, 0], [0.9, 1]], bad)),
        ("SmoothDisplacementLoss", lambda ax: moved(ax, [0.5, 0.58, 0.66, 0.7, 0.66], good),
         lambda ax: moved(ax, [0.5, 0.58, 0.14, 0.95, 0.66], bad)),
    ]  # fmt: skip

    def fan(ax, middle, style, wrong):
        corners = np.array([[0.4, 0.0], [1.6, 0.0], [1.6, 1.0], [0.4, 1.0]])
        for i in range(4):
            a, b = corners[i], corners[(i + 1) % 4]
            (ax_, ay), (bx, by) = a - middle, b - middle
            inverted = ax_ * by - ay * bx < 0
            cell(ax, [middle, a, b], wrong if inverted else style)
        ax.scatter(*middle, s=34, color=wrong[0], zorder=5)

    for i, (name, left, right) in enumerate(panels):
        x, y = 0.2 + 3.0 * (i % 3), 1.85 - 1.65 * (i // 3)
        for j, draw in enumerate((left, right)):
            draw(d.axes(x + 1.38 * j, y, 1.22, 0.72, (-0.1, 2.1), (-0.15, 1.15)))
        d.name(x + 1.3, y + 1.02, name, fontsize=10.5)
    d.save("losses", "mesh_quality")


def mesh_to_graph():
    """Cells become edges, and labels become lists of nodes."""
    d = Drawing(9, 2.0)
    vessel = Vessel(n_x=13, n_y=5)
    left = d.axes(0.4, 0.45, 3.45, 1.2)
    (n_x, n_y), p = vessel.shape, vessel.nodes
    present = set(vessel.edges)
    for i in range(n_x - 1):
        for j in range(n_y - 1):
            a, b, c, e = (
                vessel.index(*k) for k in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))
            )
            halves = ((a, b, c), (a, c, e)) if (a, c) in present else ((a, b, e), (b, c, e))
            for triangle in halves:
                left.add_patch(Polygon(p[list(triangle)], fc=LIGHT, ec=BLUE, lw=1.0))
    right = d.axes(5.15, 0.45, 3.45, 1.2)
    draw_mesh(right, vessel, colours=structure_colours(vessel), size=42)
    d.arrow((4.1, 1.05), (4.95, 1.05))
    d.name(2.12, 0.2, "mesh")
    d.name(6.87, 0.2, "graph")
    d.save("mesh_ops", "mesh_to_graph")


def transform_targeting():
    """First the entry of the sample, then the attribute of the graph, then the columns."""
    d = Drawing(9, 2.5)
    vessel = Vessel(n_x=11, n_y=3)
    show(d.axes(0.3, 1.6, 1.75, 0.61), toy_image(0.07)[0], alpha=0.35)
    draw_mesh(d.axes(0.3, 0.75, 1.75, 0.61), vessel, colours=ACCENT, size=26)
    for i, (name, columns) in enumerate((("x", 4), ("coords", 3), ("y", 1))):
        y = 1.75 - 0.52 * i
        ax = d.axes(4.35, y, 0.2 * columns, 0.42)
        table(ax, 3, columns, lambda *_, colour=ACCENT if i == 0 else PALE: colour)
        d.name(4.2, y + 0.21, name, ha="right", color=ACCENT if i == 0 else "#7b8794")
    table(d.axes(7.0, 0.72, 1.45, 1.45), 6, 4, lambda i, j: ACCENT if j < 3 else PALE)
    d.arrow((2.3, 1.45), (3.0, 1.45))
    d.arrow((5.6, 1.45), (6.6, 1.45))
    d.name(1.18, 0.25, 'keys="graph"')
    d.name(4.35, 0.25, 'attr="x"')
    d.name(7.72, 0.25, "channels=[0, 1, 2]")
    d.save("transforms", "transform_targeting")


def sample_vs_dataset():
    """Two samples: as they are, each scaled on its own, and both scaled in the same way."""
    d = Drawing(9, 2.4)
    for i, (name, heights) in enumerate((("", (0.3, 1.0)), ("Norm", (1, 1)), ("FitNorm", (0.3, 1.0)))):  # fmt: skip
        ax = d.axes(0.6 + 3.0 * i, 0.6, 1.8, 1.6, (-0.6, 1.6), (0, 1.1))
        faded = i == 0
        for j, (height, colour) in enumerate(zip(heights, (BLUE, OUTLET), strict=True)):
            ax.bar(j, height, width=0.7, color=colour, alpha=0.45 if faded else 1)
        ax.plot([-0.6, 1.6], [0, 0], color=INK, lw=1.6)
        d.name(1.5 + 3.0 * i, 0.3, name)
    d.name(1.5, 0.3, "original", family="DejaVu Sans")
    d.save("transforms", "sample_vs_dataset")


if __name__ == "__main__":
    configs()
    residual_connections()
    data_pipeline()
    pipeline_inverse()
    node_channel_selection()
    hybrid_model()
    sample_image()
    rasterizer()
    chamfer()
    knn_feature_loss()
    mesh_quality()
    mesh_to_graph()
    transform_targeting()
    sample_vs_dataset()
