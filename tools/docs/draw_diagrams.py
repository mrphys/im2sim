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
                for di, dj in ((1, 0), (0, 1), (1, 1 if j < n_y // 2 else -1)):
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


def structvn():
    """One block of StructVN."""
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
            axes[1].plot(*zip(point, centres[s], strict=False), color=colours[s], lw=1.1, alpha=0.75, zorder=2)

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
    for centre, colour, weight in zip(centres, colours, (1.4, 2.2, 1.1, 4.2, 1.1, 1.8), strict=False):
        arrow(axes[3], centre, vessel.nodes[node], colour, weight, gap=(10, 6))
    axes[3].scatter(*vessel.nodes[node], s=95, c=ACCENT, edgecolors="white", zorder=6)
    save(fig, "structvn")


if __name__ == "__main__":
    structvn()
