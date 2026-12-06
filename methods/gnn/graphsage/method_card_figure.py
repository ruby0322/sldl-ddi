"""Draws method_card.png for the GraphSAGE method card: one layer, and the whole model.

Run from anywhere:  python methods/gnn/graphsage/method_card_figure.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).with_name("method_card.png")
BLUE, GRAY, INK, MUTED, FILL = "#257de0", "#9c9c9c", "#191919", "#666666", "#f4f4f4"


def arrow(ax, start: tuple, end: tuple, color: str = INK) -> None:
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=11, lw=1.3, color=color))


def node(ax, xy: tuple, label: str, color: str) -> None:
    ax.add_patch(Circle(xy, 0.32, facecolor=color, edgecolor="white", lw=2, zorder=3))
    ax.text(*xy, label, ha="center", va="center", color="white", fontsize=11, zorder=4)


def box(ax, centre: tuple, w: float, h: float, text: str, edge: str = INK) -> None:
    x, y = centre
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                facecolor=FILL, edgecolor=edge, lw=1.2))
    ax.text(x, y, text, ha="center", va="center", fontsize=9, color=INK)


def draw_layer(ax) -> None:
    """h_v' = W_1 h_v + W_2 * mean of the neighbours' h_u."""
    ax.set_title("One GraphSAGE layer: own vector + mean of neighbours", fontsize=11, color=INK, loc="left")
    ax.text(1.0, 4.2, "neighbours of v", ha="center", fontsize=8.5, color=MUTED)
    for i, y in enumerate([3.6, 2.8, 2.0], start=1):
        node(ax, (1.0, y), f"$u_{i}$", GRAY)
        arrow(ax, (1.35, y), (2.8, 2.8), MUTED)
    box(ax, (3.5, 2.8), 1.4, 0.7, "mean")
    arrow(ax, (4.2, 2.8), (5.0, 2.8))
    box(ax, (5.6, 2.8), 1.2, 0.7, r"$\times\, W_2$")

    node(ax, (1.0, 0.6), "$v$", BLUE)
    ax.text(1.0, -0.1, "drug v itself", ha="center", va="top", fontsize=8.5, color=MUTED)
    arrow(ax, (1.35, 0.6), (5.0, 0.6), BLUE)
    box(ax, (5.6, 0.6), 1.2, 0.7, r"$\times\, W_1$", edge=BLUE)

    ax.add_patch(Circle((7.5, 1.7), 0.3, facecolor="white", edgecolor=INK, lw=1.2))
    ax.text(7.5, 1.7, "+", ha="center", va="center", fontsize=13, color=INK)
    arrow(ax, (6.2, 2.8), (7.28, 1.92))
    arrow(ax, (6.2, 0.6), (7.28, 1.48), BLUE)
    arrow(ax, (7.8, 1.7), (8.85, 1.7))
    node(ax, (9.2, 1.7), "$v'$", BLUE)
    ax.text(9.2, 1.2, "new vector of v", ha="center", va="top", fontsize=8.5, color=MUTED)


def draw_model(ax) -> None:
    """Learned vectors -> 2 GraphSAGE layers -> h_u * h_v -> MLP -> score."""
    ax.set_title("The whole model", fontsize=11, color=INK, loc="left")
    steps = ["learned vector per drug\n(4,267 drugs × 256)", "GraphSAGE layer × 2", "pair (u, v):  $h_u \\odot h_v$",
             "MLP (2 layers)", "score: higher =\nmore likely to interact"]
    ys = [3.85, 2.95, 2.05, 1.15, 0.25]
    for i, (text, y) in enumerate(zip(steps, ys)):
        box(ax, (1.8, y), 3.4, 0.68, text, edge=BLUE if i == 1 else INK)
        if i:
            arrow(ax, (1.8, ys[i - 1] - 0.34), (1.8, y + 0.34))


def main() -> None:
    fig, (ax_layer, ax_model) = plt.subplots(1, 2, figsize=(10, 3.5), gridspec_kw={"width_ratios": [10, 3.8]})
    for ax, width in ((ax_layer, 10), (ax_model, 3.8)):
        ax.set_xlim(0, width)
        ax.set_ylim(-0.4, 4.4)
        ax.set_aspect("equal")
        ax.axis("off")
    draw_layer(ax_layer)
    draw_model(ax_model)
    fig.tight_layout()
    fig.savefig(OUT, dpi=200, facecolor="white")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
