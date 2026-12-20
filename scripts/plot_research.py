"""Render the measured bracket and gallery studies, using only their saved outputs."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from scipy.ndimage import label

INK = "#142936"
TEAL = "#076b73"
RUST = "#b64a1d"


def _bracket(ax, rho, pitch):
    # The projection shows the actual thresholded cells. Draw only visible
    # boundary quads, from back to front, using grid-aligned face neighbours.
    cells = (rho >= 0.5).swapaxes(0, 1)
    labels, _ = label(cells)
    largest = np.argmax(np.bincount(labels.ravel())[1:]) + 1
    axis = np.array([0.28, -0.52, 0.97])
    axis /= np.linalg.norm(axis)
    right = np.cross([0, 0, 1], axis)
    right /= np.linalg.norm(right)
    camera = np.stack([right, np.cross(axis, right)]).T
    palette = [["#345169", "#244154", "#7196a4"], ["#ba4b1c", "#963b1b", "#ee8953"]]
    quads = []
    for i, sign in enumerate(np.sign(axis).astype(int)):
        neighbour = np.roll(cells, -sign, axis=i)
        edge = [slice(None)] * 3
        edge[i] = -1 if sign > 0 else 0
        neighbour[tuple(edge)] = False
        where = np.argwhere(cells & ~neighbour)
        u, v = np.delete(np.eye(3), i, axis=0)
        for idx in where:
            side = idx + np.eye(3)[i] * (sign > 0)
            q = np.array([side, side + u, side + u + v, side + v])
            color = palette[int(labels[tuple(idx)] != largest)][i]
            quads.append((idx @ axis, pitch * q @ camera, color))
    quads.sort(key=lambda x: x[0])
    _, points, colors = zip(*quads)
    ax.add_collection(PolyCollection(points, facecolors=colors, edgecolors=colors, linewidths=0.27))
    ax.set(xlim=(-0.8, 26.2), ylim=(-8.7, 16.2), aspect="equal")
    ax.axis("off")


def brackets(root):
    fig = plt.figure(figsize=(10.3, 7.65))
    fig.text(
        0.04, 0.947, "Mounting material and grid resolution", fontsize=19, weight="bold", color=INK
    )
    fig.text(
        0.04,
        0.907,
        "At density 0.5, orange cells share no face-connected path to the largest component.",
        color=RUST,
        fontsize=11,
    )
    for i, variant in enumerate(["adjacent", "collars"]):
        x = 0.04 + 0.48 * i
        fig.text(
            x,
            0.84,
            ["1 mm depth at the bores", "CAD annuli, radii 2–3 mm"][i],
            fontsize=13,
            weight="bold",
            color=TEAL,
        )
        for j, h in enumerate(["1", "0.5"]):
            f = root / "refinement" / h / variant
            record = json.loads((f / "report.json").read_text())
            r = record["assessment"]
            rho = np.load(f / "density.npy", allow_pickle=False)
            n = r["binary"]["components"]
            assert n == label(rho >= 0.5)[1]
            y = 0.50 - 0.38 * j
            ax = fig.add_axes([x, y, 0.44, 0.32])
            _bracket(ax, rho, float(h))
            fig.text(
                x,
                y + 0.025,
                f"{h} mm grid    /    {n} component" + ("s" if n != 1 else ""),
                fontsize=11,
                weight="bold",
                color=RUST if n != 1 else INK,
            )
            volume = r["stl"]["relative_mesh_volume_error"]
            work = r["physical"]["compliance"]
            fig.text(
                x,
                y - 0.005,
                f"Work  {work:.3f} N mm       STL volume vs target  {volume:+.2%}",
                color=INK,
                fontsize=10,
            )
    fig.text(
        0.04,
        0.037,
        "Same STEP solid, 100 N load and 40% budget. Volumes use the closed STL. Work uses the physical density.",
        fontsize=9.5,
        color=INK,
    )
    return fig


def gallery(root):
    data = json.loads((root / "gallery" / "comparison.json").read_text())
    names = [{"bow": "Arch", "channel": "Clearance"}.get(k, k.title()) for k in data]
    y = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 5.1))
    fig.subplots_adjust(left=0.13, right=0.96, top=0.73, bottom=0.17, wspace=0.35)
    fig.text(0.035, 0.91, "What changed during export?", fontsize=19, weight="bold", color=INK)
    fig.text(
        0.035,
        0.845,
        "Nine archived physical fields. Each pair uses the same input and density cutoff of 0.5.",
        fontsize=11,
        color=INK,
    )
    counts = [v["smooth"]["missing_load_nodes"] for v in data.values()]
    losses = []
    for k in data:
        r = json.loads((root / "gallery" / k / "report.json").read_text())
        losses.append(-100 * r["stl"]["relative_mesh_volume_error"])
    for ax, values, title in zip(
        axes,
        [counts, losses],
        ["Missing load nodes after smoothing", "STL volume below target, unsmoothed"],
    ):
        left = ax is axes[0]
        ax.set_title(title, fontsize=11, loc="left", pad=12, weight="bold", color=INK)
        ax.barh(y, values, height=0.48, color=RUST if left else TEAL)
        ax.set_yticks(y, labels=names if left else [])
        ax.set_ylim(len(y) - 0.5, -0.5)
        ax.set_xlim(0, 1.25 * max(values))
        ax.tick_params(axis="both", length=0, colors=INK, labelsize=10)
        ax.set_xticks([])
        ax.spines[:].set_visible(False)
        for j, v in enumerate(values):
            ax.text(
                v + 0.025 * max(values),
                j,
                str(v) if left else f"{v:.2f}%",
                va="center",
                fontsize=10,
                color=INK,
            )
    fig.text(
        0.13,
        0.061,
        f"{sum(v['raw']['missing_load_nodes'] for v in data.values())} missing load nodes without smoothing.",
        fontsize=9.5,
        color=INK,
    )
    fig.text(
        0.61,
        0.061,
        f"{sum(x > 2 for x in losses)} of {len(losses)} exceeded a 2% difference.",
        fontsize=9.5,
        color=INK,
    )
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for plot in [brackets, gallery]:
        fig = plot(args.root)
        fig.savefig(args.out / (plot.__name__ + ".png"), dpi=180)
        plt.close(fig)
