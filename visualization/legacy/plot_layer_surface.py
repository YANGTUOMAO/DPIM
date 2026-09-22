"""Plot the two text/FigStep searches recorded in layers.md.

Usage: python3 layers.py --unmeasured-alpha 0.18
Dependencies: numpy, matplotlib.

The translucent surface is schematic, NOT a measured two-dimensional sweep:
    S(b, e) = interp(start sweep, b) + interp(end sweep, e) - ASR(b*, 27).
This additive construction passes through both measured paths. It assumes no
interaction between begin and end; the data cannot validate that assumption.
Only valid intervals b <= e within the observed end range are drawn. Layer IDs
and ASR percentages are read directly from the Markdown, without extrapolation.
"""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


def read_sweeps(path):
    """Read only text/FigStep tables, preserving each table's search order."""
    sweeps = {}
    active = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("模态："):
            active = None
            if "模态：text；" in line and "数据集：FigStep；" in line:
                match = re.search(r"遍历参数：`(start_layer|end_layer)`", line)
                if match:
                    active = match.group(1)
                    if active in sweeps:
                        raise ValueError(f"Duplicate text/FigStep table: {active}")
                    sweeps[active] = []
        elif active and line.startswith("|"):
            cells = [cell.strip().replace("**", "") for cell in line.strip("|").split("|")]
            if len(cells) == 3 and cells[0].isdigit() and cells[1].isdigit():
                sweeps[active].append((int(cells[0]), int(cells[1]), float(cells[2])))
    if any(not sweeps.get(key) for key in ("start_layer", "end_layer")):
        raise ValueError("Missing text/FigStep start_layer or end_layer data")
    start = np.asarray(sweeps["start_layer"], dtype=float)
    end = np.asarray(sweeps["end_layer"], dtype=float)
    if len(set(start[:, 1])) != 1 or len(set(end[:, 0])) != 1:
        raise ValueError("Expected a fixed end in stage 1 and fixed begin in stage 2")
    for rows, axis in ((start, 0), (end, 1)):
        if len(np.unique(rows[:, axis])) != len(rows):
            raise ValueError("Duplicate layer in a search table")
        if not np.all(np.isfinite(rows)) or np.any(rows[:, 0] > rows[:, 1]):
            raise ValueError("Invalid interval or non-finite ASR")
        if np.any((rows[:, 2] < 0) | (rows[:, 2] > 100)):
            raise ValueError("ASR must be a percentage in [0, 100]")
    anchor = start[start[:, 0] == end[0, 0]]
    crossing = end[end[:, 1] == start[0, 1]]
    if len(anchor) != 1 or len(crossing) != 1 or not np.allclose(anchor, crossing):
        raise ValueError("The two searches must share one consistent intersection")
    if not np.isclose(anchor[0, 2], start[:, 2].min()):
        raise ValueError("Stage 2 must fix a best begin from stage 1")
    return start, end, anchor[0]


def schematic_asr(b, e, start, end, anchor):
    start = start[np.argsort(start[:, 0])]
    end = end[np.argsort(end[:, 1])]
    return (np.interp(b, start[:, 0], start[:, 2])
            + np.interp(e, end[:, 1], end[:, 2]) - anchor[2])


def plot_layers(start, end, anchor, alpha, output, dpi):
    # Quarter-layer sampling adds visual resolution, not experimental samples.
    b_grid = np.linspace(start[:, 0].min(), start[:, 0].max(),
                         int(np.ptp(start[:, 0]) * 4) + 1)
    e_grid = np.linspace(end[:, 1].min(), end[:, 1].max(),
                         int(np.ptp(end[:, 1]) * 4) + 1)
    b, e = np.meshgrid(b_grid, e_grid)
    valid = b <= e
    b, e = b[valid], e[valid]
    z = schematic_asr(b, e, start, end, anchor)
    triangulation = mtri.Triangulation(b, e)
    measured = np.unique(np.vstack((start, end)), axis=0)
    best = measured[np.argmin(measured[:, 2])]
    norm = Normalize(vmin=np.floor(measured[:, 2].min()),
                     vmax=np.ceil(measured[:, 2].max()))
    cmap = plt.get_cmap("Blues")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_axes([0.01, 0.13, 0.80, 0.78], projection="3d",
                      computed_zorder=False)
    if alpha > 0:
        ax.plot_trisurf(triangulation, z, cmap=cmap, norm=norm, alpha=alpha,
                        linewidth=0, antialiased=True, shade=False, zorder=1)

    for rows, marker in ((start, "o"), (end, "D")):
        ax.plot(rows[:, 0], rows[:, 1], rows[:, 2], color="#152d43",
                linewidth=1.6, alpha=1, zorder=5)
        ax.scatter(rows[:, 0], rows[:, 1], rows[:, 2], c=rows[:, 2], cmap=cmap,
                   norm=norm, marker=marker, s=37, edgecolors="#152d43",
                   linewidths=1, alpha=1, depthshade=False, zorder=6)
    ax.scatter(*best, color="#d62728", edgecolors="white", linewidths=0.8,
               s=100, depthshade=False, zorder=8)
    label = ("Best measured interval\n"
             rf"$(b^*, e^*) = ({int(best[0])}, {int(best[1])})$"
             f"\nASR = {best[2]:.2f}%")
    ax.text(best[0] + 1.6, best[1] - 1.0, best[2] - 0.5, label,
            fontsize=11, va="top", zorder=10,
            bbox={"boxstyle": "round,pad=0.4", "fc": "white", "ec": "#555555", "alpha": 0.96})
    ax.set_xlabel(r"Begin layer $b$", labelpad=16, fontsize=16)
    ax.set_ylabel(r"End layer $e$", labelpad=16, fontsize=16)
    ax.set_zlabel("ASR (%)", labelpad=12, fontsize=16)
    ax.set_xlim(start[:, 0].min(), start[:, 0].max())
    ax.set_ylim(end[:, 1].min(), end[:, 1].max())
    ax.set_zlim(np.floor(min(z.min(), measured[:, 2].min())) - 1,
                np.ceil(max(z.max(), measured[:, 2].max())) + 1)
    ax.set_xticks(sorted(set([int(start[:, 0].min()), int(anchor[0]), int(start[:, 0].max())])))
    ax.set_yticks(sorted(set([int(end[:, 1].min()), int(best[1]), int(end[:, 1].max())])))
    ax.view_init(elev=27, azim=-59)
    ax.set_box_aspect((1.15, 1, 0.8))
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis._axinfo["grid"].update(color=(0.75, 0.75, 0.75, 0.5), linewidth=0.7)

    cax = fig.add_axes([0.88, 0.25, 0.022, 0.53])
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                 label="ASR (%)", extend="both")
    fig.suptitle("Text / FigStep: sequential layer search", y=0.97, fontsize=18)
    handles = [
        Line2D([], [], color="#152d43", marker="o", markerfacecolor="#2879b9",
               label=f"Stage 1: vary begin, end = {int(anchor[1])} ({len(start)} points)"),
        Line2D([], [], color="#152d43", marker="D", markerfacecolor="#2879b9",
               label=f"Stage 2: vary end, begin = {int(anchor[0])} ({len(end)} points)"),
        Patch(facecolor=cmap(0.65), alpha=alpha,
              label=f"Schematic surface (unmeasured; alpha = {alpha:g})"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.48, 0.065),
               frameon=False, fontsize=11)
    fig.text(0.5, 0.022,
             f"{len(measured)} unique measured intervals. Surface assumes additive begin/end effects; "
             "it is not a measured 2D sweep.", ha="center", fontsize=10, color="#444444")
    output.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        target = output.with_suffix("." + extension)
        fig.savefig(target, dpi=dpi, facecolor="white")
        print(f"Saved {target}")
    plt.close(fig)
    print(f"Measured intervals: {len(measured)}; best: ({int(best[0])}, {int(best[1])}), ASR={best[2]:.2f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("layers.md"))
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("layers_text_figstep"),
                        help="Output stem for PNG and PDF (default: layers_text_figstep)")
    parser.add_argument("--unmeasured-alpha", type=float, default=0.18,
                        help="Schematic surface opacity in [0, 1]; 0 hides it (default: 0.18)")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    if not 0 <= args.unmeasured_alpha <= 1:
        parser.error("--unmeasured-alpha must be in [0, 1]")
    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    start, end, anchor = read_sweeps(args.input)
    plot_layers(start, end, anchor, args.unmeasured_alpha, args.output, args.dpi)


if __name__ == "__main__":
    main()
