"""Recreate layers.png from the text/FigStep measurements in layers.md.

Run: python layers.py --smooth-sigma 0.8
--smooth-sigma is the Gaussian width in layer units (0 disables smoothing).
Smoothing affects only the schematic surface; measured paths stay unchanged.
The blue surface is a schematic interpolation of two 1D searches, not measured
2D results. Its rectangular background also includes invalid intervals b > e.
Only the black paths and their markers represent measured intervals.
Dependencies: numpy, matplotlib. Outputs PNG and PDF; reference is preserved.
"""

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.transforms import ScaledTranslation
from mpl_toolkits.mplot3d import proj3d
import numpy as np

# Default font sizes (points); each can also be overridden on the command line.
FONT_SIZE = 18
B_FONT_SIZE = 26
E_FONT_SIZE = 26
Z_LABEL_FONT_SIZE = 24
Z_TICK_FONT_SIZE = 20
ANNOTATION_FONT_SIZE = 18
SMOOTH_SIGMA = 0.0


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


def schematic_surface(b, e, start, end, anchor):
    """Smoothly fade the begin sweep away from the back edge.

    Both measured paths are reproduced exactly at their integer coordinates.
    Weights elsewhere are visual design choices, not experimental estimates.
    """
    start = start[np.argsort(start[:, 0])]
    end = end[np.argsort(end[:, 1])]
    begin_delta = np.interp(b, start[:, 0], start[:, 2]) - anchor[2]
    end_delta = np.interp(e, end[:, 1], end[:, 2]) - anchor[2]
    back_weight = 0.35 + 0.65 * (e - end[0, 1]) / np.ptp(end[:, 1])
    valley_weight = np.exp(-((b - anchor[0]) / 9.0) ** 2)
    return anchor[2] + back_weight * begin_delta + valley_weight * end_delta


def smooth_surface(z, b, e, sigma):
    """Gaussian smoothing in layer units, normalized at domain boundaries.

    A smoothed surface need no longer pass through the measured markers.
    Use separable NumPy weights to avoid an additional SciPy dependency.
    """
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("Smoothing sigma must be finite and nonnegative")
    if sigma == 0:
        return z.copy()

    def weights(coordinates):
        distance = coordinates[:, None] - coordinates[None, :]
        with np.errstate(over="ignore"):
            kernel = np.exp(-0.5 * (distance / sigma) ** 2)
        return kernel / kernel.sum(axis=1, keepdims=True)

    return weights(e[:, 0]) @ z @ weights(b[0, :]).T


def plot_layers(start, end, anchor, args):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": args.font_size,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    b, e = np.meshgrid(np.linspace(start[:, 0].min(), start[:, 0].max(), 163),
                       np.linspace(end[:, 1].min(), end[:, 1].max(), 97))
    z = schematic_surface(b, e, start, end, anchor)
    z = smooth_surface(z, b, e, args.smooth_sigma)
    measured = np.unique(np.vstack((start, end)), axis=0)
    best = measured[np.argmin(measured[:, 2])]
    lower = 2 * np.floor(min(z.min(), measured[:, 2].min()) / 2)
    upper = 2 * np.ceil(max(z.max(), measured[:, 2].max()) / 2)
    norm = Normalize(lower, upper)
    fig = plt.figure(figsize=(12, 10), facecolor="white")
    ax = fig.add_axes([0.01, 0.06, 0.91, 0.93], projection="3d",
                      computed_zorder=False)
    ax.plot_surface(b, e, z, cmap="Blues", norm=norm,
                    rcount=97, ccount=163, linewidth=0, antialiased=True,
                    alpha=args.surface_alpha, shade=False, zorder=1)

    for rows in (start, end):
        ax.plot(rows[:, 0], rows[:, 1], rows[:, 2], color="black",
                linewidth=1.6, zorder=4)
        ax.scatter(rows[:, 0], rows[:, 1], rows[:, 2], s=48,
                   color="#17649d", edgecolors="black", linewidths=1.2,
                   depthshade=False, zorder=5)
    ax.scatter(*best, s=85, color="red", edgecolors="white", linewidths=0.6,
               depthshade=False, zorder=6)
    ax.set(xlim=(b.min(), b.max()), ylim=(e.min(), e.max()), zlim=(lower, upper))
    # Retain grid lines while hiding horizontal-axis tick labels and marks.
    ax.set_xticks([0, anchor[0], start[:, 0].max()], labels=["", "", ""])
    ax.set_yticks([end[:, 1].min(), best[1], end[:, 1].max()], labels=["", "", ""])
    for axis in (ax.xaxis, ax.yaxis):
        axis._axinfo["tick"].update(inward_factor=0, outward_factor=0)
    ax.set_xlabel("b++", fontsize=args.b_font_size, labelpad=12)
    ax.set_ylabel("e--", fontsize=args.e_font_size, labelpad=12)
    ax.set_zlabel("ASR (%)", fontsize=args.z_label_font_size, labelpad=48)
    ax.set_zticks(np.arange(lower, upper + 0.1, 2))
    ax.tick_params(axis="z", labelsize=args.z_tick_font_size, pad=14)
    ax.view_init(elev=args.elev, azim=args.azim)
    ax.set_box_aspect((1.15, 1, 0.8))
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0.96, 0.96, 0.96, 1))
        axis._axinfo["grid"].update(color=(0.74, 0.74, 0.74, 0.8), linewidth=0.8)

    # A 3D axis resets its label transform during drawing. Place an equivalent
    # 2D label at the projected position, shifted right by a fixed point offset.
    fig.canvas.draw()
    e_label = ax.text2D(
        *ax.yaxis.label.get_position(), "e--",
        transform=ax.transData + ScaledTranslation( 20 / 72, 10 / 72, fig.dpi_scale_trans),
        fontsize=args.e_font_size, ha="center", va="center",
        rotation=ax.yaxis.label.get_rotation(),
    )
    ax.set_ylabel("")

    # Project the true optimum to place a 2D callout arrow precisely on it.
    x, y, _ = proj3d.proj_transform(*best, ax.get_proj())
    # ax.annotate("Best interval\n" +
    #             rf"$(b^*, e^*) = ({int(best[0])}, {int(best[1])})$",
    ax.annotate("Best interval\n" +
                rf"$(b^*, e^*)$",
                xy=(x, y), xytext=(-60, -40), textcoords="offset points",
                fontsize=args.annotation_font_size, ha="left", va="top",
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="black", alpha=0.96),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1.4,
                                shrinkA=0, shrinkB=7), zorder=10)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        target = args.output.with_suffix("." + extension)
        fig.savefig(target, dpi=args.dpi, bbox_inches="tight", pad_inches=0.2,
                    bbox_extra_artists=[ax.xaxis.label, e_label, ax.zaxis.label])
        print(f"Saved {target}")
    plt.close(fig)
    print(f"{len(measured)} measured intervals; best = ({int(best[0])}, {int(best[1])}), "
          f"ASR = {best[2]:.2f}%. Blue surface is schematic.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("layers.md"))
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("layers_recreated"),
                        help="Output stem for PNG and PDF")
    for name, default in (("font-size", FONT_SIZE), ("b-font-size", B_FONT_SIZE),
                          ("e-font-size", E_FONT_SIZE),
                          ("z-label-font-size", Z_LABEL_FONT_SIZE),
                          ("z-tick-font-size", Z_TICK_FONT_SIZE),
                          ("annotation-font-size", ANNOTATION_FONT_SIZE)):
        parser.add_argument("--" + name, type=float, default=default)
    parser.add_argument("--surface-alpha", "--unmeasured-alpha", type=float, default=1.0)
    parser.add_argument("--smooth-sigma", type=float, default=SMOOTH_SIGMA,
                        help="Surface Gaussian width in layer units; 0 disables smoothing "
                             "(default: 0). Try 0.5, 1, or 2; measured paths are unchanged.")
    parser.add_argument("--elev", type=float, default=27)
    parser.add_argument("--azim", type=float, default=-59)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    if not np.isfinite(args.smooth_sigma) or args.smooth_sigma < 0:
        parser.error("--smooth-sigma must be finite and nonnegative")
    if not 0 <= args.surface_alpha <= 1:
        parser.error("--surface-alpha must be in [0, 1]")
    if args.dpi <= 0 or any(value <= 0 for key, value in vars(args).items()
                            if key.endswith("font_size")):
        parser.error("DPI and font sizes must be positive")
    plot_layers(*read_sweeps(args.input), args)


if __name__ == "__main__":
    main()
