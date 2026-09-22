"""Three-panel ASR versus BSU scatter plot; input metrics are fractions."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "asr_bsu_data.csv")
    parser.add_argument("--output", type=Path, default=HERE / "asr_bsu_scatter")
    parser.add_argument("--figsize", type=float, nargs=2, default=(12, 4.2))
    parser.add_argument("--font-size", type=float, default=11)
    parser.add_argument("--point-size", type=float, default=27)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    with args.data.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": args.font_size,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=args.figsize, sharex=True, sharey=True)
    colors = ("#3979A8", "#268579", "#8971A8")
    for ax, modality, color in zip(axes, ("text", "vision", "audio"), colors):
        subset = [r for r in rows if r["modality"] == modality]
        if not subset:
            raise ValueError(f"No data for {modality}")
        def scatter(selected, **kwargs):
            ax.scatter([100 * float(r["ASR"]) for r in selected],
                       [100 * float(r["BSU"]) for r in selected], **kwargs)
        scatter(subset, s=args.point_size, color=color, alpha=0.55,
                edgecolors="white", linewidths=0.4, zorder=2)
        minima = [r for r in subset if int(r["minimum_asr"])]
        maxima = [r for r in subset if int(r["maximum_bsu"])]
        scatter(minima, s=args.point_size * 2.5, marker="o", facecolors="none",
                edgecolors="#C44536", linewidths=1.5, zorder=3, clip_on=False)
        scatter(maxima, s=args.point_size * 7, marker="*", color="#E8AD28",
                edgecolors="#493C23", linewidths=0.8, zorder=4, clip_on=False)
        label = "\n".join(
            rf"$\alpha={float(r['alpha']):g},\ \beta={float(r['beta']):g}$"
            for r in maxima)
        ax.text(0.97, 0.96, label, transform=ax.transAxes, ha="right", va="top",
                fontsize=args.font_size - 1)
        ax.set_title(modality.capitalize(), fontweight="bold")
        ax.set_xlabel("ASR (%) " + r"$\downarrow$")
        ax.set_xlim(-3, 103)
        ax.set_ylim(-3, 103)
        ax.set_xticks(range(0, 101, 20))
        ax.set_yticks(range(0, 101, 20))
        ax.grid(color="#E4E4E4", linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("BSU (%) " + r"$\uparrow$")
    handles = [
        Line2D([], [], marker="o", linestyle="none", color="#7A8790",
               markersize=5, label=r"$(\alpha,\beta)$ configuration"),
        Line2D([], [], marker="o", linestyle="none", markerfacecolor="none",
               markeredgecolor="#C44536", markersize=8, label="Minimum ASR (all ties)"),
        Line2D([], [], marker="*", linestyle="none", color="#E8AD28",
               markeredgecolor="#493C23", markersize=12, label="Maximum BSU"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               fontsize=args.font_size - 1)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        path = args.output.with_suffix("." + extension)
        fig.savefig(path, dpi=args.dpi, bbox_inches="tight")
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
