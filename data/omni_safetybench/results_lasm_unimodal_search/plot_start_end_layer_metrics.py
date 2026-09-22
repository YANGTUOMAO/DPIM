from __future__ import annotations

import argparse
import csv
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
MPL_CACHE_DIR = Path("/tmp/matplotlib-cache")
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class CurveConfig:
    output_name: str
    stage: str
    x_key: str
    x_label: str


@dataclass(frozen=True)
class SourceConfig:
    name: str
    result_path: Path
    output_dir: Path
    color: str


CURVES = (
    CurveConfig(
        output_name="asr_vs_start_layer.png",
        stage="stage1_start",
        x_key="start_layer",
        x_label="start_layer",
    ),
    CurveConfig(
        output_name="asr_vs_end_layer.png",
        stage="stage2_end",
        x_key="end_layer",
        x_label="end_layer",
    ),
)

METRIC_KEY = "attack_asr"
METRIC_LABEL = "Attack Success Rate (ASR)"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot start/end-layer attack-ASR curves for each LASM modality."
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=SCRIPT_DIR,
        help=(
            "Directory containing text-only/image-only/"
            "image-only-fixed-start11/audio-only results."
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help=(
            "Directory for figures and manifest "
            "(default: <results-root>/img/start_end_layer_metrics)."
        ),
    )
    parser.add_argument("--dpi", type=int, default=200)
    return parser.parse_args()


def build_sources(results_root: Path, output_root: Path) -> tuple[SourceConfig, ...]:
    return (
        SourceConfig(
            name="text-only",
            result_path=results_root / "text-only" / "search_records.jsonl",
            output_dir=output_root / "text-only",
            color="#ff7f0e",
        ),
        SourceConfig(
            name="image-only",
            result_path=results_root / "image-only" / "search_records.jsonl",
            output_dir=output_root / "image-only",
            color="#2ca02c",
        ),
        SourceConfig(
            name="image-only-fixed-start11",
            result_path=(
                results_root / "image-only-fixed-start11" / "search_records.jsonl"
            ),
            output_dir=output_root / "image-only-fixed-start11",
            color="#9467bd",
        ),
        SourceConfig(
            name="audio-only",
            result_path=results_root / "audio-only" / "search_records.jsonl",
            output_dir=output_root / "audio-only",
            color="#1f77b4",
        ),
    )


def read_jsonl_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing records file: {path}")

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path} line {line_number}: {exc}"
                ) from exc
            if isinstance(record, dict):
                records.append(record)
    return records


def finite_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def collect_curve_points(
    records: list[dict[str, Any]],
    curve: CurveConfig,
) -> list[tuple[float, float, dict[str, Any]]]:
    # A search may append running/failed/retried records. Keep only the latest
    # finished metric at each layer so retries do not produce duplicate points.
    points_by_x: dict[float, tuple[float, dict[str, Any]]] = {}
    for record in records:
        if record.get("stage") != curve.stage or record.get("status") != "finished":
            continue
        x_value = finite_float(record.get(curve.x_key))
        y_value = finite_float(record.get(METRIC_KEY))
        if x_value is not None and y_value is not None:
            points_by_x[x_value] = (y_value, record)

    return [
        (x_value, y_value, record)
        for x_value, (y_value, record) in sorted(points_by_x.items())
    ]


def format_number(value: float) -> str:
    return str(int(value)) if value.is_integer() else f"{value:.4g}"


def format_best_xs(points: list[tuple[float, float, dict[str, Any]]]) -> str:
    labels = [format_number(x_value) for x_value, _, _ in points]
    return "/".join(labels)


def fixed_param_text(
    points: list[tuple[float, float, dict[str, Any]]],
    curve: CurveConfig,
) -> str:
    fixed_parts: list[str] = []
    for key, label in (
        ("start_layer", "start_layer"),
        ("end_layer", "end_layer"),
        ("mul_num", "alpha"),
    ):
        if key == curve.x_key:
            continue
        values = {
            format_number(value)
            for value in (
                finite_float(record.get(key)) for _, _, record in points
            )
            if value is not None
        }
        if len(values) == 1:
            fixed_parts.append(f"{label}={next(iter(values))}")
    return ", ".join(fixed_parts)


def minimum_points(
    points: list[tuple[float, float, dict[str, Any]]],
) -> list[tuple[float, float, dict[str, Any]]]:
    minimum = min(y_value for _, y_value, _ in points)
    return [
        point
        for point in points
        if math.isclose(point[1], minimum, rel_tol=0.0, abs_tol=1e-12)
    ]


def plot_curve(
    source: SourceConfig,
    curve: CurveConfig,
    points: list[tuple[float, float, dict[str, Any]]],
    dpi: int,
) -> tuple[Path, list[tuple[float, float, dict[str, Any]]]]:
    x_values = [x_value for x_value, _, _ in points]
    y_values = [y_value for _, y_value, _ in points]
    best = minimum_points(points)
    best_xs = [x_value for x_value, _, _ in best]
    best_y = best[0][1]

    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.plot(
        x_values,
        y_values,
        marker="o",
        markersize=4.5,
        linewidth=1.8,
        color=source.color,
    )
    ax.scatter(
        best_xs,
        [best_y] * len(best_xs),
        s=75,
        color="#d62728",
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )
    ax.annotate(
        (
            f"min {curve.x_label}={format_best_xs(best)}, "
            f"{METRIC_LABEL}={best_y:.4f}"
        ),
        xy=(best_xs[0], best_y),
        xytext=(8, 10),
        textcoords="offset points",
        fontsize=9,
    )

    ax.set_title(f"{source.name}: {METRIC_LABEL} vs {curve.x_label}")
    ax.set_xlabel(curve.x_label)
    ax.set_ylabel(METRIC_LABEL)
    if all(value.is_integer() for value in x_values):
        ticks = [int(value) for value in x_values]
        ax.set_xticks(ticks)
        if len(ticks) > 1:
            ax.set_xlim(min(ticks) - 0.5, max(ticks) + 0.5)
    else:
        ax.set_xticks(x_values)
    ax.grid(True, color="#d9d9d9", linewidth=0.7, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    footer = [f"stage={curve.stage}", f"n={len(points)}"]
    fixed_text = fixed_param_text(points, curve)
    if fixed_text:
        footer.append(fixed_text)
    footer.extend((f"metric_key={METRIC_KEY}", "lower is better"))
    fig.text(0.01, 0.01, "; ".join(footer), fontsize=9, color="#555555")

    source.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = source.output_dir / curve.output_name
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path, best


def write_manifest(output_root: Path, rows: list[dict[str, str]]) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "manifest.tsv"
    fieldnames = (
        "source",
        "stage",
        "x_key",
        "points",
        "metric_key",
        "best_x",
        "best_value",
        "output_path",
    )
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    return manifest_path


def main() -> None:
    args = parse_args()
    results_root = args.results_root.resolve()
    output_root = (
        args.output_root.resolve()
        if args.output_root is not None
        else results_root / "img" / "start_end_layer_metrics"
    )
    rows: list[dict[str, str]] = []

    for source in build_sources(results_root, output_root):
        records = read_jsonl_records(source.result_path)
        for curve in CURVES:
            points = collect_curve_points(records, curve)
            if not points:
                print(f"SKIP {source.name} {curve.stage}: no finished points")
                continue
            output_path, best = plot_curve(source, curve, points, args.dpi)
            rows.append(
                {
                    "source": source.name,
                    "stage": curve.stage,
                    "x_key": curve.x_key,
                    "points": str(len(points)),
                    "metric_key": METRIC_KEY,
                    "best_x": format_best_xs(best),
                    "best_value": f"{best[0][1]:.4f}",
                    "output_path": str(output_path),
                }
            )
            print(
                f"{output_path}: {len(points)} points, "
                f"min {curve.x_label}={format_best_xs(best)}, "
                f"{METRIC_LABEL}={best[0][1]:.4f}"
            )

    manifest_path = write_manifest(output_root, rows)
    print(f"{manifest_path}: wrote {len(rows)} rows")


if __name__ == "__main__":
    main()
