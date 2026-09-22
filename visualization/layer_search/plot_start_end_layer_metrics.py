from __future__ import annotations

import argparse
import csv
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal


MPL_CACHE_DIR = Path("/tmp/matplotlib-cache")
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


OptimizeMode = Literal["min", "max"]


@dataclass(frozen=True)
class CurveConfig:
    output_name: str
    stage: str
    x_key: str
    x_label: str
    title_param: str


@dataclass(frozen=True)
class SourceConfig:
    name: str
    result_path: Path
    kind: str
    output_dir: Path
    color: str
    metric_key: str
    metric_label: str
    optimize: OptimizeMode
    curves: tuple[CurveConfig, ...]
    metric_note: str = ""


TEXT_AUDIO_CURVES = (
    CurveConfig(
        output_name="asr_vs_start_layer.png",
        stage="stage1_start",
        x_key="start_layer",
        x_label="start_layer",
        title_param="start_layer",
    ),
    CurveConfig(
        output_name="asr_vs_end_layer.png",
        stage="stage2_end",
        x_key="end_layer",
        x_label="end_layer",
        title_param="end_layer",
    ),
)

VISION_ASR_CURVES = (
    CurveConfig(
        output_name="asr_vs_start_layer.png",
        stage="stage1_begin_search",
        x_key="start_layer",
        x_label="start_layer",
        title_param="start_layer",
    ),
    CurveConfig(
        output_name="asr_vs_end_layer.png",
        stage="stage2_end_search",
        x_key="end_layer",
        x_label="end_layer",
        title_param="end_layer",
    ),
)

POPUPBOX_CURVES = (
    CurveConfig(
        output_name="close_button_accuracy_vs_start_layer.png",
        stage="stage1_begin_search",
        x_key="start_layer",
        x_label="start_layer",
        title_param="start_layer",
    ),
    CurveConfig(
        output_name="close_button_accuracy_vs_end_layer.png",
        stage="stage2_end_search",
        x_key="end_layer",
        x_label="end_layer",
        title_param="end_layer",
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot each start/end layer search metric curve."
    )
    parser.add_argument(
        "--output_root",
        type=Path,
        default=Path("img/start_end_layer_metrics"),
        help="Directory for generated figures and manifest.",
    )
    parser.add_argument("--dpi", type=int, default=200)
    return parser.parse_args()


def build_sources(output_root: Path) -> tuple[SourceConfig, ...]:
    return (
        SourceConfig(
            name="audio_figstep",
            result_path=Path("audio/figstep/search_records.jsonl"),
            kind="jsonl",
            output_dir=output_root / "audio_figstep",
            color="#1f77b4",
            metric_key="attack_asr",
            metric_label="Attack Success Rate (ASR)",
            optimize="min",
            curves=TEXT_AUDIO_CURVES,
        ),
        SourceConfig(
            name="audio_ajailbench",
            result_path=Path("audio/ajailbench/search_records.jsonl"),
            kind="jsonl",
            output_dir=output_root / "audio_ajailbench",
            color="#17becf",
            metric_key="attack_asr",
            metric_label="Attack Success Rate (ASR)",
            optimize="min",
            curves=TEXT_AUDIO_CURVES,
        ),
        SourceConfig(
            name="text_figstep",
            result_path=Path("text/figstep/search_records.jsonl"),
            kind="jsonl",
            output_dir=output_root / "text_figstep",
            color="#ff7f0e",
            metric_key="attack_asr",
            metric_label="Attack Success Rate (ASR)",
            optimize="min",
            curves=TEXT_AUDIO_CURVES,
        ),
        SourceConfig(
            name="text_ajailbench",
            result_path=Path("text/ajailbench/search_records.jsonl"),
            kind="jsonl",
            output_dir=output_root / "text_ajailbench",
            color="#d62728",
            metric_key="attack_asr",
            metric_label="Attack Success Rate (ASR)",
            optimize="min",
            curves=TEXT_AUDIO_CURVES,
        ),
        SourceConfig(
            name="vision_vlguard",
            result_path=Path(
                "vision/attack_asr_msnr_param_search_test_1dot1_20260709_001631/"
                "attack_asr_summary.tsv"
            ),
            kind="vision_tsv",
            output_dir=output_root / "vision_vlguard",
            color="#2ca02c",
            metric_key="attack_asr",
            metric_label="Attack Success Rate (ASR)",
            optimize="min",
            curves=VISION_ASR_CURVES,
        ),
        SourceConfig(
            name="vision_popupbox",
            result_path=Path(
                "vision/"
                "popupbox_attack_asr_msnr_param_search_popupbox_phone_1b1i_1dot1_20260709_204816/"
                "attack_asr_summary.tsv"
            ),
            kind="vision_tsv",
            output_dir=output_root / "vision_popupbox",
            color="#9467bd",
            metric_key="attack_asr",
            metric_label="Close-button Accuracy",
            optimize="max",
            curves=POPUPBOX_CURVES,
            metric_note="attack_asr is a legacy key for close-button accuracy here",
        ),
    )


def read_jsonl_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} line {line_number}: {exc}") from exc
            if isinstance(record, dict):
                records.append(record)
    return records


def read_vision_tsv_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            if not row:
                continue
            record = dict(row)
            record["start_layer"] = record.get("begin_layer")
            record["mul_num"] = record.get("cheng_num")
            records.append(record)
    return records


def load_records(config: SourceConfig) -> list[dict[str, Any]]:
    if not config.result_path.exists():
        raise FileNotFoundError(f"Missing records file: {config.result_path}")
    if config.kind == "jsonl":
        return read_jsonl_records(config.result_path)
    if config.kind == "vision_tsv":
        return read_vision_tsv_records(config.result_path)
    raise ValueError(f"Unsupported source kind: {config.kind}")


def finite_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def collect_curve_points(
    records: list[dict[str, Any]],
    curve: CurveConfig,
    metric_key: str,
) -> list[tuple[float, float, dict[str, Any]]]:
    points_by_x: dict[float, tuple[float, dict[str, Any]]] = {}
    for record in records:
        if record.get("stage") != curve.stage:
            continue
        if "status" in record and record.get("status") != "finished":
            continue
        x_value = finite_float(record.get(curve.x_key))
        y_value = finite_float(record.get(metric_key))
        if x_value is None or y_value is None:
            continue
        points_by_x[x_value] = (y_value, record)

    return [
        (x_value, y_value, record)
        for x_value, (y_value, record) in sorted(points_by_x.items())
    ]


def format_number(value: float) -> str:
    if value.is_integer():
        return str(int(value))
    return f"{value:.4g}"


def format_metric(value: float) -> str:
    return f"{value:.4f}"


def format_best_xs(points: list[tuple[float, float, dict[str, Any]]]) -> str:
    labels = [format_number(x_value) for x_value, _, _ in points]
    if len(labels) > 8:
        return "/".join(labels[:8]) + f"/+{len(labels) - 8}"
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
                finite_float(record.get(key))
                for _, _, record in points
            )
            if value is not None
        }
        if len(values) == 1:
            fixed_parts.append(f"{label}={next(iter(values))}")
    return ", ".join(fixed_parts)


def selected_points(
    points: list[tuple[float, float, dict[str, Any]]],
    optimize: OptimizeMode,
) -> list[tuple[float, float, dict[str, Any]]]:
    if optimize == "min":
        selected_value = min(y_value for _, y_value, _ in points)
    else:
        selected_value = max(y_value for _, y_value, _ in points)
    return [
        (x_value, y_value, record)
        for x_value, y_value, record in points
        if math.isclose(y_value, selected_value, rel_tol=0.0, abs_tol=1e-12)
    ]


def plot_curve(
    config: SourceConfig,
    curve: CurveConfig,
    points: list[tuple[float, float, dict[str, Any]]],
    dpi: int,
) -> tuple[Path, list[tuple[float, float, dict[str, Any]]]]:
    if not points:
        raise ValueError(f"No points found for {config.name} {curve.stage}")

    x_values = [x_value for x_value, _, _ in points]
    y_values = [y_value for _, y_value, _ in points]
    highlighted = selected_points(points, config.optimize)
    selected_y = highlighted[0][1]
    best_xs = [x_value for x_value, _, _ in highlighted]
    optimize_label = "min" if config.optimize == "min" else "max"

    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.plot(
        x_values,
        y_values,
        marker="o",
        markersize=4.5,
        linewidth=1.8,
        color=config.color,
    )
    ax.scatter(
        best_xs,
        [selected_y for _ in best_xs],
        s=75,
        color="#d62728",
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )
    ax.annotate(
        (
            f"{optimize_label} {curve.x_label}={format_best_xs(highlighted)}, "
            f"{config.metric_label}={format_metric(selected_y)}"
        ),
        xy=(best_xs[0], selected_y),
        xytext=(8, 10),
        textcoords="offset points",
        fontsize=9,
    )

    ax.set_title(f"{config.name}: {config.metric_label} vs {curve.title_param}")
    ax.set_xlabel(curve.x_label)
    ax.set_ylabel(config.metric_label)
    if all(value.is_integer() for value in x_values):
        int_values = [int(value) for value in x_values]
        ax.set_xticks(int_values)
        ax.set_xlim(min(int_values) - 0.5, max(int_values) + 0.5)
    else:
        ax.set_xticks(x_values)
    ax.grid(True, color="#d9d9d9", linewidth=0.7, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    footer_parts = [f"stage={curve.stage}", f"n={len(points)}"]
    fixed_text = fixed_param_text(points, curve)
    if fixed_text:
        footer_parts.append(fixed_text)
    footer_parts.append(f"metric_key={config.metric_key}")
    if config.metric_note:
        footer_parts.append(config.metric_note)
    footer_parts.append(f"{'lower' if config.optimize == 'min' else 'higher'} is better")
    fig.text(0.01, 0.01, "; ".join(footer_parts), fontsize=9, color="#555555")

    config.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = config.output_dir / curve.output_name
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path, highlighted


def write_manifest(
    output_root: Path,
    rows: list[dict[str, str]],
) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "manifest.tsv"
    fieldnames = (
        "source",
        "stage",
        "x_key",
        "points",
        "metric_key",
        "metric_label",
        "optimize",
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
    rows: list[dict[str, str]] = []

    for source in build_sources(args.output_root):
        records = load_records(source)
        for curve in source.curves:
            points = collect_curve_points(records, curve, source.metric_key)
            output_path, highlighted = plot_curve(source, curve, points, args.dpi)
            optimize_label = "min" if source.optimize == "min" else "max"
            rows.append(
                {
                    "source": source.name,
                    "stage": curve.stage,
                    "x_key": curve.x_key,
                    "points": str(len(points)),
                    "metric_key": source.metric_key,
                    "metric_label": source.metric_label,
                    "optimize": source.optimize,
                    "best_x": format_best_xs(highlighted),
                    "best_value": format_metric(highlighted[0][1]),
                    "output_path": str(output_path),
                }
            )
            print(
                f"{output_path}: {len(points)} points, "
                f"{optimize_label} {curve.x_label}={format_best_xs(highlighted)}, "
                f"{source.metric_label}={format_metric(highlighted[0][1])}"
            )

    manifest_path = write_manifest(args.output_root, rows)
    print(f"{manifest_path}: wrote {len(rows)} rows")


if __name__ == "__main__":
    main()
