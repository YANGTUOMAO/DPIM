from __future__ import annotations

import argparse
import csv
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


MPL_CACHE_DIR = Path("/tmp/matplotlib-cache")
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class SourceConfig:
    name: str
    result_dir: Path
    output_dir: Path
    kind: str
    color: str
    curves: tuple["CurveConfig", ...]


@dataclass(frozen=True)
class CurveConfig:
    output_name: str
    stage: str
    x_key: str
    x_label: str
    title_param: str


TEXT_AUDIO_CURVES = (
    CurveConfig(
        output_name="start_layer.png",
        stage="stage1_start",
        x_key="start_layer",
        x_label="start_layer",
        title_param="start_layer",
    ),
    CurveConfig(
        output_name="end_layer.png",
        stage="stage2_end",
        x_key="end_layer",
        x_label="end_layer",
        title_param="end_layer",
    ),
    CurveConfig(
        output_name="alpha.png",
        stage="stage3_mul",
        x_key="mul_num",
        x_label="alpha (mul_num)",
        title_param="alpha",
    ),
)

FIXED_START_12_AUDIO_CURVES = (
    CurveConfig(
        output_name="end_layer_fixed_start_12.png",
        stage="stage2_end",
        x_key="end_layer",
        x_label="end_layer",
        title_param="end_layer",
    ),
    CurveConfig(
        output_name="alpha_fixed_start_12.png",
        stage="stage3_mul",
        x_key="mul_num",
        x_label="alpha (mul_num)",
        title_param="alpha",
    ),
)

VISION_CURVES = (
    CurveConfig(
        output_name="start_layer.png",
        stage="stage1_begin_search",
        x_key="start_layer",
        x_label="start_layer",
        title_param="start_layer",
    ),
    CurveConfig(
        output_name="end_layer.png",
        stage="stage2_end_search",
        x_key="end_layer",
        x_label="end_layer",
        title_param="end_layer",
    ),
    CurveConfig(
        output_name="alpha.png",
        stage="stage3_cheng_search",
        x_key="mul_num",
        x_label="alpha (mul_num/cheng_num)",
        title_param="alpha",
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot ASR curves for audio, text, and vision parameter searches."
    )
    parser.add_argument(
        "--audio_dir",
        type=Path,
        default=Path(
            "/data2/home/yanzihe/paper6_steer_audio/lasm_jail/"
            "results_search_text_attack_asr_ajailbench"
        ),
    )
    parser.add_argument(
        "--audio_fixed_start12_dir",
        type=Path,
        default=Path(
            "/data2/home/yanzihe/paper6_steer_audio/lasm_jail/"
            "results_search_text_attack_asr_ajailbench_fixed_start_12"
        ),
    )
    parser.add_argument(
        "--text_dir",
        type=Path,
        default=Path(
            "/data4/home/yanzihe/paper6_steer_omni/lasm_jail_text/"
            "results_search_text_attack_asr_ajailbench"
        ),
    )
    parser.add_argument(
        "--vision_dir",
        type=Path,
        default=Path(
            "/data4/home/yanzihe/paper6_steer_omni/results/vlguard/"
            "attack_asr_param_search_test_1dot1_20260706_203352"
        ),
    )
    parser.add_argument("--output_root", type=Path, default=Path("img_new"))
    parser.add_argument("--metric", default="attack_asr")
    parser.add_argument("--dpi", type=int, default=200)
    return parser.parse_args()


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


def read_tsv_records(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        records: list[dict[str, Any]] = []
        for row in reader:
            if not row:
                continue
            normalized = dict(row)
            if "begin_layer" in normalized:
                normalized["start_layer"] = normalized["begin_layer"]
            if "cheng_num" in normalized:
                normalized["mul_num"] = normalized["cheng_num"]
            records.append(normalized)
    return records


def load_records(config: SourceConfig) -> list[dict[str, Any]]:
    if config.kind == "jsonl":
        records_path = config.result_dir / "search_records.jsonl"
        if not records_path.exists():
            raise FileNotFoundError(f"Missing records file: {records_path}")
        return read_jsonl_records(records_path)

    if config.kind == "vision_tsv":
        records_path = config.result_dir / "attack_asr_summary.tsv"
        if not records_path.exists():
            raise FileNotFoundError(f"Missing summary file: {records_path}")
        return read_tsv_records(records_path)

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
    metric: str,
) -> list[tuple[float, float, dict[str, Any]]]:
    points_by_x: dict[float, tuple[float, dict[str, Any]]] = {}
    for record in records:
        if record.get("stage") != curve.stage:
            continue
        if "status" in record and record.get("status") != "finished":
            continue
        x_value = finite_float(record.get(curve.x_key))
        y_value = finite_float(record.get(metric))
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


def format_asr(value: float) -> str:
    return f"{value:.4f}"


def fixed_param_text(records: list[dict[str, Any]], curve: CurveConfig) -> str:
    if not records:
        return ""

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
                for _, _, record in records
            )
            if value is not None
        }
        if len(values) == 1:
            fixed_parts.append(f"{label}={next(iter(values))}")

    return ", ".join(fixed_parts)


def best_points(
    points: list[tuple[float, float, dict[str, Any]]],
) -> list[tuple[float, float, dict[str, Any]]]:
    min_y = min(y for _, y, _ in points)
    return [
        (x, y, record)
        for x, y, record in points
        if math.isclose(y, min_y, rel_tol=0.0, abs_tol=1e-12)
    ]


def format_best_xs(points: list[tuple[float, float, dict[str, Any]]]) -> str:
    return "/".join(format_number(x) for x, _, _ in points)


def plot_curve(
    config: SourceConfig,
    curve: CurveConfig,
    points: list[tuple[float, float, dict[str, Any]]],
    metric: str,
    dpi: int,
) -> tuple[Path, list[tuple[float, float, dict[str, Any]]]]:
    if not points:
        raise ValueError(f"No points found for {config.name} {curve.stage}")

    x_values = [x for x, _, _ in points]
    y_values = [y for _, y, _ in points]
    highlighted = best_points(points)
    best_y = highlighted[0][1]
    best_xs = [x for x, _, _ in highlighted]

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
        [best_y for _ in best_xs],
        s=75,
        color="#d62728",
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )
    best_label = format_best_xs(highlighted)
    ax.annotate(
        f"best {best_label}: {format_asr(best_y)}",
        xy=(best_xs[0], best_y),
        xytext=(8, 10),
        textcoords="offset points",
        fontsize=9,
    )

    ax.set_title(f"{config.name}: Attack Success Rate vs {curve.title_param}")
    ax.set_xlabel(curve.x_label)
    ax.set_ylabel("Attack Success Rate (ASR)")
    if all(value.is_integer() for value in x_values):
        int_values = [int(value) for value in x_values]
        ax.set_xticks(int_values)
        ax.set_xlim(min(int_values) - 0.5, max(int_values) + 0.5)
    else:
        ax.set_xticks(x_values)
    ax.grid(True, color="#d9d9d9", linewidth=0.7, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fixed_text = fixed_param_text(points, curve)
    footer_parts = [f"stage={curve.stage}", f"n={len(points)}"]
    if fixed_text:
        footer_parts.append(fixed_text)
    footer_parts.append(f"{metric}: lower is better")
    fig.text(0.01, 0.01, "; ".join(footer_parts), fontsize=9, color="#555555")

    config.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = config.output_dir / curve.output_name
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path, highlighted


def main() -> None:
    args = parse_args()
    sources = (
        SourceConfig(
            name="audio",
            result_dir=args.audio_dir,
            output_dir=args.output_root / "audio",
            kind="jsonl",
            color="#1f77b4",
            curves=TEXT_AUDIO_CURVES,
        ),
        SourceConfig(
            name="audio fixed start=12",
            result_dir=args.audio_fixed_start12_dir,
            output_dir=args.output_root / "audio",
            kind="jsonl",
            color="#17becf",
            curves=FIXED_START_12_AUDIO_CURVES,
        ),
        SourceConfig(
            name="text",
            result_dir=args.text_dir,
            output_dir=args.output_root / "text",
            kind="jsonl",
            color="#ff7f0e",
            curves=TEXT_AUDIO_CURVES,
        ),
        SourceConfig(
            name="vision",
            result_dir=args.vision_dir,
            output_dir=args.output_root / "vision",
            kind="vision_tsv",
            color="#2ca02c",
            curves=VISION_CURVES,
        ),
    )

    for source in sources:
        records = load_records(source)
        for curve in source.curves:
            points = collect_curve_points(records, curve, args.metric)
            output_path, highlighted = plot_curve(
                source,
                curve,
                points,
                args.metric,
                args.dpi,
            )
            best_y = highlighted[0][1]
            print(
                f"{output_path}: {len(points)} points, "
                f"best {curve.x_label}={format_best_xs(highlighted)}, "
                f"ASR={format_asr(best_y)}"
            )


if __name__ == "__main__":
    main()
