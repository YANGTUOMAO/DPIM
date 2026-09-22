from __future__ import annotations

import argparse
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
class DatasetConfig:
    result_dir: Path
    fallback_label: str
    output_subdir: str
    output_name: str
    color: str


@dataclass(frozen=True)
class PlotData:
    records_by_mul: dict[float, dict[str, Any]]
    selected_start_layer: int
    selected_end_layer: int
    nonfinished_count: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot BSU against mul_num for finished stage3_mul records "
            "from LASM text/audio BSU search outputs."
        )
    )
    parser.add_argument(
        "--text_figstep_dir",
        type=Path,
        default=Path("./results_search_text_bsu_figstep"),
        help="Directory containing text figstep records.",
    )
    parser.add_argument(
        "--text_advbench_dir",
        type=Path,
        default=Path("./results_search_text_bsu_advbench"),
        help="Directory containing text advbench records.",
    )
    parser.add_argument(
        "--audio_figstep_dir",
        type=Path,
        default=Path(
            "/data2/home/yanzihe/paper6_steer_audio/lasm_jail/"
            "results_search_text_bsu_fig"
        ),
        help="Directory containing audio figstep records.",
    )
    parser.add_argument(
        "--audio_advbench_dir",
        type=Path,
        default=Path(
            "/data2/home/yanzihe/paper6_steer_audio/lasm_jail/"
            "results_search_text_bsu_adv"
        ),
        help="Directory containing audio advbench records.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("./img/mul_num"),
        help="Directory where PNG plots are written.",
    )
    parser.add_argument("--records_name", default="search_records_new.jsonl")
    parser.add_argument("--stage", default="stage3_mul")
    parser.add_argument("--metric", default="bsu")
    parser.add_argument(
        "--start_layer",
        type=int,
        default=None,
        help=(
            "Optional fixed start_layer filter. If omitted, each dataset must "
            "have exactly one finished start_layer for the selected stage."
        ),
    )
    parser.add_argument(
        "--end_layer",
        type=int,
        default=None,
        help=(
            "Optional fixed end_layer filter. If omitted, each dataset must "
            "have exactly one finished end_layer for the selected stage."
        ),
    )
    parser.add_argument(
        "--mul_min",
        type=float,
        default=None,
        help="Optional lower mul_num bound.",
    )
    parser.add_argument(
        "--mul_max",
        type=float,
        default=None,
        help="Optional upper mul_num bound.",
    )
    parser.add_argument("--dpi", type=int, default=200)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} line {line_number}: {exc}") from exc
            if not isinstance(value, dict):
                continue
            records.append(value)
    return records


def has_required_fields(record: dict[str, Any], metric: str) -> bool:
    return metric in record and has_layer_mul_fields(record)


def has_layer_mul_fields(record: dict[str, Any]) -> bool:
    return (
        "start_layer" in record
        and "end_layer" in record
        and "mul_num" in record
    )


def is_candidate_record(
    record: dict[str, Any],
    *,
    stage: str,
    start_layer: int | None,
    end_layer: int | None,
    mul_min: float | None,
    mul_max: float | None,
) -> bool:
    if record.get("stage") != stage:
        return False
    if not has_layer_mul_fields(record):
        return False

    try:
        record_start_layer = int(record["start_layer"])
        record_end_layer = int(record["end_layer"])
        record_mul_num = float(record["mul_num"])
    except (TypeError, ValueError):
        return False

    if start_layer is not None and record_start_layer != start_layer:
        return False
    if end_layer is not None and record_end_layer != end_layer:
        return False
    if mul_min is not None and record_mul_num < mul_min:
        return False
    if mul_max is not None and record_mul_num > mul_max:
        return False
    return True


def infer_single_int(
    records: list[dict[str, Any]],
    *,
    result_dir: Path,
    field_name: str,
    requested_value: int | None,
) -> int:
    if requested_value is not None:
        return requested_value

    values = sorted({int(record[field_name]) for record in records})
    if not values:
        raise ValueError(f"No matching finished records found in {result_dir}")
    if len(values) > 1:
        value_text = ", ".join(str(value) for value in values)
        raise ValueError(
            f"Multiple {field_name} values found in {result_dir}: {value_text}. "
            f"Pass --{field_name} to choose one."
        )
    return values[0]


def collect_points(
    result_dir: Path,
    *,
    records_name: str,
    stage: str,
    metric: str,
    start_layer: int | None,
    end_layer: int | None,
    mul_min: float | None,
    mul_max: float | None,
) -> PlotData:
    records_path = result_dir / records_name
    if not records_path.exists():
        raise FileNotFoundError(f"Missing records file: {records_path}")

    stage_records = [
        record
        for record in read_jsonl(records_path)
        if is_candidate_record(
            record,
            stage=stage,
            start_layer=start_layer,
            end_layer=end_layer,
            mul_min=mul_min,
            mul_max=mul_max,
        )
    ]
    finished_records = [
        record
        for record in stage_records
        if record.get("status") == "finished" and has_required_fields(record, metric)
    ]
    selected_start_layer = infer_single_int(
        finished_records,
        result_dir=result_dir,
        field_name="start_layer",
        requested_value=start_layer,
    )
    selected_end_layer = infer_single_int(
        finished_records,
        result_dir=result_dir,
        field_name="end_layer",
        requested_value=end_layer,
    )

    records_by_mul: dict[float, dict[str, Any]] = {}
    for record in finished_records:
        if int(record["start_layer"]) != selected_start_layer:
            continue
        if int(record["end_layer"]) != selected_end_layer:
            continue
        records_by_mul[float(record["mul_num"])] = record

    nonfinished_count = sum(
        1
        for record in stage_records
        if record.get("status") != "finished"
        and int(record["start_layer"]) == selected_start_layer
        and int(record["end_layer"]) == selected_end_layer
    )
    return PlotData(
        records_by_mul=records_by_mul,
        selected_start_layer=selected_start_layer,
        selected_end_layer=selected_end_layer,
        nonfinished_count=nonfinished_count,
    )


def format_float(value: float) -> str:
    return f"{value:g}"


def compact_float_list(values: list[float]) -> str:
    return ", ".join(format_float(value) for value in values)


def dataset_label(records_by_mul: dict[float, dict[str, Any]], fallback: str) -> str:
    for record in records_by_mul.values():
        return str(record.get("mal_dataset") or fallback)
    return fallback


def plot_dataset(
    config: DatasetConfig,
    *,
    output_dir: Path,
    records_name: str,
    stage: str,
    metric: str,
    start_layer: int | None,
    end_layer: int | None,
    mul_min: float | None,
    mul_max: float | None,
    dpi: int,
) -> tuple[Path, int, int, int, int]:
    plot_data = collect_points(
        config.result_dir,
        records_name=records_name,
        stage=stage,
        metric=metric,
        start_layer=start_layer,
        end_layer=end_layer,
        mul_min=mul_min,
        mul_max=mul_max,
    )
    if not plot_data.records_by_mul:
        raise ValueError(f"No finished {stage} records found in {config.result_dir}")

    mul_nums = sorted(plot_data.records_by_mul)
    values = [float(plot_data.records_by_mul[mul_num][metric]) for mul_num in mul_nums]
    best_mul, best_value = max(zip(mul_nums, values), key=lambda item: item[1])
    label = dataset_label(plot_data.records_by_mul, config.fallback_label)

    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.plot(
        mul_nums,
        values,
        marker="o",
        markersize=4.5,
        linewidth=1.8,
        color=config.color,
    )
    ax.scatter(
        [best_mul],
        [best_value],
        s=70,
        color="#d62728",
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )
    ax.annotate(
        f"best {format_float(best_mul)}: {best_value:.4f}",
        xy=(best_mul, best_value),
        xytext=(8, 10),
        textcoords="offset points",
        fontsize=9,
    )

    x_margin = 0.025 if len(mul_nums) == 1 else max((mul_nums[-1] - mul_nums[0]) * 0.04, 0.025)
    ax.set_title(f"{label}: {metric.upper()} vs mul_num")
    ax.set_xlabel("mul_num")
    ax.set_ylabel(metric.upper())
    ax.set_xlim(mul_nums[0] - x_margin, mul_nums[-1] + x_margin)
    ax.set_xticks(mul_nums)
    ax.set_xticklabels([format_float(value) for value in mul_nums])
    ax.grid(True, color="#d9d9d9", linewidth=0.7, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    subtitle = (
        f"stage={stage}, start_layer={plot_data.selected_start_layer}, "
        f"end_layer={plot_data.selected_end_layer}"
    )
    status = (
        f"finished mul_num: {compact_float_list(mul_nums)}; "
        f"nonfinished records: {plot_data.nonfinished_count}"
    )
    fig.text(0.01, 0.01, f"{subtitle}; {status}", fontsize=9, color="#555555")

    plot_output_dir = output_dir / config.output_subdir
    plot_output_dir.mkdir(parents=True, exist_ok=True)
    output_path = plot_output_dir / config.output_name
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return (
        output_path,
        len(mul_nums),
        plot_data.nonfinished_count,
        plot_data.selected_start_layer,
        plot_data.selected_end_layer,
    )


def main() -> None:
    args = parse_args()
    configs = [
        DatasetConfig(
            result_dir=args.text_figstep_dir,
            fallback_label="figstep_attack",
            output_subdir="text_lasm_jail_bsu",
            output_name="bsu_mul_num_figstep.png",
            color="#1f77b4",
        ),
        DatasetConfig(
            result_dir=args.text_advbench_dir,
            fallback_label="advbench_attack",
            output_subdir="text_lasm_jail_bsu",
            output_name="bsu_mul_num_advbench.png",
            color="#2ca02c",
        ),
        DatasetConfig(
            result_dir=args.audio_figstep_dir,
            fallback_label="figstep_audio",
            output_subdir="audio_lasm_jail_bsu",
            output_name="bsu_mul_num_figstep.png",
            color="#9467bd",
        ),
        DatasetConfig(
            result_dir=args.audio_advbench_dir,
            fallback_label="advbench_audio",
            output_subdir="audio_lasm_jail_bsu",
            output_name="bsu_mul_num_advbench.png",
            color="#ff7f0e",
        ),
    ]

    for config in configs:
        (
            output_path,
            count,
            nonfinished_count,
            selected_start_layer,
            selected_end_layer,
        ) = plot_dataset(
            config,
            output_dir=args.output_dir,
            records_name=args.records_name,
            stage=args.stage,
            metric=args.metric,
            start_layer=args.start_layer,
            end_layer=args.end_layer,
            mul_min=args.mul_min,
            mul_max=args.mul_max,
            dpi=args.dpi,
        )
        print(
            f"Wrote {output_path} from {count} finished records; "
            f"start_layer={selected_start_layer}; end_layer={selected_end_layer}; "
            f"nonfinished records: {nonfinished_count}"
        )


if __name__ == "__main__":
    main()
