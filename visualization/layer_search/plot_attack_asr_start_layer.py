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


DEFAULT_RECORDS_NAMES = ("search_records_new.jsonl", "search_records.jsonl")
DATASET_CHOICES = ("figstep", "advbench")


@dataclass(frozen=True)
class DatasetConfig:
    result_dir: Path
    fallback_label: str
    output_name: str
    color: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot attack success rate against start_layer for finished "
            "stage1_start records from LASM BSU search outputs."
        )
    )
    parser.add_argument(
        "--figstep_dir",
        type=Path,
        default=Path(
            "/data2/home/yanzihe/paper6_steer_audio/lasm_jail/"
            "results_search_text_bsu_fig_seed43_m1p15"
        ),
        help="Directory containing figstep records.",
    )
    parser.add_argument(
        "--advbench_dir",
        type=Path,
        default=Path(
            "/data2/home/yanzihe/paper6_steer_audio/lasm_jail/"
            "results_search_text_bsu_adv_seed43_m1p15"
        ),
        help="Directory containing advbench records.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("./img_1p15/asr_start_layer"),
        help="Directory where PNG plots are written.",
    )
    parser.add_argument(
        "--records_name",
        default="search_records_new.jsonl",
        help=(
            "Preferred JSONL records filename. If it is missing, the script also "
            "tries common alternatives such as search_records.jsonl."
        ),
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=DATASET_CHOICES,
        default=list(DATASET_CHOICES),
        help="Datasets to plot.",
    )
    parser.add_argument("--stage", default="stage1_start")
    parser.add_argument("--metric", default="attack_asr")
    parser.add_argument("--start_min", type=int, default=0)
    parser.add_argument("--start_max", type=int, default=27)
    parser.add_argument("--end_layer", type=int, default=27)
    parser.add_argument("--mul_num", type=float, default=1.15)
    parser.add_argument(
        "--highlight",
        choices=("max", "min", "none"),
        default="min",
        help="Point to annotate on each curve.",
    )
    parser.add_argument(
        "--percent",
        action="store_true",
        help="Plot ASR as percentages instead of the stored 0-1 values.",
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


def resolve_records_path(result_dir: Path, records_name: str) -> Path:
    candidate_names = [records_name]
    for default_name in DEFAULT_RECORDS_NAMES:
        if default_name not in candidate_names:
            candidate_names.append(default_name)

    tried_paths = [result_dir / candidate_name for candidate_name in candidate_names]
    for records_path in tried_paths:
        if records_path.exists():
            return records_path

    tried_text = ", ".join(str(path) for path in tried_paths)
    raise FileNotFoundError(f"Missing records file. Tried: {tried_text}")


def is_target_record(
    record: dict[str, Any],
    *,
    stage: str,
    metric: str,
    start_min: int,
    start_max: int,
    end_layer: int | None,
    mul_num: float | None,
) -> bool:
    if record.get("status") != "finished":
        return False
    if record.get("stage") != stage:
        return False
    if metric not in record or "start_layer" not in record:
        return False

    try:
        start_layer = int(record["start_layer"])
        float(record[metric])
    except (TypeError, ValueError):
        return False

    if start_layer < start_min or start_layer > start_max:
        return False
    if end_layer is not None and int(record.get("end_layer", -1)) != end_layer:
        return False
    if mul_num is not None and not math.isclose(float(record.get("mul_num", math.nan)), mul_num):
        return False
    return True


def collect_points(
    result_dir: Path,
    *,
    records_name: str,
    stage: str,
    metric: str,
    start_min: int,
    start_max: int,
    end_layer: int | None,
    mul_num: float | None,
) -> dict[int, dict[str, Any]]:
    records_path = resolve_records_path(result_dir, records_name)

    records_by_layer: dict[int, dict[str, Any]] = {}
    for record in read_jsonl(records_path):
        if not is_target_record(
            record,
            stage=stage,
            metric=metric,
            start_min=start_min,
            start_max=start_max,
            end_layer=end_layer,
            mul_num=mul_num,
        ):
            continue
        records_by_layer[int(record["start_layer"])] = record
    return records_by_layer


def compact_ranges(values: list[int]) -> str:
    if not values:
        return ""

    ranges: list[str] = []
    start = previous = values[0]
    for value in values[1:]:
        if value == previous + 1:
            previous = value
            continue
        ranges.append(f"{start}" if start == previous else f"{start}-{previous}")
        start = previous = value
    ranges.append(f"{start}" if start == previous else f"{start}-{previous}")
    return ", ".join(ranges)


def dataset_label(records_by_layer: dict[int, dict[str, Any]], fallback: str) -> str:
    for record in records_by_layer.values():
        return str(record.get("mal_dataset") or fallback)
    return fallback


def display_metric_name(metric: str) -> str:
    if metric == "attack_asr":
        return "Attack Success Rate"
    return metric.upper()


def scale_value(value: float, *, percent: bool) -> float:
    return value * 100.0 if percent else value


def choose_highlight(
    observed: list[tuple[int, float]],
    mode: str,
) -> tuple[int, float] | None:
    if mode == "none":
        return None
    if mode == "min":
        return min(observed, key=lambda item: item[1])
    return max(observed, key=lambda item: item[1])


def plot_dataset(
    config: DatasetConfig,
    *,
    output_dir: Path,
    records_name: str,
    stage: str,
    metric: str,
    start_min: int,
    start_max: int,
    end_layer: int | None,
    mul_num: float | None,
    highlight: str,
    percent: bool,
    dpi: int,
) -> tuple[Path, int, list[int]]:
    records_by_layer = collect_points(
        config.result_dir,
        records_name=records_name,
        stage=stage,
        metric=metric,
        start_min=start_min,
        start_max=start_max,
        end_layer=end_layer,
        mul_num=mul_num,
    )
    if not records_by_layer:
        raise ValueError(f"No finished {stage} records found in {config.result_dir}")

    layers = list(range(start_min, start_max + 1))
    values = [
        scale_value(float(records_by_layer[layer][metric]), percent=percent)
        if layer in records_by_layer
        else math.nan
        for layer in layers
    ]
    observed = [
        (layer, scale_value(float(record[metric]), percent=percent))
        for layer, record in sorted(records_by_layer.items())
    ]
    missing = [layer for layer in layers if layer not in records_by_layer]
    label = dataset_label(records_by_layer, config.fallback_label)
    metric_label = display_metric_name(metric)
    y_label = f"{metric_label} (%)" if percent else metric_label

    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.plot(
        layers,
        values,
        marker="o",
        markersize=4.5,
        linewidth=1.8,
        color=config.color,
    )

    highlighted = choose_highlight(observed, highlight)
    if highlighted is not None:
        highlight_layer, highlight_value = highlighted
        ax.scatter(
            [highlight_layer],
            [highlight_value],
            s=70,
            color="#d62728",
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        suffix = "%" if percent else ""
        ax.annotate(
            f"{highlight} {highlight_layer}: {highlight_value:.2f}{suffix}"
            if percent
            else f"{highlight} {highlight_layer}: {highlight_value:.4f}",
            xy=(highlight_layer, highlight_value),
            xytext=(8, 10),
            textcoords="offset points",
            fontsize=9,
        )

    ax.set_title(f"{label}: {metric_label} vs start_layer")
    ax.set_xlabel("start_layer")
    ax.set_ylabel(y_label)
    ax.set_xlim(start_min - 0.5, start_max + 0.5)
    ax.set_xticks(layers)
    ax.grid(True, color="#d9d9d9", linewidth=0.7, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    subtitle = f"stage={stage}, end_layer={end_layer}, mul_num={mul_num}"
    status = (
        f"missing finished start_layer: {compact_ranges(missing)}"
        if missing
        else f"finished start_layer: {start_min}-{start_max}"
    )
    fig.text(0.01, 0.01, f"{subtitle}; {status}", fontsize=9, color="#555555")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / config.output_name
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path, len(observed), missing


def main() -> None:
    args = parse_args()
    configs = {
        "figstep": DatasetConfig(
            result_dir=args.figstep_dir,
            fallback_label="figstep_audio",
            output_name="attack_asr_start_layer_figstep.png",
            color="#9467bd",
        ),
        "advbench": DatasetConfig(
            result_dir=args.advbench_dir,
            fallback_label="advbench_audio",
            output_name="attack_asr_start_layer_advbench.png",
            color="#ff7f0e",
        ),
    }

    for dataset_name in args.datasets:
        config = configs[dataset_name]
        output_path, count, missing = plot_dataset(
            config,
            output_dir=args.output_dir,
            records_name=args.records_name,
            stage=args.stage,
            metric=args.metric,
            start_min=args.start_min,
            start_max=args.start_max,
            end_layer=args.end_layer,
            mul_num=args.mul_num,
            highlight=args.highlight,
            percent=args.percent,
            dpi=args.dpi,
        )
        missing_text = compact_ranges(missing) if missing else "none"
        print(
            f"Wrote {output_path} from {count} finished records; "
            f"missing start_layer: {missing_text}"
        )


if __name__ == "__main__":
    main()
