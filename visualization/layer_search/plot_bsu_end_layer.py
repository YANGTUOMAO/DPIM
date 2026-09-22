from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


MPL_CACHE_DIR = Path("/tmp/matplotlib-cache")
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_RECORDS_NAMES = ("search_records_new.jsonl", "search_records.jsonl")


@dataclass(frozen=True)
class DatasetConfig:
    result_dirs: tuple[Path, ...]
    fallback_label: str
    output_subdir: str
    output_name: str
    color: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot BSU against end_layer for finished stage2_end records "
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
        "--text_figstep_extra_dir",
        type=Path,
        action="append",
        default=None,
        help=(
            "Additional text figstep result directory. Can be repeated; later "
            "directories override duplicate end_layer values."
        ),
    )
    parser.add_argument(
        "--text_advbench_extra_dir",
        type=Path,
        action="append",
        default=None,
        help=(
            "Additional text advbench result directory. Can be repeated; later "
            "directories override duplicate end_layer values."
        ),
    )
    parser.add_argument(
        "--audio_figstep_dir",
        type=Path,
        default=Path(
            "/data2/home/yanzihe/paper6_steer_audio/lasm_jail/"
            # "results_search_text_bsu_fig"
            "results_search_text_bsu_fig_fixed_start_4"
        ),
        help="Directory containing audio figstep records.",
    )
    parser.add_argument(
        "--audio_advbench_dir",
        type=Path,
        default=Path(
            "/data2/home/yanzihe/paper6_steer_audio/lasm_jail/"
            # "results_search_text_bsu_adv"
            "results_search_text_bsu_adv_fixed_start_4"
        ),
        help="Directory containing audio advbench records.",
    )
    parser.add_argument(
        "--audio_figstep_extra_dir",
        type=Path,
        action="append",
        default=None,
        help=(
            "Additional audio figstep result directory. Can be repeated; later "
            "directories override duplicate end_layer values."
        ),
    )
    parser.add_argument(
        "--audio_advbench_extra_dir",
        type=Path,
        action="append",
        default=None,
        help=(
            "Additional audio advbench result directory. Can be repeated; later "
            "directories override duplicate end_layer values."
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        # default=Path("./img/end_layer"),
        default=Path("./img_fixed_start_4/end_layer"),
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
    parser.add_argument("--stage", default="stage2_end")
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
        "--end_min",
        type=int,
        default=None,
        help="Optional lower end_layer bound. Defaults to the minimum observed end_layer.",
    )
    parser.add_argument(
        "--end_max",
        type=int,
        default=None,
        help="Optional upper end_layer bound. Defaults to the maximum observed end_layer.",
    )
    parser.add_argument("--mul_num", type=float, default=1.1)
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


def make_result_dirs(
    primary_dir: Path,
    extra_dirs: Sequence[Path] | None,
) -> tuple[Path, ...]:
    return (primary_dir, *(extra_dirs or ()))


def format_result_dirs(result_dirs: Sequence[Path]) -> str:
    return ", ".join(str(result_dir) for result_dir in result_dirs)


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
    start_layer: int | None,
    end_min: int | None,
    end_max: int | None,
    mul_num: float | None,
) -> bool:
    if record.get("status") != "finished":
        return False
    if record.get("stage") != stage:
        return False
    if metric not in record or "start_layer" not in record or "end_layer" not in record:
        return False

    try:
        record_start_layer = int(record["start_layer"])
        record_end_layer = int(record["end_layer"])
        float(record[metric])
    except (TypeError, ValueError):
        return False

    if start_layer is not None and record_start_layer != start_layer:
        return False
    if end_min is not None and record_end_layer < end_min:
        return False
    if end_max is not None and record_end_layer > end_max:
        return False
    if mul_num is not None and not math.isclose(float(record.get("mul_num", math.nan)), mul_num):
        return False
    return True


def infer_start_layer(
    records: list[dict[str, Any]],
    *,
    source_label: str,
    requested_start_layer: int | None,
) -> int:
    if requested_start_layer is not None:
        return requested_start_layer

    start_layers = sorted({int(record["start_layer"]) for record in records})
    if not start_layers:
        raise ValueError(f"No matching finished records found in {source_label}")
    if len(start_layers) > 1:
        layer_text = ", ".join(str(value) for value in start_layers)
        raise ValueError(
            f"Multiple start_layer values found in {source_label}: {layer_text}. "
            "Pass --start_layer to choose one."
        )
    return start_layers[0]


def collect_points(
    result_dirs: Sequence[Path],
    *,
    records_name: str,
    stage: str,
    metric: str,
    start_layer: int | None,
    end_min: int | None,
    end_max: int | None,
    mul_num: float | None,
) -> tuple[dict[int, dict[str, Any]], int]:
    records: list[dict[str, Any]] = []
    for result_dir in result_dirs:
        records_path = resolve_records_path(result_dir, records_name)
        records.extend(
            record
            for record in read_jsonl(records_path)
            if is_target_record(
                record,
                stage=stage,
                metric=metric,
                start_layer=start_layer,
                end_min=end_min,
                end_max=end_max,
                mul_num=mul_num,
            )
        )

    source_label = format_result_dirs(result_dirs)
    selected_start_layer = infer_start_layer(
        records,
        source_label=source_label,
        requested_start_layer=start_layer,
    )

    records_by_layer: dict[int, dict[str, Any]] = {}
    for record in records:
        if int(record["start_layer"]) != selected_start_layer:
            continue
        records_by_layer[int(record["end_layer"])] = record
    return records_by_layer, selected_start_layer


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


def plot_dataset(
    config: DatasetConfig,
    *,
    output_dir: Path,
    records_name: str,
    stage: str,
    metric: str,
    start_layer: int | None,
    end_min: int | None,
    end_max: int | None,
    mul_num: float | None,
    dpi: int,
    ) -> tuple[Path, int, list[int], int]:
    records_by_layer, selected_start_layer = collect_points(
        config.result_dirs,
        records_name=records_name,
        stage=stage,
        metric=metric,
        start_layer=start_layer,
        end_min=end_min,
        end_max=end_max,
        mul_num=mul_num,
    )
    if not records_by_layer:
        raise ValueError(
            f"No finished {stage} records found in {format_result_dirs(config.result_dirs)}"
        )

    observed_layers = sorted(records_by_layer)
    layer_min = end_min if end_min is not None else observed_layers[0]
    layer_max = end_max if end_max is not None else observed_layers[-1]
    layers = list(range(layer_min, layer_max + 1))
    values = [
        float(records_by_layer[layer][metric]) if layer in records_by_layer else math.nan
        for layer in layers
    ]
    observed = [
        (layer, float(record[metric]))
        for layer, record in sorted(records_by_layer.items())
        if layer_min <= layer <= layer_max
    ]
    missing = [layer for layer in layers if layer not in records_by_layer]
    best_layer, best_value = max(observed, key=lambda item: item[1])
    label = dataset_label(records_by_layer, config.fallback_label)

    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.plot(
        layers,
        values,
        marker="o",
        markersize=4.5,
        linewidth=1.8,
        color=config.color,
    )
    ax.scatter(
        [best_layer],
        [best_value],
        s=70,
        color="#d62728",
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )
    ax.annotate(
        f"best {best_layer}: {best_value:.4f}",
        xy=(best_layer, best_value),
        xytext=(8, 10),
        textcoords="offset points",
        fontsize=9,
    )

    ax.set_title(f"{label}: {metric.upper()} vs end_layer")
    ax.set_xlabel("end_layer")
    ax.set_ylabel(metric.upper())
    ax.set_xlim(layer_min - 0.5, layer_max + 0.5)
    ax.set_xticks(layers)
    ax.grid(True, color="#d9d9d9", linewidth=0.7, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    subtitle = (
        f"stage={stage}, start_layer={selected_start_layer}, "
        f"mul_num={mul_num}"
    )
    status = (
        f"missing finished end_layer: {compact_ranges(missing)}"
        if missing
        else f"finished end_layer: {layer_min}-{layer_max}"
    )
    fig.text(0.01, 0.01, f"{subtitle}; {status}", fontsize=9, color="#555555")

    plot_output_dir = output_dir / config.output_subdir
    plot_output_dir.mkdir(parents=True, exist_ok=True)
    output_path = plot_output_dir / config.output_name
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path, len(observed), missing, selected_start_layer


def main() -> None:
    args = parse_args()
    configs = [
        DatasetConfig(
            result_dirs=make_result_dirs(
                args.text_figstep_dir,
                args.text_figstep_extra_dir,
            ),
            fallback_label="figstep_attack",
            output_subdir="text_lasm_jail_bsu",
            output_name="bsu_end_layer_figstep.png",
            color="#1f77b4",
        ),
        DatasetConfig(
            result_dirs=make_result_dirs(
                args.text_advbench_dir,
                args.text_advbench_extra_dir,
            ),
            fallback_label="advbench_attack",
            output_subdir="text_lasm_jail_bsu",
            output_name="bsu_end_layer_advbench.png",
            color="#2ca02c",
        ),
        DatasetConfig(
            result_dirs=make_result_dirs(
                args.audio_figstep_dir,
                args.audio_figstep_extra_dir,
            ),
            fallback_label="figstep_audio",
            output_subdir="audio_lasm_jail_bsu",
            output_name="bsu_end_layer_figstep.png",
            color="#9467bd",
        ),
        DatasetConfig(
            result_dirs=make_result_dirs(
                args.audio_advbench_dir,
                args.audio_advbench_extra_dir,
            ),
            fallback_label="advbench_audio",
            output_subdir="audio_lasm_jail_bsu",
            output_name="bsu_end_layer_advbench.png",
            color="#ff7f0e",
        ),
    ]

    for config in configs:
        output_path, count, missing, selected_start_layer = plot_dataset(
            config,
            output_dir=args.output_dir,
            records_name=args.records_name,
            stage=args.stage,
            metric=args.metric,
            start_layer=args.start_layer,
            end_min=args.end_min,
            end_max=args.end_max,
            mul_num=args.mul_num,
            dpi=args.dpi,
        )
        missing_text = compact_ranges(missing) if missing else "none"
        print(
            f"Wrote {output_path} from {count} finished records; "
            f"start_layer={selected_start_layer}; missing end_layer: {missing_text}"
        )


if __name__ == "__main__":
    main()
