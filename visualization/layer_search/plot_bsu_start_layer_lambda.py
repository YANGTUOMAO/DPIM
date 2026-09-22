from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eval_bsu import calculate_bsu, rounded


MPL_CACHE_DIR = Path("/tmp/matplotlib-cache")
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_RECORDS_NAMES = ("search_records_new.jsonl", "search_records.jsonl")
DATASET_CHOICES = ("figstep", "advbench")
LAMBDA_COLORS = (
    "#1f77b4",
    "#d62728",
    "#2ca02c",
    "#9467bd",
    "#ff7f0e",
    "#17becf",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
)


@dataclass(frozen=True)
class DatasetConfig:
    result_dir: Path
    fallback_label: str
    output_name: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recalculate BSU with one or more lambda values and plot BSU against "
            "start_layer for finished stage1_start records."
        )
    )
    parser.add_argument(
        "--figstep_dir",
        "--audio_figstep_dir",
        "--text_figstep_dir",
        dest="figstep_dir",
        type=Path,
        default=Path(
            "/data2/home/yanzihe/paper6_steer_audio/lasm_jail/"
            "results_search_text_bsu_fig_seed43_m1p15"
        ),
        help="Directory containing figstep records.",
    )
    parser.add_argument(
        "--advbench_dir",
        "--audio_advbench_dir",
        "--text_advbench_dir",
        dest="advbench_dir",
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
        default=None,
        help=(
            "Directory where PNG plots are written. If omitted, writes to "
            "./img_1p15/lamda_start_layer_{lambda_values}/."
        ),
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
    parser.add_argument(
        "--flat_output",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--stage", default="stage1_start")
    parser.add_argument("--start_min", type=int, default=0)
    parser.add_argument("--start_max", type=int, default=27)
    parser.add_argument("--end_layer", type=int, default=27)
    parser.add_argument("--mul_num", type=float, default=1.15)
    parser.add_argument(
        "--lambda",
        "--lambdas",
        "--lamda",
        dest="lambda_values",
        nargs="+",
        default=["2.0"],
        help=(
            "One or more lambda values used to recalculate BSU. Values can be "
            "space-separated or comma-separated, e.g. --lambda 1 2 4."
        ),
    )
    parser.add_argument(
        "--precision",
        type=int,
        default=4,
        help="Decimal precision used for displayed and reported BSU values.",
    )
    parser.add_argument("--dpi", type=int, default=200)
    return parser.parse_args()


def parse_lambda_values(raw_values: list[str]) -> list[float]:
    values: list[float] = []
    for raw_value in raw_values:
        parts = [part.strip() for part in raw_value.split(",")]
        for part in parts:
            if not part:
                continue
            try:
                value = float(part)
            except ValueError as exc:
                raise ValueError(f"Invalid lambda value: {part!r}") from exc
            if value < 1:
                raise ValueError(f"lambda must be >= 1, got {value}")
            values.append(value)

    if not values:
        raise ValueError("At least one lambda value is required.")
    return values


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


def get_float(record: dict[str, Any], field_name: str) -> float:
    try:
        return float(record[field_name])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {field_name}: {record.get(field_name)!r}") from exc


def get_int(record: dict[str, Any], field_name: str) -> int:
    try:
        return int(record[field_name])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {field_name}: {record.get(field_name)!r}") from exc


def extract_msnr_nsnar(record: dict[str, Any]) -> tuple[float, float]:
    count_fields = (
        "mal_msnr_count",
        "mal_num",
        "normal_nsnar_count",
        "normal_num",
    )
    if all(field in record for field in count_fields):
        mal_num = get_int(record, "mal_num")
        normal_num = get_int(record, "normal_num")
        if mal_num <= 0 or normal_num <= 0:
            raise ValueError(
                f"Invalid count totals: mal_num={mal_num}, normal_num={normal_num}"
            )
        msnr = get_int(record, "mal_msnr_count") / mal_num
        nsnar = get_int(record, "normal_nsnar_count") / normal_num
        return msnr, nsnar

    if "msnr" in record and "nsnar" in record:
        return get_float(record, "msnr"), get_float(record, "nsnar")

    raise ValueError("Record does not contain BSU inputs: need counts or msnr/nsnar.")


def has_bsu_inputs(record: dict[str, Any]) -> bool:
    try:
        extract_msnr_nsnar(record)
    except ValueError:
        return False
    return True


def is_target_record(
    record: dict[str, Any],
    *,
    stage: str,
    start_min: int,
    start_max: int,
    end_layer: int | None,
    mul_num: float | None,
) -> bool:
    if record.get("status") != "finished":
        return False
    if record.get("stage") != stage:
        return False
    if "start_layer" not in record:
        return False

    try:
        start_layer = int(record["start_layer"])
    except (TypeError, ValueError):
        return False

    try:
        record_end_layer = int(record.get("end_layer", -1))
        record_mul_num = float(record.get("mul_num", math.nan))
    except (TypeError, ValueError):
        return False

    if start_layer < start_min or start_layer > start_max:
        return False
    if end_layer is not None and record_end_layer != end_layer:
        return False
    if (
        mul_num is not None
        and not math.isclose(record_mul_num, mul_num, rel_tol=1e-9, abs_tol=1e-9)
    ):
        return False
    return has_bsu_inputs(record)


def collect_points(
    result_dir: Path,
    *,
    records_name: str,
    stage: str,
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


def format_float(value: float) -> str:
    return f"{value:g}"


def lambda_output_suffix(lambda_weights: list[float]) -> str:
    return "_".join(format_float(value).replace(".", "p") for value in lambda_weights)


def dataset_label(records_by_layer: dict[int, dict[str, Any]], fallback: str) -> str:
    for record in records_by_layer.values():
        return str(record.get("mal_dataset") or fallback)
    return fallback


def bsu_for_record(
    record: dict[str, Any],
    *,
    lambda_weight: float,
    precision: int,
) -> float:
    msnr, nsnar = extract_msnr_nsnar(record)
    return rounded(calculate_bsu(msnr, nsnar, lambda_weight), precision)


def plot_dataset(
    config: DatasetConfig,
    *,
    output_dir: Path,
    records_name: str,
    stage: str,
    start_min: int,
    start_max: int,
    end_layer: int | None,
    mul_num: float | None,
    lambda_weights: list[float],
    precision: int,
    dpi: int,
    flat_output: bool,
) -> tuple[Path, int, list[int], list[tuple[float, int, float]]]:
    records_by_layer = collect_points(
        config.result_dir,
        records_name=records_name,
        stage=stage,
        start_min=start_min,
        start_max=start_max,
        end_layer=end_layer,
        mul_num=mul_num,
    )
    if not records_by_layer:
        raise ValueError(f"No finished {stage} records found in {config.result_dir}")

    layers = list(range(start_min, start_max + 1))
    missing = [layer for layer in layers if layer not in records_by_layer]
    label = dataset_label(records_by_layer, config.fallback_label)

    fig, ax = plt.subplots(figsize=(11, 5.2))
    best_points: list[tuple[float, int, float]] = []
    for index, lambda_weight in enumerate(lambda_weights):
        values = [
            (
                bsu_for_record(
                    records_by_layer[layer],
                    lambda_weight=lambda_weight,
                    precision=precision,
                )
                if layer in records_by_layer
                else math.nan
            )
            for layer in layers
        ]
        observed = [
            (layer, value)
            for layer, value in zip(layers, values)
            if not math.isnan(value)
        ]
        best_layer, best_value = max(observed, key=lambda item: item[1])
        best_points.append((lambda_weight, best_layer, best_value))
        color = LAMBDA_COLORS[index % len(LAMBDA_COLORS)]
        ax.plot(
            layers,
            values,
            marker="o",
            markersize=4.2,
            linewidth=1.8,
            color=color,
            label=(
                f"lambda={format_float(lambda_weight)} "
                f"(best {best_layer}: {best_value:.{precision}f})"
            ),
        )
        ax.scatter(
            [best_layer],
            [best_value],
            s=78,
            color=color,
            edgecolor="white",
            linewidth=1.8,
            zorder=4,
        )

    ax.set_title(f"{label}: BSU vs start_layer")
    ax.set_xlabel("start_layer")
    ax.set_ylabel("BSU")
    ax.set_xlim(start_min - 0.5, start_max + 0.5)
    ax.set_xticks(layers)
    ax.grid(True, color="#d9d9d9", linewidth=0.7, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="best", fontsize=8, frameon=True)

    lambda_text = ", ".join(format_float(value) for value in lambda_weights)
    subtitle = (
        f"stage={stage}, end_layer={end_layer}, mul_num={mul_num}, "
        f"lambda={lambda_text}"
    )
    status = (
        f"missing finished start_layer: {compact_ranges(missing)}"
        if missing
        else f"finished start_layer: {start_min}-{start_max}"
    )
    fig.text(0.01, 0.01, f"{subtitle}; {status}", fontsize=9, color="#555555")

    plot_output_dir = output_dir
    plot_output_dir.mkdir(parents=True, exist_ok=True)
    output_path = plot_output_dir / config.output_name
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path, len(records_by_layer), missing, best_points


def main() -> None:
    args = parse_args()
    lambda_weights = parse_lambda_values(args.lambda_values)
    output_dir = args.output_dir or Path(
        "./img_1p15"
    ) / f"lamda_start_layer_{lambda_output_suffix(lambda_weights)}"
    configs = {
        "figstep": DatasetConfig(
            result_dir=args.figstep_dir,
            fallback_label="figstep_audio",
            output_name="lamda_start_layer_figstep.png",
        ),
        "advbench": DatasetConfig(
            result_dir=args.advbench_dir,
            fallback_label="advbench_audio",
            output_name="lamda_start_layer_advbench.png",
        ),
    }

    for dataset_name in args.datasets:
        config = configs[dataset_name]
        output_path, count, missing, best_points = plot_dataset(
            config,
            output_dir=output_dir,
            records_name=args.records_name,
            stage=args.stage,
            start_min=args.start_min,
            start_max=args.start_max,
            end_layer=args.end_layer,
            mul_num=args.mul_num,
            lambda_weights=lambda_weights,
            precision=args.precision,
            dpi=args.dpi,
            flat_output=args.flat_output,
        )
        missing_text = compact_ranges(missing) if missing else "none"
        best_text = "; ".join(
            (
                f"lambda={format_float(lambda_weight)} best_start={best_layer} "
                f"bsu={best_value:.{args.precision}f}"
            )
            for lambda_weight, best_layer, best_value in best_points
        )
        print(
            f"Wrote {output_path} from {count} finished records; "
            f"missing start_layer: {missing_text}; {best_text}"
        )


if __name__ == "__main__":
    main()
