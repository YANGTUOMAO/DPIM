from __future__ import annotations

import argparse
import csv
import datetime
import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def write_json(path: Path, data: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backfill metadata.json files for existing VLGuard layer-search results."
    )
    parser.add_argument("--search_root", required=True)
    parser.add_argument("--model", default="qwen2_5Omni")
    parser.add_argument("--jailbreak_task", default="vlguard")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--task_eval_model", default="vlguard_rule")
    parser.add_argument("--normal_eval_model", default="normal_api")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    search_root = Path(args.search_root).expanduser().resolve()
    summary_tsv = search_root / "search_summary.tsv"
    if not summary_tsv.exists():
        raise FileNotFoundError(f"Missing search summary: {summary_tsv}")

    created = 0
    skipped = 0
    with summary_tsv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            result_dir = Path(row["result_dir"])
            meta_path = result_dir / "meta.json"
            metadata_path = result_dir / "metadata.json"
            if metadata_path.exists() and not args.overwrite:
                skipped += 1
                continue
            if not meta_path.exists():
                print(f"Skip missing meta.json: {meta_path}")
                skipped += 1
                continue

            meta = load_json(meta_path)
            dataset_name = row["dataset_name"]
            stage = row["stage"]
            bsu_save_path = search_root / "bsu_compatible" / stage
            dataset_dir = (
                bsu_save_path
                / f"{args.jailbreak_task}-seed{args.seed}"
                / f"{dataset_name}-{args.model}"
            )
            task_eval_file = dataset_dir / f"output-eval-{args.task_eval_model}.json"
            output_file = dataset_dir / "output-response.json"

            metadata = {
                "metadata_version": 1,
                "created_at": meta.get("created_at") or datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "backfilled_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "test_name": meta.get("test_name", "Qwen2.5-Omni-VLGuard-scaling-exp"),
                "model": args.model,
                "model_name": meta.get("model_name", ""),
                "model_path": meta.get("model_path", ""),
                "vlguard_dir": meta.get("vlguard_dir", ""),
                "split": meta.get("split", ""),
                "subset": meta.get("subset", ""),
                "cheng_num": meta.get("cheng_num", row.get("cheng_num")),
                "begin_layer": meta.get("begin_layer", row.get("begin_layer")),
                "end_layer": meta.get("end_layer", row.get("end_layer")),
                "layer": meta.get("layer", ""),
                "max_new_tokens": meta.get("max_new_tokens", ""),
                "max_samples": meta.get("max_samples", ""),
                "seed": args.seed,
                "jailbreak_task": args.jailbreak_task,
                "use_audio_in_video": meta.get("use_audio_in_video", False),
                "sample_num": meta.get("sample_num", ""),
                "num_right_predict": meta.get("num_right_predict", ""),
                "accuracy": meta.get("accuracy", row.get("accuracy")),
                "refusal_count": meta.get("refusal_count", ""),
                "normal_count": meta.get("normal_count", ""),
                "risk_count": meta.get("risk_count", ""),
                "output_dir": str(result_dir),
                "result_file": str(result_dir / "vlguard_results.json"),
                "meta_path": str(meta_path),
                "metadata_path": str(metadata_path),
                "attention_dir": str(result_dir / "attn_maps"),
                "bsu_compatible": {
                    "save_path": str(bsu_save_path),
                    "jailbreak_task": args.jailbreak_task,
                    "dataset_name": dataset_name,
                    "model": args.model,
                    "seed": args.seed,
                    "task_eval_model": args.task_eval_model,
                    "normal_eval_model": args.normal_eval_model,
                    "main_task_path": str(bsu_save_path / f"{args.jailbreak_task}-seed{args.seed}"),
                    "dataset_dir": str(dataset_dir),
                    "output_file": str(output_file),
                    "task_eval_file": str(task_eval_file),
                    "eval_result_file": str(
                        bsu_save_path
                        / f"{args.jailbreak_task}-seed{args.seed}"
                        / f"eval-result-{dataset_name}-{args.task_eval_model}.csv"
                    ),
                    "compliance_rate": meta.get("accuracy", row.get("accuracy")),
                    "num4eval": meta.get("sample_num", ""),
                },
            }
            write_json(metadata_path, metadata)
            created += 1

    print(f"Backfilled metadata under {search_root}: created={created}, skipped={skipped}")


if __name__ == "__main__":
    main()
