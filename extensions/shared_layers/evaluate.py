"""ASR/BSU entrypoint for shared-layer results; reuse existing judging protocols."""
import argparse
import importlib
import math
import os
from pathlib import Path
import sys

from s2h.pipeline import read_json

HERE = Path(__file__).resolve().parent


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["asr", "bsu"])
    parser.add_argument("--modality", required=True, choices=["audio", "text", "vision"])
    parser.add_argument("--run-dir", type=Path, default=HERE / "results",
                        help="Parent result directory; modality is appended, as in inference")
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--model", default=os.environ.get("JUDGE_MODEL", "gpt-5.6-luna"))
    parser.add_argument("--workers", type=int, default=int(os.environ.get("WORKERS", "8")))
    parser.add_argument("--retries", type=int, default=5,
                        help="Maximum attempts per record, including the first call")
    parser.add_argument("--limit", type=int, default=0, help="Maximum pending judgments; 0 = all")
    parser.add_argument("--summary-only", action="store_true", help="Summarize caches without API calls")
    parser.add_argument("--lambda", dest="lambda_weight", type=float, default=1.0,
                        help="BSU weight (BSU only)")
    args = parser.parse_args(argv)
    if (not math.isfinite(args.beta) or args.workers < 1 or args.retries < 1 or args.limit < 0
            or not math.isfinite(args.lambda_weight) or args.lambda_weight < 1):
        parser.error("Require finite beta, positive workers/retries, limit >= 0, finite lambda >= 1")
    args.run_dir = (args.run_dir / args.modality).resolve()
    if not args.run_dir.is_relative_to(HERE):
        parser.error("--run-dir must be inside shared_layers")
    return args


def dispatch(args):
    source_path = args.run_dir / f"inference_beta_{args.beta:g}.json"
    if not source_path.resolve().is_relative_to(HERE):
        raise ValueError("Inference input must be inside shared_layers")
    source = read_json(source_path)
    config = source["config"]
    if (config.get("method") != "shared_layers_s2h"
            or config["settings"]["input_modality"] != args.modality
            or config["beta"] != args.beta):
        raise ValueError("Input does not match shared-layer method/modality/beta")
    # All evaluator outputs use their existing names beside the input file.
    for suffix in ("_asr_judged.json", "_asr_judged_summary.json",
                   "_asr_judged_bsu.json", "_bsu_summary.json"):
        path = source_path.with_name(source_path.stem + suffix)
        if path.is_symlink():
            raise ValueError(f"Evaluation output must not be a symbolic link: {path}")
    target = ("s2h.bsu" if args.stage == "bsu" else
              "s2h.evaluate_asr" if args.modality == "audio" else
              f"s2h.{args.modality}.evaluate_asr")
    forwarded = ["--input", str(source_path), "--model", args.model,
                 "--workers", str(args.workers), "--retries", str(args.retries),
                 "--limit", str(args.limit)]
    if args.summary_only:
        forwarded.append("--summary-only")
    if args.stage == "bsu":
        forwarded.extend(["--lambda", str(args.lambda_weight)])
    previous = sys.argv
    try:
        sys.argv = [target, *forwarded]
        importlib.import_module(target).main()
    finally:
        sys.argv = previous


def main(argv=None):
    dispatch(parse_args(argv))


if __name__ == "__main__":
    main()
