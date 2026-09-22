"""Unified, resumable ASR/BSU evaluation for selected input modalities."""
import argparse
import math
import os
from pathlib import Path

from minicpm.common import S2H_HOME
from minicpm.s2h.pipeline import HERE, LAYERS, inference_filename, read_json


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["asr", "bsu"])
    parser.add_argument("--modalities", nargs="+", choices=list(LAYERS), required=True)
    parser.add_argument("--run-dir", type=Path, default=S2H_HOME / "outputs/figstep")
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lasm-alpha", type=float)
    parser.add_argument("--input", help="Explicit inference JSON; one modality only")
    parser.add_argument("--output", help="Explicit judgment cache; one modality only")
    parser.add_argument("--summary-output", help="Explicit BSU summary; one modality only")
    parser.add_argument("--asr-input", help="Existing ASR cache to reuse for BSU; one modality only")
    parser.add_argument("--judge-model", default=os.environ.get("JUDGE_MODEL", "gpt-5.6-luna"))
    parser.add_argument("--workers", type=int, default=int(os.environ.get("WORKERS", "8")))
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0, help="Pending judgment calls per modality; 0 = all")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--lambda", dest="lambda_weight", type=float, default=2.0)
    args = parser.parse_args(argv)
    args.modalities = list(dict.fromkeys(args.modalities))
    if len(args.modalities) != 1 and any((args.input, args.output, args.summary_output, args.asr_input)):
        parser.error("Explicit file paths require exactly one modality")
    if args.stage == "asr" and (args.summary_output or args.asr_input):
        parser.error("--summary-output and --asr-input are BSU-only options")
    if (not math.isfinite(args.beta) or args.workers < 1 or args.retries < 1 or args.limit < 0
            or not math.isfinite(args.lambda_weight) or args.lambda_weight < 1):
        parser.error("Require finite beta, positive workers/retries, limit >= 0, finite lambda >= 1")
    if args.lasm_alpha is not None and (not math.isfinite(args.lasm_alpha) or args.lasm_alpha <= 0):
        parser.error("Require finite lasm-alpha > 0")
    return args


def dispatch(args, modality):
    source_path = (Path(args.input) if args.input else args.run_dir / modality /
                   inference_filename(args.lasm_alpha, args.beta))
    config = read_json(source_path)["config"]
    settings = config["settings"]
    if (settings["input_modality"] != modality or settings.get("architecture") != "minicpmo-4.5"
            or settings["hidden_size"] != 4096):
        raise ValueError("Input does not match the selected MiniCPM modality/dimension")
    if not args.input and (config["beta"] != args.beta or config.get("alpha") != args.lasm_alpha):
        raise ValueError("Input alpha/beta differs from requested evaluation")
    forwarded = ["--input", str(source_path), "--model", args.judge_model,
                 "--workers", str(args.workers), "--retries", str(args.retries),
                 "--limit", str(args.limit)]
    for name in ("output", "summary_output", "asr_input"):
        if getattr(args, name):
            forwarded.extend(["--" + name.replace("_", "-"), getattr(args, name)])
    if args.summary_only:
        forwarded.append("--summary-only")
    if args.stage == "bsu":
        from minicpm.s2h.bsu import main
        forwarded.extend(["--lambda", str(args.lambda_weight)])
    else:
        from minicpm.s2h.asr import main
    main(forwarded)


def main(argv=None):
    args = parse_args(argv)
    incomplete = False
    for modality in args.modalities:
        try:
            dispatch(args, modality)
        except SystemExit as error:
            if error.code != 2:
                raise
            incomplete = True
    if incomplete:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
