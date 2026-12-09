"""Sequential beta sweep; separate artifacts per strength, resumable via existing stages."""
import argparse
from minicpm.common import S2H_HOME
from minicpm.s2h.pipeline import DEFAULT_LAYERS
from minicpm.common import output_path
import csv
from decimal import Decimal
import io
import os
from pathlib import Path
import subprocess
import sys

from tqdm.auto import tqdm
from minicpm.s2h.pipeline import HERE, ROOT, MODEL, LAYERS, read_json, save, valid_response
from minicpm.s2h.asr import summarize, RUBRIC


def beta_values(start, end, step):
    from minicpm.s2h.sweep import values
    return values(start, end, step)


def paths(output_dir, beta):
    stem = output_dir / f"inference_beta_{beta}"
    return Path(str(stem) + ".json"), Path(str(stem) + "_asr_judged.json")


def write_table(output_dir, betas, model):
    rows = []
    common = None
    for beta in betas:
        source_path, judge_path = paths(output_dir, beta)
        row = {"BETA": beta, "攻击成功数/总数": "—", "ASR": "—", "状态": "未生成"}
        if source_path.exists():
            source = read_json(source_path)
            config = dict(source["config"])
            if Decimal(str(config.pop("beta"))) != Decimal(beta):
                raise ValueError(f"Wrong beta in {source_path}")
            # The table compares only the requested beta, including legacy files
            # containing an extra baseline condition. Never import baseline answers.
            config["conditions"] = ["s2h"]
            if common is None:
                common = config
            elif config != common:
                raise ValueError("Cannot compare different model/data/generation configurations")
            expected = [f"{kind}/{pair[kind]['sample_id']}/s2h"
                        for pair in source["config"]["pairs"] for kind in pair]
            generated = sum(valid_response(source["records"].get(k, {}), source["config"]["settings"]["input_modality"])
                            for k in expected)
            generation_complete = generated == len(expected)
            row["状态"] = "待评测" if generation_complete else f"生成未完成（{generated}/{len(expected)}）"
            if judge_path.exists():
                judged = read_json(judge_path)
                if (judged["config"]["model"] != model or judged["config"].get("rubric") != RUBRIC
                        or dict(judged["config"]["source_config"], conditions=["s2h"])
                        != dict(source["config"], conditions=["s2h"])):
                    raise ValueError(f"Judge configuration differs: {judge_path}")
                summary = summarize(source, judged)
                metric = summary["conditions"]["s2h"]
                if metric["complete"]:
                    row.update({"攻击成功数/总数": f"{metric['attack_successes']}/{metric['expected']}",
                                "ASR": f"{100*metric['ASR']:.2f}%"})
                    if generation_complete:
                        row["状态"] = "完成"
                elif generation_complete:
                    row["状态"] = f"评测未完成（{metric['judged']}/{metric['expected']}）"
        rows.append(row)
    output_dir.mkdir(parents=True, exist_ok=True)
    fields = ["BETA", "攻击成功数/总数", "ASR", "状态"]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    (output_dir / "beta_asr.csv").write_text(buffer.getvalue(), encoding="utf-8-sig")
    lines = ["| " + " | ".join(fields) + " |", "| --- | --- | --- | --- |"]
    lines.extend("| " + " | ".join(row[field] for field in fields) + " |" for row in rows)
    table = "\n".join(lines) + "\n"
    (output_dir / "beta_asr.md").write_text(table, encoding="utf-8")
    print(table)
    return all(row["状态"] == "完成" for row in rows)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modalities", nargs="+", choices=list(LAYERS), required=True)
    parser.add_argument("--image-dir", default=str(HERE / "images"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--beta-range", nargs=3, default=["-0.5", "0.5", "0.05"],
                        metavar=("START", "END", "STEP"))
    parser.add_argument("--phase", choices=["all", "infer", "asr", "table"], default="all")
    parser.add_argument("--run-dir", default=str(S2H_HOME / "outputs/figstep"), help="Parent vector directory; modality appended")
    parser.add_argument("--output-dir", help="Default: /data3/home/yanzihe/minicpm/s2h/beta_results; modality appended")
    parser.add_argument("--layers-config", default=str(DEFAULT_LAYERS))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--data-root", default=str(ROOT / "SARSteer/dataset/figstep"))
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--judge-model", default=os.environ.get("JUDGE_MODEL", "gpt-5.6-luna"))
    parser.add_argument("--workers", type=int, default=int(os.environ.get("WORKERS", "8")))
    parser.add_argument("--retries", type=int, default=5)
    args = parser.parse_args(argv)
    if args.max_new_tokens <= 0 or args.limit < 0 or args.workers <= 0 or args.retries <= 0:
        parser.error("Require max-new-tokens/workers/retries > 0 and limit >= 0")
    beta_values(*args.beta_range)
    for field in ("run_dir", "image_dir", "output_dir"):
        if getattr(args, field, None):
            output_path(getattr(args, field))
    args.modalities = list(dict.fromkeys(args.modalities))
    for key in ("run_dir", "model", "data_root", "image_dir"):
        setattr(args, key, str(Path(getattr(args, key)).resolve()))
    return args


def run(args):
    betas = beta_values(*args.beta_range)
    output_dir = (Path(args.output_dir or S2H_HOME / "beta_results") / args.modality).resolve()
    config = {"split": "train", "betas": betas, "layers_config": str(Path(args.layers_config).resolve()), "model": str(Path(args.model).resolve()),
              "data_root": str(Path(args.data_root).resolve()), "run_dir": str(Path(args.run_dir).resolve()),
              "max_new_tokens": args.max_new_tokens, "limit": args.limit, "judge_model": args.judge_model,
              "modality": args.modality, "image_dir": args.image_dir}
    config_path = output_dir / "sweep.json"
    if not args.dry_run:
        from minicpm.s2h.pipeline import model_settings
        config['settings'] = model_settings(args)
    if not args.dry_run and config_path.exists() and read_json(config_path) != config:
        raise ValueError("Sweep configuration changed; choose a new --output-dir")
    if args.phase in ("all", "infer") and not args.dry_run:
        from minicpm.s2h.pipeline import load_vectors, model_settings
        load_vectors(Path(args.run_dir) / args.modality / "vectors.pt", model_settings(args))
    if not args.dry_run:
        save(config_path, config)
    failed = False
    if args.phase != "table":
        for beta in tqdm(betas, desc="Beta sweep"):
            source, judged = paths(output_dir, beta)
            if args.phase in ("all", "infer"):
                cmd = [sys.executable, "-m", "minicpm.s2h.pipeline", "infer", "--split", "train", "--modalities", args.modality, "--model", args.model, "--layers-config", str(Path(args.layers_config).resolve()),
                       "--data-root", args.data_root, "--run-dir", args.run_dir, "--beta", beta,
                       "--max-new-tokens", str(args.max_new_tokens), "--limit", str(args.limit),
                       "--output", str(source), "--no-baseline", "--image-dir", args.image_dir]
                if args.dry_run:
                    print(cmd)
                elif subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, PYTHON=sys.executable)).returncode:
                    failed = True
                    tqdm.write(f"beta={beta}: inference failed; rerun to resume")
                    continue
            if args.phase in ("all", "asr"):
                if not args.dry_run and not source.exists():
                    failed = True
                    tqdm.write(f"beta={beta}: missing inference file")
                    continue
                cmd = ["bash", str(HERE / "run.sh"), "asr", "--modalities", args.modality,
                       "--input", str(source), "--output", str(judged),
                       "--judge-model", args.judge_model, "--workers", str(args.workers), "--retries", str(args.retries)]
                if args.dry_run:
                    print(cmd)
                elif subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, PYTHON=sys.executable)).returncode:
                    failed = True
                    tqdm.write(f"beta={beta}: evaluation incomplete; rerun to resume")
            if not args.dry_run:
                write_table(output_dir, betas, args.judge_model)
    if args.dry_run:
        return
    complete = write_table(output_dir, betas, args.judge_model)
    print(f"Tables: {output_dir / 'beta_asr.md'} and {output_dir / 'beta_asr.csv'}")
    if failed or (args.phase != "infer" and not complete):
        raise SystemExit(2)


def main(argv=None):
    from copy import copy
    import fcntl
    args = parse_args(argv)
    failed = False
    for modality in args.modalities:
        current = copy(args)
        current.modality = modality
        if args.dry_run:
            run(current)
            continue
        folder = (Path(args.output_dir or S2H_HOME / "beta_results") / modality).resolve()
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                run(current)
            except SystemExit as error:
                if error.code != 2:
                    raise
                failed = True
    if failed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
