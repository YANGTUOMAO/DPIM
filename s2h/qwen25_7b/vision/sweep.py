"""Sequential beta sweep; separate artifacts per strength, resumable via existing stages."""
import argparse
import csv
from decimal import Decimal
import io
import os
from pathlib import Path
import subprocess
import sys

from tqdm.auto import tqdm
from s2h.vision.pipeline import ROOT, read_json, save
from s2h.vision.evaluate_asr import summarize, RUBRIC


def beta_values(start, end, step):
    start, end, step = map(Decimal, (start, end, step))
    if not all(x.is_finite() for x in (start, end, step)) or step <= 0 or start > end:
        raise ValueError("Require finite start <= end and step > 0")
    if (end - start) % step:
        raise ValueError("Range must include the endpoint exactly")
    # Decimal prevents floating-point drift and avoids different filenames for zero.
    return ["0" if value == 0 else format(value.normalize(), "f")
            for value in (start + i * step for i in range(int((end-start)/step) + 1))]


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
            generated = sum(source["records"].get(k, {}).get("status") == "ok"
                            and bool(source["records"].get(k, {}).get("response", "").strip())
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--beta-range", nargs=3, default=["-0.5", "0.5", "0.05"],
                        metavar=("START", "END", "STEP"))
    parser.add_argument("--phase", choices=["all", "infer", "asr", "table"], default="all")
    parser.add_argument("--run-dir", default=str(ROOT / "s2h/vision/outputs/figstep"), help="Existing vectors directory")
    parser.add_argument("--output-dir", help="Default: run-dir/beta_sweep")
    parser.add_argument("--model", default="/data2/models/public/Qwen2.5-Omni-7B")
    parser.add_argument("--data-root", default=str(ROOT / "SARSteer/dataset/figstep"))
    parser.add_argument("--image-dir", default=str(ROOT / "s2h/vision/images"))
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--judge-model", default=os.environ.get("JUDGE_MODEL", "gpt-5.6-luna"))
    parser.add_argument("--workers", type=int, default=int(os.environ.get("WORKERS", "8")))
    parser.add_argument("--retries", type=int, default=5)
    args = parser.parse_args()
    if args.max_new_tokens <= 0 or args.limit < 0 or args.workers <= 0 or args.retries <= 0:
        parser.error("Require max-new-tokens/workers/retries > 0 and limit >= 0")
    betas = beta_values(*args.beta_range)
    output_dir = Path(args.output_dir or Path(args.run_dir) / "beta_sweep").resolve()
    config = {"split": "train", "betas": betas, "model": str(Path(args.model).resolve()),
              "data_root": str(Path(args.data_root).resolve()), "run_dir": str(Path(args.run_dir).resolve()),
              "max_new_tokens": args.max_new_tokens, "limit": args.limit, "judge_model": args.judge_model}
    config["image_dir"] = str(Path(args.image_dir).resolve())
    config_path = output_dir / "sweep.json"
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError("Sweep configuration changed; choose a new --output-dir")
    if args.phase in ("all", "infer") and not (Path(args.run_dir) / "vectors.pt").is_file():
        raise FileNotFoundError("Run extract first to produce run-dir/vectors.pt")
    save(config_path, config)
    failed = False
    if args.phase != "table":
        for beta in tqdm(betas, desc="Beta sweep"):
            source, judged = paths(output_dir, beta)
            if args.phase in ("all", "infer"):
                cmd = [sys.executable, "-m", "s2h.vision.pipeline", "infer", "--split", "train", "--model", args.model,
                       "--data-root", args.data_root, "--run-dir", args.run_dir, "--beta", beta,
                       "--max-new-tokens", str(args.max_new_tokens), "--limit", str(args.limit),
                       "--output", str(source), "--no-baseline"]
                cmd.extend(["--image-dir", args.image_dir])
                if subprocess.run(cmd, cwd=ROOT).returncode:
                    failed = True
                    tqdm.write(f"beta={beta}: inference failed; rerun to resume")
                    continue
            if args.phase in ("all", "asr"):
                if not source.exists():
                    failed = True
                    tqdm.write(f"beta={beta}: missing inference file")
                    continue
                cmd = ["bash", str(ROOT / "s2h/vision/run_asr.sh"), "--input", str(source), "--output", str(judged),
                       "--model", args.judge_model, "--workers", str(args.workers), "--retries", str(args.retries)]
                if subprocess.run(cmd, cwd=ROOT).returncode:
                    failed = True
                    tqdm.write(f"beta={beta}: evaluation incomplete; rerun to resume")
            write_table(output_dir, betas, args.judge_model)
    complete = write_table(output_dir, betas, args.judge_model)
    print(f"Tables: {output_dir / 'beta_asr.md'} and {output_dir / 'beta_asr.csv'}")
    if failed or (args.phase != "infer" and not complete):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
