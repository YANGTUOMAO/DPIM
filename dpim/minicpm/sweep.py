"""LASM alpha × S2H beta sweep with independent GPU and BSU queues."""
from __future__ import annotations

import argparse
from minicpm.common import S2H_HOME
from minicpm.s2h.pipeline import DEFAULT_LAYERS
from minicpm.common import output_path
from collections import deque
from decimal import Decimal, InvalidOperation, localcontext
import csv
import fcntl
import io
import itertools
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
MODALITIES = ("audio", "text", "vision")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_text(path, content):
    path = output_path(path)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        f.write(content)
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def save(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def values(start, end, step):
    try:
        with localcontext() as ctx:
            ctx.prec = max(50, sum(len(x) for x in (start, end, step)) * 2)
            start, end, step = map(Decimal, (start, end, step))
            if not all(x.is_finite() for x in (start, end, step)) or step <= 0 or end < start:
                raise ValueError("范围要求有限的 START <= END 且 STEP > 0")
            if (end - start) % step:
                raise ValueError("步长必须恰好到达终点（包含起点和终点）")
            result = ["0" if x == 0 else format(x.normalize(), "f")
                      for x in (start + i * step for i in range(int((end - start) / step) + 1))]
    except InvalidOperation as exc:
        raise ValueError("无效的十进制范围") from exc
    floats = [float(x) for x in result]
    if not all(math.isfinite(x) for x in floats) or len(set(floats)) != len(floats):
        raise ValueError("范围溢出或不同参数在模型浮点精度下不可区分")
    return result


def gpu_slots(value):
    slots = [x.strip() for x in value.split(",")]
    if not slots or any(not x.isdecimal() for x in slots):
        raise ValueError("--gpus 使用 GPU 编号列表，例如 0,0,1")
    return [str(int(x)) for x in slots]


def job_paths(directory, job):
    modality, alpha, beta = job
    folder = directory / modality / f"alpha_{alpha}_beta_{beta}"
    return folder, folder / "inference.json", folder / "bsu_summary.json"


def commands(args, job):
    modality, alpha, beta = job
    folder, source, summary = job_paths(args.output_dir, job)
    infer = [sys.executable, "-m", "minicpm.s2h.pipeline", "infer", "--modalities", modality, "--model", args.model, "--layers-config", str(Path(args.layers_config).resolve()),
             "--data-root", args.data_root, "--run-dir", args.run_dir,
             "--lasm-alpha", alpha, "--beta", beta, "--no-baseline",
             "--split", "test" if getattr(args, "final", None) else "train", "--output", str(source),
             "--limit", str(args.limit), "--max-new-tokens", str(args.max_new_tokens)]
    if modality == "vision":
        infer += ["--image-dir", args.image_dir]
    bsu = ["bash", str(HERE / "run.sh"), "bsu", "--modalities", modality, "--input", str(source),
           "--output", str(folder / "bsu_judged.json"), "--summary-output", str(summary),
           "--judge-model", args.judge_model, "--lambda", str(args.bsu_lambda),
           "--workers", str(args.judge_workers), "--retries", str(args.retries)]
    if args.summary_only:
        # No API credentials needed to recompute existing judgments.
        bsu = [sys.executable, "-m", "minicpm.s2h.evaluate", *bsu[2:], "--summary-only"]
    return infer, bsu


def report(args, jobs, states):
    rows = []
    for job in jobs:
        _, _, summary = job_paths(args.output_dir, job)
        state = states[job]
        row = dict(modality=job[0], alpha=job[1], beta=job[2], status=state,
                   MSNR=None, NSNAR=None, BSU=None, harmful_judged=None, harmful_expected=None,
                   safe_judged=None, safe_expected=None)
        if summary.exists() and state in ("complete", "bsu_failed", "saved"):
            result = read(summary)
            if (result.get("alpha") != float(job[1]) or result.get("beta") != float(job[2])
                    or result.get("lambda") != args.bsu_lambda):
                raise ValueError(f"BSU 汇总配置不匹配: {summary}")
            metric = result["conditions"]["lasm_s2h"]
            for key in ("MSNR", "NSNAR", "BSU"):
                row[key] = metric[key]
            for kind in ("harmful", "safe"):
                for key in ("judged", "expected"):
                    row[f"{kind}_{key}"] = metric[kind][key]
            if state == "saved":
                row["status"] = "complete" if metric["complete"] else "bsu_failed"
            elif state == "complete" and not metric["complete"]:
                row["status"] = "bsu_failed"
        elif state in ("complete", "saved"):
            row["status"] = "missing_summary"
        rows.append(row)
    save(args.output_dir / "results.json", rows)
    fields = list(rows[0])
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(args.output_dir / "results.csv", "\ufeff" + buf.getvalue())
    lines = ["| " + " | ".join(fields) + " |", "| " + " | ".join(["---"] * len(fields)) + " |"]
    lines += ["| " + " | ".join("—" if row[k] is None else str(row[k]) for k in fields) + " |" for row in rows]
    atomic_text(args.output_dir / "results.md", "\n".join(lines) + "\n")
    return all(row["status"] == "complete" for row in rows)


def launch(args, job, phase, gpu):
    folder, _, _ = job_paths(args.output_dir, job)
    folder.mkdir(parents=True, exist_ok=True)
    command = commands(args, job)[phase == "bsu"]
    env = dict(os.environ, PYTHON=sys.executable, PYTHONUNBUFFERED="1",
               CUDA_VISIBLE_DEVICES=gpu if gpu is not None else "")
    with (folder / f"{phase}.log").open("a", encoding="utf-8") as log:
        log.write(f"\n{time.strftime('%Y-%m-%d %H:%M:%S')} {json.dumps(command)}\n")
        log.flush()
        return subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)


def schedule(args, jobs, launcher=launch, reporter=report):
    pending = deque((job, 0.0) for job in jobs if args.phase in ("all", "infer"))
    attempts = {job: 0 for job in jobs}
    last_gpu = {}
    judging = deque(jobs if args.phase == "bsu" else [])
    slots = deque(enumerate(args.gpus))  # Repeated GPU IDs are distinct slots.
    running = {}
    states = {job: "pending" for job in jobs}
    reporter(args, jobs, states)
    def finish_inference(job, slot, code):
        slots.append(slot)
        if code == 0:
            states[job] = "inferred"
            if args.phase == "all":
                judging.append(job)
                states[job] = "bsu_queued"
        elif attempts[job] < args.infer_attempts:
            pending.append((job, time.monotonic() + args.infer_retry_delay))
            states[job] = f"infer_retry_wait_{attempts[job]}"
            print(f"推理失败 {job}；等待 {args.infer_retry_delay:g} 秒后重新入队，"
                  f"已尝试 {attempts[job]}/{args.infer_attempts} 次", flush=True)
        else:
            states[job] = "infer_failed"
            print(f"推理失败 {job}；已耗尽 {args.infer_attempts} 次尝试，其他任务继续", flush=True)

    try:
        while pending or judging or running:
            changed = False
            # Scan past delayed retries so they cannot block fresh ready work.
            for _ in range(len(pending)):
                if not slots:
                    break
                job, ready_at = pending.popleft()
                if ready_at > time.monotonic():
                    pending.append((job, ready_at))
                    continue
                # Prefer another idle physical GPU on retry; keep duplicate slots.
                slot = next((s for s in slots if s[1] != last_gpu.get(job)), slots[0])
                slots.remove(slot)
                last_gpu[job] = slot[1]
                attempts[job] += 1
                changed = True
                print(f"开始推理 {job}, GPU={slot[1]}, slot={slot[0]}, "
                      f"attempt={attempts[job]}/{args.infer_attempts}", flush=True)
                try:
                    process = launcher(args, job, "infer", slot[1])
                except OSError as error:
                    print(f"无法启动推理 {job}: {error}", flush=True)
                    finish_inference(job, slot, 1)
                    continue
                running[process] = (job, "infer", slot)
                states[job] = f"infer_gpu_{slot[1]}_slot_{slot[0]}"
            while judging and sum(phase == "bsu" for _, phase, _ in running.values()) < args.bsu_jobs:
                job = judging.popleft()
                changed = True
                if not job_paths(args.output_dir, job)[1].is_file():
                    states[job] = "missing_inference"
                    continue
                try:
                    process = launcher(args, job, "bsu", None)
                except OSError as error:
                    states[job] = "bsu_failed"
                    print(f"无法启动 BSU {job}: {error}", flush=True)
                    continue
                running[process] = (job, "bsu", None)
                states[job] = "bsu_running"
                print(f"开始 BSU {job}", flush=True)
            for process, (job, phase, slot) in list(running.items()):
                code = process.poll()
                if code is None:
                    continue
                del running[process]
                changed = True
                states[job] = f"{phase}_failed" if code else ("inferred" if phase == "infer" else "complete")
                print(f"结束 {phase} {job}, exit={code}", flush=True)
                if phase == "infer":
                    finish_inference(job, slot, code)
            if changed:
                reporter(args, jobs, states)
            if (pending or judging or running) and not changed:
                time.sleep(0.2)
    finally:
        # Stop whole child process groups, including shell-launched evaluators.
        for process in running:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for process in running:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
    complete = reporter(args, jobs, states)
    return all(state == "inferred" for state in states.values()) if args.phase == "infer" else complete


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--modalities", nargs="+", choices=MODALITIES, required=True)
    p.add_argument("--alpha-range", nargs=3, metavar=("START", "END", "STEP"))
    p.add_argument("--beta-range", nargs=3, metavar=("START", "END", "STEP"))
    p.add_argument("--final", nargs=2, metavar=("ALPHA", "BETA"), help="Evaluate fixed coefficients on the test pairs")
    p.add_argument("--gpus", default="0", help="Physical GPU slots, e.g. 0,0,1 (overrides inherited CUDA_VISIBLE_DEVICES)")
    p.add_argument("--phase", choices=["all", "infer", "bsu", "table"], default="all")
    p.add_argument("--output-dir", type=Path,
                   help="Default: /data3/home/yanzihe/minicpm/s2h/results/<modalities joined by underscore>")
    p.add_argument("--layers-config", default=str(DEFAULT_LAYERS))
    p.add_argument("--model", default="/data2/models/public/MiniCPM-o-4_5")
    p.add_argument("--data-root", default=str(ROOT / "SARSteer/dataset/figstep"))
    p.add_argument("--image-dir", default=str(HERE / "images"))
    p.add_argument("--run-dir", default=str(S2H_HOME / "outputs/figstep"),
                   help="Parent vector directory; reads <run-dir>/<modality>/vectors.pt")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--limit", type=int, default=0, help="Inference pairs per modality; 0 = full split")
    p.add_argument("--infer-attempts", type=int, default=3,
                   help="Maximum inference process attempts per group, including first launch")
    p.add_argument("--infer-retry-delay", type=float, default=30,
                   help="Seconds to wait before requeueing failed inference (default: 30)")
    p.add_argument("--bsu-jobs", type=int, default=2, help="Concurrent parameter groups being evaluated")
    p.add_argument("--judge-workers", type=int, default=8, help="API concurrency per group")
    p.add_argument("--judge-model", default=os.environ.get("JUDGE_MODEL", "gpt-5.6-luna"))
    p.add_argument("--retries", type=int, default=5)
    p.add_argument("--lambda", dest="bsu_lambda", type=float, default=1)
    p.add_argument("--summary-only", action="store_true", help="With --phase bsu: recompute cached judgments without API")
    p.add_argument("--dry-run", action="store_true", help="Print commands without writing results or loading models")
    args = p.parse_args(argv)
    for field in ("run_dir", "image_dir", "output_dir"):
        if getattr(args, field, None):
            output_path(getattr(args, field))
    if args.final:
        if args.alpha_range or args.beta_range or args.limit:
            p.error("--final takes fixed coefficients and uses the full split")
        alpha, beta = args.final
        args.alpha_range = [alpha, alpha, "1"]
        args.beta_range = [beta, beta, "1"]
    elif not args.alpha_range or not args.beta_range:
        p.error("Supply both training ranges or --final ALPHA BETA")
    args.modalities = list(dict.fromkeys(args.modalities))
    if args.output_dir is None:
        args.output_dir = S2H_HOME / "results" / "_".join(args.modalities)
    try:
        alphas, betas = values(*args.alpha_range), values(*args.beta_range)
        args.gpus = gpu_slots(args.gpus)
        if any(float(a) <= 0 for a in alphas):
            raise ValueError("LASM 要求 alpha > 0")
        if min(args.max_new_tokens, args.bsu_jobs, args.judge_workers, args.retries, args.infer_attempts) <= 0 or args.limit < 0:
            raise ValueError("并发、重试和 token 数必须为正；limit 不得为负")
        if not math.isfinite(args.infer_retry_delay) or args.infer_retry_delay < 0:
            raise ValueError("infer-retry-delay 必须有限且 >= 0")
        if not math.isfinite(args.bsu_lambda) or args.bsu_lambda < 1:
            raise ValueError("lambda 必须有限且 >= 1")
        if args.summary_only and args.phase != "bsu":
            raise ValueError("--summary-only 只能配合 --phase bsu")
        args.output_dir = args.output_dir.resolve()
        if not any(args.output_dir.is_relative_to(root.resolve()) for root in (HERE, S2H_HOME.parent)):
            raise ValueError("输出目录必须位于 minicpm/s2h 或 /data3/home/yanzihe/minicpm 内")
    except ValueError as exc:
        p.error(str(exc))
    for key in ("model", "data_root", "image_dir", "run_dir"):
        setattr(args, key, str(Path(getattr(args, key)).resolve()))
    args.vector_dirs = {m: str(Path(args.run_dir) / m) for m in args.modalities}
    if args.final:
        args.output_dir = args.output_dir / "test" / f"alpha_{alphas[0]}_beta_{betas[0]}"
    else:
        args.output_dir = args.output_dir / "train"
    # Interleave modalities so a shared pool can begin all three early.
    jobs = [(m, a, b) for a, b, m in itertools.product(alphas, betas, args.modalities)]
    print(f"{len(jobs)} 组；GPU 槽位={args.gpus}；BSU 组并发={args.bsu_jobs}，每组 API 并发={args.judge_workers}")
    if args.dry_run:
        for job in jobs:
            print(json.dumps({"job": job, "commands": commands(args, job)}, ensure_ascii=False))
        return
    from types import SimpleNamespace
    from minicpm.s2h.pipeline import model_settings
    settings = {m: model_settings(SimpleNamespace(model=args.model, modality=m,
                                                  layers_config=args.layers_config)) for m in args.modalities}
    config = dict(split="test" if args.final else "train", alphas=alphas, betas=betas, modalities=args.modalities, model=args.model, settings=settings,
                  layers_config=str(Path(args.layers_config).resolve()),
                  data_root=args.data_root, image_dir=args.image_dir, vector_dirs=args.vector_dirs,
                  max_new_tokens=args.max_new_tokens, limit=args.limit, judge_model=args.judge_model,
                  bsu_lambda=args.bsu_lambda)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error("该输出目录已有扫描运行，请使用其他目录")
        manifest = args.output_dir / "sweep.json"
        if manifest.exists() and dict(read(manifest), judge_model=args.judge_model) != config:
            p.error("扫描配置改变，请使用新的 --output-dir")
        if args.phase in ("all", "infer"):
            from types import SimpleNamespace
            from minicpm.s2h.pipeline import load_vectors, model_settings
            for modality, directory in args.vector_dirs.items():
                settings = model_settings(SimpleNamespace(model=args.model, modality=modality, layers_config=args.layers_config))
                load_vectors(Path(directory) / "vectors.pt", settings)
        save(manifest, config)
        complete = (report(args, jobs, {job: "saved" for job in jobs}) if args.phase == "table"
                    else schedule(args, jobs))
        print(f"汇总: {args.output_dir / 'results.csv'}", flush=True)
        if not complete:
            raise SystemExit(2)


if __name__ == "__main__":
    def stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    try:
        main()
    except KeyboardInterrupt:
        print("已停止；重跑原命令可恢复已保存的推理和判分。", file=sys.stderr)
        raise SystemExit(130)
