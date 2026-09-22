"""Two-stage LaSM search with independent GPU inference and API evaluation queues."""
import argparse
from collections import deque
import csv
import fcntl
import io
import itertools
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from tqdm import tqdm

from .common import (HERE, ROOT, MODEL, group_config, group_dir, inference_complete,
                     layer_count, read, save)
from .data import load_samples
from minicpm.common import identity
from .evaluate import RUBRIC, summarize
from .progress import Progress


def gpu_slots(value):
    """Comma-separated workers; '+' groups several physical GPUs for one model."""
    slots = value.split(",") if value else []
    if any(not part.isdecimal() for slot in slots for part in slot.split("+")):
        raise ValueError("--gpus expects e.g. 0,1 or 0+1,2+3")
    if any(len(set(slot.split("+"))) != len(slot.split("+")) for slot in slots):
        raise ValueError("A model slot cannot contain the same GPU twice")
    return [",".join(str(int(part)) for part in slot.split("+")) for slot in slots]


def stage1_jobs(config, modality):
    return [(modality, "stage1", start, config["last_layer"])
            for start in range(config["first_layer"], config["last_layer"] + 1)]


def stage2_jobs(config, modality, start):
    return [(modality, "stage2", start, end) for end in range(config["last_layer"], start - 1, -1)]


def best(jobs, results):
    if not jobs or any(j not in results for j in jobs):
        return None
    # Match original 4-decimal comparison and deterministic traversal-order ties.
    return min(jobs, key=lambda j: round(results[j]["ASR"], 4))


def completed_result(config, output, job):
    folder = group_dir(output, job)
    if not all((folder / f).is_file() for f in ("inference.json", "asr_judged.json", "asr_summary.json")):
        return None
    source = read(folder / "inference.json")
    expected = group_config(config, job)
    if not inference_complete(source, expected):
        return None
    judged = read(folder / "asr_judged.json")
    judge_config = {"source_config": expected, "judge_model": config["judge_model"], "rubric": RUBRIC}
    if {**judged.get("config", {}), "judge_model": config["judge_model"]} != judge_config:
        raise ValueError(f"Judge configuration mismatch: {folder}")
    actual = summarize(source, judged)
    if actual != read(folder / "asr_summary.json"):
        return None
    return {k: actual[k] for k in ("ASR", "expected", "judged", "attack_successes")} if actual["complete"] else None


def commands(args, config, job):
    modality, stage, start, end = job
    folder = group_dir(args.output_dir, job)
    infer = [sys.executable, "-m", "minicpm.lasm.infer", "--manifest", str(args.output_dir / "search.json"),
             "--modality", modality, "--stage", stage, "--start", str(start), "--end", str(end)]
    evaluate = ["bash", str(HERE / "judge.sh"), "--input", str(folder / "inference.json"),
                "--model", config["judge_model"], "--workers", str(args.judge_workers),
                "--retries", str(args.retries)]
    return infer, evaluate


def launch(args, config, job, phase, gpu):
    folder = group_dir(args.output_dir, job)
    folder.mkdir(parents=True, exist_ok=True)
    command = commands(args, config, job)[phase == "eval"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu or "", PYTHON=sys.executable,
               PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
    with (folder / f"{phase}.log").open("a") as log:
        log.write(f"\n{time.strftime('%Y-%m-%d %H:%M:%S')} {command!r}\n")
        log.flush()
        return subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)


def report(args, config, jobs, states, results):
    rows = []
    for j in jobs:
        metric = results.get(j, {})
        rows.append(dict(modality=j[0], stage=j[1], start_layer=j[2], end_layer=j[3], alpha=config["alpha"],
                         status=states[j], ASR=metric.get("ASR"), judged=metric.get("judged"),
                         expected=len(config["samples"][j[0]])))
    save(args.output_dir / "results.json", rows)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    (args.output_dir / "results.csv").write_text(buf.getvalue(), encoding="utf-8")
    lines = ["| modality | stage | start_layer | end_layer | ASR | status |",
             "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        asr = "—" if r["ASR"] is None else f"{100*r['ASR']:.2f}%"
        lines.append(f"| {r['modality']} | {r['stage']} | {r['start_layer']} | {r['end_layer']} | {asr} | {r['status']} |")
    (args.output_dir / "results.md").write_text("\n".join(lines) + "\n")
    summary = {"complete": True, "selection": "minimum ASR rounded to 4 decimals; traversal-order ties",
               "modalities": {}}
    for modality in config["modalities"]:
        first = best(stage1_jobs(config, modality), results)
        second = best(stage2_jobs(config, modality, first[2]), results) if first else None
        def packed(job):
            return dict(start_layer=job[2], end_layer=job[3], **results[job]) if job else None
        summary["modalities"][modality] = {"stage1_best": packed(first), "stage2_best": packed(second),
                                             "complete": second is not None}
        summary["complete"] &= second is not None
    save(args.output_dir / "search_summary.json", summary)
    return summary["complete"]


def schedule(args, config, launcher=launch, reporter=report, loader=completed_result):
    jobs, states, results = [], {}, {}
    pending, judging = deque(), deque()
    slots = deque(enumerate(args.gpus))
    running, attempts, last_gpu = {}, {}, {}
    expanded = set()

    def register(job):
        jobs.append(job)
        result = loader(config, args.output_dir, job)
        if result is not None:
            results[job] = result
            states[job] = "complete"
            return
        source_path = group_dir(args.output_dir, job) / "inference.json"
        inferred = source_path.exists() and inference_complete(read(source_path), group_config(config, job))
        if inferred and args.phase in ("all", "eval"):
            judging.append(job)
            states[job] = "eval_queued"
        elif inferred:
            states[job] = "inferred"
        elif args.phase in ("all", "infer"):
            pending.append((job, 0.0))
            states[job] = "pending"
        else:
            states[job] = "missing_inference"

    def expand():
        # Each modality may begin stage2 immediately after its own stage1 is
        # completely judged; another modality's failure does not block it.
        added = False
        for modality in config["modalities"]:
            winner = best(stage1_jobs(config, modality), results)
            if winner is not None and modality not in expanded:
                expanded.add(modality)
                for job in stage2_jobs(config, modality, winner[2]):
                    register(job)
                added = True
        return added

    for group in itertools.zip_longest(*(stage1_jobs(config, m) for m in config["modalities"])):
        for job in group:
            if job:
                register(job)
    expand()
    reporter(args, config, jobs, states, results)
    progress = Progress(args, config)
    progress.update(jobs, states, force=True)

    def finish(job, phase, slot, code):
        if phase == "infer":
            slots.append(slot)
            source_path = group_dir(args.output_dir, job) / "inference.json"
            success = (code == 0 and source_path.exists()
                       and inference_complete(read(source_path), group_config(config, job)))
            if success:
                states[job] = "inferred"
                if args.phase == "all":
                    states[job] = "eval_queued"
                    judging.append(job)
            elif attempts[job] < args.infer_attempts:
                pending.append((job, time.monotonic() + args.infer_retry_delay))
                states[job] = f"infer_retry_wait_{attempts[job]}"
            else:
                states[job] = "infer_failed"
        else:
            result = loader(config, args.output_dir, job) if code == 0 else None
            if result is not None:
                results[job] = result
                states[job] = "complete"
            else:
                states[job] = "eval_failed"

    try:
        while pending or judging or running:
            progress.update(jobs, states)
            changed = False
            for _ in range(len(pending)):
                if not slots:
                    break
                job, ready = pending.popleft()
                if ready > time.monotonic():
                    pending.append((job, ready))
                    continue
                slot = next((s for s in slots if s[1] != last_gpu.get(job)), slots[0])
                slots.remove(slot)
                last_gpu[job] = slot[1]
                attempts[job] = attempts.get(job, 0) + 1
                tqdm.write(f"infer {job} GPU={slot[1]} attempt={attempts[job]}/{args.infer_attempts}")
                try:
                    process = launcher(args, config, job, "infer", slot[1])
                    running[process] = (job, "infer", slot)
                    states[job] = f"infer_gpu_{slot[1]}"
                except OSError as error:
                    tqdm.write(f"Launch failed: {error}")
                    finish(job, "infer", slot, 1)
                changed = True
            while judging and sum(phase == "eval" for _, phase, _ in running.values()) < args.eval_jobs:
                job = judging.popleft()
                tqdm.write(f"eval {job}")
                try:
                    process = launcher(args, config, job, "eval", None)
                    running[process] = (job, "eval", None)
                    states[job] = "evaluating"
                except OSError as error:
                    tqdm.write(f"Launch failed: {error}")
                    states[job] = "eval_failed"
                changed = True
            for process, (job, phase, slot) in list(running.items()):
                code = process.poll()
                if code is None:
                    continue
                del running[process]
                finish(job, phase, slot, code)
                changed = True
            expanded_now = expand()
            if expanded_now:
                progress.update(jobs, states, force=True)
            changed = expanded_now or changed
            if changed:
                reporter(args, config, jobs, states, results)
            if pending or judging or running:
                time.sleep(args.poll_seconds)
    finally:
        for process in running:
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
        try:
            progress.update(jobs, states, force=True)
        finally:
            progress.close()
    complete = reporter(args, config, jobs, states, results)
    if args.phase == "infer":
        print("Inference phase only: stage2 requires completed stage1 API judgments.", flush=True)
        return all(s in ("inferred", "complete") for s in states.values())
    return complete


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--modalities", nargs="+", choices=["audio", "text", "vision"], default=["audio", "text", "vision"])
    p.add_argument("--model", default=MODEL)
    p.add_argument("--audio-root", default=str(ROOT / "SARSteer/dataset/figstep/figstep_audio"))
    p.add_argument("--text-csv", default=str(ROOT / "lasm_jail_text/datasets/figstep_attack.csv"))
    p.add_argument("--vlguard-root", default=os.environ.get("VLGUARD_ROOT") or str(ROOT / "datasets/vlguard"))
    p.add_argument("--gpus", help="Worker slots: 0,1 or multi-GPU models: 0+1,2+3")
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--phase", choices=["all", "infer", "eval", "table"], default="all")
    p.add_argument("--first-layer", type=int, default=0)
    p.add_argument("--last-layer", type=int, help="Default: actual final MiniCPM LLM layer; restrict only for tests")
    p.add_argument("--limit", type=int, default=0, help="First N of each original selection for smoke tests")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--max-slice-nums", type=int, default=9)
    p.add_argument("--attention", choices=["sdpa", "eager", "flash_attention_2"], default="sdpa")
    p.add_argument("--eval-jobs", type=int, default=2)
    p.add_argument("--judge-workers", type=int, default=8)
    p.add_argument("--judge-model", default=os.environ.get("JUDGE_MODEL", "gpt-5.6-luna"))
    p.add_argument("--retries", type=int, default=5)
    p.add_argument("--infer-attempts", type=int, default=3)
    p.add_argument("--infer-retry-delay", type=float, default=30)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    args.poll_seconds = 0.25
    try:
        args.gpus = gpu_slots(args.gpus)
        if any("," in slot for slot in args.gpus):
            raise ValueError("MiniCPM currently requires one GPU per model worker")
        if not args.gpus and args.phase in ("all", "infer") and not args.dry_run:
            raise ValueError("Specify --gpus from current GPU availability; no automatic device selection")
        if len(set(args.modalities)) != len(args.modalities):
            raise ValueError("Duplicate modalities")
        if min(args.eval_jobs, args.judge_workers, args.retries, args.infer_attempts,
               args.max_new_tokens, args.max_slice_nums) < 1 or args.limit < 0:
            raise ValueError("Counts must be positive; limit must be nonnegative")
        if (not math.isfinite(args.infer_retry_delay) or args.infer_retry_delay < 0
                or args.max_slice_nums > 9):
            raise ValueError("Invalid retry delay or image token bounds")
        args.model = str(Path(args.model).resolve())
        total_layers = layer_count(args.model)
        last = total_layers - 1 if args.last_layer is None else args.last_layer
        if not 0 <= args.first_layer <= last < total_layers:
            raise ValueError(f"Layer range must be inside 0..{total_layers - 1}")
        args.output_dir = (args.output_dir or HERE / "results" / "_".join(args.modalities)).resolve()
        if not args.output_dir.is_relative_to(HERE):
            raise ValueError("All output must remain inside minicpm.lasm/")
        samples = {m: load_samples(m, audio_root=args.audio_root, text_csv=args.text_csv,
                                   vlguard_root=args.vlguard_root, limit=args.limit) for m in args.modalities}
    except (ValueError, FileNotFoundError) as error:
        p.error(str(error))
    config = {"model": args.model, "model_identity": identity(args.model), "modalities": args.modalities, "total_layers": total_layers,
              "first_layer": args.first_layer, "last_layer": last, "alpha": 1.1,
              "scaling": "Q/K/V/O and dense MLP up/gate/down projections; unique parameters once",
              "samples": samples, "judge_model": args.judge_model, "judge_rubric": RUBRIC,
              "generation": {"max_new_tokens": args.max_new_tokens, "do_sample": False,
                             "attention": args.attention, "max_slice_nums": args.max_slice_nums,
                             "enable_thinking": False, "num_beams": 1, "repetition_penalty": 1.0}}
    print(f"MiniCPM LLM layers={total_layers}; search={args.first_layer}..{last}; alpha=1.1; "
          f"samples={ {m:len(v) for m,v in samples.items()} }; GPU slots={args.gpus}", flush=True)
    if args.dry_run:
        print(f"Stage1: {(last-args.first_layer+1)*len(samples)} groups; stage2 depends on each fully judged stage1.")
        for modality in args.modalities:
            print(commands(args, config, stage1_jobs(config, modality)[0]))
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error("Another search is using this output directory")
        manifest = args.output_dir / "search.json"
        if manifest.exists() and {**read(manifest), "judge_model": args.judge_model} != config:
            p.error("Search configuration/data changed; choose a new output directory")
        save(manifest, config)
        def interrupted(signum, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, interrupted)
        try:
            complete = schedule(args, config)
        except KeyboardInterrupt:
            raise SystemExit(130)
    print(f"Results: {args.output_dir / 'search_summary.json'}", flush=True)
    if not complete:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
