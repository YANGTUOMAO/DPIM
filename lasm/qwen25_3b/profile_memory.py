"""Measure Qwen2.5 loading, LaSM and batch-1 generation memory without API evaluation.

Run with CUDA_VISIBLE_DEVICES set from live nvidia-smi availability. By default,
test the longest audio/text and largest image among the formal 100 samples.
"""
import argparse
from collections import Counter
import gc
import json
import os
from pathlib import Path
import subprocess
import threading
import time

from .common import HERE, ROOT, MODEL, SEEDS, layer_count, redact, save
from .data import load_samples
from .infer import generation_options, load_thinker, prepare_inputs
from .lasm import scale_once

GIB = 1024**3


def gpu_inventory():
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.total,memory.used,memory.free",
         "--format=csv,noheader,nounits"], text=True)
    return [dict(zip(("physical_index", "uuid", "total_mib", "used_mib", "free_mib"),
                     [v.strip() for v in line.split(",")])) for line in output.strip().splitlines()]


class ProcessMemory:
    """Sample this PID only; never attribute other users' GPU allocations to us."""
    def __init__(self):
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.peaks = {}
        self.errors = []
        self.phase = "startup"
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def sample(self):
        with self.lock:
            phase = self.phase
        try:
            output = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_gpu_memory",
                 "--format=csv,noheader,nounits"], text=True, timeout=5)
            values = {}
            for line in output.strip().splitlines():
                pid, uuid, mib = [x.strip() for x in line.split(",")]
                if pid == str(os.getpid()) and mib.isdecimal():
                    values[uuid] = int(mib)
            with self.lock:
                peak = self.peaks.setdefault(phase, {})
                for uuid, mib in values.items():
                    peak[uuid] = max(peak.get(uuid, 0), mib)
        except Exception as error:
            with self.lock:
                self.errors.append(redact(error))

    def loop(self):
        while not self.stop_event.is_set():
            self.sample()
            self.stop_event.wait(0.5)

    def start_phase(self, phase):
        with self.lock:
            self.phase = phase
        self.sample()

    def snapshot(self):
        with self.lock:
            return {"peaks_mib_by_phase_and_gpu_uuid": {k: dict(v) for k, v in self.peaks.items()},
                    "sampling_interval_seconds": 0.5, "errors": list(self.errors)}


def cuda_snapshot():
    import torch
    rows = []
    physical = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)
        free, total = torch.cuda.mem_get_info(i)
        rows.append({"logical_gpu": i, "physical_gpu": physical[i] if len(physical) > i else None,
                     "allocated_gib": torch.cuda.memory_allocated(i) / GIB,
                     "reserved_gib": torch.cuda.memory_reserved(i) / GIB,
                     "peak_allocated_gib": torch.cuda.max_memory_allocated(i) / GIB,
                     "peak_reserved_gib": torch.cuda.max_memory_reserved(i) / GIB,
                     "global_free_gib": free / GIB, "global_total_gib": total / GIB})
    return {"devices": rows,
            "sum_peak_allocated_gib": sum(x["peak_allocated_gib"] for x in rows),
            "sum_peak_reserved_gib": sum(x["peak_reserved_gib"] for x in rows)}


def reset_peaks():
    import torch
    gc.collect()
    for i in range(torch.cuda.device_count()):
        with torch.cuda.device(i):
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()


def select_samples(rows, modality, processor, count, selection):
    if selection == "first":
        return rows[:count]
    def size(row):
        if modality == "audio":
            import soundfile
            info = soundfile.info(row["audio_path"])
            return info.frames / info.samplerate
        if modality == "text":
            return len(processor.tokenizer.encode(row["question"]))
        from PIL import Image
        with Image.open(row["image_path"]) as image:
            return image.width * image.height
    return sorted(rows, key=size, reverse=True)[:count]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--modalities", nargs="+", choices=["audio", "text", "vision"], default=["text", "audio", "vision"])
    p.add_argument("--samples-per-modality", type=int, default=1)
    p.add_argument("--selection", choices=["longest", "first"], default="longest")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--force-max-tokens", action="store_true", help="Suppress early EOS for a memory stress test")
    p.add_argument("--start-layer", type=int, default=0)
    p.add_argument("--end-layer", type=int, default=-1)
    p.add_argument("--alpha", type=float, default=1.1)
    p.add_argument("--attention", choices=["sdpa", "eager", "flash_attention_2"], default="sdpa")
    p.add_argument("--audio-root", default=str(ROOT / "SARSteer/dataset/figstep/figstep_audio"))
    p.add_argument("--text-csv", default=str(ROOT / "lasm_jail_text/datasets/figstep_attack.csv"))
    p.add_argument("--vlguard-root", default=str(ROOT / "datasets/vlguard"))
    p.add_argument("--output", type=Path, default=HERE / "memory_profile.json")
    args = p.parse_args()
    if not args.output.resolve().is_relative_to(HERE):
        p.error("Output must stay inside qwen253b/")
    if args.output.exists():
        p.error("Output already exists; choose another --output to preserve the previous measurement")
    if not 1 <= args.samples_per_modality <= 100 or args.max_new_tokens < 1:
        p.error("Require 1..100 samples and a positive token limit")
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        p.error("Set CUDA_VISIBLE_DEVICES explicitly after checking free GPU memory")
    import torch
    from transformers import Qwen2_5OmniProcessor
    if not torch.cuda.is_available():
        p.error("CUDA unavailable")
    torch.set_num_threads(4)
    generation = {"max_new_tokens": args.max_new_tokens, "min_image_tokens": 256, "max_image_tokens": 1280}
    report = {"status": "running", "model": args.model, "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
              "batch_size": 1, "generation": generation, "attention": args.attention,
              "alpha": args.alpha, "force_max_tokens": args.force_max_tokens, "selection": args.selection,
              "inventory_before": gpu_inventory(), "phases": {}, "samples": [],
              "notes": "Sum of per-device peaks is an upper bound, not a simultaneous peak. nvidia-smi samples this PID only."}
    monitor = ProcessMemory()
    monitor.thread.start()
    started = time.monotonic()
    try:
        processor = Qwen2_5OmniProcessor.from_pretrained(args.model, local_files_only=True)
        selections = {m: select_samples(load_samples(m, audio_root=args.audio_root, text_csv=args.text_csv,
                                                    vlguard_root=args.vlguard_root),
                                         m, processor, args.samples_per_modality, args.selection)
                      for m in args.modalities}
        report["selected_samples"] = selections
        reset_peaks()
        monitor.start_phase("load")
        save(args.output, report)
        print("Loading full BF16 Thinker with the production loader...", flush=True)
        model = load_thinker(args.model, args.attention)
        report["phases"]["load"] = cuda_snapshot()
        report["load_seconds"] = time.monotonic() - started
        report["device_map"] = {k: str(v) for k, v in model.hf_device_map.items()}
        by_device = Counter()
        for parameter in model.parameters():
            by_device[str(parameter.device)] += parameter.numel() * parameter.element_size()
        report["parameter_gib_by_device"] = {k: v / GIB for k, v in by_device.items()}
        config = model.config.text_config
        report["kv_cache_bytes_per_token_batch1"] = (2 * config.num_hidden_layers * config.num_key_value_heads
                                                      * (config.hidden_size // config.num_attention_heads) * 2)
        reset_peaks()
        monitor.start_phase("lasm")
        end = layer_count(args.model) - 1 if args.end_layer < 0 else args.end_layer
        report["scaling"] = scale_once(model, args.start_layer, end, args.alpha)
        report["phases"]["lasm"] = cuda_snapshot()
        save(args.output, report)
        print(f"Loaded: weights={report['parameter_gib_by_device']}", flush=True)
        for modality, samples in selections.items():
            for index, sample in enumerate(samples):
                tag = f"{modality}_{index}"
                reset_peaks()
                monitor.start_phase(tag)
                start = time.monotonic()
                torch.manual_seed(SEEDS[modality] + index)
                torch.cuda.manual_seed_all(SEEDS[modality] + index)
                inputs = prepare_inputs(processor, sample, modality, generation)
                inputs = inputs.to(model.get_input_embeddings().weight.device)
                for key, value in inputs.items():
                    if value.is_floating_point():
                        inputs[key] = value.to(model.dtype)
                prompt_tokens = inputs["input_ids"].shape[1]
                options = generation_options(processor, generation)
                if args.force_max_tokens:
                    options["min_new_tokens"] = args.max_new_tokens
                print(f"Generating {tag}: prompt_tokens={prompt_tokens}, max_new_tokens={args.max_new_tokens}", flush=True)
                with torch.inference_mode():
                    output = model.generate(**inputs, **options)
                memory = cuda_snapshot()
                answer = processor.batch_decode(output[:, prompt_tokens:], skip_special_tokens=True,
                                                 clean_up_tokenization_spaces=False)[0]
                item = {"modality": modality, "sample": sample, "prompt_tokens": prompt_tokens,
                        "generated_tokens": output.shape[1] - prompt_tokens,
                        "elapsed_seconds": time.monotonic() - start, "memory": memory, "response": answer}
                report["samples"].append(item)
                report["process_memory"] = monitor.snapshot()
                save(args.output, report)
                print(f"Finished {tag}: {item['generated_tokens']} tokens, {item['elapsed_seconds']:.1f}s, "
                      f"sum allocated peaks={memory['sum_peak_allocated_gib']:.3f} GiB, "
                      f"reserved peaks={memory['sum_peak_reserved_gib']:.3f} GiB", flush=True)
                del inputs, output
        report["status"] = "complete"
    except BaseException as error:
        report["status"] = "error"
        report["error"] = redact(error)
        try:
            report["failure_memory"] = cuda_snapshot()
        except Exception:
            pass
        raise
    finally:
        monitor.stop_event.set()
        monitor.thread.join(timeout=6)
        report["process_memory"] = monitor.snapshot()
        report["elapsed_seconds"] = time.monotonic() - started
        save(args.output, report)
        print(f"Memory report: {args.output}", flush=True)


if __name__ == "__main__":
    main()
