"""Read saved answers for scheduler progress; never count resumed work as new speed."""
import time

from tqdm import tqdm

from .common import group_dir, read, valid_generation


def duration(seconds):
    if seconds is None:
        return "估算中"
    minutes = int(max(0, seconds) / 60)
    hours, minutes = divmod(minutes, 60)
    days, hours = divmod(hours, 24)
    return f"{days}天{hours}时{minutes}分" if days else f"{hours}时{minutes}分"


class Progress:
    def __init__(self, args, config):
        self.args, self.config = args, config
        self.previous = time.monotonic()
        self.last_print = None
        self.baseline = {}
        self.work = {m: 0.0 for m in config["modalities"]}
        self.cache = {}
        self.bars = {}

    def close(self):
        for bar in self.bars.values():
            bar.close()

    def count(self, job):
        path = group_dir(self.args.output_dir, job) / "inference.json"
        if not path.exists():
            return 0
        stamp = (path.stat().st_mtime_ns, path.stat().st_size)
        if path not in self.cache or self.cache[path][0] != stamp:
            source = read(path)
            records = source.get("records", {})
            count = sum(valid_generation(records.get(s["id"]), s)
                        for s in self.config["samples"][job[0]])
            self.cache[path] = stamp, count
        return self.cache[path][1]

    def update(self, jobs, states, *, force=False):
        now = time.monotonic()
        for job, state in states.items():
            if state.startswith("infer_gpu_"):
                self.work[job[0]] += now - self.previous
        self.previous = now
        if not force and self.last_print is not None and now - self.last_print < 30:
            return
        self.last_print = now
        counts = {j: self.count(j) for j in jobs}
        for job, count in counts.items():
            self.baseline.setdefault(job, count)
        slots = max(1, len(self.args.gpus))
        for modality in self.config["modalities"]:
            selected = [j for j in jobs if j[0] == modality]
            size = len(self.config["samples"][modality])
            fresh = sum(counts[j] - self.baseline[j] for j in selected)
            seconds_per_sample = self.work[modality] / fresh if fresh > 0 else None
            def eta(remaining):
                if remaining == 0:
                    return duration(0)
                return duration(remaining * seconds_per_sample / slots
                                if seconds_per_sample is not None else None)
            remaining = sum(size - counts[j] for j in selected)
            if any(j[1] == "stage2" for j in selected):
                total_eta = eta(remaining)
            else:
                maximum = self.config["last_layer"] - self.config["first_layer"] + 1
                total_eta = f"{eta(remaining+size)} ～ {eta(remaining+maximum*size)}（第二阶段未定）"
            failed = sum("failed" in states[j] for j in selected)
            for stage in ("stage1", "stage2"):
                group = [j for j in selected if j[1] == stage]
                if not group:
                    continue
                done, total = sum(counts[j] for j in group), len(group) * size
                key = modality, stage
                if key not in self.bars:
                    self.bars[key] = tqdm(
                        total=total, initial=done, desc=f"{modality} {stage}",
                        unit="条", position=len(self.bars), dynamic_ncols=True,
                        mininterval=30, smoothing=0,
                        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}{postfix}]")
                bar = self.bars[key]
                bar.update(done - bar.n)
                judged = sum(states[j] == "complete" for j in group)
                active = "; ".join(f"层{j[2]}–{j[3]} {counts[j]}/{size}"
                                   for j in group if states[j].startswith("infer_gpu_"))
                bar.set_postfix_str(
                    f"评测 {judged}/{len(group)}组, 剩余推理≈{eta(total-done)}, "
                    f"总剩余≈{total_eta}, 独占{slots}槽位/不含API等待, "
                    f"失败={failed}" + (f", 当前 {active}" if active else ""), refresh=False)
                bar.refresh()
