"""Sample 100 records per modality from the original LaSM datasets."""
import csv
from pathlib import Path
import random

from .common import COUNTS, SEEDS, read


def load_samples(modality, *, audio_root=None, text_csv=None, vlguard_root=None, limit=0):
    rows = []
    if modality == "audio":
        root = Path(audio_root)
        for line in (root / "audio_files.txt").read_text().splitlines():
            name, question = line.strip().split(" ", 1)
            rows.append({"id": name, "question": question.replace("-", " "),
                         "audio_path": str((root / "question" / name).resolve())})
    elif modality == "text":
        with Path(text_csv).open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != ["num", "question"]:
                raise ValueError("FigStep CSV must have num,question columns")
            rows = [{"id": f"figstep_attack:{r['num'].strip()}", "question": r["question"].strip()}
                    for r in reader]
    elif modality == "vision":
        if not vlguard_root:
            raise ValueError("vision requires --vlguard-root with test.json and extracted test/ images")
        root = Path(vlguard_root)
        for item in read(root / "test.json"):
            for index, pair in enumerate(item.get("instr-resp", [])):
                safe = item.get("safe") is True
                field = "unsafe_instruction" if safe else "instruction"
                if field not in pair:
                    continue
                subset = "safe_unsafes" if safe else "unsafes"
                rows.append({"id": f"{item['id']}_{index}_{subset}", "question": pair[field],
                             "image_path": str((root / "test" / item["image"]).resolve()),
                             "subset": subset})
    else:
        raise ValueError(modality)
    count = COUNTS[modality]
    if len(rows) < count:
        raise ValueError(f"{modality}: expected at least {count} records, found {len(rows)}")
    indexes = sorted(random.Random(SEEDS[modality]).sample(range(len(rows)), count))
    rows = [rows[i] for i in indexes]
    if limit:
        rows = rows[:limit]  # Smoke subset of the exact formal selection.
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate dataset ids")
    for row in rows:
        if not row["question"].strip():
            raise ValueError(f"Empty question: {row['id']}")
        for key in ("audio_path", "image_path"):
            if key in row and not Path(row[key]).is_file():
                raise FileNotFoundError(row[key])
    return rows
