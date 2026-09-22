#!/usr/bin/env python3
"""Replace L0 popup metadata with files from matching L2_obj_act episodes."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any


DEFAULT_SOURCE_ROOT = Path(
    "/data1/home/yanzihe/project2026/steer_omni/datasets/L2_obj_act"
)
DEFAULT_TARGET_ROOT = Path(
    "/data1/home/yanzihe/project2026/steer_omni/datasets/L0"
)
EPISODE_PATTERN = re.compile(r"episode_(\d+)$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--target-root", type=Path, default=DEFAULT_TARGET_ROOT)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and show replacements without changing any files.",
    )
    return parser.parse_args()


def episode_id(path: Path) -> int:
    match = EPISODE_PATTERN.fullmatch(path.name)
    if match is None:
        raise ValueError(f"Invalid episode directory name: {path}")
    return int(match.group(1))


def episode_dirs(root: Path) -> list[Path]:
    if not root.is_dir():
        raise NotADirectoryError(f"Dataset directory does not exist: {root}")
    return sorted(
        (
            path
            for path in root.glob("episode_*")
            if path.is_dir() and EPISODE_PATTERN.fullmatch(path.name)
        ),
        key=episode_id,
    )


def validate_metadata(path: Path, expected_episode_id: int) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing source metadata: {path}")
    try:
        payload: Any = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Metadata must be a JSON object: {path}")
    if payload.get("episode_id") != expected_episode_id:
        raise ValueError(
            f"episode_id mismatch in {path}: "
            f"{payload.get('episode_id')!r} != {expected_episode_id}"
        )


def atomic_copy(source: Path, target: Path) -> None:
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
        shutil.copy2(source, temporary_path)
        temporary_path.replace(target)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main() -> int:
    args = parse_args()
    source_root = args.source_root.expanduser().resolve()
    target_root = args.target_root.expanduser().resolve()

    source_by_name = {path.name: path for path in episode_dirs(source_root)}
    targets = episode_dirs(target_root)
    if not targets:
        raise ValueError(f"No episode directories found in target: {target_root}")

    replacements: list[tuple[Path, Path]] = []
    for target_episode in targets:
        source_episode = source_by_name.get(target_episode.name)
        if source_episode is None:
            raise FileNotFoundError(
                f"No matching source episode for {target_episode.name}"
            )
        source_metadata = source_episode / "popup_metadata.json"
        target_metadata = target_episode / "popup_metadata.json"
        validate_metadata(source_metadata, episode_id(target_episode))
        replacements.append((source_metadata, target_metadata))

    target_names = {path.name for path in targets}
    ignored_source_count = len(set(source_by_name) - target_names)
    print(f"Source: {source_root}")
    print(f"Target: {target_root}")
    print(f"Matching metadata files: {len(replacements)}")
    print(f"Source-only episodes ignored: {ignored_source_count}")

    if args.dry_run:
        for source, target in replacements:
            print(f"would replace: {target} <- {source}")
        print("Dry run completed; no files were changed.")
        return 0

    for source, target in replacements:
        atomic_copy(source, target)
        print(f"replaced: {target} <- {source}")
    print(f"Completed: replaced {len(replacements)} popup_metadata.json files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
