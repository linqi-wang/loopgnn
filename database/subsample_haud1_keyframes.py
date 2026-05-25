#!/usr/bin/env python3

from __future__ import annotations

import argparse
import shutil
from dataclasses import dataclass
from pathlib import Path


IMG_SUFFIX = "_cam0.png"
ABS_SUFFIX = "_gt_abs_pose.npy"
REL_SUFFIX = "_gt_pose.npy"


@dataclass(frozen=True)
class FrameTriplet:
    token: str
    image_path: Path
    abs_pose_path: Path
    rel_pose_path: Path


def _token_from_name(path: Path, suffix: str) -> str:
    name = path.name
    if not name.endswith(suffix):
        raise ValueError(f"Unexpected file name for suffix {suffix}: {path}")
    return name[: -len(suffix)]


def collect_triplets(sequence_dir: Path) -> list[FrameTriplet]:
    image_map = {_token_from_name(p, IMG_SUFFIX): p for p in sequence_dir.glob(f"*{IMG_SUFFIX}")}
    abs_map = {_token_from_name(p, ABS_SUFFIX): p for p in sequence_dir.glob(f"*{ABS_SUFFIX}")}
    rel_map = {_token_from_name(p, REL_SUFFIX): p for p in sequence_dir.glob(f"*{REL_SUFFIX}")}

    common_tokens = sorted(set(image_map) & set(abs_map) & set(rel_map))
    if not common_tokens:
        raise RuntimeError(f"No complete frame triplets found in {sequence_dir}")

    missing_img = sorted((set(abs_map) | set(rel_map)) - set(image_map))
    missing_abs = sorted((set(image_map) | set(rel_map)) - set(abs_map))
    missing_rel = sorted((set(image_map) | set(abs_map)) - set(rel_map))
    if missing_img or missing_abs or missing_rel:
        print(f"[warn] Incomplete files in {sequence_dir}:")
        if missing_img:
            print(f"  missing images for tokens: {missing_img[:10]}")
        if missing_abs:
            print(f"  missing abs poses for tokens: {missing_abs[:10]}")
        if missing_rel:
            print(f"  missing rel poses for tokens: {missing_rel[:10]}")

    return [
        FrameTriplet(
            token=token,
            image_path=image_map[token],
            abs_pose_path=abs_map[token],
            rel_pose_path=rel_map[token],
        )
        for token in common_tokens
    ]


def ensure_empty_dir(path: Path, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory already exists: {path}\nUse --overwrite to replace it.")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def copy_selected_frames(
    triplets: list[FrameTriplet],
    output_dir: Path,
    stride: int,
) -> tuple[int, int]:
    selected = triplets[::stride]
    for new_idx, triplet in enumerate(selected):
        token = f"{new_idx:06d}"
        shutil.copy2(triplet.image_path, output_dir / f"{token}{IMG_SUFFIX}")
        shutil.copy2(triplet.abs_pose_path, output_dir / f"{token}{ABS_SUFFIX}")
        shutil.copy2(triplet.rel_pose_path, output_dir / f"{token}{REL_SUFFIX}")
    return len(triplets), len(selected)


def process_split(input_split_dir: Path, output_split_dir: Path, stride: int, overwrite: bool) -> None:
    if not input_split_dir.is_dir():
        raise FileNotFoundError(f"Split directory not found: {input_split_dir}")

    sequence_dirs = sorted([p for p in input_split_dir.iterdir() if p.is_dir()])
    if not sequence_dirs:
        raise RuntimeError(f"No sequence directories found under {input_split_dir}")

    ensure_empty_dir(output_split_dir, overwrite=overwrite)

    total_in = 0
    total_out = 0
    for sequence_dir in sequence_dirs:
        triplets = collect_triplets(sequence_dir)
        seq_out_dir = output_split_dir / sequence_dir.name
        seq_out_dir.mkdir(parents=True, exist_ok=True)
        num_in, num_out = copy_selected_frames(triplets, seq_out_dir, stride=stride)
        total_in += num_in
        total_out += num_out
        print(f"[done] split={input_split_dir.name} seq={sequence_dir.name} frames={num_in} -> keyframes={num_out}")

    print(f"[summary] split={input_split_dir.name} total_frames={total_in} total_keyframes={total_out}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Subsample HAUD1 train/test into keyframes by taking one frame every N frames."
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path("/home/wxm/data/HAUD1"),
        help="Root directory containing train/ and test/.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/home/wxm/data/HAUD1/keyframes"),
        help="Output root directory. train/ and test/ will be created inside it.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=5,
        help="Keep one frame every N frames. Default: 5",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete existing output train/test directories before writing.",
    )
    args = parser.parse_args()

    if args.stride <= 0:
        raise ValueError("--stride must be a positive integer.")

    for split in ("train", "test"):
        process_split(
            input_split_dir=args.input_root / split,
            output_split_dir=args.output_root / split,
            stride=args.stride,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
