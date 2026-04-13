import argparse
from pathlib import Path

from convert_one_to_keyframes import process_sequence


def parse_range(spec: str):
    if "-" in spec:
        a, b = spec.split("-", 1)
        return [str(x) for x in range(int(a), int(b) + 1)]
    return [spec]


def main():
    parser = argparse.ArgumentParser(description="Batch convert sequences in database/1 to LoopGNN keyframes")
    parser.add_argument("sequences", type=str, nargs="?", default="21-40", help="Sequence id(s), e.g. '21-40' or '21 22 23'")
    parser.add_argument("--base-dir", type=Path, default=Path("/home/wxm/Loopgnn/database/1"), help="Base directory containing sequences and pose txt files")
    parser.add_argument("--image-subdir", type=str, default="image_2")
    parser.add_argument("--output-root", type=Path, default=Path("/home/wxm/Loopgnn/data/HAUD1"))
    parser.add_argument("--cam", type=str, default="cam0")
    args, extras = parser.parse_known_args()

    # Allow space-separated sequences as well
    seqs = []
    for token in args.sequences.split():
        seqs.extend(parse_range(token))

    print(f"Base dir: {args.base_dir}")
    print(f"Output root: {args.output_root}")
    print(f"Sequences: {seqs}")

    for seq in seqs:
        pose_path = args.base_dir / f"{seq}.txt"
        img_dir = args.base_dir / seq / args.image_subdir
        if not pose_path.exists():
            print(f"[skip] {seq}: pose not found: {pose_path}")
            continue
        if not img_dir.exists():
            print(f"[skip] {seq}: image dir not found: {img_dir}")
            continue

        # Prefer per-sequence CSV if present (root or inside the sequence folder)
        csv = None
        cands = [
            args.base_dir / f"{seq}.csv",
            args.base_dir / f"{seq}_stamp.csv",
            args.base_dir / seq / f"{seq}.csv",
            args.base_dir / seq / f"{seq}_stamp.csv",
            args.base_dir / seq / "stamp.csv",
        ]
        for c in cands:
            if c.exists():
                csv = c
                break

        print(f"[proc] {seq}: csv={csv}")
        process_sequence(
            sequence=seq,
            base_dir=args.base_dir,
            image_subdir=args.image_subdir,
            output_root=args.output_root,
            cam=args.cam,
            csv_path=csv,
        )


if __name__ == "__main__":
    main()
