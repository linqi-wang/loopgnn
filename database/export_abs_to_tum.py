import argparse
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
from scipy.spatial.transform import Rotation as R


def load_csv_pairs(csv_path: Path) -> List[Tuple[float, str]]:
    pairs: List[Tuple[float, str]] = []
    with csv_path.open("r") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if "," in line:
                ts_str, name = line.split(",", 1)
            else:
                parts = line.split()
                if len(parts) < 2:
                    raise ValueError(f"Malformed CSV line: '{line}'")
                ts_str, name = parts[0], parts[1]
            pairs.append((float(ts_str), name))
    return pairs


def find_csv(base_dir: Path, seq: str) -> Optional[Path]:
    cands = [
        base_dir / f"{seq}.csv",
        base_dir / f"{seq}_stamp.csv",
        base_dir / seq / f"{seq}.csv",
        base_dir / seq / f"{seq}_stamp.csv",
        base_dir / seq / "stamp.csv",
    ]
    for c in cands:
        if c.exists():
            return c
    return None


def export_sequence(output_root: Path, base_dir: Path, seq: str) -> Path:
    seq_dir = output_root / seq
    if not seq_dir.exists():
        raise FileNotFoundError(f"Sequence output not found: {seq_dir}")

    # Count available frames
    n = 0
    while (seq_dir / f"{n:06d}_gt_abs_pose.npy").exists():
        n += 1
    if n == 0:
        raise FileNotFoundError(f"No *_gt_abs_pose.npy under {seq_dir}")

    # Locate CSV
    csv_path = find_csv(base_dir, seq)
    csv_pairs = load_csv_pairs(csv_path) if csv_path is not None else None
    if csv_pairs is None:
        print(f"[warn] {seq}: No CSV found; using frame indices as timestamps")

    out_path = seq_dir / "abs_poses_tum_with_csv_ts.txt"
    with out_path.open("w") as out:
        if csv_pairs is not None:
            limit = min(n, len(csv_pairs))
            for i in range(limit):
                T = np.load(seq_dir / f"{i:06d}_gt_abs_pose.npy")
                t = T[:3, 3]
                q = R.from_matrix(T[:3, :3]).as_quat()  # x,y,z,w
                ts = csv_pairs[i][0]
                out.write(
                    f"{ts} {t[0]} {t[1]} {t[2]} {q[0]} {q[1]} {q[2]} {q[3]}\n"
                )
        else:
            for i in range(n):
                T = np.load(seq_dir / f"{i:06d}_gt_abs_pose.npy")
                t = T[:3, 3]
                q = R.from_matrix(T[:3, :3]).as_quat()  # x,y,z,w
                ts = float(i)
                out.write(
                    f"{ts} {t[0]} {t[1]} {t[2]} {q[0]} {q[1]} {q[2]} {q[3]}\n"
                )

    # Quick report
    if csv_pairs is not None:
        print(
            f"[ok] {seq}: wrote {min(n, len(csv_pairs))} lines with CSV timestamps from {csv_path.name} (poses={n}, csv={len(csv_pairs)})"
        )
    else:
        print(f"[ok] {seq}: wrote {n} lines with index timestamps (no CSV)")

    return out_path


def parse_range(spec: str):
    spec = spec.strip()
    if not spec:
        return []
    out = []
    for tok in spec.split():
        if "-" in tok:
            a, b = tok.split("-", 1)
            out.extend([str(x) for x in range(int(a), int(b) + 1)])
        else:
            out.append(tok)
    return out


def main():
    ap = argparse.ArgumentParser(description="Export absolute poses to TUM with CSV timestamps")
    ap.add_argument("sequences", type=str, nargs="?", default="21", help="e.g. '21' or '21-40'")
    ap.add_argument("--output-root", type=Path, default=Path("/home/wxm/Loopgnn/data/HAUD1"))
    ap.add_argument("--base-dir", type=Path, default=Path("/home/wxm/Loopgnn/database/1"))
    args = ap.parse_args()

    seqs = parse_range(args.sequences)
    for seq in seqs:
        path = export_sequence(args.output_root, args.base_dir, seq)
        print(f"Wrote: {path}")


if __name__ == "__main__":
    main()
