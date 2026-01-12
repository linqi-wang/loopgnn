import argparse
import math
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as Rot


def load_gt_tum(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load ground-truth poses stored in TUM-like format:
    timestamp tx ty tz qx qy qz qw
    """
    data = np.loadtxt(path)
    ts = data[:, 0]
    trans = data[:, 1:4]
    quat = data[:, 4:8]
    return ts, trans, quat


def try_with_extensions(root: Path, stem: str, extensions: List[str]) -> Optional[Path]:
    for ext in extensions:
        p = root / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def load_csv_pairs(csv_path: Path) -> List[Tuple[float, str]]:
    """
    Read CSV with lines like: timestamp,filename or timestamp filename
    Returns list of (timestamp, filename) in file order.
    """
    pairs: List[Tuple[float, str]] = []
    with csv_path.open("r") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            # support comma or whitespace
            if "," in line:
                ts_str, name = line.split(",", 1)
            else:
                parts = line.split()
                if len(parts) < 2:
                    raise ValueError(f"Malformed CSV line: '{line}'")
                ts_str, name = parts[0], parts[1]
            pairs.append((float(ts_str), name))
    return pairs


def quat_to_rotation_matrix(qx, qy, qz, qw):
    quat = [qx, qy, qz, qw]
    rotation = Rot.from_quat(quat)
    return rotation.as_matrix()


def quat_slerp(q0, q1, alpha):
    dot = np.dot(q0, q1)
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        return (q0 + alpha * (q1 - q0)) / np.linalg.norm(q0 + alpha * (q1 - q0))
    theta_0 = math.acos(dot)
    sin_theta_0 = math.sin(theta_0)
    theta = theta_0 * alpha
    sin_theta = math.sin(theta)
    s0 = math.cos(theta) - dot * sin_theta / sin_theta_0
    s1 = sin_theta / sin_theta_0
    return s0 * q0 + s1 * q1


def se3_from(trans, quat):
    qx, qy, qz, qw = quat
    R = quat_to_rotation_matrix(qx, qy, qz, qw)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = trans
    return T


def interpolate_pose(ts_query, ts_gt, trans_gt, quat_gt):
    i = np.searchsorted(ts_gt, ts_query)
    if i == 0:
        return trans_gt[0], quat_gt[0]
    if i == len(ts_gt):
        return trans_gt[-1], quat_gt[-1]
    t0, t1 = ts_gt[i - 1], ts_gt[i]
    if t1 == t0:
        return trans_gt[i - 1], quat_gt[i - 1]
    alpha = (ts_query - t0) / (t1 - t0)
    trans = trans_gt[i - 1] + alpha * (trans_gt[i] - trans_gt[i - 1])
    quat = quat_slerp(quat_gt[i - 1], quat_gt[i], alpha)
    return trans, quat


def process_sequence(
    sequence: str,
    base_dir: Path,
    image_subdir: str,
    output_root: Path,
    cam: str = "cam0",
    csv_path: Optional[Path] = None,
):
    """
    Convert dataset under base_dir into LoopGNN-style keyframe files.

    Expected layout for sequence 'XX' under base_dir:
      - poses: base_dir/XX.txt (TUM-like: ts tx ty tz qx qy qz qw)
      - images: base_dir/XX/<image_subdir>/*.{jpg,png}
      - optional CSV mapping: provided via csv_path or base_dir/XX.csv, with lines
        'timestamp,filename' or 'timestamp filename'.
    """
    pose_path = base_dir / f"{sequence}.txt"
    if not pose_path.exists():
        raise FileNotFoundError(f"Pose file not found: {pose_path}")

    img_dir = base_dir / sequence / image_subdir
    if not img_dir.exists():
        raise FileNotFoundError(f"Image folder not found: {img_dir}")

    # Determine CSV if provided or adjacent
    if csv_path is None:
        candidate_csvs = [base_dir / f"{sequence}.csv", base_dir / f"{sequence}_stamp.csv"]
        for c in candidate_csvs:
            if c.exists():
                csv_path = c
                break

    ts_gt, trans_gt, quat_gt = load_gt_tum(pose_path)
    output_dir = output_root / sequence
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build the list of (timestamp, image_path) pairs
    pairs: List[Tuple[float, Path]] = []

    if csv_path is not None and csv_path.exists():
        # Build a quick cache of available stems for robust matching
        available = {p.stem: p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".png", ".jpeg")}
        csv_pairs = load_csv_pairs(csv_path)
        for ts, name in csv_pairs:
            # name may have or not have extension
            raw_stem = Path(name).stem
            # 1) direct match
            p = available.get(raw_stem)
            # 2) try common extensions directly
            if p is None:
                p = try_with_extensions(img_dir, raw_stem, [".jpg", ".png", ".jpeg"])
            # 3) fallback: extract trailing digits (e.g., left00340 -> 00340)
            if p is None:
                import re
                m = re.search(r"(\d+)$", raw_stem)
                if m:
                    num = m.group(1)
                    # try exact numeric stem, and common zero-pads
                    for cand in {num, num.zfill(5), num.zfill(6)}:
                        p = available.get(cand) or try_with_extensions(img_dir, cand, [".jpg", ".png", ".jpeg"])
                        if p is not None:
                            break
            if p is None:
                raise FileNotFoundError(
                    f"Image from CSV not found: {img_dir}/{raw_stem} (tried numeric fallback)"
                )
            pairs.append((ts, p))
        # Keep CSV order (assumed chronological)
    else:
        # Fallback: enumerate images and pair with nearest gt timestamps.
        imgs = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".png", ".jpeg")])
        if len(imgs) == 0:
            raise FileNotFoundError(f"No images found under {img_dir}")
        # If image count equals gt count, align by index; otherwise, spread across ts.
        if len(imgs) == len(ts_gt):
            for i, p in enumerate(imgs):
                pairs.append((float(ts_gt[i]), p))
        else:
            # Uniformly map image indices into gt timestamp domain
            t_min, t_max = float(ts_gt[0]), float(ts_gt[-1])
            for i, p in enumerate(imgs):
                alpha = i / max(1, (len(imgs) - 1))
                ts = t_min + alpha * (t_max - t_min)
                pairs.append((ts, p))

    first_T = None
    for idx, (ts, img_path) in enumerate(pairs):
        img = Image.open(img_path)
        img_array = np.array(img)
        Image.fromarray(img_array).save(output_dir / f"{idx:06d}_{cam}.png")

        trans, quat = interpolate_pose(ts, ts_gt, trans_gt, quat_gt)
        T_abs = se3_from(trans, quat)
        if first_T is None:
            first_T = T_abs
        T_rel = np.linalg.inv(first_T) @ T_abs

        np.save(output_dir / f"{idx:06d}_gt_abs_pose.npy", T_abs)
        np.save(output_dir / f"{idx:06d}_gt_pose.npy", T_rel)

        print(f"Processed {img_path.name} -> {idx:06d}_{cam}.png @ ts={ts}")


def main():
    parser = argparse.ArgumentParser(description="Convert database/1 sequences to LoopGNN keyframes")
    parser.add_argument("sequence", type=str, help="Sequence id (e.g., '21')")
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path("/home/wxm/Loopgnn/database/1"),
        help="Base directory containing sequences and pose txt files",
    )
    parser.add_argument(
        "--image-subdir",
        type=str,
        default="image_2",
        help="Subfolder inside each sequence containing images",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Optional CSV file mapping timestamps to image names",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/home/wxm/Loopgnn/data/1"),
        help="Root directory for generated keyframes",
    )
    parser.add_argument(
        "--cam",
        type=str,
        default="cam0",
        help="Camera tag to embed in output filenames (cam0/cam1)",
    )
    args = parser.parse_args()

    process_sequence(
        sequence=args.sequence,
        base_dir=args.base_dir,
        image_subdir=args.image_subdir,
        output_root=args.output_root,
        cam=args.cam,
        csv_path=args.csv,
    )


if __name__ == "__main__":
    import csv  # local import to avoid global dependency order concerns

    main()
