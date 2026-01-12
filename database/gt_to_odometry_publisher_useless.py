import math
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as Rot


def load_gt_tum(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load ground-truth poses stored in TUM format (timestamp tx ty tz qx qy qz qw).
    """
    # GT files already have timestamps in the first column, no header line.
    data = np.loadtxt(path)
    ts = data[:, 0]
    trans = data[:, 1:4]
    quat = data[:, 4:8]
    return ts, trans, quat


def load_timestamps(sequence: str, base_dir: Path, camera_prefix: str):
    """
    Load (timestamp, image_name) pairs for the chosen camera (left/right).
    This keeps real timestamps from the csv, avoiding artificial step size 1.
    """
    ts_file = base_dir / "ImageTimeStamp" / f"{sequence}_stamp.csv"
    if not ts_file.exists():
        raise FileNotFoundError(f"Timestamp file not found: {ts_file}")

    pairs = []
    with ts_file.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ts_str, name = line.split(",")
            if not name.startswith(camera_prefix):
                continue
            pairs.append((float(ts_str), name))

    if not pairs:
        raise ValueError(f"No timestamps found for camera '{camera_prefix}' in {ts_file}")

    return sorted(pairs, key=lambda x: x[0])

def quat_to_rotation_matrix(qx, qy, qz, qw):
    # 使用 SciPy 将四元数转换为旋转矩阵
    quat = [qx, qy, qz, qw]
    rotation = Rot.from_quat(quat)  # 创建旋转对象
    return rotation.as_matrix()  # 返回旋转矩阵


def quat_slerp(q0, q1, alpha):
    dot = np.dot(q0, q1)
    if dot < 0.0:  # 避免长弧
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
    t0, t1 = ts_gt[i-1], ts_gt[i]
    alpha = (ts_query - t0) / (t1 - t0)
    trans = trans_gt[i-1] + alpha * (trans_gt[i] - trans_gt[i-1])
    quat = quat_slerp(quat_gt[i-1], quat_gt[i], alpha)
    return trans, quat

def process_sequence(
    sequence: str,
    base_dir: Path = Path("/home/wxm/Loopgnn/database/HAUD"),
    cam: str = "cam0",
    output_root: Path = Path("/home/wxm/Loopgnn/data/HAUD"),
):
    """
    Convert images + TUM ground truth into LoopGNN style keyframe files.

    Args:
        sequence: Sequence identifier, e.g. "1_1_0_0".
        base_dir: Root directory of the dataset.
        cam: Camera subfolder name (cam0 or cam1).
        output_root: Root directory for generated keyframes.
    """
    pose_path = base_dir / "gt_trajectory" / f"{sequence}_gt.txt"
    if not pose_path.exists():
        raise FileNotFoundError(f"Pose file not found: {pose_path}")

    # Map camera alias to actual filename prefix in HAUD (left/right).
    camera_prefix = {"cam0": "left", "cam1": "right"}.get(cam, cam)

    image_dir = base_dir / "RawDataFiles" / sequence
    if not image_dir.exists():
        raise FileNotFoundError(f"Image folder not found: {image_dir}")

    output_dir = output_root / sequence
    output_dir.mkdir(parents=True, exist_ok=True)
    

    ts_gt, trans_gt, quat_gt = load_gt_tum(pose_path)
    ts_name_pairs = load_timestamps(sequence, base_dir, camera_prefix)


    first_T = None
    for idx, (ts, stem) in enumerate(ts_name_pairs):
        img_path = image_dir / f"{stem}.jpg"
        if not img_path.exists():
            img_path = image_dir / f"{stem}.png"
        if not img_path.exists():
            raise FileNotFoundError(f"Image not found for timestamp {ts}: {stem}")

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

        print(f"Processing image {img_path.stem}")
        print(f"Timestamp: {ts}, Trans: {trans}, Quat: {quat}")
        print(f"Saving to {output_dir / f'{idx:06d}_gt_abs_pose.npy'}")
        



if __name__ == "__main__":
    process_sequence("sequence_09")
