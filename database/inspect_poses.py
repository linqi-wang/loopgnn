import argparse
from pathlib import Path
import numpy as np


def load_sequence(seq_dir: Path):
    idx = 0
    T_abs_list, T_rel_list = [], []
    while True:
        abs_p = seq_dir / f"{idx:06d}_gt_abs_pose.npy"
        rel_p = seq_dir / f"{idx:06d}_gt_pose.npy"
        if not abs_p.exists() or not rel_p.exists():
            break
        T_abs = np.load(abs_p)
        T_rel = np.load(rel_p)
        T_abs_list.append(T_abs)
        T_rel_list.append(T_rel)
        idx += 1
    return T_abs_list, T_rel_list


def rot_to_angle(R):
    # angle of rotation from rotation matrix
    cos_theta = (np.trace(R) - 1.0) / 2.0
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def check(seq_dir: Path, atol_rot_deg: float = 0.1, atol_trans: float = 1e-3):
    T_abs_list, T_rel_list = load_sequence(seq_dir)
    n = len(T_abs_list)
    if n == 0:
        print(f"No pose files found under {seq_dir}")
        return 1

    I4 = np.eye(4)
    # Orthonormality checks and determinants
    max_orth_err_abs = 0.0
    max_orth_err_rel = 0.0
    for i in range(n):
        Ra = T_abs_list[i][:3, :3]
        Rr = T_rel_list[i][:3, :3]
        ea = np.linalg.norm(Ra.T @ Ra - np.eye(3), ord='fro')
        er = np.linalg.norm(Rr.T @ Rr - np.eye(3), ord='fro')
        max_orth_err_abs = max(max_orth_err_abs, ea)
        max_orth_err_rel = max(max_orth_err_rel, er)

    # Consistency: T_rel ≈ inv(T_abs0) @ T_abs
    T0_inv = np.linalg.inv(T_abs_list[0])
    rot_errs_deg, trans_errs = [], []
    for i in range(n):
        T_rel_pred = T0_inv @ T_abs_list[i]
        R_pred = T_rel_pred[:3, :3]
        t_pred = T_rel_pred[:3, 3]
        R_gt = T_rel_list[i][:3, :3]
        t_gt = T_rel_list[i][:3, 3]

        R_err = R_pred.T @ R_gt
        rot_errs_deg.append(rot_to_angle(R_err))
        trans_errs.append(float(np.linalg.norm(t_pred - t_gt)))

    # Report
    print(f"Sequence dir: {seq_dir}")
    print(f"Frames: {n}")
    print(f"First rel ~ I4? ||T_rel0 - I||_F = {np.linalg.norm(T_rel_list[0] - I4):.3e}")
    print(f"Max orthonormality error (abs): {max_orth_err_abs:.3e}")
    print(f"Max orthonormality error (rel): {max_orth_err_rel:.3e}")
    print(f"Rotation error (deg): mean={np.mean(rot_errs_deg):.4f}, max={np.max(rot_errs_deg):.4f}")
    print(f"Translation error (m): mean={np.mean(trans_errs):.6f}, max={np.max(trans_errs):.6f}")

    ok = (np.max(rot_errs_deg) <= atol_rot_deg) and (np.max(trans_errs) <= atol_trans)
    print(f"CONSISTENT (T_rel == inv(T0)*T_abs) within tol? {ok}")
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser(description="Inspect absolute and relative poses for a sequence")
    ap.add_argument("seq_dir", type=Path, help="Directory containing *_gt_abs_pose.npy and *_gt_pose.npy")
    ap.add_argument("--rot-tol-deg", type=float, default=0.1, help="Max allowed rotation error in degrees")
    ap.add_argument("--trans-tol", type=float, default=1e-3, help="Max allowed translation error in meters")
    args = ap.parse_args()
    raise SystemExit(check(args.seq_dir, args.rot_tol_deg, args.trans_tol))


if __name__ == "__main__":
    main()

