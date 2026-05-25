from __future__ import annotations

"""
Pair-level VLAD cosine similarity debugger for LoopGNN/HAUD.

Purpose
-------
Given two concatenated keyframe indices in a split, this script visualizes how
cosine similarity is computed from the precomputed global VLAD descriptors.
It also reports ranking information, pose/GT relation, and saves image/plot/JSON
artifacts for diagnosing weak retrieval recall.

Example
-------
# Put this file under: learning/loopgnn/scripts/debug_cosine_pair_viz.py
# Run from project root, e.g. /home/wxm/Loopgnn2/learning
MPLCONFIGDIR=/tmp python -m loopgnn.scripts.debug_cosine_pair_viz \
  +viz_pair.split=train \
  +viz_pair.idx_a=1712 \
  +viz_pair.idx_b=10981 \
  +viz_pair.index_base=1 \
  +viz_pair.topn_dims=80 \
  +viz_pair.rank_topn=20

Notes
-----
- idx_a/idx_b refer to the concatenated index after collecting the configured
  split sequences and applying keyframe_stride.
- index_base=1 means the input index is human-readable 1-based. Use index_base=0
  if your indices are Python 0-based.
- This script does not recompute descriptors. It loads:
  <project>/data/<dataset>/<kp_method>/<dataset>_<split>_global_descriptors.pt
"""

import glob
import json
import math
import os
from pathlib import Path
from typing import Any

# Avoid Matplotlib cache permission errors on servers / docker / HPC.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import cv2
import hydra
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

from loopgnn.data.td2_keyframes import angle_between_rotations_quaternion


DEFAULT_PAIR_CFG = {
    "split": "train",
    "seqs": None,              # None -> use all config sequences for this split
    "idx_a": 1712,
    "idx_b": 10981,
    "index_base": 1,           # 1: input idx is 1-based; 0: input idx is 0-based
    "tile_size": [640, 360],
    "rank_topn": 20,           # save top-N retrieved images for each query
    "topn_dims": 80,           # number of descriptor dimensions shown in contribution bar plot
    "vicinal_window": 50,     # None -> fallback to preprocessing.vicinal_window; int -> debug-time neighbor mask
    "topk_cap": None,          # optional retrieval top-k cap for ranking context
    "output_tag": None,
    "save_full_csv": True,
    "plot_hist_bins": 100,
}


def _get_cfg(params: DictConfig, key: str, default: Any) -> Any:
    value = OmegaConf.select(params, key)
    return default if value is None else value


def _frame_token(image_path: str) -> str:
    stem = Path(image_path).stem
    for suffix in ("_cam0", "_image_left_color"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def _sequence_name(image_path: str) -> str:
    return Path(image_path).parent.name


def _collect_keyframe_images(dataset_path: str, split: str, sequences: list[str], keyframe_stride: int) -> list[dict[str, str]]:
    base_folder = Path(dataset_path)
    split_folder = base_folder / split
    if split_folder.is_dir():
        base_folder = split_folder

    image_files = glob.glob(str(base_folder / "*" / "*_cam0.png"))
    if not image_files:
        image_files = glob.glob(str(base_folder / "*" / "*_image_left_color.png"))

    seq_set = {str(seq) for seq in sequences}
    image_files = [f for f in image_files if _sequence_name(f) in seq_set]
    ordered: list[str] = []
    for seq in sequences:
        seq_files = [f for f in image_files if _sequence_name(f) == str(seq)]
        seq_files.sort()
        ordered.extend(seq_files)
    image_files = ordered

    if keyframe_stride > 1:
        kept: list[str] = []
        for seq in sequences:
            seq_str = str(seq)
            seq_files = [f for f in image_files if _sequence_name(f) == seq_str]
            kept.extend(seq_files[::keyframe_stride])
        image_files = kept

    return [{"left_image": image_path} for image_path in image_files]


def _collect_abs_pose_files(dataset_path: str, split: str, sequences: list[str], keyframe_stride: int) -> list[str]:
    base_folder = Path(dataset_path)
    split_folder = base_folder / split
    if split_folder.is_dir():
        base_folder = split_folder

    pose_files = glob.glob(str(base_folder / "*" / "*_gt_abs_pose.npy"))
    seq_set = {str(seq) for seq in sequences}
    pose_files = [f for f in pose_files if _sequence_name(f) in seq_set]
    ordered: list[str] = []
    for seq in sequences:
        seq_files = [f for f in pose_files if _sequence_name(f) == str(seq)]
        seq_files.sort()
        ordered.extend(seq_files)
    pose_files = ordered

    if keyframe_stride > 1:
        kept: list[str] = []
        for seq in sequences:
            seq_str = str(seq)
            seq_files = [f for f in pose_files if _sequence_name(f) == seq_str]
            kept.extend(seq_files[::keyframe_stride])
        pose_files = kept

    return pose_files


def _filter_by_selected_sequences(
    keyframes: list[dict[str, str]],
    abs_pose_files: list[str],
    global_desc: torch.Tensor,
    selected_sequences: list[str],
) -> tuple[list[dict[str, str]], list[str], torch.Tensor]:
    seq_set = {str(seq) for seq in selected_sequences}
    keep_indices = [i for i, item in enumerate(keyframes) if _sequence_name(item["left_image"]) in seq_set]
    return (
        [keyframes[i] for i in keep_indices],
        [abs_pose_files[i] for i in keep_indices],
        global_desc[keep_indices],
    )


def _load_and_resize(image_path: str, size: tuple[int, int]) -> np.ndarray:
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Failed to read image: {image_path}")
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def _annotate_image(image: np.ndarray, lines: list[str]) -> np.ndarray:
    canvas = image.copy()
    y = 26
    for line in lines:
        cv2.putText(canvas, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
        y += 26
    return canvas


def _safe_float(x: Any) -> float | None:
    try:
        return float(x)
    except Exception:
        return None


def _rank_of_target(scores: torch.Tensor, query_idx: int, target_idx: int, vicinal_window: int | None = None) -> dict[str, Any]:
    work = scores.clone()
    work[query_idx] = -torch.inf
    masked_out = False
    if vicinal_window is not None and vicinal_window > 0:
        lo = max(0, query_idx - vicinal_window)
        hi = min(work.shape[0], query_idx + vicinal_window + 1)
        if lo <= target_idx < hi:
            masked_out = True
        work[lo:hi] = -torch.inf

    target_score = scores[target_idx]
    if masked_out or not torch.isfinite(work[target_idx]):
        return {
            "rank": None,
            "target_score": float(target_score.detach().cpu().item()),
            "masked_out_by_vicinal_window": bool(masked_out),
            "num_valid_candidates": int(torch.isfinite(work).sum().item()),
        }
    rank = int((work > target_score).sum().item() + 1)
    return {
        "rank": rank,
        "target_score": float(target_score.detach().cpu().item()),
        "masked_out_by_vicinal_window": False,
        "num_valid_candidates": int(torch.isfinite(work).sum().item()),
    }


def _select_topn(scores: torch.Tensor, query_idx: int, n: int, vicinal_window: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    work = scores.clone()
    work[query_idx] = -torch.inf
    if vicinal_window is not None and vicinal_window > 0:
        lo = max(0, query_idx - vicinal_window)
        hi = min(work.shape[0], query_idx + vicinal_window + 1)
        work[lo:hi] = -torch.inf

    finite = torch.isfinite(work)
    cand = torch.nonzero(finite, as_tuple=False).squeeze(1)
    if cand.numel() == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.float32)
    k = min(n, cand.numel())
    top_scores, order = torch.topk(work[cand], k=k, largest=True, sorted=True)
    top_indices = cand[order]
    return top_indices.cpu().numpy(), top_scores.cpu().numpy()


def _make_pair_overview(
    img_a: np.ndarray,
    img_b: np.ndarray,
    out_path: Path,
    title_lines: list[str],
) -> None:
    h = max(img_a.shape[0], img_b.shape[0])
    w = img_a.shape[1] + img_b.shape[1]
    header_h = 108
    canvas = np.full((header_h + h, w, 3), 245, dtype=np.uint8)
    y = 28
    for line in title_lines:
        cv2.putText(canvas, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 20, 20), 2, cv2.LINE_AA)
        y += 30
    canvas[header_h : header_h + img_a.shape[0], 0 : img_a.shape[1]] = img_a
    canvas[header_h : header_h + img_b.shape[0], img_a.shape[1] : img_a.shape[1] + img_b.shape[1]] = img_b
    cv2.imwrite(str(out_path), canvas)


def _make_topn_overview(
    query_tile: np.ndarray,
    top_indices: np.ndarray,
    top_scores: np.ndarray,
    keyframes: list[dict[str, str]],
    target_idx: int,
    out_path: Path,
    tile_size: tuple[int, int],
    title: str,
    cols: int = 4,
) -> None:
    tiles = [query_tile]
    for rank, (idx, score) in enumerate(zip(top_indices.tolist(), top_scores.tolist()), start=1):
        p = keyframes[int(idx)]["left_image"]
        tag = "TARGET" if int(idx) == target_idx else ""
        tile = _load_and_resize(p, tile_size)
        tile = _annotate_image(
            tile,
            [
                f"rank {rank:03d} score {float(score):.4f} {tag}",
                f"idx1 {int(idx)+1} idx0 {int(idx)}",
                f"seq {_sequence_name(p)} frame {_frame_token(p)}",
            ],
        )
        tiles.append(tile)

    tile_h, tile_w = tiles[0].shape[:2]
    header_h = 48
    rows = math.ceil(len(tiles) / cols)
    canvas = np.full((header_h + rows * tile_h, cols * tile_w, 3), 245, dtype=np.uint8)
    cv2.putText(canvas, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (20, 20, 20), 2, cv2.LINE_AA)

    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        y0 = header_h + r * tile_h
        x0 = c * tile_w
        canvas[y0 : y0 + tile_h, x0 : x0 + tile_w] = tile
    cv2.imwrite(str(out_path), canvas)


def _save_score_hist(scores: torch.Tensor, target_idx: int, query_idx: int, out_path: Path, bins: int = 100) -> None:
    values = scores.detach().cpu().numpy().astype(np.float64)
    target_score = float(values[target_idx])
    values = np.delete(values, query_idx)
    plt.figure(figsize=(10, 5))
    plt.hist(values, bins=bins)
    plt.axvline(target_score, linestyle="--", linewidth=2, label=f"target score={target_score:.4f}")
    plt.xlabel("cosine similarity")
    plt.ylabel("count")
    plt.title("Similarity distribution for query")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def _save_top_contribution_plot(contrib: np.ndarray, out_path: Path, topn: int = 80) -> dict[str, Any]:
    topn = min(topn, contrib.shape[0])
    order_abs = np.argsort(np.abs(contrib))[::-1][:topn]
    vals = contrib[order_abs]
    xlabels = [str(int(i)) for i in order_abs]

    plt.figure(figsize=(max(12, topn * 0.16), 6))
    plt.bar(np.arange(topn), vals)
    plt.axhline(0.0, linewidth=1)
    plt.xticks(np.arange(topn), xlabels, rotation=90, fontsize=7)
    plt.xlabel("descriptor dimension index, sorted by |contribution|")
    plt.ylabel("contribution = a_norm[d] * b_norm[d]")
    plt.title(f"Top-{topn} absolute dimension contributions to cosine")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()

    return {
        "top_abs_indices": [int(i) for i in order_abs.tolist()],
        "top_abs_contributions": [float(x) for x in vals.tolist()],
    }


def _reshape_vlad(vec: np.ndarray, clusters: int, desc_dim: int) -> np.ndarray | None:
    if vec.ndim != 1:
        vec = vec.reshape(-1)
    if vec.shape[0] == clusters * desc_dim:
        return vec.reshape(clusters, desc_dim)
    return None


def _save_heatmaps(
    a_norm: np.ndarray,
    b_norm: np.ndarray,
    contrib: np.ndarray,
    clusters: int,
    desc_dim: int,
    out_dir: Path,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    A = _reshape_vlad(a_norm, clusters, desc_dim)
    B = _reshape_vlad(b_norm, clusters, desc_dim)
    C = _reshape_vlad(contrib, clusters, desc_dim)
    if A is None or B is None or C is None:
        out["reshaped"] = False
        out["reason"] = f"D={a_norm.shape[0]} is not equal to clusters*desc_dim={clusters}*{desc_dim}={clusters*desc_dim}"
        return out

    for name, mat, title in [
        ("descriptor_a_norm_heatmap.png", A, "Normalized VLAD descriptor A"),
        ("descriptor_b_norm_heatmap.png", B, "Normalized VLAD descriptor B"),
        ("dimension_contribution_heatmap.png", C, "Per-dimension cosine contribution A_norm * B_norm"),
    ]:
        plt.figure(figsize=(12, 7))
        plt.imshow(mat, aspect="auto")
        plt.colorbar(fraction=0.025, pad=0.02)
        plt.xlabel("descriptor dimension inside cluster")
        plt.ylabel("VLAD cluster")
        plt.title(title)
        plt.tight_layout()
        plt.savefig(out_dir / name, dpi=180)
        plt.close()

    cluster_contrib = C.sum(axis=1)
    order = np.argsort(np.abs(cluster_contrib))[::-1]
    top = order[: min(80, len(order))]
    plt.figure(figsize=(14, 6))
    plt.bar(np.arange(len(top)), cluster_contrib[top])
    plt.axhline(0.0, linewidth=1)
    plt.xticks(np.arange(len(top)), [str(int(i)) for i in top], rotation=90, fontsize=7)
    plt.xlabel("VLAD cluster index, sorted by |cluster contribution|")
    plt.ylabel("sum contribution over descriptor dimensions")
    plt.title("Top VLAD cluster contributions to cosine")
    plt.tight_layout()
    plt.savefig(out_dir / "cluster_contribution_bar.png", dpi=180)
    plt.close()

    np.savetxt(out_dir / "cluster_contributions.csv", np.stack([np.arange(len(cluster_contrib)), cluster_contrib], axis=1), delimiter=",", header="cluster,contribution", comments="")

    out["reshaped"] = True
    out["cluster_contrib_sum"] = float(cluster_contrib.sum())
    out["top_clusters_by_abs_contribution"] = [int(i) for i in top.tolist()]
    return out


def _save_contribution_csv(contrib: np.ndarray, a_norm: np.ndarray, b_norm: np.ndarray, out_path: Path, full: bool = True, topn: int = 500) -> None:
    order = np.argsort(np.abs(contrib))[::-1]
    if not full:
        order = order[: min(topn, len(order))]
    arr = np.stack([order, a_norm[order], b_norm[order], contrib[order], np.abs(contrib[order])], axis=1)
    np.savetxt(
        out_path,
        arr,
        delimiter=",",
        header="dim_index,a_norm,b_norm,contribution,abs_contribution",
        comments="",
    )


def _pose_pair_info(pose_matrix: np.ndarray, idx_a: int, idx_b: int, dist_thresh_m: float, angle_thresh_deg: float) -> dict[str, Any]:
    pa = pose_matrix[idx_a]
    pb = pose_matrix[idx_b]
    dist = float(np.linalg.norm(pa[:3, 3] - pb[:3, 3]))
    angle_rad = float(angle_between_rotations_quaternion(pa[:3, :3], pb[:3, :3]))
    angle_deg = float(np.rad2deg(angle_rad))
    return {
        "translation_distance_m": dist,
        "rotation_angle_deg": angle_deg,
        "is_gt_loop_by_threshold": bool(dist < dist_thresh_m and angle_deg < angle_thresh_deg),
        "gt_dist_thresh_m": float(dist_thresh_m),
        "gt_angle_thresh_deg": float(angle_thresh_deg),
    }


@hydra.main(version_base=None, config_path="../../config", config_name="config_HAUD.yaml")
def main(params: DictConfig) -> None:
    dataset_name = str(params.main.dataset)
    kp_method = str(params.main.kp_method)
    split = str(_get_cfg(params, "viz_pair.split", DEFAULT_PAIR_CFG["split"]))
    idx_a_in = int(_get_cfg(params, "viz_pair.idx_a", DEFAULT_PAIR_CFG["idx_a"]))
    idx_b_in = int(_get_cfg(params, "viz_pair.idx_b", DEFAULT_PAIR_CFG["idx_b"]))
    index_base = int(_get_cfg(params, "viz_pair.index_base", DEFAULT_PAIR_CFG["index_base"]))
    if index_base not in (0, 1):
        raise ValueError("viz_pair.index_base must be 0 or 1")
    idx_a = idx_a_in - index_base
    idx_b = idx_b_in - index_base

    tile_size_list = _get_cfg(params, "viz_pair.tile_size", DEFAULT_PAIR_CFG["tile_size"])
    tile_size = (int(tile_size_list[0]), int(tile_size_list[1]))
    rank_topn = int(_get_cfg(params, "viz_pair.rank_topn", DEFAULT_PAIR_CFG["rank_topn"]))
    topn_dims = int(_get_cfg(params, "viz_pair.topn_dims", DEFAULT_PAIR_CFG["topn_dims"]))
    topk_cap = _get_cfg(params, "viz_pair.topk_cap", DEFAULT_PAIR_CFG["topk_cap"])
    topk_cap = None if topk_cap is None else int(topk_cap)
    output_tag = _get_cfg(params, "viz_pair.output_tag", DEFAULT_PAIR_CFG["output_tag"])
    save_full_csv = bool(_get_cfg(params, "viz_pair.save_full_csv", DEFAULT_PAIR_CFG["save_full_csv"]))
    hist_bins = int(_get_cfg(params, "viz_pair.plot_hist_bins", DEFAULT_PAIR_CFG["plot_hist_bins"]))

    retrieval_ratio = float(params.preprocessing.retrieval_ratio)
    keyframe_stride = int(_get_cfg(params, "preprocessing.keyframe_stride", 1))
    # Debug-time neighbor mask. Command-line override example:
    #   +viz_pair.vicinal_window=50
    # If not provided, fall back to preprocessing.vicinal_window so the script
    # remains compatible with the training/inference config.
    viz_vicinal_window_cfg = _get_cfg(params, "viz_pair.vicinal_window", DEFAULT_PAIR_CFG["vicinal_window"])
    if viz_vicinal_window_cfg is None:
        vicinal_window_source = "preprocessing.vicinal_window"
        vicinal_window = int(_get_cfg(params, "preprocessing.vicinal_window", 0))
    else:
        vicinal_window_source = "viz_pair.vicinal_window"
        vicinal_window = int(viz_vicinal_window_cfg)
    if vicinal_window < 0:
        raise ValueError("vicinal_window must be >= 0; use 0 to disable neighbor masking")
    dist_thresh_m = float(_get_cfg(params, "preprocessing.gt_loop.dist_thresh_m", 0.2))
    angle_thresh_deg = float(_get_cfg(params, "preprocessing.gt_loop.angle_thresh_deg", 18.0))
    desc_dim = int(params.preprocessing.kp[kp_method].desc_dim)
    clusters = int(params.preprocessing.kp[kp_method].vlad_clusters)

    configured_split_sequences = [str(x) for x in params.data[dataset_name][split]]
    selected_sequences_cfg = _get_cfg(params, "viz_pair.seqs", DEFAULT_PAIR_CFG["seqs"])
    if selected_sequences_cfg is None:
        selected_sequences = configured_split_sequences
    else:
        selected_sequences = [str(x) for x in selected_sequences_cfg]
    invalid = [s for s in selected_sequences if s not in configured_split_sequences]
    if invalid:
        raise ValueError(f"Selected sequences {invalid} not in configured {dataset_name}/{split}: {configured_split_sequences}")

    dataset_path = str(params.paths.data[dataset_name])
    project_root = Path(str(params.paths.project))

    keyframes_all = _collect_keyframe_images(dataset_path, split, configured_split_sequences, keyframe_stride)
    abs_pose_files_all = _collect_abs_pose_files(dataset_path, split, configured_split_sequences, keyframe_stride)
    num_all = len(keyframes_all)
    if num_all == 0:
        raise RuntimeError(f"No keyframe images found for {dataset_name}/{split} at {dataset_path}")
    if len(abs_pose_files_all) != num_all:
        raise ValueError(f"Abs pose count {len(abs_pose_files_all)} does not match image count {num_all}")

    desc_path = project_root / "data" / dataset_name / kp_method / f"{dataset_name}_{split}_global_descriptors.pt"
    if not desc_path.exists():
        raise FileNotFoundError(f"Global descriptors not found: {desc_path}\nRun generate_vlad_td2.py first.")
    global_desc = torch.load(desc_path, weights_only=True)
    if not torch.is_tensor(global_desc):
        global_desc = torch.as_tensor(global_desc)
    global_desc = global_desc.to(torch.float32).cpu()
    if global_desc.shape[0] != num_all:
        raise ValueError(f"Descriptor count {global_desc.shape[0]} does not match keyframe count {num_all}")

    keyframes, abs_pose_files, global_desc = _filter_by_selected_sequences(
        keyframes_all, abs_pose_files_all, global_desc, selected_sequences
    )
    num = len(keyframes)
    if not (0 <= idx_a < num and 0 <= idx_b < num):
        raise IndexError(f"idx_a/idx_b out of range after index_base conversion. Valid 0-based range: 0..{num-1}. Got {idx_a}, {idx_b}")
    if idx_a == idx_b:
        raise ValueError("idx_a and idx_b must be different frames")

    pose_matrix = np.stack([np.load(p) for p in abs_pose_files], axis=0).reshape(-1, 4, 4)

    desc_norm = F.normalize(global_desc, dim=1)
    vec_a = global_desc[idx_a]
    vec_b = global_desc[idx_b]
    a_norm = desc_norm[idx_a]
    b_norm = desc_norm[idx_b]

    raw_dot = float(torch.dot(vec_a, vec_b).item())
    norm_a_raw = float(torch.linalg.norm(vec_a).item())
    norm_b_raw = float(torch.linalg.norm(vec_b).item())
    cos_from_raw_formula = raw_dot / (norm_a_raw * norm_b_raw + 1e-12)
    cosine = float(torch.dot(a_norm, b_norm).item())
    contrib_t = a_norm * b_norm
    contrib = contrib_t.numpy()
    contrib_sum = float(contrib.sum())

    scores_a = desc_norm @ a_norm
    scores_b = desc_norm @ b_norm
    rank_b_raw = _rank_of_target(scores_a, idx_a, idx_b, vicinal_window=None)
    rank_b_masked = _rank_of_target(scores_a, idx_a, idx_b, vicinal_window=vicinal_window)
    rank_a_raw = _rank_of_target(scores_b, idx_b, idx_a, vicinal_window=None)
    rank_a_masked = _rank_of_target(scores_b, idx_b, idx_a, vicinal_window=vicinal_window)

    topk = max(1, int(retrieval_ratio * num))
    if topk_cap is not None:
        topk = min(topk, topk_cap)

    path_a = keyframes[idx_a]["left_image"]
    path_b = keyframes[idx_b]["left_image"]
    seq_a, seq_b = _sequence_name(path_a), _sequence_name(path_b)
    frame_a, frame_b = _frame_token(path_a), _frame_token(path_b)
    pair_vicinal = bool(seq_a == seq_b and abs(idx_a - idx_b) <= vicinal_window) if vicinal_window > 0 else False
    pose_info = _pose_pair_info(pose_matrix, idx_a, idx_b, dist_thresh_m, angle_thresh_deg)

    out_label = f"{dataset_name}_{split}_{kp_method}_idx{idx_a_in}_idx{idx_b_in}_base{index_base}"
    if output_tag is not None and str(output_tag).strip():
        out_label += f"_{str(output_tag).strip()}"
    out_dir = project_root / "viz" / "cosine_pair_debug" / out_label
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save pair overview image.
    img_a = _annotate_image(
        _load_and_resize(path_a, tile_size),
        [
            "A",
            f"idx input={idx_a_in} idx0={idx_a} idx1={idx_a+1}",
            f"seq {seq_a} frame {frame_a}",
        ],
    )
    img_b = _annotate_image(
        _load_and_resize(path_b, tile_size),
        [
            "B",
            f"idx input={idx_b_in} idx0={idx_b} idx1={idx_b+1}",
            f"seq {seq_b} frame {frame_b}",
        ],
    )
    _make_pair_overview(
        img_a,
        img_b,
        out_dir / "pair_overview.jpg",
        [
            f"cosine(A,B)={cosine:.6f} | raw_dot={raw_dot:.6f} | ||A||={norm_a_raw:.6f} ||B||={norm_b_raw:.6f}",
            f"A->B rank raw={rank_b_raw['rank']} masked={rank_b_masked['rank']} | B->A rank raw={rank_a_raw['rank']} masked={rank_a_masked['rank']}",
            f"pose dist={pose_info['translation_distance_m']:.4f}m angle={pose_info['rotation_angle_deg']:.3f}deg GT={pose_info['is_gt_loop_by_threshold']} vicinal={pair_vicinal}",
        ],
    )

    # Save top retrieval overviews.
    top_a_raw_idx, top_a_raw_scores = _select_topn(scores_a, idx_a, rank_topn, vicinal_window=None)
    top_a_mask_idx, top_a_mask_scores = _select_topn(scores_a, idx_a, rank_topn, vicinal_window=vicinal_window)
    top_b_raw_idx, top_b_raw_scores = _select_topn(scores_b, idx_b, rank_topn, vicinal_window=None)
    top_b_mask_idx, top_b_mask_scores = _select_topn(scores_b, idx_b, rank_topn, vicinal_window=vicinal_window)
    _make_topn_overview(img_a, top_a_raw_idx, top_a_raw_scores, keyframes, idx_b, out_dir / "topn_A_raw.jpg", tile_size, f"A raw top-{rank_topn} | target B highlighted if retrieved")
    _make_topn_overview(img_a, top_a_mask_idx, top_a_mask_scores, keyframes, idx_b, out_dir / "topn_A_masked.jpg", tile_size, f"A masked top-{rank_topn} | vicinal={vicinal_window}")
    _make_topn_overview(img_b, top_b_raw_idx, top_b_raw_scores, keyframes, idx_a, out_dir / "topn_B_raw.jpg", tile_size, f"B raw top-{rank_topn} | target A highlighted if retrieved")
    _make_topn_overview(img_b, top_b_mask_idx, top_b_mask_scores, keyframes, idx_a, out_dir / "topn_B_masked.jpg", tile_size, f"B masked top-{rank_topn} | vicinal={vicinal_window}")

    # Save plots.
    _save_score_hist(scores_a, idx_b, idx_a, out_dir / "score_hist_query_A.png", bins=hist_bins)
    _save_score_hist(scores_b, idx_a, idx_b, out_dir / "score_hist_query_B.png", bins=hist_bins)
    top_contrib_info = _save_top_contribution_plot(contrib, out_dir / "top_dimension_contributions.png", topn=topn_dims)
    heatmap_info = _save_heatmaps(a_norm.numpy(), b_norm.numpy(), contrib, clusters, desc_dim, out_dir)
    _save_contribution_csv(contrib, a_norm.numpy(), b_norm.numpy(), out_dir / "dimension_contributions_sorted.csv", full=save_full_csv, topn=1000)

    # Save formula text.
    formula_txt = f"""Cosine similarity debug report
================================
Dataset: {dataset_name}
Split: {split}
KP method: {kp_method}
Selected sequences: {selected_sequences}
Number of keyframes after filtering: {num}
Descriptor shape: {tuple(global_desc.shape)}
Descriptor dim D: {global_desc.shape[1]}
Configured VLAD clusters: {clusters}
Configured local descriptor dim: {desc_dim}
Expected VLAD dim clusters*desc_dim: {clusters * desc_dim}

Input indices:
  idx_a_input = {idx_a_in}
  idx_b_input = {idx_b_in}
  index_base  = {index_base}
Converted Python 0-based indices:
  idx_a = {idx_a}
  idx_b = {idx_b}

Formula used by retrieval:
  desc_norm = F.normalize(global_desc, dim=1)
  cosine(A,B) = desc_norm[idx_a] dot desc_norm[idx_b]

Raw formula check:
  raw_dot = A dot B = {raw_dot:.12f}
  ||A||   = {norm_a_raw:.12f}
  ||B||   = {norm_b_raw:.12f}
  raw_dot / (||A|| * ||B||) = {cos_from_raw_formula:.12f}

Normalized-dot result:
  cosine = {cosine:.12f}
  sum_d(A_norm[d] * B_norm[d]) = {contrib_sum:.12f}
  absolute numerical difference = {abs(cosine - contrib_sum):.12e}

Ranking context:
  retrieval_ratio = {retrieval_ratio}
  topk = {topk}
  vicinal_window = {vicinal_window}  (source: {vicinal_window_source})
  A -> B raw rank    = {rank_b_raw['rank']}
  A -> B masked rank = {rank_b_masked['rank']}  masked_out={rank_b_masked['masked_out_by_vicinal_window']}
  B -> A raw rank    = {rank_a_raw['rank']}
  B -> A masked rank = {rank_a_masked['rank']}  masked_out={rank_a_masked['masked_out_by_vicinal_window']}

Pose / GT relation:
  sequence A = {seq_a}, frame A = {frame_a}, path A = {path_a}
  sequence B = {seq_b}, frame B = {frame_b}, path B = {path_b}
  translation distance = {pose_info['translation_distance_m']:.12f} m
  rotation angle       = {pose_info['rotation_angle_deg']:.12f} deg
  GT threshold         = dist < {dist_thresh_m} m and angle < {angle_thresh_deg} deg
  is_gt_loop_by_threshold = {pose_info['is_gt_loop_by_threshold']}
  same-sequence vicinal by idx window = {pair_vicinal}

Generated files:
  pair_overview.jpg
  score_hist_query_A.png / score_hist_query_B.png
  top_dimension_contributions.png
  descriptor_a_norm_heatmap.png / descriptor_b_norm_heatmap.png / dimension_contribution_heatmap.png / cluster_contribution_bar.png (if VLAD reshape succeeds)
  topn_A_raw.jpg / topn_A_masked.jpg / topn_B_raw.jpg / topn_B_masked.jpg
  dimension_contributions_sorted.csv
  pair_debug_meta.json
"""
    (out_dir / "formula_report.txt").write_text(formula_txt, encoding="utf-8")

    meta = {
        "dataset": dataset_name,
        "split": split,
        "kp_method": kp_method,
        "selected_sequences": selected_sequences,
        "num_keyframes": int(num),
        "keyframe_stride": int(keyframe_stride),
        "retrieval_ratio": float(retrieval_ratio),
        "topk": int(topk),
        "vicinal_window": int(vicinal_window),
        "vicinal_window_source": vicinal_window_source,
        "input": {
            "idx_a": int(idx_a_in),
            "idx_b": int(idx_b_in),
            "index_base": int(index_base),
            "idx_a_0based": int(idx_a),
            "idx_b_0based": int(idx_b),
        },
        "frame_a": {"sequence": seq_a, "frame_token": frame_a, "image_path": path_a},
        "frame_b": {"sequence": seq_b, "frame_token": frame_b, "image_path": path_b},
        "cosine_calculation": {
            "raw_dot": raw_dot,
            "norm_a_raw": norm_a_raw,
            "norm_b_raw": norm_b_raw,
            "cos_from_raw_formula": float(cos_from_raw_formula),
            "cosine_after_F_normalize": cosine,
            "contribution_sum": contrib_sum,
            "abs_diff_cosine_vs_contribution_sum": abs(cosine - contrib_sum),
            "descriptor_dim": int(global_desc.shape[1]),
        },
        "ranking": {
            "a_to_b_raw": rank_b_raw,
            "a_to_b_masked": rank_b_masked,
            "b_to_a_raw": rank_a_raw,
            "b_to_a_masked": rank_a_masked,
        },
        "pose_gt_relation": pose_info,
        "same_sequence_vicinal_by_idx_window": pair_vicinal,
        "top_contribution_info": top_contrib_info,
        "heatmap_info": heatmap_info,
        "output_dir": str(out_dir),
    }
    with open(out_dir / "pair_debug_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("================ Pair cosine debug done ================")
    print(f"Output dir: {out_dir}")
    print(f"vicinal_window={vicinal_window} (source: {vicinal_window_source})")
    print(f"A: input_idx={idx_a_in}, idx0={idx_a}, seq={seq_a}, frame={frame_a}")
    print(f"B: input_idx={idx_b_in}, idx0={idx_b}, seq={seq_b}, frame={frame_b}")
    print(f"cosine(A,B) = {cosine:.8f}")
    print(f"raw_dot/(||A||||B||) = {cos_from_raw_formula:.8f}")
    print(f"A->B rank raw={rank_b_raw['rank']}, masked={rank_b_masked['rank']}, masked_out={rank_b_masked['masked_out_by_vicinal_window']}")
    print(f"B->A rank raw={rank_a_raw['rank']}, masked={rank_a_masked['rank']}, masked_out={rank_a_masked['masked_out_by_vicinal_window']}")
    print(f"pose dist={pose_info['translation_distance_m']:.4f}m, angle={pose_info['rotation_angle_deg']:.3f}deg, GT={pose_info['is_gt_loop_by_threshold']}")
    print("Open pair_overview.jpg, top_dimension_contributions.png, and pair_debug_meta.json first.")


if __name__ == "__main__":
    main()
