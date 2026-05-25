from __future__ import annotations

"""
Step-by-step VLAD pair pipeline visualizer.

What it shows
-------------
For two concatenated keyframe indices, this script visualizes:
1. the actual cached local keypoints/descriptors entering VLAD
2. VLAD cluster centers and hard assignment statistics
3. per-keypoint residual norms (descriptor - assigned center)
4. per-cluster residual sums before / after intra-normalization
5. flatten + global L2 normalization
6. final cosine score and per-dimension / per-cluster contributions

Example
-------
MPLCONFIGDIR=/tmp PYTHONPATH=./learning python -m loopgnn.scripts.visualize_vlad_pair_pipeline \
  +viz_pair.split=train \
  +viz_pair.idx_a=1712 \
  +viz_pair.idx_b=10981 \
  +viz_pair.index_base=1
"""

import glob
import json
import math
import os
from pathlib import Path
from typing import Any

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


DEFAULT_PIPELINE_CFG = {
    "split": "train",
    "seqs": None,
    "idx_a": 1712,
    "idx_b": 10981,
    "index_base": 1,
    "tile_size": [640, 360],
    "top_clusters": 20,
    "top_points": 200,          # number of strongest-residual local points drawn in dedicated view
    "top_dims": 120,
    "output_tag": None,
}


def _get_cfg(params: DictConfig, key: str, default: Any) -> Any:
    value = OmegaConf.select(params, key)
    return default if value is None else value


def _sequence_name(image_path: str) -> str:
    return Path(image_path).parent.name


def _frame_token(image_path: str) -> str:
    stem = Path(image_path).stem
    for suffix in ("_cam0", "_image_left_color"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def _collect_files(dataset_path: str, split: str, sequences: list[str], keyframe_stride: int, suffix: str) -> list[str]:
    base_folder = Path(dataset_path)
    split_folder = base_folder / split
    if split_folder.is_dir():
        base_folder = split_folder

    files = glob.glob(str(base_folder / "*" / f"*{suffix}"))
    seq_set = {str(seq) for seq in sequences}
    files = [f for f in files if _sequence_name(f) in seq_set]
    ordered: list[str] = []
    for seq in sequences:
        seq_files = [f for f in files if _sequence_name(f) == str(seq)]
        seq_files.sort()
        ordered.extend(seq_files)
    files = ordered

    if keyframe_stride > 1:
        kept: list[str] = []
        for seq in sequences:
            seq_str = str(seq)
            seq_files = [f for f in files if _sequence_name(f) == seq_str]
            kept.extend(seq_files[::keyframe_stride])
        files = kept
    return files


def _filter_by_selected_sequences[T](items: list[T], image_files_all: list[str], selected_sequences: list[str]) -> list[T]:
    seq_set = {str(seq) for seq in selected_sequences}
    keep_indices = [i for i, p in enumerate(image_files_all) if _sequence_name(p) in seq_set]
    return [items[i] for i in keep_indices]


def _safe_torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def _annotate_image(image: np.ndarray, lines: list[str]) -> np.ndarray:
    canvas = image.copy()
    y = 28
    for line in lines:
        cv2.putText(canvas, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 1, cv2.LINE_AA)
        y += 28
    return canvas


def _load_and_resize(image_path: str, size: tuple[int, int]) -> np.ndarray:
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Failed to read image: {image_path}")
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def _make_pair_overview(img_a: np.ndarray, img_b: np.ndarray, out_path: Path, title_lines: list[str]) -> None:
    h = max(img_a.shape[0], img_b.shape[0])
    w = img_a.shape[1] + img_b.shape[1]
    header_h = 120
    canvas = np.full((header_h + h, w, 3), 245, dtype=np.uint8)
    y = 28
    for line in title_lines:
        cv2.putText(canvas, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 20, 20), 2, cv2.LINE_AA)
        y += 30
    canvas[header_h : header_h + img_a.shape[0], : img_a.shape[1]] = img_a
    canvas[header_h : header_h + img_b.shape[0], img_a.shape[1] : img_a.shape[1] + img_b.shape[1]] = img_b
    cv2.imwrite(str(out_path), canvas)


def _draw_keypoints_with_scalar(
    image_bgr: np.ndarray,
    kpts_xy: np.ndarray,
    values: np.ndarray | None,
    out_path: Path,
    title_lines: list[str],
    max_points: int | None = None,
) -> None:
    canvas = image_bgr.copy()
    if values is None:
        order = np.arange(len(kpts_xy))
        values_norm = None
    else:
        order = np.argsort(values)[::-1]
        if max_points is not None:
            order = order[: min(max_points, len(order))]
        vals = values[order]
        denom = float(vals.max() - vals.min()) if len(vals) and float(vals.max() - vals.min()) > 1e-12 else 1.0
        values_norm = (vals - vals.min()) / denom if len(vals) else vals
    if values is None and max_points is not None:
        order = order[: min(max_points, len(order))]

    for draw_i, idx in enumerate(order):
        x, y = kpts_xy[idx]
        if np.isnan(x) or np.isnan(y):
            continue
        if values_norm is None:
            color = (0, 255, 0)
            radius = 2
        else:
            v = float(values_norm[draw_i])
            color = tuple(int(c) for c in matplotlib.cm.turbo(v)[:3][::-1] * np.array([255, 255, 255]))
            radius = 2 + int(round(3 * v))
        cv2.circle(canvas, (int(round(float(x))), int(round(float(y)))), radius, color, -1, cv2.LINE_AA)
    canvas = _annotate_image(canvas, title_lines)
    cv2.imwrite(str(out_path), canvas)


def _assignment_labels(descs_valid: torch.Tensor, centers: torch.Tensor, dist_mode: str) -> torch.Tensor:
    if dist_mode == "cosine":
        descs_n = F.normalize(descs_valid, dim=1)
        centers_n = F.normalize(centers, dim=1)
        sim = descs_n @ centers_n.t()
        return torch.argmax(sim, dim=1)
    if dist_mode == "euclidean":
        dist = torch.cdist(descs_valid, centers)
        return torch.argmin(dist, dim=1)
    raise ValueError(f"Unsupported dist_mode: {dist_mode}")


def _compute_vlad_from_locals(
    descs_valid: torch.Tensor,
    centers: torch.Tensor,
    labels: torch.Tensor,
    norm_descs: bool = True,
    intra_norm: bool = True,
) -> dict[str, torch.Tensor]:
    num_clusters, desc_dim = centers.shape
    descs_for_residual = F.normalize(descs_valid, dim=1) if norm_descs else descs_valid
    residuals_per_point = descs_for_residual - centers[labels]
    cluster_sums = torch.zeros((num_clusters, desc_dim), dtype=torch.float32)
    for k in labels.unique():
        mask = labels == k
        cluster_sums[int(k)] = residuals_per_point[mask].sum(dim=0)

    cluster_sums_intra = cluster_sums.clone()
    if intra_norm:
        nonzero = torch.linalg.norm(cluster_sums_intra, dim=1) > 0
        cluster_sums_intra[nonzero] = F.normalize(cluster_sums_intra[nonzero], dim=1)

    flat_pre_global = cluster_sums_intra.reshape(-1)
    flat_norm = F.normalize(flat_pre_global, dim=0)
    return {
        "residuals_per_point": residuals_per_point,
        "descs_for_residual": descs_for_residual,
        "cluster_sums": cluster_sums,
        "cluster_sums_intra": cluster_sums_intra,
        "flat_pre_global": flat_pre_global,
        "flat_norm": flat_norm,
    }


def _save_hist(values: np.ndarray, out_path: Path, title: str, xlabel: str, bins: int = 50) -> None:
    plt.figure(figsize=(8, 4.8))
    plt.hist(values, bins=bins, color="#1f77b4", alpha=0.92, edgecolor="black")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def _save_heatmap(mat: np.ndarray, out_path: Path, title: str, xlabel: str, ylabel: str) -> None:
    plt.figure(figsize=(12, 6))
    plt.imshow(mat, aspect="auto", cmap="viridis")
    plt.colorbar(fraction=0.025, pad=0.02)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def _save_bar(values: np.ndarray, out_path: Path, title: str, xlabel: str, ylabel: str, topn: int = 20) -> list[int]:
    order = np.argsort(np.abs(values))[::-1][: min(topn, len(values))]
    plt.figure(figsize=(12, 5))
    plt.bar(np.arange(len(order)), values[order])
    plt.axhline(0.0, linewidth=1)
    plt.xticks(np.arange(len(order)), [str(int(i)) for i in order], rotation=90, fontsize=8)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()
    return [int(i) for i in order.tolist()]


def _save_pca_residual_plot(
    descs_valid: torch.Tensor,
    centers: torch.Tensor,
    labels: torch.Tensor,
    residuals: torch.Tensor,
    out_path: Path,
    title: str,
    top_points: int,
) -> None:
    if descs_valid.shape[0] == 0:
        return
    idx_order = torch.argsort(torch.linalg.norm(residuals, dim=1), descending=True)
    idx_keep = idx_order[: min(top_points, len(idx_order))]
    desc_sel = descs_valid[idx_keep]
    center_sel = centers[labels[idx_keep]]

    X = torch.cat([desc_sel, center_sel], dim=0).cpu().numpy()
    Xc = X - X.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    basis = vt[:2].T
    proj = Xc @ basis
    n = desc_sel.shape[0]
    desc_2d = proj[:n]
    centers_2d = proj[n:]

    plt.figure(figsize=(8, 8))
    plt.scatter(centers_2d[:, 0], centers_2d[:, 1], c="red", s=26, label="assigned centers")
    plt.scatter(desc_2d[:, 0], desc_2d[:, 1], c="blue", s=18, alpha=0.85, label="local descriptors")
    for i in range(n):
        plt.arrow(
            centers_2d[i, 0],
            centers_2d[i, 1],
            desc_2d[i, 0] - centers_2d[i, 0],
            desc_2d[i, 1] - centers_2d[i, 1],
            alpha=0.35,
            width=0.001,
            length_includes_head=True,
            color="gray",
        )
    plt.legend()
    plt.title(title)
    plt.xlabel("PCA-1")
    plt.ylabel("PCA-2")
    plt.axis("equal")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def _pose_pair_info(abs_pose_files: list[str], idx_a: int, idx_b: int, dist_thresh_m: float, angle_thresh_deg: float) -> dict[str, Any]:
    pa = np.load(abs_pose_files[idx_a])
    pb = np.load(abs_pose_files[idx_b])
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


def _describe_frame(
    label: str,
    idx: int,
    image_path: str,
    kpts_fixed: torch.Tensor,
    desc_fixed: torch.Tensor,
    centers: torch.Tensor,
    dist_mode: str,
    top_clusters: int,
    top_points: int,
    out_dir: Path,
    tile_size: tuple[int, int],
) -> dict[str, Any]:
    valid_mask = ~torch.isnan(desc_fixed).any(dim=1)
    kpts_valid = kpts_fixed[valid_mask].to(torch.float32)
    desc_valid = desc_fixed[valid_mask].to(torch.float32)
    labels = _assignment_labels(desc_valid, centers, dist_mode)
    vlad_parts = _compute_vlad_from_locals(desc_valid, centers, labels, norm_descs=True, intra_norm=True)
    residuals = vlad_parts["residuals_per_point"]
    residual_norms = torch.linalg.norm(residuals, dim=1)
    cluster_counts = torch.bincount(labels, minlength=centers.shape[0]).to(torch.int64)
    cluster_raw_norms = torch.linalg.norm(vlad_parts["cluster_sums"], dim=1)
    cluster_intra_norms = torch.linalg.norm(vlad_parts["cluster_sums_intra"], dim=1)

    image = _load_and_resize(image_path, tile_size)
    _draw_keypoints_with_scalar(
        image,
        kpts_valid.cpu().numpy(),
        None,
        out_dir / f"{label}_valid_kpts.png",
        [
            f"{label}: all valid keypoints",
            f"idx1 {idx+1} seq {_sequence_name(image_path)} frame {_frame_token(image_path)}",
            f"valid points {desc_valid.shape[0]} desc dim {desc_valid.shape[1]}",
        ],
    )
    _draw_keypoints_with_scalar(
        image,
        kpts_valid.cpu().numpy(),
        residual_norms.cpu().numpy(),
        out_dir / f"{label}_residual_norm_kpts.png",
        [
            f"{label}: keypoints colored by ||descriptor-center||",
            "red/yellow = larger residual norm",
        ],
    )
    _draw_keypoints_with_scalar(
        image,
        kpts_valid.cpu().numpy(),
        residual_norms.cpu().numpy(),
        out_dir / f"{label}_top_residual_points.png",
        [
            f"{label}: top-{min(top_points, desc_valid.shape[0])} strongest residual points",
            "subset used in descriptor-center PCA residual plot",
        ],
        max_points=top_points,
    )

    _save_hist(residual_norms.cpu().numpy(), out_dir / f"{label}_residual_norm_hist.png", f"{label} residual norm histogram", "||descriptor-center||")
    _save_heatmap(desc_valid.cpu().numpy()[: min(256, desc_valid.shape[0])], out_dir / f"{label}_valid_desc_heatmap.png", f"{label} valid local descriptors (first rows)", "descriptor dimension", "local keypoint row")
    _save_heatmap(vlad_parts["cluster_sums"].cpu().numpy(), out_dir / f"{label}_cluster_residual_sums_raw_heatmap.png", f"{label} per-cluster residual sums before intra-norm", "descriptor dimension", "cluster")
    _save_heatmap(vlad_parts["cluster_sums_intra"].cpu().numpy(), out_dir / f"{label}_cluster_residual_sums_intra_heatmap.png", f"{label} per-cluster residual sums after intra-norm", "descriptor dimension", "cluster")

    top_count_clusters = _save_bar(cluster_counts.cpu().numpy().astype(np.float64), out_dir / f"{label}_top_cluster_counts.png", f"{label} top assigned clusters by count", "cluster index", "num assigned local descriptors", topn=top_clusters)
    top_raw_clusters = _save_bar(cluster_raw_norms.cpu().numpy(), out_dir / f"{label}_top_cluster_raw_norms.png", f"{label} top clusters by raw residual-sum norm", "cluster index", "||sum residuals||", topn=top_clusters)
    top_intra_clusters = _save_bar(cluster_intra_norms.cpu().numpy(), out_dir / f"{label}_top_cluster_intra_norms.png", f"{label} top clusters by intra-normalized block norm", "cluster index", "||intra-normalized block||", topn=top_clusters)

    _save_pca_residual_plot(desc_valid, centers, labels, residuals, out_dir / f"{label}_descriptor_center_pca.png", f"{label} descriptor-center residuals in PCA plane", top_points=top_points)

    np.savetxt(
        out_dir / f"{label}_cluster_summary.csv",
        np.stack(
            [
                np.arange(centers.shape[0]),
                cluster_counts.cpu().numpy(),
                cluster_raw_norms.cpu().numpy(),
                cluster_intra_norms.cpu().numpy(),
            ],
            axis=1,
        ),
        delimiter=",",
        header="cluster,count,raw_residual_sum_norm,intra_block_norm",
        comments="",
    )
    np.savetxt(
        out_dir / f"{label}_point_summary.csv",
        np.concatenate(
            [
                kpts_valid.cpu().numpy(),
                labels.unsqueeze(1).cpu().numpy(),
                residual_norms.unsqueeze(1).cpu().numpy(),
            ],
            axis=1,
        ),
        delimiter=",",
        header="x,y,assigned_cluster,residual_norm",
        comments="",
    )

    return {
        "num_valid_points": int(desc_valid.shape[0]),
        "desc_dim": int(desc_valid.shape[1]),
        "labels": labels,
        "kpts_valid": kpts_valid,
        "desc_valid": desc_valid,
        "residual_norms": residual_norms,
        "cluster_counts": cluster_counts,
        "cluster_raw_norms": cluster_raw_norms,
        "cluster_intra_norms": cluster_intra_norms,
        "vlad_parts": vlad_parts,
        "top_count_clusters": top_count_clusters,
        "top_raw_clusters": top_raw_clusters,
        "top_intra_clusters": top_intra_clusters,
    }


@hydra.main(version_base=None, config_path="../../config", config_name="config_HAUD.yaml")
def main(params: DictConfig) -> None:
    dataset_name = str(params.main.dataset)
    kp_method = str(params.main.kp_method)
    split = str(_get_cfg(params, "viz_pair.split", DEFAULT_PIPELINE_CFG["split"]))
    idx_a_in = int(_get_cfg(params, "viz_pair.idx_a", DEFAULT_PIPELINE_CFG["idx_a"]))
    idx_b_in = int(_get_cfg(params, "viz_pair.idx_b", DEFAULT_PIPELINE_CFG["idx_b"]))
    index_base = int(_get_cfg(params, "viz_pair.index_base", DEFAULT_PIPELINE_CFG["index_base"]))
    if index_base not in (0, 1):
        raise ValueError("viz_pair.index_base must be 0 or 1")
    idx_a = idx_a_in - index_base
    idx_b = idx_b_in - index_base

    tile_size_list = _get_cfg(params, "viz_pair.tile_size", DEFAULT_PIPELINE_CFG["tile_size"])
    tile_size = (int(tile_size_list[0]), int(tile_size_list[1]))
    top_clusters = int(_get_cfg(params, "viz_pair.top_clusters", DEFAULT_PIPELINE_CFG["top_clusters"]))
    top_points = int(_get_cfg(params, "viz_pair.top_points", DEFAULT_PIPELINE_CFG["top_points"]))
    top_dims = int(_get_cfg(params, "viz_pair.top_dims", DEFAULT_PIPELINE_CFG["top_dims"]))
    output_tag = _get_cfg(params, "viz_pair.output_tag", DEFAULT_PIPELINE_CFG["output_tag"])

    configured_split_sequences = [str(x) for x in params.data[dataset_name][split]]
    selected_sequences_cfg = _get_cfg(params, "viz_pair.seqs", DEFAULT_PIPELINE_CFG["seqs"])
    if selected_sequences_cfg is None:
        selected_sequences = configured_split_sequences
    else:
        selected_sequences = [str(x) for x in selected_sequences_cfg]

    invalid = [s for s in selected_sequences if s not in configured_split_sequences]
    if invalid:
        raise ValueError(f"Selected sequences {invalid} not in configured {dataset_name}/{split}: {configured_split_sequences}")

    dataset_path = str(params.paths.data[dataset_name])
    project_root = Path(str(params.paths.project))
    keyframe_stride = int(_get_cfg(params, "preprocessing.keyframe_stride", 1))
    desc_dim = int(params.preprocessing.kp[kp_method].desc_dim)
    num_clusters = int(params.preprocessing.kp[kp_method].vlad_clusters)
    dist_mode = str(params.preprocessing.kp[kp_method].vlad_dist_mode)
    dist_thresh_m = float(_get_cfg(params, "preprocessing.gt_loop.dist_thresh_m", 0.2))
    angle_thresh_deg = float(_get_cfg(params, "preprocessing.gt_loop.angle_thresh_deg", 18.0))

    image_files_all = _collect_files(dataset_path, split, configured_split_sequences, keyframe_stride, "_cam0.png")
    if not image_files_all:
        image_files_all = _collect_files(dataset_path, split, configured_split_sequences, keyframe_stride, "_image_left_color.png")
    abs_pose_files_all = _collect_files(dataset_path, split, configured_split_sequences, keyframe_stride, "_gt_abs_pose.npy")
    if len(image_files_all) != len(abs_pose_files_all):
        raise ValueError(f"Image count {len(image_files_all)} does not match abs pose count {len(abs_pose_files_all)}")

    global_desc_path = project_root / "data" / dataset_name / kp_method / f"{dataset_name}_{split}_global_descriptors.pt"
    centers_path = project_root / "data" / dataset_name / kp_method / "c_centers.pt"
    if not global_desc_path.exists():
        raise FileNotFoundError(f"Global descriptors not found: {global_desc_path}")
    if not centers_path.exists():
        raise FileNotFoundError(f"Cluster centers not found: {centers_path}")

    global_desc_all = _safe_torch_load(global_desc_path)
    if not torch.is_tensor(global_desc_all):
        global_desc_all = torch.as_tensor(global_desc_all)
    global_desc_all = global_desc_all.to(torch.float32).cpu()
    centers = _safe_torch_load(centers_path)
    if not torch.is_tensor(centers):
        centers = torch.as_tensor(centers)
    centers = centers.to(torch.float32).cpu()

    image_files = _filter_by_selected_sequences(image_files_all, image_files_all, selected_sequences)
    abs_pose_files = _filter_by_selected_sequences(abs_pose_files_all, image_files_all, selected_sequences)
    global_desc = global_desc_all[[i for i, p in enumerate(image_files_all) if _sequence_name(p) in set(selected_sequences)]]

    if global_desc.shape[0] != len(image_files):
        raise ValueError("Filtered global descriptor count does not match filtered image count")
    if not (0 <= idx_a < len(image_files) and 0 <= idx_b < len(image_files)):
        raise IndexError(f"idx_a/idx_b out of range. Valid 0-based range: 0..{len(image_files)-1}. Got {idx_a}, {idx_b}")
    if idx_a == idx_b:
        raise ValueError("idx_a and idx_b must be different")
    if centers.shape != (num_clusters, desc_dim):
        raise ValueError(f"Loaded centers shape {tuple(centers.shape)} does not match configured {(num_clusters, desc_dim)}")

    cache_root = project_root / "data" / dataset_name / kp_method / split

    def load_local_for_global_idx(global_idx0: int) -> tuple[torch.Tensor, torch.Tensor]:
        path = image_files[global_idx0]
        seq = _sequence_name(path)
        seq_files = [p for p in image_files if _sequence_name(p) == seq]
        local_idx0 = seq_files.index(path)
        kp_seq = _safe_torch_load(cache_root / f"{seq}_kp.pt").to(torch.float32)
        desc_seq = _safe_torch_load(cache_root / f"{seq}_descriptors.pt").to(torch.float32)
        return kp_seq[local_idx0], desc_seq[local_idx0]

    kpts_a, desc_a_fixed = load_local_for_global_idx(idx_a)
    kpts_b, desc_b_fixed = load_local_for_global_idx(idx_b)

    out_label = f"{dataset_name}_{split}_{kp_method}_pipeline_idx{idx_a_in}_idx{idx_b_in}_base{index_base}"
    if output_tag:
        out_label += f"_{str(output_tag).strip()}"
    out_dir = project_root / "viz" / "vlad_pair_pipeline" / out_label
    out_dir.mkdir(parents=True, exist_ok=True)

    _save_heatmap(centers.cpu().numpy(), out_dir / "cluster_centers_heatmap.png", "VLAD cluster centers", "descriptor dimension", "cluster")

    info_a = _describe_frame("A", idx_a, image_files[idx_a], kpts_a, desc_a_fixed, centers, dist_mode, top_clusters, top_points, out_dir, tile_size)
    info_b = _describe_frame("B", idx_b, image_files[idx_b], kpts_b, desc_b_fixed, centers, dist_mode, top_clusters, top_points, out_dir, tile_size)

    vec_a_rebuilt = info_a["vlad_parts"]["flat_norm"]
    vec_b_rebuilt = info_b["vlad_parts"]["flat_norm"]
    vec_a_saved = F.normalize(global_desc[idx_a], dim=0)
    vec_b_saved = F.normalize(global_desc[idx_b], dim=0)

    max_abs_diff_a = float(torch.max(torch.abs(vec_a_rebuilt - vec_a_saved)).item())
    max_abs_diff_b = float(torch.max(torch.abs(vec_b_rebuilt - vec_b_saved)).item())
    cosine = float(torch.dot(vec_a_rebuilt, vec_b_rebuilt).item())
    cosine_saved = float(torch.dot(vec_a_saved, vec_b_saved).item())
    contrib = (vec_a_rebuilt * vec_b_rebuilt).cpu().numpy()
    cluster_contrib = contrib.reshape(num_clusters, desc_dim).sum(axis=1)

    _save_heatmap(info_a["vlad_parts"]["cluster_sums"].cpu().numpy() - info_b["vlad_parts"]["cluster_sums"].cpu().numpy(), out_dir / "cluster_residual_sums_raw_diff_A_minus_B.png", "A-B raw per-cluster residual sums", "descriptor dimension", "cluster")
    _save_heatmap((vec_a_rebuilt * vec_b_rebuilt).reshape(num_clusters, desc_dim).cpu().numpy() if torch.is_tensor(vec_a_rebuilt * vec_b_rebuilt) else contrib.reshape(num_clusters, desc_dim), out_dir / "dimension_contribution_heatmap.png", "Per-dimension cosine contribution", "descriptor dimension", "cluster")
    _save_bar(cluster_contrib, out_dir / "cluster_contribution_bar.png", "Top cluster contributions to cosine(A,B)", "cluster index", "cluster contribution sum", topn=top_clusters)
    _save_bar(contrib, out_dir / "dimension_contribution_bar.png", "Top dimension contributions to cosine(A,B)", "flat VLAD dimension index", "a_norm[d] * b_norm[d]", topn=top_dims)
    np.savetxt(
        out_dir / "dimension_contributions_sorted.csv",
        np.stack(
            [
                np.argsort(np.abs(contrib))[::-1],
                vec_a_rebuilt.cpu().numpy()[np.argsort(np.abs(contrib))[::-1]],
                vec_b_rebuilt.cpu().numpy()[np.argsort(np.abs(contrib))[::-1]],
                contrib[np.argsort(np.abs(contrib))[::-1]],
                np.abs(contrib)[np.argsort(np.abs(contrib))[::-1]],
            ],
            axis=1,
        ),
        delimiter=",",
        header="dim_index,a_norm,b_norm,contribution,abs_contribution",
        comments="",
    )

    pair_pose = _pose_pair_info(abs_pose_files, idx_a, idx_b, dist_thresh_m, angle_thresh_deg)
    img_a = _annotate_image(
        _load_and_resize(image_files[idx_a], tile_size),
        [
            "A",
            f"idx input={idx_a_in} idx0={idx_a} idx1={idx_a+1}",
            f"seq {_sequence_name(image_files[idx_a])} frame {_frame_token(image_files[idx_a])}",
        ],
    )
    img_b = _annotate_image(
        _load_and_resize(image_files[idx_b], tile_size),
        [
            "B",
            f"idx input={idx_b_in} idx0={idx_b} idx1={idx_b+1}",
            f"seq {_sequence_name(image_files[idx_b])} frame {_frame_token(image_files[idx_b])}",
        ],
    )
    _make_pair_overview(
        img_a,
        img_b,
        out_dir / "pair_overview.jpg",
        [
            f"cosine rebuilt={cosine:.8f} saved={cosine_saved:.8f}",
            f"max |rebuilt-saved| A={max_abs_diff_a:.3e} B={max_abs_diff_b:.3e}",
            f"pose dist={pair_pose['translation_distance_m']:.4f}m angle={pair_pose['rotation_angle_deg']:.3f}deg GT={pair_pose['is_gt_loop_by_threshold']}",
        ],
    )

    formula_txt = f"""VLAD pair pipeline report
================================
Dataset: {dataset_name}
Split: {split}
KP method: {kp_method}
Selected sequences: {selected_sequences}

Input indices:
  idx_a_input = {idx_a_in}
  idx_b_input = {idx_b_in}
  index_base  = {index_base}
Converted 0-based:
  idx_a = {idx_a}
  idx_b = {idx_b}

Local descriptor stage:
  A valid local descriptors shape = {tuple(info_a['desc_valid'].shape)}
  B valid local descriptors shape = {tuple(info_b['desc_valid'].shape)}
  local descriptor dim = {desc_dim}

VLAD dictionary:
  num_clusters = {num_clusters}
  centers shape = {tuple(centers.shape)}
  assignment mode = hard
  distance mode used for assignment = {dist_mode}

Per-point residual:
  residual(i) = descriptor_i - center_assigned(i)
  residual norm is visualized on:
    A_residual_norm_kpts.png
    B_residual_norm_kpts.png
    A_residual_norm_hist.png
    B_residual_norm_hist.png

Per-cluster aggregation:
  raw cluster block v_k = sum_i residual(i) for descriptors assigned to cluster k
  intra-normalized block = v_k / ||v_k|| for nonzero clusters
  flattened VLAD shape = ({num_clusters * desc_dim},)
  final global vector = L2-normalize(flatten(cluster_blocks))

Consistency check with saved global descriptors:
  max_abs_diff_a = {max_abs_diff_a:.12e}
  max_abs_diff_b = {max_abs_diff_b:.12e}

Final score:
  cosine(A,B) rebuilt = dot(A_norm, B_norm) = {cosine:.12f}
  cosine(A,B) saved   = dot(saved_A_norm, saved_B_norm) = {cosine_saved:.12f}
  contribution sum    = sum_d A_norm[d] * B_norm[d] = {float(contrib.sum()):.12f}

Pose / GT:
  pose dist = {pair_pose['translation_distance_m']:.12f} m
  pose angle = {pair_pose['rotation_angle_deg']:.12f} deg
  GT threshold = dist < {dist_thresh_m} and angle < {angle_thresh_deg}
  GT = {pair_pose['is_gt_loop_by_threshold']}

Key files to open first:
  pair_overview.jpg
  A_valid_kpts.png / B_valid_kpts.png
  A_residual_norm_kpts.png / B_residual_norm_kpts.png
  A_descriptor_center_pca.png / B_descriptor_center_pca.png
  cluster_centers_heatmap.png
  A_cluster_residual_sums_raw_heatmap.png / B_cluster_residual_sums_raw_heatmap.png
  dimension_contribution_heatmap.png
  dimension_contribution_bar.png
"""
    (out_dir / "formula_report.txt").write_text(formula_txt, encoding="utf-8")

    meta = {
        "dataset": dataset_name,
        "split": split,
        "kp_method": kp_method,
        "selected_sequences": selected_sequences,
        "idx_a_input": idx_a_in,
        "idx_b_input": idx_b_in,
        "index_base": index_base,
        "idx_a_0based": idx_a,
        "idx_b_0based": idx_b,
        "frame_a": {
            "sequence": _sequence_name(image_files[idx_a]),
            "frame_token": _frame_token(image_files[idx_a]),
            "image_path": image_files[idx_a],
        },
        "frame_b": {
            "sequence": _sequence_name(image_files[idx_b]),
            "frame_token": _frame_token(image_files[idx_b]),
            "image_path": image_files[idx_b],
        },
        "local_stage": {
            "a_num_valid": int(info_a["desc_valid"].shape[0]),
            "b_num_valid": int(info_b["desc_valid"].shape[0]),
            "desc_dim": desc_dim,
        },
        "vlad_dictionary": {
            "num_clusters": num_clusters,
            "centers_shape": list(centers.shape),
            "assignment_mode": "hard",
            "distance_mode": dist_mode,
        },
        "consistency": {
            "max_abs_diff_a": max_abs_diff_a,
            "max_abs_diff_b": max_abs_diff_b,
            "cosine_rebuilt": cosine,
            "cosine_saved": cosine_saved,
        },
        "pose_gt_relation": pair_pose,
        "output_dir": str(out_dir),
    }
    with open(out_dir / "pipeline_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("================ VLAD pair pipeline done ================")
    print(f"Output dir: {out_dir}")
    print(f"A: input_idx={idx_a_in}, idx0={idx_a}, seq={_sequence_name(image_files[idx_a])}, frame={_frame_token(image_files[idx_a])}")
    print(f"B: input_idx={idx_b_in}, idx0={idx_b}, seq={_sequence_name(image_files[idx_b])}, frame={_frame_token(image_files[idx_b])}")
    print(f"A valid local shape: {tuple(info_a['desc_valid'].shape)}")
    print(f"B valid local shape: {tuple(info_b['desc_valid'].shape)}")
    print(f"rebuilt cosine(A,B) = {cosine:.8f}")
    print(f"saved   cosine(A,B) = {cosine_saved:.8f}")
    print(f"max |rebuilt-saved| A={max_abs_diff_a:.3e} B={max_abs_diff_b:.3e}")
    print("Open pair_overview.jpg, A_valid_kpts.png, A_descriptor_center_pca.png, and dimension_contribution_heatmap.png first.")


if __name__ == "__main__":
    main()
