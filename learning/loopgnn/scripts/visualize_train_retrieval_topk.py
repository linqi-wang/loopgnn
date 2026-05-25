import glob
import json
import math
import os
from pathlib import Path
from typing import Any

import cv2
import hydra
import numpy as np
import torch
import torch.nn.functional as F
from loopgnn.data.td2_keyframes import angle_between_rotations_quaternion
from omegaconf import DictConfig, OmegaConf


DEFAULT_VIZ_CFG = {
    "split": "train",
    "seqs": None,  # None -> use all sequences from config for this split
    "query_frames": [1, 200, 2000],  # 1-based local indices within the selected split/seq subset
    "query_stride": None,  # optional 1-based stride over the selected split/seq subset
    "tile_size": [320, 180],
    "overview_cols": 4,
    "topk_cap": None,
    "output_tag": None,  # optional suffix for output folder naming
    "overview_only": True,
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
    filtered_keyframes = [keyframes[i] for i in keep_indices]
    filtered_abs_pose_files = [abs_pose_files[i] for i in keep_indices]
    filtered_desc = global_desc[keep_indices]
    return filtered_keyframes, filtered_abs_pose_files, filtered_desc


def _selected_sequences_label(selected_sequences: list[str]) -> str:
    if len(selected_sequences) == 1:
        return f"seq_{selected_sequences[0]}"
    return "seqs_" + "-".join(str(x) for x in selected_sequences)


def _annotate_image(image: np.ndarray, lines: list[str]) -> np.ndarray:
    canvas = image.copy()
    y = 22
    for line in lines:
        cv2.putText(canvas, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
        y += 24
    return canvas


def _load_and_resize(image_path: str, size: tuple[int, int]) -> np.ndarray:
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Failed to read image: {image_path}")
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def _build_candidate_record(global_idx: int, score: float, image_path: str, rank: int, is_gt: bool = False) -> dict[str, Any]:
    return {
        "rank": rank,
        "global_index_0based": int(global_idx),
        "global_index_1based": int(global_idx + 1),
        "score": float(score),
        "sequence": _sequence_name(image_path),
        "frame_token": _frame_token(image_path),
        "image_path": image_path,
        "is_gt": bool(is_gt),
    }


def _build_candidate_tiles(candidates: list[dict[str, Any]], tile_size: tuple[int, int]) -> list[np.ndarray]:
    tiles: list[np.ndarray] = []
    for cand in candidates:
        tile = _load_and_resize(cand["image_path"], tile_size)
        tile = _annotate_image(
            tile,
            [
                f"rank {cand['rank']:03d}  score {cand['score']:.4f}",
                f"seq {cand['sequence']}  frame {cand['frame_token']}",
                f"idx {cand['global_index_1based']}",
                f"GT {'YES' if cand.get('is_gt', False) else 'NO'}",
            ],
        )
        tiles.append(tile)
    return tiles


def _make_overview(
    query_tile: np.ndarray,
    candidate_tiles: list[np.ndarray],
    title: str,
    out_path: Path,
    cols: int = DEFAULT_VIZ_CFG["overview_cols"],
) -> None:
    tiles = [query_tile] + candidate_tiles
    if not tiles:
        return

    tile_h, tile_w = tiles[0].shape[:2]
    header_h = 42
    rows = math.ceil(len(tiles) / cols)
    canvas = np.full((header_h + rows * tile_h, cols * tile_w, 3), 245, dtype=np.uint8)
    cv2.putText(canvas, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2, cv2.LINE_AA)

    for idx, tile in enumerate(tiles):
        row = idx // cols
        col = idx % cols
        y0 = header_h + row * tile_h
        x0 = col * tile_w
        canvas[y0 : y0 + tile_h, x0 : x0 + tile_w] = tile

    cv2.imwrite(str(out_path), canvas)


def _select_topk(scores: torch.Tensor, topk: int, query_idx: int, vicinal_window: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    work = scores.clone()
    work[query_idx] = -torch.inf
    if vicinal_window is not None and vicinal_window > 0:
        lo = max(0, query_idx - vicinal_window)
        hi = min(work.shape[0], query_idx + vicinal_window + 1)
        work[lo:hi] = -torch.inf

    finite_mask = torch.isfinite(work)
    candidate_indices = torch.nonzero(finite_mask, as_tuple=False).squeeze(1)
    if candidate_indices.numel() == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.float32)

    candidate_scores = work[candidate_indices]
    k_eff = min(topk, candidate_indices.numel())
    top_scores, order = torch.topk(candidate_scores, k=k_eff, largest=True, sorted=True)
    top_indices = candidate_indices[order]
    return top_indices.cpu().numpy(), top_scores.cpu().numpy()


def _compute_gt_mask(
    pose_matrix: np.ndarray,
    query_idx: int,
    dist_thresh_m: float,
    angle_thresh_deg: float,
    vicinal_window: int | None = None,
) -> np.ndarray:
    q_t = pose_matrix[query_idx, :3, 3]
    q_r = pose_matrix[query_idx, :3, :3]

    pos_dist = np.linalg.norm(pose_matrix[:, :3, 3] - q_t[None, :], axis=1)
    pos_ok = pos_dist < dist_thresh_m

    angle_ok = np.zeros(pose_matrix.shape[0], dtype=bool)
    angle_thresh_rad = np.deg2rad(angle_thresh_deg)
    for i in np.nonzero(pos_ok)[0]:
        if i == query_idx:
            continue
        angle = angle_between_rotations_quaternion(q_r, pose_matrix[i, :3, :3])
        angle_ok[i] = angle < angle_thresh_rad

    gt_mask = pos_ok & angle_ok
    gt_mask[query_idx] = False
    if vicinal_window is not None and vicinal_window > 0:
        lo = max(0, query_idx - vicinal_window)
        hi = min(gt_mask.shape[0], query_idx + vicinal_window + 1)
        gt_mask[lo:hi] = False
    return gt_mask


def _compute_retrieval_stats(selected_indices: np.ndarray, gt_mask: np.ndarray) -> dict[str, Any]:
    hit_mask = gt_mask[selected_indices] if selected_indices.size > 0 else np.zeros((0,), dtype=bool)
    hits = int(hit_mask.sum())
    gt_total = int(gt_mask.sum())
    retrieved = int(selected_indices.size)
    recall = float(hits / gt_total) if gt_total > 0 else None
    precision = float(hits / retrieved) if retrieved > 0 else None
    return {
        "num_gt_positives": gt_total,
        "num_retrieved": retrieved,
        "num_hits": hits,
        "recall_at_topk": recall,
        "precision_in_topk": precision,
        "hit_global_indices_1based": [int(x + 1) for x in selected_indices[hit_mask].tolist()],
    }


@hydra.main(version_base=None, config_path="../../config", config_name="config_HAUD.yaml")
def main(params: DictConfig) -> None:
    dataset_name = params.main.dataset
    kp_method = params.main.kp_method
    split = str(_get_cfg(params, "viz_retrieval.split", DEFAULT_VIZ_CFG["split"]))
    retrieval_ratio = float(params.preprocessing.retrieval_ratio)
    vicinal_window = int(_get_cfg(params, "preprocessing.vicinal_window", 15))
    keyframe_stride = int(_get_cfg(params, "preprocessing.keyframe_stride", 1))
    configured_split_sequences = [str(x) for x in params.data[dataset_name][split]]
    selected_sequences_cfg = _get_cfg(params, "viz_retrieval.seqs", DEFAULT_VIZ_CFG["seqs"])
    if selected_sequences_cfg is None:
        selected_sequences = configured_split_sequences
    else:
        selected_sequences = [str(x) for x in selected_sequences_cfg]
    invalid_sequences = [seq for seq in selected_sequences if seq not in configured_split_sequences]
    if invalid_sequences:
        raise ValueError(
            f"Sequences {invalid_sequences} are not part of {dataset_name}/{split}. "
            f"Available: {configured_split_sequences}"
        )
    query_frames_cfg = _get_cfg(params, "viz_retrieval.query_frames", DEFAULT_VIZ_CFG["query_frames"])
    query_stride_cfg = _get_cfg(params, "viz_retrieval.query_stride", DEFAULT_VIZ_CFG["query_stride"])
    tile_size_list = _get_cfg(params, "viz_retrieval.tile_size", DEFAULT_VIZ_CFG["tile_size"])
    tile_size = (int(tile_size_list[0]), int(tile_size_list[1]))
    overview_cols = int(_get_cfg(params, "viz_retrieval.overview_cols", DEFAULT_VIZ_CFG["overview_cols"]))
    topk_cap = _get_cfg(params, "viz_retrieval.topk_cap", DEFAULT_VIZ_CFG["topk_cap"])
    output_tag = _get_cfg(params, "viz_retrieval.output_tag", DEFAULT_VIZ_CFG["output_tag"])
    overview_only = bool(_get_cfg(params, "viz_retrieval.overview_only", DEFAULT_VIZ_CFG["overview_only"]))
    if topk_cap is not None:
        topk_cap = int(topk_cap)

    dataset_path = params.paths.data[dataset_name]
    project_root = Path(params.paths.project)
    dist_thresh_m = float(_get_cfg(params, "preprocessing.gt_loop.dist_thresh_m", 0.2))
    angle_thresh_deg = float(_get_cfg(params, "preprocessing.gt_loop.angle_thresh_deg", 18.0))

    keyframes_all = _collect_keyframe_images(
        dataset_path,
        split=split,
        sequences=configured_split_sequences,
        keyframe_stride=keyframe_stride,
    )
    abs_pose_files_all = _collect_abs_pose_files(
        dataset_path,
        split=split,
        sequences=configured_split_sequences,
        keyframe_stride=keyframe_stride,
    )
    num_keyframes_all = len(keyframes_all)
    if num_keyframes_all == 0:
        raise RuntimeError(
            f"No keyframe images found under {dataset_path} for split={split}, sequences={configured_split_sequences}"
        )
    if len(abs_pose_files_all) != num_keyframes_all:
        raise ValueError(
            f"Abs pose count ({len(abs_pose_files_all)}) does not match keyframe count ({num_keyframes_all})."
        )

    desc_path = project_root / "data" / dataset_name / kp_method / f"{dataset_name}_{split}_global_descriptors.pt"
    if not desc_path.exists():
        raise FileNotFoundError(
            f"Global descriptors not found: {desc_path}\n"
            "Run generate_vlad_td2.py first, or point config to the correct dataset/cache."
        )

    global_desc = torch.load(desc_path, weights_only=True)
    if not torch.is_tensor(global_desc):
        global_desc = torch.as_tensor(global_desc)
    global_desc = global_desc.to(torch.float32)
    if global_desc.shape[0] != num_keyframes_all:
        raise ValueError(
            f"Descriptor count ({global_desc.shape[0]}) does not match keyframe count ({num_keyframes_all})."
        )
    keyframes, abs_pose_files, global_desc = _filter_by_selected_sequences(
        keyframes_all,
        abs_pose_files_all,
        global_desc,
        selected_sequences,
    )
    num_keyframes = len(keyframes)
    if num_keyframes == 0:
        raise RuntimeError(f"No keyframes remain after filtering by selected sequences: {selected_sequences}")
    pose_matrix = np.stack([np.load(pose_file) for pose_file in abs_pose_files], axis=0).reshape(-1, 4, 4)

    if query_stride_cfg is not None:
        query_stride = int(query_stride_cfg)
        if query_stride <= 0:
            raise ValueError("viz_retrieval.query_stride must be a positive integer.")
        query_frames_1based = list(range(1, num_keyframes + 1, query_stride))
    else:
        query_frames_1based = [int(x) for x in query_frames_cfg]

    topk = max(1, int(retrieval_ratio * num_keyframes))
    if topk_cap is not None:
        topk = min(topk, topk_cap)

    desc_norm = F.normalize(global_desc, dim=1)
    out_label = _selected_sequences_label(selected_sequences)
    if output_tag is not None and str(output_tag).strip():
        out_label = f"{out_label}_{str(output_tag).strip()}"
    out_root = project_root / "viz" / "retrieval_topk" / dataset_name / split / kp_method / out_label
    out_root.mkdir(parents=True, exist_ok=True)

    run_summary = {
        "dataset": dataset_name,
        "split": split,
        "kp_method": kp_method,
        "selected_sequences": selected_sequences,
        "configured_split_sequences": configured_split_sequences,
        "num_keyframes": int(num_keyframes),
        "retrieval_ratio": retrieval_ratio,
        "topk": int(topk),
        "vicinal_window": vicinal_window,
        "gt_dist_thresh_m": dist_thresh_m,
        "gt_angle_thresh_deg": angle_thresh_deg,
        "query_frames_1based": query_frames_1based,
        "overview_only": overview_only,
    }
    with open(out_root / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2, ensure_ascii=False)

    print(f"Loaded {num_keyframes} keyframes from {dataset_name}/{split}, sequences={selected_sequences}.")
    print(f"Using top-k={topk}, vicinal_window={vicinal_window}, queries={query_frames_1based}")
    print(f"Outputs will be written to: {out_root}")

    for query_1based in query_frames_1based:
        query_idx = query_1based - 1
        if not (0 <= query_idx < num_keyframes):
            print(f"[skip] query frame {query_1based} is out of range 1..{num_keyframes}")
            continue

        query_path = keyframes[query_idx]["left_image"]
        query_seq = _sequence_name(query_path)
        query_frame = _frame_token(query_path)

        scores = desc_norm @ desc_norm[query_idx]
        raw_indices, raw_scores = _select_topk(scores, topk=topk, query_idx=query_idx, vicinal_window=None)
        masked_indices, masked_scores = _select_topk(scores, topk=topk, query_idx=query_idx, vicinal_window=vicinal_window)
        raw_gt_mask = _compute_gt_mask(
            pose_matrix,
            query_idx=query_idx,
            dist_thresh_m=dist_thresh_m,
            angle_thresh_deg=angle_thresh_deg,
            vicinal_window=None,
        )
        masked_gt_mask = _compute_gt_mask(
            pose_matrix,
            query_idx=query_idx,
            dist_thresh_m=dist_thresh_m,
            angle_thresh_deg=angle_thresh_deg,
            vicinal_window=vicinal_window,
        )
        raw_stats = _compute_retrieval_stats(raw_indices, raw_gt_mask)
        masked_stats = _compute_retrieval_stats(masked_indices, masked_gt_mask)

        query_tile = _load_and_resize(query_path, tile_size)
        query_tile = _annotate_image(
            query_tile,
            [
                "QUERY",
                f"seq {query_seq}  frame {query_frame}",
                f"idx {query_1based}",
                f"GT raw={raw_stats['num_gt_positives']}  GT masked={masked_stats['num_gt_positives']}",
            ],
        )

        raw_candidates = [
            _build_candidate_record(
                int(idx),
                float(score),
                keyframes[int(idx)]["left_image"],
                rank + 1,
                is_gt=bool(raw_gt_mask[int(idx)]),
            )
            for rank, (idx, score) in enumerate(zip(raw_indices.tolist(), raw_scores.tolist()))
        ]
        masked_candidates = [
            _build_candidate_record(
                int(idx),
                float(score),
                keyframes[int(idx)]["left_image"],
                rank + 1,
                is_gt=bool(masked_gt_mask[int(idx)]),
            )
            for rank, (idx, score) in enumerate(zip(masked_indices.tolist(), masked_scores.tolist()))
        ]

        raw_tiles = _build_candidate_tiles(raw_candidates, tile_size)
        masked_tiles = _build_candidate_tiles(masked_candidates, tile_size)

        _make_overview(
            query_tile,
            raw_tiles,
            title=(
                f"Query {query_1based} | raw top-k={len(raw_candidates)} | "
                f"hits={raw_stats['num_hits']}/{raw_stats['num_gt_positives']} | "
                f"precision={raw_stats['precision_in_topk'] if raw_stats['precision_in_topk'] is not None else 'NA'}"
            ),
            out_path=out_root / f"query_{query_1based:06d}_seq_{query_seq}_frame_{query_frame}_raw.jpg",
            cols=overview_cols,
        )
        _make_overview(
            query_tile,
            masked_tiles,
            title=(
                f"Query {query_1based} | masked top-k={len(masked_candidates)} | vicinal={vicinal_window} | "
                f"hits={masked_stats['num_hits']}/{masked_stats['num_gt_positives']} | "
                f"precision={masked_stats['precision_in_topk'] if masked_stats['precision_in_topk'] is not None else 'NA'}"
            ),
            out_path=out_root / f"query_{query_1based:06d}_seq_{query_seq}_frame_{query_frame}_masked.jpg",
            cols=overview_cols,
        )

        if not overview_only:
            query_dir = out_root / f"query_{query_1based:06d}_seq_{query_seq}_frame_{query_frame}"
            raw_dir = query_dir / "raw_topk"
            masked_dir = query_dir / "masked_topk"
            query_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(query_dir / "query.png"), query_tile)
            for cand, tile in zip(raw_candidates, raw_tiles):
                filename = (
                    f"rank_{cand['rank']:03d}_idx_{cand['global_index_1based']:06d}"
                    f"_seq_{cand['sequence']}_frame_{cand['frame_token']}.png"
                )
                raw_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(raw_dir / filename), tile)
            for cand, tile in zip(masked_candidates, masked_tiles):
                filename = (
                    f"rank_{cand['rank']:03d}_idx_{cand['global_index_1based']:06d}"
                    f"_seq_{cand['sequence']}_frame_{cand['frame_token']}.png"
                )
                masked_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(masked_dir / filename), tile)
            meta = {
                "query": {
                    "global_index_0based": query_idx,
                    "global_index_1based": query_1based,
                    "sequence": query_seq,
                    "frame_token": query_frame,
                    "image_path": query_path,
                },
                "gt_config": {
                    "dist_thresh_m": dist_thresh_m,
                    "angle_thresh_deg": angle_thresh_deg,
                    "vicinal_window": vicinal_window,
                },
                "raw_stats": raw_stats,
                "masked_stats": masked_stats,
                "raw_topk": raw_candidates,
                "masked_topk": masked_candidates,
            }
            with open(query_dir / "meta.json", "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2, ensure_ascii=False)

        print(
            f"[done] query={query_1based} seq={query_seq} frame={query_frame} "
            f"raw_hits={raw_stats['num_hits']}/{raw_stats['num_gt_positives']} "
            f"masked_hits={masked_stats['num_hits']}/{masked_stats['num_gt_positives']}"
        )


if __name__ == "__main__":
    main()
