from __future__ import annotations

"""
Single-frame pre-VLAD input visualizer for LoopGNN.

Purpose
-------
Inspect what a single frame actually contributes to VLAD aggregation:
- the fixed-shape cached keypoints/descriptors (e.g. 1024 x 64 for LiftFeat)
- the valid rows that remain after NaN filtering
- the spatial distribution of those valid keypoints on the image
- optional LiftFeat raw detection statistics/scores before project-side padding

Default use case
----------------
Visualize one HAUD1 frame exactly as it enters the current VLAD pipeline.

Example
-------
MPLCONFIGDIR=/tmp PYTHONPATH=./learning python -m loopgnn.scripts.visualize_pre_vlad_inputs \
  +viz_pre_vlad.split=train \
  +viz_pre_vlad.seq=22 \
  +viz_pre_vlad.frame=471
"""

import glob
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
LIFTFEAT_THIRD_PARTY = PROJECT_ROOT / "imm" / "matching" / "third_party" / "LiftFeat"
if str(LIFTFEAT_THIRD_PARTY) not in sys.path:
    sys.path.insert(0, str(LIFTFEAT_THIRD_PARTY))

import cv2
import hydra
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from loopgnn.utils.keypoints import get_extractor


DEFAULT_VIZ_PRE_VLAD_CFG = {
    "split": "train",
    "seq": None,                # None -> infer from global_idx or use first sequence in split
    "frame": 1,                 # 1-based local frame index within sequence after keyframe_stride
    "global_idx": None,         # optional 1-based concatenated index after keyframe_stride
    "index_base": 1,            # interpretation for global_idx if provided
    "use_cache": True,          # prefer exact saved *_descriptors.pt / *_kp.pt
    "save_valid_descriptors": True,
    "recompute_liftfeat_raw": True,  # only for liftfeat: inspect raw model.extract() outputs too
    "point_radius": 3,
    "point_thickness": -1,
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


def _collect_image_files(dataset_path: str, split: str, sequences: list[str], keyframe_stride: int) -> list[str]:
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

    return image_files


def _resolve_target(
    image_files: list[str],
    split_sequences: list[str],
    seq: str | None,
    frame_1based: int,
    global_idx: int | None,
    index_base: int,
) -> dict[str, Any]:
    if not image_files:
        raise ValueError("No image files found for the requested split/sequences.")

    if global_idx is not None:
        idx0 = int(global_idx) - 1 if int(index_base) == 1 else int(global_idx)
        if idx0 < 0 or idx0 >= len(image_files):
            raise IndexError(f"global_idx={global_idx} resolves to idx0={idx0}, out of range 0..{len(image_files)-1}")
        image_path = image_files[idx0]
        seq_name = _sequence_name(image_path)
        seq_files = [f for f in image_files if _sequence_name(f) == seq_name]
        local_idx0 = seq_files.index(image_path)
        return {
            "global_idx0": idx0,
            "global_idx1": idx0 + 1,
            "seq": seq_name,
            "local_idx0": local_idx0,
            "local_idx1": local_idx0 + 1,
            "image_path": image_path,
        }

    seq_name = str(seq) if seq is not None else str(split_sequences[0])
    seq_files = [f for f in image_files if _sequence_name(f) == seq_name]
    if not seq_files:
        raise ValueError(f"No images found for seq={seq_name}.")

    local_idx0 = int(frame_1based) - 1
    if local_idx0 < 0 or local_idx0 >= len(seq_files):
        raise IndexError(f"frame={frame_1based} resolves to local_idx0={local_idx0}, out of range 0..{len(seq_files)-1} for seq={seq_name}")

    image_path = seq_files[local_idx0]
    global_idx0 = image_files.index(image_path)
    return {
        "global_idx0": global_idx0,
        "global_idx1": global_idx0 + 1,
        "seq": seq_name,
        "local_idx0": local_idx0,
        "local_idx1": local_idx0 + 1,
        "image_path": image_path,
    }


def _load_cached_frame_tensors(cache_root: Path, seq: str, local_idx0: int) -> tuple[torch.Tensor, torch.Tensor]:
    desc_path = cache_root / f"{seq}_descriptors.pt"
    kp_path = cache_root / f"{seq}_kp.pt"
    if not desc_path.is_file() or not kp_path.is_file():
        raise FileNotFoundError(f"Cache not found: {desc_path} / {kp_path}")
    desc_all = torch.load(desc_path, weights_only=True)
    kp_all = torch.load(kp_path, weights_only=True)
    return kp_all[local_idx0].to(torch.float32), desc_all[local_idx0].to(torch.float32)


def _pad_or_trim(kpts: torch.Tensor, descs: torch.Tensor, num_kp: int) -> tuple[torch.Tensor, torch.Tensor]:
    if descs.shape[0] < num_kp:
        pad_n = num_kp - descs.shape[0]
        kpts = torch.cat([kpts, torch.full((pad_n, 2), float("nan"))], dim=0)
        descs = torch.cat([descs, torch.full((pad_n, descs.shape[1]), float("nan"))], dim=0)
    elif descs.shape[0] > num_kp:
        kpts = kpts[:num_kp]
        descs = descs[:num_kp]
    return kpts, descs


def _valid_mask_from_kpts(kpts: torch.Tensor) -> torch.Tensor:
    return ~torch.isnan(kpts).any(dim=1)


def _draw_keypoints(image_bgr: np.ndarray, kpts_xy: np.ndarray, color: tuple[int, int, int], radius: int, thickness: int) -> np.ndarray:
    canvas = image_bgr.copy()
    for x, y in kpts_xy:
        if np.isnan(x) or np.isnan(y):
            continue
        cv2.circle(canvas, (int(round(float(x))), int(round(float(y)))), radius, color, thickness, cv2.LINE_AA)
    return canvas


def _annotate(image_bgr: np.ndarray, lines: list[str]) -> np.ndarray:
    canvas = image_bgr.copy()
    y = 28
    for line in lines:
        cv2.putText(canvas, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 1, cv2.LINE_AA)
        y += 28
    return canvas


def _save_hist(values: np.ndarray, title: str, xlabel: str, out_path: Path, bins: int = 40) -> None:
    plt.figure(figsize=(7.2, 4.6))
    plt.hist(values, bins=bins, color="#2a7fff", alpha=0.9, edgecolor="black")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def _save_descriptor_heatmap(desc_valid: torch.Tensor, out_path: Path) -> None:
    if desc_valid.numel() == 0:
        return
    max_rows = min(128, desc_valid.shape[0])
    vis = desc_valid[:max_rows].cpu().numpy()
    plt.figure(figsize=(10, 5))
    plt.imshow(vis, aspect="auto", cmap="viridis")
    plt.colorbar()
    plt.title(f"First {max_rows} valid descriptors")
    plt.xlabel("descriptor dimension")
    plt.ylabel("keypoint row")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def _liftfeat_raw_info(extractor: Any, image_path: str, img_size: int, num_kp: int) -> dict[str, Any]:
    img_bgr = extractor.load_image(image_path, resize=img_size)
    data = extractor.model.extract(img_bgr)
    kpts = data["keypoints"].detach().cpu().to(torch.float32)
    descs = data["descriptors"].detach().cpu().to(torch.float32)
    scores = data["scores"].detach().cpu().to(torch.float32)

    H = img_bgr.shape[0]
    N = descs.shape[0]
    if N > 0 and scores.numel() == N:
        order = torch.argsort(scores, descending=True)
    else:
        order = torch.arange(N)

    kpts_ord = kpts[order]
    descs_ord = descs[order]
    scores_ord = scores[order]
    top_mask = kpts_ord[:, 1] < (H / 2)
    bot_mask = ~top_mask
    top_idx = torch.nonzero(top_mask, as_tuple=False).squeeze(1)
    bot_idx = torch.nonzero(bot_mask, as_tuple=False).squeeze(1)

    quota_top = num_kp // 2
    sel_top = top_idx[:quota_top]
    sel_bot = bot_idx[: (num_kp - sel_top.numel())]
    sel = torch.cat([sel_top, sel_bot], dim=0)

    if sel.numel() < min(num_kp, N):
        remaining_pool = torch.arange(N)
        mask_remaining = torch.ones(N, dtype=torch.bool)
        mask_remaining[sel] = False
        remaining = remaining_pool[mask_remaining]
        fill = remaining[: (num_kp - sel.numel())]
        sel = torch.cat([sel, fill], dim=0)

    sel = sel[: min(num_kp, N)]
    kpts_sel = kpts_ord[sel]
    descs_sel = descs_ord[sel]
    scores_sel = scores_ord[sel]

    return {
        "image_bgr": img_bgr,
        "raw_num_detected": int(N),
        "raw_keypoints": kpts.cpu().numpy(),
        "raw_scores": scores.cpu().numpy(),
        "selected_num_before_padding": int(kpts_sel.shape[0]),
        "selected_keypoints": kpts_sel.cpu().numpy(),
        "selected_scores": scores_sel.cpu().numpy(),
        "selected_descriptors": descs_sel,
    }


@hydra.main(version_base=None, config_path="../../config", config_name="config_HAUD.yaml")
def main(params: DictConfig) -> None:
    split = str(_get_cfg(params, "viz_pre_vlad.split", DEFAULT_VIZ_PRE_VLAD_CFG["split"]))
    seq = _get_cfg(params, "viz_pre_vlad.seq", DEFAULT_VIZ_PRE_VLAD_CFG["seq"])
    frame = int(_get_cfg(params, "viz_pre_vlad.frame", DEFAULT_VIZ_PRE_VLAD_CFG["frame"]))
    global_idx = _get_cfg(params, "viz_pre_vlad.global_idx", DEFAULT_VIZ_PRE_VLAD_CFG["global_idx"])
    index_base = int(_get_cfg(params, "viz_pre_vlad.index_base", DEFAULT_VIZ_PRE_VLAD_CFG["index_base"]))
    use_cache = bool(_get_cfg(params, "viz_pre_vlad.use_cache", DEFAULT_VIZ_PRE_VLAD_CFG["use_cache"]))
    save_valid_descriptors = bool(_get_cfg(params, "viz_pre_vlad.save_valid_descriptors", DEFAULT_VIZ_PRE_VLAD_CFG["save_valid_descriptors"]))
    recompute_liftfeat_raw = bool(_get_cfg(params, "viz_pre_vlad.recompute_liftfeat_raw", DEFAULT_VIZ_PRE_VLAD_CFG["recompute_liftfeat_raw"]))
    point_radius = int(_get_cfg(params, "viz_pre_vlad.point_radius", DEFAULT_VIZ_PRE_VLAD_CFG["point_radius"]))
    point_thickness = int(_get_cfg(params, "viz_pre_vlad.point_thickness", DEFAULT_VIZ_PRE_VLAD_CFG["point_thickness"]))
    output_tag = _get_cfg(params, "viz_pre_vlad.output_tag", DEFAULT_VIZ_PRE_VLAD_CFG["output_tag"])

    dataset = str(params.main.dataset)
    kp_method = str(params.main.kp_method)
    img_size = int(params.preprocessing.img_size)
    num_kp = int(params.preprocessing.kp[kp_method].num_kp)
    desc_dim_cfg = int(params.preprocessing.kp[kp_method].desc_dim)
    dataset_path = str(params.paths.data[dataset])
    project_path = Path(str(params.paths.project))
    keyframe_stride = int(getattr(params.preprocessing, "keyframe_stride", 1))
    split_sequences = [str(x) for x in params.data[dataset][split]]

    image_files = _collect_image_files(dataset_path, split, split_sequences, keyframe_stride)
    target = _resolve_target(image_files, split_sequences, None if seq is None else str(seq), frame, global_idx, index_base)

    cache_root = project_path / "data" / dataset / kp_method / split
    extractor = get_extractor(kp_method, device=str(params.main.device), max_num_keypoints=num_kp)

    if use_cache:
        try:
            kpts_fixed, desc_fixed = _load_cached_frame_tensors(cache_root, target["seq"], target["local_idx0"])
            source = "cache"
        except FileNotFoundError:
            img = extractor.load_image(target["image_path"], resize=img_size)
            kpts_fixed, desc_fixed = extractor.forward(img)
            kpts_fixed, desc_fixed = _pad_or_trim(kpts_fixed.to(torch.float32), desc_fixed.to(torch.float32), num_kp)
            source = "recomputed_fallback"
    else:
        img = extractor.load_image(target["image_path"], resize=img_size)
        kpts_fixed, desc_fixed = extractor.forward(img)
        kpts_fixed, desc_fixed = _pad_or_trim(kpts_fixed.to(torch.float32), desc_fixed.to(torch.float32), num_kp)
        source = "recomputed"

    valid_mask = _valid_mask_from_kpts(kpts_fixed)
    desc_valid = desc_fixed[valid_mask]
    kpts_valid = kpts_fixed[valid_mask]
    num_valid = int(valid_mask.sum().item())
    num_nan_rows = int((~valid_mask).sum().item())

    image_bgr = cv2.imread(target["image_path"])
    if image_bgr is None:
        raise FileNotFoundError(target["image_path"])
    image_bgr = cv2.resize(image_bgr, (img_size, img_size), interpolation=cv2.INTER_AREA)

    vis_valid = _draw_keypoints(image_bgr, kpts_valid.cpu().numpy(), (0, 255, 0), point_radius, point_thickness)
    vis_valid = _annotate(
        vis_valid,
        [
            f"{dataset} {split} seq {target['seq']} frame {target['local_idx1']}",
            f"global idx {target['global_idx1']}  token {_frame_token(target['image_path'])}",
            f"cached/fixed shape {tuple(desc_fixed.shape)}  valid pre-VLAD {tuple(desc_valid.shape)}",
        ],
    )

    seq_tag = f"seq_{target['seq']}"
    frame_tag = f"frame_{target['local_idx1']:06d}"
    out_name = f"{dataset}_{split}_{kp_method}_{seq_tag}_{frame_tag}"
    if output_tag:
        out_name += f"_{output_tag}"
    out_dir = project_path / "viz" / "pre_vlad_inputs" / out_name
    out_dir.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(out_dir / "image_with_valid_kpts.png"), vis_valid)

    if num_valid > 0:
        top_count = int((kpts_valid[:, 1] < (img_size / 2)).sum().item())
        bottom_count = int(num_valid - top_count)
        _save_hist(kpts_valid[:, 1].cpu().numpy(), "Valid keypoint y distribution", "y pixel", out_dir / "valid_kpt_y_hist.png")
        _save_descriptor_heatmap(desc_valid, out_dir / "valid_descriptor_heatmap.png")
    else:
        top_count = 0
        bottom_count = 0

    raw_info: dict[str, Any] | None = None
    if kp_method == "liftfeat" and recompute_liftfeat_raw:
        raw_info = _liftfeat_raw_info(extractor, target["image_path"], img_size, num_kp)
        raw_vis = _draw_keypoints(raw_info["image_bgr"], raw_info["raw_keypoints"], (0, 165, 255), point_radius, point_thickness)
        raw_vis = _annotate(
            raw_vis,
            [
                f"LiftFeat raw detections before project-side fixed num_kp",
                f"raw detected {raw_info['raw_num_detected']}  selected before padding {raw_info['selected_num_before_padding']}",
                f"fixed num_kp {num_kp}  valid into VLAD {num_valid}",
            ],
        )
        cv2.imwrite(str(out_dir / "image_with_raw_liftfeat_kpts.png"), raw_vis)

        sel_vis = _draw_keypoints(raw_info["image_bgr"], raw_info["selected_keypoints"], (255, 0, 0), point_radius, point_thickness)
        sel_vis = _annotate(
            sel_vis,
            [
                "LiftFeat selected keypoints before NaN padding",
                f"selected rows {raw_info['selected_num_before_padding']}  desc dim {desc_dim_cfg}",
            ],
        )
        cv2.imwrite(str(out_dir / "image_with_selected_liftfeat_kpts.png"), sel_vis)

        if raw_info["raw_scores"].size > 0:
            _save_hist(raw_info["raw_scores"], "LiftFeat raw detection scores", "score", out_dir / "raw_scores_hist.png")
        if raw_info["selected_scores"].size > 0:
            _save_hist(raw_info["selected_scores"], "LiftFeat selected detection scores", "score", out_dir / "selected_scores_hist.png")

    meta = {
        "dataset": dataset,
        "split": split,
        "kp_method": kp_method,
        "source": source,
        "image_path": target["image_path"],
        "sequence": target["seq"],
        "frame_token": _frame_token(target["image_path"]),
        "local_frame_index_0based": target["local_idx0"],
        "local_frame_index_1based": target["local_idx1"],
        "global_index_0based": target["global_idx0"],
        "global_index_1based": target["global_idx1"],
        "keyframe_stride": keyframe_stride,
        "img_size": img_size,
        "num_kp_config": num_kp,
        "desc_dim_config": desc_dim_cfg,
        "fixed_kpt_shape": list(kpts_fixed.shape),
        "fixed_desc_shape": list(desc_fixed.shape),
        "num_valid_kpts": num_valid,
        "num_nan_rows": num_nan_rows,
        "pre_vlad_shape": list(desc_valid.shape),
        "valid_top_half_count": top_count,
        "valid_bottom_half_count": bottom_count,
        "cache_root": str(cache_root),
    }

    if raw_info is not None:
        meta["liftfeat_raw"] = {
            "raw_num_detected": raw_info["raw_num_detected"],
            "selected_num_before_padding": raw_info["selected_num_before_padding"],
            "raw_score_min": float(np.min(raw_info["raw_scores"])) if raw_info["raw_scores"].size else None,
            "raw_score_max": float(np.max(raw_info["raw_scores"])) if raw_info["raw_scores"].size else None,
            "selected_score_min": float(np.min(raw_info["selected_scores"])) if raw_info["selected_scores"].size else None,
            "selected_score_max": float(np.max(raw_info["selected_scores"])) if raw_info["selected_scores"].size else None,
        }

    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    torch.save(kpts_fixed.cpu(), out_dir / "fixed_kpts.pt")
    torch.save(desc_fixed.cpu(), out_dir / "fixed_desc.pt")
    if save_valid_descriptors:
        torch.save(kpts_valid.cpu(), out_dir / "pre_vlad_valid_kpts.pt")
        torch.save(desc_valid.cpu(), out_dir / "pre_vlad_valid_desc.pt")

    print("================ Pre-VLAD visualization done ================")
    print(f"Output dir: {out_dir}")
    print(f"source={source}")
    print(
        f"{dataset} {split} seq={target['seq']} frame={target['local_idx1']} "
        f"global_idx={target['global_idx1']} token={_frame_token(target['image_path'])}"
    )
    print(f"fixed_desc_shape={tuple(desc_fixed.shape)}  pre_vlad_shape={tuple(desc_valid.shape)}")
    print(f"num_valid_kpts={num_valid}  num_nan_rows={num_nan_rows}")
    if raw_info is not None:
        print(
            f"liftfeat raw detected={raw_info['raw_num_detected']}  "
            f"selected_before_padding={raw_info['selected_num_before_padding']}"
        )
    print("Open image_with_valid_kpts.png and meta.json first.")


if __name__ == "__main__":
    main()
