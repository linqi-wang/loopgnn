import os

import hydra
import numpy as np
import torch
import tqdm
from omegaconf import DictConfig

from loopgnn.data.nclt_keyframes import NCLTKeyframes
from loopgnn.data.td2_keyframes import TD2Keyframes
from loopgnn.models.salad import SALADLikeAggregator
from loopgnn.utils.vlad import compute_retrieval_recall


np.random.seed(42)
torch.manual_seed(42)


def _build_dataset(params: DictConfig, split: str):
    dataset_name = params.main.dataset
    scenes = params.data[dataset_name][split]
    dataset_path = params.paths.data[dataset_name]
    stride = int(getattr(params.preprocessing, "keyframe_stride", 1))
    gt_cfg = getattr(params.preprocessing, "gt_loop", None)
    dist_thresh = float(getattr(gt_cfg, "dist_thresh_m", 0.2)) if gt_cfg is not None else 0.2
    angle_thresh_deg = float(getattr(gt_cfg, "angle_thresh_deg", 18.0)) if gt_cfg is not None else 18.0
    angle_thresh = angle_thresh_deg * (np.pi / 180.0)

    common_kwargs = dict(
        kp_method=params.main.kp_method,
        split=split,
        seqs=scenes,
        cross_seq_loops=params.preprocessing.cross_seq_loops[split],
        scene_wise=params.preprocessing.scene_wise[split],
    )
    if dataset_name == "nclt":
        return NCLTKeyframes(
            dataset_path,
            crop_params=params.data[dataset_name].crop_params,
            **common_kwargs,
        )
    if dataset_name in {"td2", "RUT_RT", "HAUD", "HAUD1"}:
        return TD2Keyframes(
            dataset_path,
            keyframe_stride=stride,
            dist_thresh=dist_thresh,
            angle_thresh=angle_thresh,
            **common_kwargs,
        )
    raise ValueError(f"Unsupported dataset for SALAD export: {dataset_name}")


def _flatten_scene_tensor(desc_tensor):
    if isinstance(desc_tensor, dict):
        return torch.cat([desc_tensor[i] for i in range(len(desc_tensor))], dim=0)
    return desc_tensor


@hydra.main(version_base=None, config_path="../../config", config_name="config_HAUD")
def main(params: DictConfig):
    device = torch.device(params.main.device if torch.cuda.is_available() else "cpu")
    dataset_name = params.main.dataset
    kp_method = params.main.kp_method
    desc_dim = int(params.preprocessing.kp[kp_method].desc_dim)
    num_kp = int(params.preprocessing.kp[kp_method].num_kp)

    salad_cfg = getattr(params.gnn, "salad", None)
    num_clusters = int(getattr(salad_cfg, "num_clusters", 32)) if salad_cfg is not None else 32
    cluster_dim = int(getattr(salad_cfg, "cluster_dim", 32)) if salad_cfg is not None else 32
    hidden_dim = int(getattr(salad_cfg, "hidden_dim", max(128, desc_dim * 2))) if salad_cfg is not None else max(128, desc_dim * 2)
    global_dim = int(getattr(salad_cfg, "global_dim", cluster_dim)) if salad_cfg is not None else cluster_dim
    sinkhorn_iters = int(getattr(salad_cfg, "sinkhorn_iters", 5)) if salad_cfg is not None else 5
    dropout = float(getattr(salad_cfg, "dropout", 0.0)) if salad_cfg is not None else 0.0
    batch_size = int(getattr(salad_cfg, "batch_size", 128)) if salad_cfg is not None else 128
    checkpoint = str(getattr(salad_cfg, "checkpoint", "")) if salad_cfg is not None else ""
    out_suffix = str(getattr(salad_cfg, "out_suffix", "salad")) if salad_cfg is not None else "salad"

    aggregator = SALADLikeAggregator(
        input_dim=desc_dim,
        num_clusters=num_clusters,
        cluster_dim=cluster_dim,
        hidden_dim=hidden_dim,
        global_dim=global_dim,
        sinkhorn_iters=sinkhorn_iters,
        dropout=dropout,
    ).to(device)
    aggregator.eval()

    if checkpoint:
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        missing, unexpected = aggregator.load_state_dict(state, strict=False)
        print(f"Loaded SALAD checkpoint from {checkpoint}")
        if missing:
            print(f"Missing keys: {missing}")
        if unexpected:
            print(f"Unexpected keys: {unexpected}")
    else:
        print("No SALAD checkpoint configured. Export will use randomly initialized weights and is only suitable for smoke testing.")

    save_dir = os.path.join(params.paths.project, "data", dataset_name, kp_method)
    os.makedirs(save_dir, exist_ok=True)

    for split in ("train", "test"):
        data = _build_dataset(params, split)
        data.load_kp_descriptors(os.path.join(params.paths.project, "data"))
        desc_matrix = _flatten_scene_tensor(data.kp_descriptor_matrix).to(torch.float32)
        assert desc_matrix.shape[1] == num_kp and desc_matrix.shape[2] == desc_dim, "Descriptor tensor shape mismatch."

        outputs = []
        for start in tqdm.tqdm(range(0, desc_matrix.shape[0], batch_size), desc=f"SALAD export {split}"):
            batch = desc_matrix[start:start + batch_size].to(device)
            mask = torch.isfinite(batch).all(dim=-1)
            with torch.no_grad():
                global_desc = aggregator(batch, mask=mask)
            outputs.append(global_desc.cpu())

        global_desc = torch.cat(outputs, dim=0)
        out_path = os.path.join(save_dir, f"{dataset_name}_{split}_{out_suffix}_global_descriptors.pt")
        data.add_global_descriptors(global_desc, save_path=out_path)
        print(f"[{split}] saved descriptors: {tuple(global_desc.shape)} -> {out_path}")

        if split == "test":
            try:
                recall = compute_retrieval_recall(data)
                print(f"[{split}] retrieval recall: {recall}")
            except Exception as exc:
                print(f"[{split}] retrieval evaluation skipped: {exc}")


if __name__ == "__main__":
    main()
