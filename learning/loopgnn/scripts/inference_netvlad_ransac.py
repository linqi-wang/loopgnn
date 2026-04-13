import os
from collections import defaultdict
from typing import List

import cv2
import hydra
import numpy as np
import scipy
import torch
import torch_geometric.data  # 仅为风格一致；未直接使用 Data 对象
import tqdm
from omegaconf import DictConfig, OmegaConf
from torcheval.metrics import BinaryAUPRC, BinaryF1Score, BinaryRecallAtFixedPrecision, Mean

from loopgnn.data.td2_keyframes import TD2Keyframes
try:
    # 复用端到端 NetVLAD 训练脚本里的编码器与导出函数
    from loopgnn.scripts.train_netvlad_e2e import NetVLADEncoder, load_netvlad_cfg, export_descriptors
except Exception:
    NetVLADEncoder = None
    load_netvlad_cfg = None
    export_descriptors = None


# -------------------------- RANSAC 默认参数 ---------------------------
DEFAULT_RANSAC_ITERS = 2000
DEFAULT_RANSAC_CONF = 0.95
DEFAULT_REPROJ_THRESH = 3


def _get(params: DictConfig, key: str, default=None):
    try:
        v = OmegaConf.select(params, key)
        return default if v is None else v
    except Exception:
        return default


def _desc_dir(params: DictConfig) -> str:
    return os.path.join(
        params.paths.project,
        "data",
        params.main.dataset,
        "netvlad_e2e",
    )


class NetVLADRansacEval:
    def __init__(self, params: DictConfig):
        self.params = params
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.kp_method = params.main.kp_method
        self.desc_dim = params.preprocessing.kp[self.kp_method].desc_dim
        self.num_kp = params.preprocessing.kp[self.kp_method].num_kp

        self.match_min_cossim = float(_get(params, "netvlad_eval.match_min_cossim", 0.82))
        self.topk_cap = int(_get(params, "netvlad_eval.topk_cap", 1000))
        self.retrieval_ratio = float(self.params.preprocessing.retrieval_ratio)

        # 相机内参
        intr = np.array(self.params.data[self.params.main.dataset].intrinsics).reshape(3, 3)
        self.K = intr

        # 数据集（scene_wise）
        dataset_path = params.paths.data[params.main.dataset]
        test_scenes = params.data[params.main.dataset].test
        stride = int(_get(params, 'preprocessing.keyframe_stride', 1))
        self.kf_data = TD2Keyframes(
            dataset_path,
            split="test",
            seqs=test_scenes,
            scene_wise=True,
            cross_seq_loops=params.preprocessing.cross_seq_loops["test"],
            keyframe_stride=stride,
        )
        # 加载局部特征缓存（匹配+RANSAC用）
        self.kf_data.kp_method = self.kp_method
        self.kf_data.load_kp_descriptors(os.path.join(self.params.paths.project, "data"))

        # 读取 NetVLAD-E2E 导出的全局向量
        gpath = _get(params, "netvlad_eval.desc_dir", _desc_dir(params))
        gfile = os.path.join(gpath, f"{params.main.dataset}_test_global_descriptors.pt")
        if not os.path.exists(gfile):
            raise FileNotFoundError(f"NetVLAD descriptors not found: {gfile}\n请先运行 train_netvlad_e2e.py 导出全局向量")
        self.global_desc_all = torch.load(gfile, weights_only=True)
        # 归一化以便用点积做余弦相似度
        self.global_desc_all = torch.nn.functional.normalize(self.global_desc_all, dim=1)

        # 为每个场景构建切片索引与相似度矩阵（lazy，评估时计算）
        self.scene_offsets = self.kf_data.scene_idx_offsets

    # -------------------------- 几何估计（鲁棒版） --------------------------
    def find_epipolor_geometry(
        self,
        points1: np.ndarray | torch.Tensor,
        points2: np.ndarray | torch.Tensor,
        reproj_thresh: int = DEFAULT_REPROJ_THRESH,
        num_iters: int = DEFAULT_RANSAC_ITERS,
        ransac_conf: float = DEFAULT_RANSAC_CONF,
    ):
        if isinstance(points1, torch.Tensor):
            points1 = points1.detach().cpu().numpy()
        if isinstance(points2, torch.Tensor):
            points2 = points2.detach().cpu().numpy()
        if points1 is None or points2 is None:
            return None, np.zeros((0,), dtype=bool)
        if points1.ndim != 2 or points2.ndim != 2 or points1.shape[1] != 2 or points2.shape[1] != 2:
            return None, np.zeros((0,), dtype=bool)
        if points1.shape[0] < 8 or points2.shape[0] < 8:
            return None, np.zeros((points1.shape[0],), dtype=bool)

        F, inliers = cv2.findFundamentalMat(points1, points2, cv2.FM_RANSAC, reproj_thresh, ransac_conf, num_iters)
        if inliers is None or F is None:
            try:
                F, inliers = cv2.findFundamentalMat(points1, points2, cv2.USAC_MAGSAC, reproj_thresh, ransac_conf, num_iters)
            except Exception:
                F, inliers = None, None
        if inliers is None or F is None:
            try:
                F, inliers = cv2.findFundamentalMat(points1, points2, cv2.FM_LMEDS)
            except Exception:
                F, inliers = None, None
        if inliers is None or F is None:
            try:
                F, inliers = cv2.findFundamentalMat(points1, points2, cv2.FM_8POINT)
            except Exception:
                F, inliers = None, None
        if inliers is None or F is None:
            return None, np.zeros((points1.shape[0],), dtype=bool)
        inliers = inliers.reshape(-1).astype(bool)
        return F, inliers

    # ------------------------------ 评估主流程 ------------------------------
    def evaluate(self):
        metrics = defaultdict(list)
        average_precision = BinaryAUPRC()
        maximum_recall = BinaryRecallAtFixedPrecision(min_precision=1.0)
        f1_score = BinaryF1Score(device=str(self.device))
        average_relative_pose_error = Mean()
        average_translation_error = Mean()

        overall_ap, overall_mr, overall_f1 = {}, {}, {}
        overall_ape, overall_ate = {}, {}

        for scene_idx in range(len(self.kf_data.sequences)):
            print(f"Scene {scene_idx}")
            scene_len = len(self.kf_data.keyframes[scene_idx])
            offset = self.scene_offsets[scene_idx]
            gdesc = self.global_desc_all[offset : offset + scene_len]  # [N, D]
            # 直接用归一化后点积得到余弦相似度矩阵
            sim = (gdesc @ gdesc.t()).cpu().numpy()  # [N, N]

            # 可选：保存 NetVLAD 相似度矩阵，便于后续复用（不跑 RANSAC 直接评估等）
            if bool(_get(self.params, "netvlad_eval.save_sim", False)):
                out_dir = _get(self.params, "netvlad_eval.sim_out_dir", os.path.join(_desc_dir(self.params), "sim"))
                os.makedirs(out_dir, exist_ok=True)
                fmt = str(_get(self.params, "netvlad_eval.save_format", "pt")).lower()
                fname = f"{self.params.main.dataset}_test_netvlad_sim_scene{scene_idx}"
                if fmt == "npy":
                    np.save(os.path.join(out_dir, fname + ".npy"), sim)
                else:
                    torch.save(torch.from_numpy(sim), os.path.join(out_dir, fname + ".pt"))

            # 结果矩阵（RANSAC 内点率）
            ransac_scores = np.zeros_like(sim)

            # 读取匹配所需的局部特征
            kp_desc = self.kf_data.kp_descriptor_matrix[scene_idx]
            kp_xy = self.kf_data.kp_matrix[scene_idx]
            poses = self.kf_data.pose_matrix[scene_idx]

            topk = min(int(self.retrieval_ratio * scene_len), self.topk_cap)
            if topk < 1:
                topk = 1
            loop = tqdm.tqdm(range(scene_len), total=scene_len, desc="NetVLAD+RANSAC")
            for q in loop:
                nbrs = np.argpartition(sim[q], topk)[-topk:]
                for t in nbrs:
                    if t == q:
                        continue
                    # 提取并清洗局部匹配
                    q_desc = kp_desc[q].reshape(-1, self.desc_dim)
                    t_desc = kp_desc[t].reshape(-1, self.desc_dim)
                    q_kp = kp_xy[q].reshape(-1, 2)
                    t_kp = kp_xy[t].reshape(-1, 2)

                    cossim = q_desc @ t_desc.t()
                    cossim_t = t_desc @ q_desc.t()
                    _, m12 = cossim.max(dim=1)
                    _, m21 = cossim_t.max(dim=1)
                    idx0 = torch.arange(len(m12), device=m12.device)
                    mutual = m21[m12] == idx0
                    if self.match_min_cossim > 0:
                        best = cossim.max(dim=1)[0]
                        good = best > self.match_min_cossim
                        idx0 = idx0[mutual & good]
                        idx1 = m12[mutual & good]
                    else:
                        idx0 = idx0[mutual]
                        idx1 = m12[mutual]

                    mk0, mk1 = q_kp[idx0], t_kp[idx1]
                    if mk0.numel() == 0 or mk1.numel() == 0:
                        continue
                    finite = torch.isfinite(mk0).all(dim=1) & torch.isfinite(mk1).all(dim=1)
                    mk0, mk1 = mk0[finite], mk1[finite]
                    if mk0.shape[0] < 8:
                        continue

                    F, inl = self.find_epipolor_geometry(mk0, mk1)
                    if F is None or mk1.shape[0] == 0:
                        continue
                    score = float(inl.sum()) / float(mk1.shape[0])
                    ransac_scores[q, t] = score

                    if score > 0.5:
                        try:
                            E, _ = cv2.findEssentialMat(mk0.numpy(), mk1.numpy(), self.K, cv2.RANSAC, 0.999, 1.0)
                            if E is not None:
                                _, R, tvec, _ = cv2.recoverPose(E, mk0.numpy(), mk1.numpy(), self.K)
                                rel_gt = scipy.linalg.inv(poses[q]) @ poses[t]
                                Rgt = rel_gt[:3, :3]
                                tgt = rel_gt[:3, 3] / (np.linalg.norm(rel_gt[:3, 3]) + 1e-6)
                                te = torch.norm(torch.from_numpy(tvec) - torch.from_numpy(tgt))
                                if torch.isfinite(te):
                                    average_translation_error.update(te)
                                dR = Rgt.T @ R
                                theta = np.arccos(np.clip((np.trace(dR) - 1) / 2.0, -1.0, 1.0))
                                average_relative_pose_error.update(torch.tensor(np.rad2deg(theta)))
                        except Exception:
                            pass

            # 评估：全量边，不过滤零分数
            labels = torch.from_numpy(self.kf_data.gt_loop_matrix[scene_idx]).flatten().long()
            preds = torch.from_numpy(ransac_scores).flatten().to(torch.float32)
            average_precision.reset(); maximum_recall.reset(); f1_score.reset()
            average_relative_pose_error.reset(); average_translation_error.reset()
            average_precision.update(preds, labels)
            maximum_recall.update(preds, labels)
            f1_score.update(preds, labels)
            overall_ap[scene_idx] = average_precision.compute().item()
            overall_mr[scene_idx] = maximum_recall.compute()[0].item()
            overall_f1[scene_idx] = f1_score.compute().item()
            try:
                overall_ape[scene_idx] = average_relative_pose_error.compute().item()
                overall_ate[scene_idx] = average_translation_error.compute().item()
            except Exception:
                overall_ape[scene_idx] = float("nan")
                overall_ate[scene_idx] = float("nan")
            print(f"Scene {scene_idx} AP={overall_ap[scene_idx]:.4f} MR@P1.0={overall_mr[scene_idx]:.4f} F1={overall_f1[scene_idx]:.4f}")

        # 汇总
        metrics = {
            "test/avgprec": float(np.nanmean(list(overall_ap.values()))),
            "test/max_rec": float(np.nanmean(list(overall_mr.values()))),
            "test/f1": float(np.nanmean(list(overall_f1.values()))),
            "test/ape": float(np.nanmean(list(overall_ape.values()))),
            "test/ate": float(np.nanmean(list(overall_ate.values()))),
        }
        return metrics


@hydra.main(version_base=None, config_path="../../config", config_name="config_HAUD")
def main(params: DictConfig):
    """
    NetVLAD (端到端导出的全局向量) + RANSAC 几何验证：
    - 从 data/<dataset>/netvlad_e2e 读取 *_global_descriptors.pt
    - 计算每个场景内的相似度矩阵
    - 按 retrieval_ratio 取 top-k 候选，对候选执行 RANSAC，内点率作为分数
    - 输出 AP 与“精度=1.0 下的最大召回率”

    可覆盖的 Hydra 键：
    - netvlad_eval.desc_dir: 描述子目录（默认 data/<dataset>/netvlad_e2e）
    - netvlad_eval.match_min_cossim: 局部匹配余弦阈值，默认 0.82
    - netvlad_eval.topk_cap: 检索候选上限，默认 1000
    """
    # 若指定了 checkpoint，则先按该权重导出一版 test 描述子，再评估
    ckpt = _get(params, "netvlad_eval.checkpoint", None)
    if ckpt is not None:
        if NetVLADEncoder is None or export_descriptors is None:
            raise RuntimeError("找不到 NetVLADEncoder/export_descriptors，请确认 train_netvlad_e2e.py 存在且可导入")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # 从 netvlad_eval.* 或 netvlad.* 取结构超参，若都无则用训练脚本默认值
        backbone = _get(params, "netvlad_eval.backbone", _get(params, "netvlad.backbone", "resnet34"))
        cluster_size = int(_get(params, "netvlad_eval.cluster_size", _get(params, "netvlad.cluster_size", 64)))
        out_dim = _get(params, "netvlad_eval.out_dim", _get(params, "netvlad.out_dim", None))
        print(f"[NetVLAD-E2E] 使用权重导出描述子: {ckpt} (backbone={backbone}, K={cluster_size}, out_dim={out_dim})")
        encoder = NetVLADEncoder(backbone, cluster_size, out_dim).to(device)
        encoder.load_state_dict(torch.load(str(ckpt), map_location=device))
        export_descriptors(encoder, params, split="test", device=device)
        # 若用户未设 desc_dir，则默认读取刚导出的目录；否则按用户覆盖
        if _get(params, "netvlad_eval.desc_dir", None) is None:
            # 确保下游读取到默认导出目录
            OmegaConf.update(params, "netvlad_eval.desc_dir", _desc_dir(params), merge=True)

    evaluator = NetVLADRansacEval(params)
    result = evaluator.evaluate()
    print(result)


if __name__ == "__main__":
    main()
