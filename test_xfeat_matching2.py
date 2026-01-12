#!/usr/bin/env python3
"""
test_xfeat_matching2.py

用途
- 在相同的前处理/匹配/验证配置下，对比 XFeat 与 LiftFeat 的两图匹配效果。
- 统一：
  - 读图与尺寸（cv2 + 固定 --img-size）
  - 关键点数（截断/NaN 填充到 --num-kp 行）
  - 匹配（余弦相似度 + 互选 Mutual NN）
  - 几何验证（Fundamental Matrix + RANSAC）
  - 指标（匹配数、RANSAC 内点数/内点率、耗时）
  - 可视化（蓝色=互选匹配；绿色=RANSAC 内点），默认保存到 --save-dir

用法示例
  python test_xfeat_matching2.py img0.png img1.png --method both --img-size 512 --num-kp 1024 --device cuda --save-dir ./viz --prefix seq01
"""
import argparse
import time
import os
from typing import Tuple, Dict

import cv2
import numpy as np
import torch


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_and_resize(path: str, img_size: int) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    if img_size is not None and img_size > 0:
        img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA)
    return img


def normalize_desc(desc: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.normalize(desc, p=2, dim=1)


def mutual_nn_match(desc0: torch.Tensor, desc1: torch.Tensor) -> Tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Cosine-similarity mutual NN matching. Returns (idx0, idx1, sim_values)."""
    d0 = normalize_desc(desc0)
    d1 = normalize_desc(desc1)
    sim = d0 @ d1.t()  # [N0, N1]

    sim0, idx01 = sim.max(dim=1)  # best in 1 for each 0
    sim1, idx10 = sim.max(dim=0)  # best in 0 for each 1

    idx0 = torch.arange(idx01.shape[0], device=idx01.device)
    mutual = idx10[idx01] == idx0

    sel0 = idx0[mutual].cpu().numpy()
    sel1 = idx01[mutual].cpu().numpy()
    sel_sim = sim0[mutual]
    return sel0, sel1, sel_sim


def ransac_inliers(kpts0: np.ndarray, kpts1: np.ndarray, ransac_thresh: float = 1.0) -> Tuple[int, float, np.ndarray | None]:
    if len(kpts0) < 8 or len(kpts1) < 8:
        return 0, 0.0, None
    F, mask = cv2.findFundamentalMat(kpts0, kpts1, cv2.FM_RANSAC,
                                     ransacReprojThreshold=ransac_thresh,
                                     confidence=0.999, maxIters=50000)
    if mask is None:
        return 0, 0.0, None
    inliers = int(mask.sum())
    ratio = inliers / max(len(kpts0), 1)
    return inliers, ratio, mask.reshape(-1)


def save_matches_viz(img0: np.ndarray, img1: np.ndarray,
                     matched_kpts0: np.ndarray, matched_kpts1: np.ndarray,
                     inlier_kpts0: np.ndarray, inlier_kpts1: np.ndarray,
                     save_path: str,
                     blue_lw: float = 1,
                     green_lw: float = 1) -> None:
    """使用 viz2d 手工绘制匹配图，并加粗蓝色线条。

    - 蓝色：所有互选（Mutual NN）匹配（可与绿色重合）
    - 绿色：RANSAC 内点
    """
    from matching import viz2d
    ax = viz2d.plot_images([img0, img1])
    # 互选匹配（蓝色）
    if matched_kpts0.size and matched_kpts1.size:
        viz2d.plot_matches(matched_kpts0, matched_kpts1, color="blue", lw=blue_lw, ps=2)
    # 内点（绿色）
    if inlier_kpts0.size and inlier_kpts1.size:
        viz2d.plot_matches(inlier_kpts0, inlier_kpts1, color="lime", lw=green_lw, ps=2)
    viz2d.add_text(0, "Img0", pos=(0.01, 0.01), va="bottom")
    viz2d.add_text(1, "Img1", pos=(0.01, 0.01), va="bottom")
    viz2d.save_plot(save_path)


def run_once(method: str, img0: np.ndarray, img1: np.ndarray, num_kp: int,
             device: str, detect_thr: float | None = None) -> Dict[str, object]:
    from learning.loopgnn.utils.keypoints import get_extractor

    # Try to pass detect_threshold only for liftfeat if extractor supports it
    kwargs = {}
    if method == "liftfeat" and detect_thr is not None:
        kwargs["detect_threshold"] = detect_thr

    try:
        extractor = get_extractor(method, device=device, max_num_keypoints=num_kp, **kwargs)
    except TypeError:
        # Fallback if extractor signature doesn't accept detect_threshold
        extractor = get_extractor(method, device=device, max_num_keypoints=num_kp)

    # 为了统一输入，全部转换为 torch.Tensor[C,H,W]（RGB, [0,1]）再喂给 forward。
    # 对于 LiftFeatExtractor，forward 内部已兼容 Tensor 输入并会转换回 OpenCV BGR；
    # 对于 XFeat/SuperPoint 等，本来就期望 Tensor 输入。
    def to_chw_tensor(img: np.ndarray) -> torch.Tensor:
        # cv2 读入为 BGR uint8；转 RGB float32 并归一化
        rgb = img[:, :, ::-1].copy()
        t = torch.from_numpy(rgb).permute(2, 0, 1).to(torch.float32) / 255.0
        return t

    t_img0 = to_chw_tensor(img0)
    t_img1 = to_chw_tensor(img1)

    t0 = time.perf_counter()
    k0, d0 = extractor.forward(t_img0)
    k1, d1 = extractor.forward(t_img1)
    t1 = time.perf_counter()

    # Remove NaN rows introduced by padding before matching
    def valid_rows(k: torch.Tensor, d: torch.Tensor):
        if isinstance(k, torch.Tensor):
            k_np = k.cpu().numpy()
        else:
            k_np = k
        k_mask = ~np.isnan(k_np).any(axis=1)
        k_sel = k_np[k_mask]
        d_sel = d[k_mask]
        return k_sel, d_sel

    k0v, d0v = valid_rows(k0, d0)
    k1v, d1v = valid_rows(k1, d1)

    # Convert desc to torch if needed
    if not isinstance(d0v, torch.Tensor):
        d0v = torch.as_tensor(d0v, dtype=torch.float32)
    if not isinstance(d1v, torch.Tensor):
        d1v = torch.as_tensor(d1v, dtype=torch.float32)

    m0, m1, msim = mutual_nn_match(d0v, d1v)
    mk0 = k0v[m0]
    mk1 = k1v[m1]
    inliers, inlier_ratio, mask = ransac_inliers(mk0, mk1)
    if mask is None:
        inlier_k0 = np.empty((0, 2), dtype=np.float32)
        inlier_k1 = np.empty((0, 2), dtype=np.float32)
    else:
        inlier_k0 = mk0[mask.astype(bool)]
        inlier_k1 = mk1[mask.astype(bool)]

    return {
        "method": method,
        "num_kpts0": int((~np.isnan(k0.cpu().numpy()).any(axis=1)).sum()) if isinstance(k0, torch.Tensor) else int((~np.isnan(k0).any(axis=1)).sum()),
        "num_kpts1": int((~np.isnan(k1.cpu().numpy()).any(axis=1)).sum()) if isinstance(k1, torch.Tensor) else int((~np.isnan(k1).any(axis=1)).sum()),
        "matches": int(len(m0)),
        "inliers": inliers,
        "inlier_ratio": inlier_ratio,
        "time_ms": (t1 - t0) * 1000.0,
        # For visualization
        "matched_kpts0": mk0,
        "matched_kpts1": mk1,
        "inlier_kpts0": inlier_k0,
        "inlier_kpts1": inlier_k1,
    }


def main():
    parser = argparse.ArgumentParser("Controlled comparison between XFeat and LiftFeat")
    parser.add_argument("image0", type=str)
    parser.add_argument("image1", type=str)
    parser.add_argument("--method", choices=["xfeat", "liftfeat", "both"], default="both")
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--num-kp", type=int, default=1024)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--detect-thr", type=float, default=0.05, help="LiftFeat detect threshold")
    parser.add_argument("--save-dir", type=str, default=".", help="Directory to save visualization")
    parser.add_argument("--prefix", type=str, default="", help="Filename prefix for saved images")
    args = parser.parse_args()

    set_seed(42)

    assert os.path.isfile(args.image0) and os.path.isfile(args.image1), "Input images not found"
    img0 = load_and_resize(args.image0, args.img_size)
    img1 = load_and_resize(args.image1, args.img_size)

    methods = [args.method] if args.method != "both" else ["xfeat", "liftfeat"]
    results = []
    for m in methods:
        res = run_once(m, img0, img1, args.num_kp, args.device, detect_thr=args.detect_thr)
        results.append(res)

    # 打印对比结果
    for r in results:
        print(f"\n[{r['method']}] kpts0={r['num_kpts0']} kpts1={r['num_kpts1']} \n"
              f"matches={r['matches']} inliers={r['inliers']} ({r['inlier_ratio']*100:.2f}%) \n"
              f"time={r['time_ms']:.2f} ms")

    # 保存可视化（蓝色线加粗）
    os.makedirs(args.save_dir, exist_ok=True)
    for r in results:
        save_name = f"{args.prefix + '_' if args.prefix else ''}matches_{r['method']}.png"
        save_path = os.path.join(args.save_dir, save_name)
        save_matches_viz(img0, img1, r["matched_kpts0"], r["matched_kpts1"], r["inlier_kpts0"], r["inlier_kpts1"], save_path)
        print(f"saved: {save_path}")


if __name__ == "__main__":
    main()
