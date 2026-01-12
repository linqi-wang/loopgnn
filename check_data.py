import os
import argparse
import numpy as np
from omegaconf import OmegaConf
import torch
import sys

# 确保项目根目录在 sys.path 中，以便能 import learning
project_root = "/home/wxm/Loopgnn"
if project_root not in sys.path:
    sys.path.append(project_root)

from learning.loopgnn.data.td2_keyframes import TD2Keyframes
from learning.loopgnn.data.nclt_keyframes import NCLTKeyframes

def main():
    parser = argparse.ArgumentParser(description="统计时间临近窗口过滤对 GT 回环的影响")
    parser.add_argument("--config", type=str, default="learning/config/config_HAUD.yaml", help="配置文件路径")
    parser.add_argument("--window", type=int, default=40, help="窗口大小")
    parser.add_argument("--split", type=str, default="train", help="划分")
    args = parser.parse_args()

    # 1. 载入原始配置
    # 支持传入相对或绝对路径
    config_path = args.config if os.path.isabs(args.config) else os.path.join(project_root, args.config)
    params = OmegaConf.load(config_path)
    
    # 2. 【核心修复】手动注入/补全缺失的 paths 节点（Hydra 组合未执行时 defaults 不会自动展开）
    # 假设你的数据在 <project_root>/data 下
    dataset_name = params.main.dataset
    need_merge_local = False
    try:
        _has_paths = hasattr(params, 'paths')
        _has_project = _has_paths and hasattr(params.paths, 'project')
        _has_data_map = _has_paths and hasattr(params.paths, 'data') and OmegaConf.is_dict(params.paths.data)
        need_merge_local = (not _has_project) or (not _has_data_map) or (dataset_name not in (params.paths.data.keys() if _has_data_map else {}))
    except Exception:
        need_merge_local = True

    if need_merge_local:
        # 优先尝试合并仓库里的 paths/local.yaml
        local_paths_cfg = os.path.join(project_root, "learning", "config", "paths", "local.yaml")
        if os.path.isfile(local_paths_cfg):
            local_cfg = OmegaConf.load(local_paths_cfg)
            # local.yaml 是 paths 组的内容，需要包一层 {'paths': ...}，避免覆盖顶层 data 字段
            params = OmegaConf.merge(params, OmegaConf.create({"paths": local_cfg}))
        # 兜底：仍缺失则手动补齐最小字段
        if not hasattr(params, 'paths'):
            params = OmegaConf.merge(params, OmegaConf.create({"paths": {}}))
        if not hasattr(params.paths, 'project'):
            params.paths.project = project_root
        if not hasattr(params.paths, 'data'):
            params.paths.data = {}
        if dataset_name not in params.paths.data:
            params.paths.data[dataset_name] = os.path.join(project_root, "data", dataset_name)

    # 3. 获取场景列表
    dataset_config = params.data[dataset_name]
    # 配置中一般为 train/test，无 val；做健壮处理
    if args.split == 'train':
        scenes = dataset_config.train
    elif args.split in ('test', 'val', 'valid', 'validation'):
        # 兼容 val/validation，但优先使用 test
        scenes = getattr(dataset_config, 'test', None) or getattr(dataset_config, 'val', None) or getattr(dataset_config, 'validation', None)
        if scenes is None:
            raise KeyError("Config missing test/val scenes for the requested split")
    else:
        raise ValueError(f"Unsupported split: {args.split} (expected 'train' or 'test')")

    # 4. 初始化 Dataset（直接用底层 Keyframes，避免触发 VLAD 等重计算）
    print(f"正在加载数据集 {dataset_name} ({args.split})...")
    # 4.1 解析数据根目录，健壮回退
    try:
        data_root = params.paths.data[dataset_name]
    except Exception:
        data_root = None
    # 当拿到的是项目级 data 根而非具体数据集目录时（例如 '/.../data'），做回退拼接
    if data_root is None or not os.path.isdir(data_root) or os.path.basename(data_root.rstrip(os.sep)).lower() != dataset_name.lower():
        cand = os.path.join(params.paths.project, "data", dataset_name)
        if os.path.isdir(cand):
            data_root = cand
        else:
            # 最后再尝试把 dataset_name 拼到 data_root（若 data_root 是 '/.../data'）
            dr = params.paths.data if hasattr(params.paths, 'data') else os.path.join(params.paths.project, 'data')
            if isinstance(dr, str):
                cand2 = os.path.join(dr, dataset_name)
                if os.path.isdir(cand2):
                    data_root = cand2
            if data_root is None or not os.path.isdir(data_root):
                raise FileNotFoundError(f"未找到数据目录，请检查 paths.data 映射或数据位置：尝试过 {cand} 和 {cand2 if 'cand2' in locals() else 'N/A'}")

    split_dir = os.path.join(data_root, args.split)
    if not os.path.isdir(split_dir):
        raise FileNotFoundError(f"split 目录不存在：{split_dir}（请确认 split 与数据布局一致，如 train/test）")
    # 自动枚举实际存在的序列目录
    avail_scenes = [d for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, d))]
    cfg_scenes = [str(s) for s in scenes]
    use_scenes = sorted(list(set(avail_scenes).intersection(set(cfg_scenes))))
    if len(use_scenes) == 0:
        # 若配置与磁盘不一致，则退化为使用磁盘序列并告警
        print(f"[warn] 配置中的 scenes 与磁盘不一致；将使用磁盘可用序列: {avail_scenes[:8]} ...")
        use_scenes = sorted(avail_scenes)

    if dataset_name.lower() in ("td2", "haud", "haud1", "rut_rt"):
        kf = TD2Keyframes(
            folder=data_root,
            kp_method=params.main.kp_method,
            split=args.split,
            seqs=use_scenes,
            cross_seq_loops=params.preprocessing.cross_seq_loops[args.split],
            scene_wise=params.preprocessing.scene_wise[args.split],
        )
    elif dataset_name.lower() == "nclt":
        kf = NCLTKeyframes(
            folder=data_root,
            kp_method=params.main.kp_method,
            split=args.split,
            seqs=use_scenes,
            cross_seq_loops=params.preprocessing.cross_seq_loops[args.split],
            scene_wise=params.preprocessing.scene_wise[args.split],
            crop_params=params.data[dataset_name].get("crop_params", {}),
        )
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    win = args.window

    # 5. 分析逻辑
    def analyze_matrix(M):-----
        if isinstance(M, dict):
            all_gaps = []
            total_pos = 0
            vicinal_pos = 0
            for sid, mat in M.items():
                pos = np.argwhere(mat > 0)
                total_pos += len(pos)
                if len(pos) > 0:
                    gaps = np.abs(pos[:, 1] - pos[:, 0])
                    all_gaps.extend(gaps.tolist())
                    vicinal_pos += np.sum(gaps <= win)
            return total_pos, int(vicinal_pos), np.array(all_gaps)
        else:
            pos = np.argwhere(M > 0)
            total_pos = len(pos)
            gaps = np.abs(pos[:, 1] - pos[:, 0]) if total_pos > 0 else np.array([])
            vicinal_pos = np.sum(gaps <= win) if total_pos > 0 else 0
            return total_pos, int(vicinal_pos), gaps

    total, vic, gaps = analyze_matrix(kf.gt_loop_matrix)

    # 6. 打印输出 (保持之前的可视化逻辑)
    print("\n" + "="*50)
    print(f"分析结果 (窗口 win={win}):")
    if total == 0:
        print("未发现正样本。")
    else:
        print(f"GT 正样本总数: {total}")
        print(f"被窗口误伤数: {vic} ({ (vic/total)*100 :.2f}%)")
        for t in [10, 20, 40, 60, 80]:
            p = np.mean(gaps <= t) * 100
            print(f" 帧差 ≤ {t:2d} 占比: {p:6.2f}%")
    print("="*50)

if __name__ == "__main__":
    main()
