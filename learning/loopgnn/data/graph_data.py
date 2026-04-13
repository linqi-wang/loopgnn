"""
GraphDataset 模块(用于 PyTorch Geometric 的图数据集)

作用概述
- 为 LoopGNN 构建图样本(节点=关键帧, 边=候选回环), 供 GNN 训练/推理使用。
- 从各数据集适配器(TD2/NCLT/…)加载关键点、局部描述子与位姿; 用 VLAD 生成全局描述子;
  通过全局相似度(VLAD)检索每个查询帧的邻域并构图; 相关大矩阵均做磁盘缓存。

核心流程(初始化 → 取样)
1) load_kp_descriptors: 从磁盘加载局部特征矩阵(形如 [N, K, D])及关键点坐标。
2) VLAD.fit: 从 cache_dir 读取/训练聚类中心 c_centers.pt。准备 VLAD 编码器。
3) 生成/加载 split 级别的全局描述子：{dataset}_{split}_global_descriptors.pt。
4) 生成/加载密集 VLAD 相似度矩阵：{dataset}_{split}_dense_vlad_sim.pt。
5) __getitem__: 对某个样本索引，按 VLAD 相似度选出 top-k 邻域，构建去自环的完全有向图，
   打包为 PyG 的 Data 实例返回。

返回的 Data 字段(每次 __getitem__ 的"一个小图")
- node_feats: (num_nodes, K*D) 该帧的局部描述子拼接。
- node_kps:   (num_nodes, K*2) 该帧关键点坐标拼接。
- node_poses: (num_nodes, 16)  该帧 4x4 位姿展平。
- edge_index: (2, E)           邻域子图内的有向边索引(相对编号 0..num_nodes-1)。
- edge_attr:  (E, 1)           边特征, VLAD 相似度。
- rel_poses:  (E, 16)          两帧间相对位姿(4x4 展平)。
- y:          (E,)             边标签, 是否真回环(0/1)。
- pot_loop_edges: (E,)         启发式潜在回环标记(跨"簇"记 1)。
- query_edges:    (E,)         是否连接到查询节点的边(1/0)。

关键配置(OmegaConf)
- paths:      params.paths.project, params.paths.data[dataset]
- main:       dataset(td2/nclt/RUT_RT/HAUD/HAUD1), kp_method, recompute_vlad_sim
- preprocessing:
  - scene_wise[split], cross_seq_loops[split]
  - retrieval_ratio(邻域规模比例, 最多 1000)
  - remove_vicinal_kf(训练时移除邻近帧以提升多样性)
- preprocessing.kp[kp_method]: num_kp, desc_dim, vlad_clusters, vlad_mode, vlad_dist_mode

缓存文件位置(相对 <project>/data)
- <dataset>/<kp_method>/c_centers.pt
- <dataset>/<kp_method>/<dataset>_<split>_global_descriptors.pt
- <dataset>/<kp_method>/<dataset>_<split>_dense_vlad_sim.pt

最简用法
    params = OmegaConf.load("learning/config/config_td2.yaml")
    dataset = GraphDataset(params, scenes=[...], split="train")
    loader = torch_geometric.loader.DataLoader(dataset, batch_size=1, shuffle=True)
    for data in loader:
        # data 是一个 torch_geometric.data.Data(小图)
        pass
"""

# torch.cuda.empty_cache()
# torch.cuda.memory_summary(device=None, abbreviated=False)
import os
from typing import Dict, List

import numpy as np
import torch
import torch_geometric.data
# import torchvision.transforms as transforms
import tqdm
from loopgnn.data.nclt_keyframes import NCLTKeyframes
from loopgnn.data.td2_keyframes import TD2Keyframes
from loopgnn.utils.vlad import VLAD, compute_cosine_sim, get_top_k_recall
from omegaconf import DictConfig, OmegaConf


class GraphDataset(torch_geometric.data.Dataset):
    """将关键帧数据组织成可供 PyG 使用的图数据集（节点=关键帧，边=候选回环）。"""

    def __init__(self, params: DictConfig, scenes: List[str], split: str):
        super(GraphDataset, self).__init__()
        """
        Initializes a graph dataset.
        Args:
        """
        self.params = params
        self.scenes = scenes
        self.split = split
        self.dataset_path = self.params.paths.data[params.main.dataset]
        self.cross_seq_loops = self.params.preprocessing.cross_seq_loops[self.split]
        self.scene_wise = self.params.preprocessing.scene_wise[self.split]
        self.kp_method = self.params.main.kp_method
        self.desc_dim = self.params.preprocessing.kp[self.kp_method].desc_dim
        # allow remove_vicinal_kf to be bool or per-split dict
        rvk = self.params.preprocessing.remove_vicinal_kf
        try:
            from omegaconf import DictConfig as _DC  # local alias to avoid top import issues
            is_mapping = isinstance(rvk, (dict, _DC))
        except Exception:
            is_mapping = isinstance(rvk, dict)
        self.remove_vicinal_kf = rvk[self.split] if is_mapping else bool(rvk)
        try:
            self.vicinal_window = int(getattr(self.params.preprocessing, 'vicinal_window', 20))
        except Exception:
            self.vicinal_window = 20

        stride = 1
        try:
            stride = int(getattr(self.params.preprocessing, 'keyframe_stride', 1))
        except Exception:
            stride = 1
        # Read GT loop thresholds from config (degrees -> radians)
        try:
            _dist_m = float(getattr(self.params.preprocessing.gt_loop, 'dist_thresh_m', 0.2))
        except Exception:
            _dist_m = 0.2
        try:
            _ang_deg = float(getattr(self.params.preprocessing.gt_loop, 'angle_thresh_deg', 18.0))
        except Exception:
            _ang_deg = 18.0
        _ang_rad = _ang_deg * (np.pi / 180.0)

        if params.main.dataset == "td2":
            self.kf_data = TD2Keyframes(self.dataset_path, 
                                        kp_method=self.kp_method,
                                        split=self.split, 
                                        seqs=self.scenes, 
                                        cross_seq_loops=self.cross_seq_loops, 
                                        scene_wise=self.scene_wise,
                                        keyframe_stride=stride,
                                        dist_thresh=_dist_m,
                                        angle_thresh=_ang_rad)
        elif params.main.dataset == "nclt":
            self.kf_data = NCLTKeyframes(self.dataset_path, 
                                         kp_method=self.kp_method,
                                         split=self.split, 
                                         seqs=self.scenes, 
                                         scene_wise=self.scene_wise, 
                                         cross_seq_loops=self.cross_seq_loops,
                                         crop_params=params.data[params.main.dataset].crop_params)
        elif params.main.dataset == "RUT_RT":
            self.kf_data = TD2Keyframes(self.dataset_path, 
                                        kp_method=self.kp_method,
                                        split=self.split, 
                                        seqs=self.scenes, 
                                        cross_seq_loops=self.cross_seq_loops, 
                                        scene_wise=self.scene_wise,
                                        keyframe_stride=stride,
                                        dist_thresh=_dist_m,
                                        angle_thresh=_ang_rad)
        elif params.main.dataset == "HAUD":
            self.kf_data = TD2Keyframes(self.dataset_path, 
                                        kp_method=self.kp_method,
                                        split=self.split, 
                                        seqs=self.scenes, 
                                        cross_seq_loops=self.cross_seq_loops, 
                                        scene_wise=self.scene_wise,
                                        keyframe_stride=stride,
                                        dist_thresh=_dist_m,
                                        angle_thresh=_ang_rad)
        elif params.main.dataset == "HAUD1":
            self.kf_data = TD2Keyframes(self.dataset_path, 
                                        kp_method=self.kp_method,
                                        split=self.split, 
                                        seqs=self.scenes, 
                                        cross_seq_loops=self.cross_seq_loops, 
                                        scene_wise=self.scene_wise,
                                        keyframe_stride=stride,
                                        dist_thresh=_dist_m,
                                        angle_thresh=_ang_rad)

        # 一次性打印：按序列统计 raw vs after_stride 帧数（便于判断 topk 可用范围）
        try:
            raw_counts = getattr(self.kf_data, 'raw_counts_per_scene', {})
            aft_counts = getattr(self.kf_data, 'after_stride_counts_per_scene', {})
            if isinstance(raw_counts, dict) and isinstance(aft_counts, dict) and len(raw_counts) > 0:
                print("[Dataset Stats] per-sequence frames (raw -> after_stride):")
                rat = float(self.params.preprocessing.retrieval_ratio)
                for s in self.scenes:
                    key = str(s)
                    raw = int(raw_counts.get(key, 0))
                    aft = int(aft_counts.get(key, 0))
                    rec_k = max(1, int(np.ceil(rat * max(1, aft))))
                    print(f"  seq {key}: raw={raw}, after_stride={aft}, rec_topk≈{rec_k}")
        except Exception:
            pass

        self.kf_data.load_kp_descriptors(os.path.join(self.params.paths.project, "data")) 

        # 使用配置中的聚类簇数，确保与已缓存的 c_centers.pt 保持一致
        self.vlad = VLAD(num_clusters=self.params.preprocessing.kp[self.kp_method].vlad_clusters, 
                         desc_dim=self.desc_dim, 
                         dist_mode=self.params.preprocessing.kp[self.kp_method].vlad_dist_mode, 
                         vlad_mode=self.params.preprocessing.kp[self.kp_method].vlad_mode, 
                         cache_dir=os.path.join(params.paths.project, "data", params.main.dataset, self.kp_method))
        # 参照 LoopGNN Sec.3.1：仅加载聚类中心（不重新拟合），用于相似度检索与全局特征生成
        self.vlad.fit(train_descs=None)
        print("Loaded VLAD weights")
        
        self.global_descriptor_path = os.path.join(params.paths.project, "data", params.main.dataset, self.kp_method, f"{params.main.dataset}_{self.split}_global_descriptors.pt")
        if os.path.exists(self.global_descriptor_path) and not bool(getattr(params.main, 'recompute_desc', False)):
            print(f"Loading global descriptors for {self.split} set")
            self.kf_data.load_global_descriptors(self.global_descriptor_path)
        else:
            print(f"Generating global descriptors for {self.split} set")
            # 支持 scene_wise 情况：kp_descriptor_matrix 可能是按场景分的 dict，需要先按场景顺序拼接
            desc_mat = self.kf_data.kp_descriptor_matrix
            if isinstance(desc_mat, dict):
                # 按 sequences 中的场景顺序拼接，确保与后续索引一致
                desc_list = [desc_mat[i] for i in range(len(self.kf_data.sequences))]
                flat_desc = torch.cat(desc_list, dim=0).to(params.main.device)
            else:
                flat_desc = desc_mat.to(params.main.device)
            global_desc = self.vlad.generate_multi(flat_desc)
            self.kf_data.add_global_descriptors(global_desc, save_path=self.global_descriptor_path)
        
        self.global_edge_registry = {}
        
        # 遍历所有场景，基于 VLAD 相似度为每个关键帧采样邻域
        self.evaluated_kf_idcs = []

        # 通过 VLAD 检索采样邻域（dense_vlad_sim 仅保留每行前 top-k 的相似度）
        vlad_sim_path = f"data/{self.params.main.dataset}/{self.kp_method}/{self.params.main.dataset}_{self.split}_dense_vlad_sim.pt"
        if os.path.exists(vlad_sim_path) and not self.params.main.recompute_vlad_sim:
            print(f"Loading dense VLAD similarities for {self.split} set")
            self.dense_vlad_sim = torch.load(vlad_sim_path, weights_only=True).numpy()
            if self.scene_wise:
                self.evaluated_kf_idcs = list(range(sum([len(kfs) for kfs in self.kf_data.keyframes.values()])))    
            else:
                self.evaluated_kf_idcs = list(range(len(self.kf_data.keyframes)))
        else:
            if not self.scene_wise:
                print("Extracting dense VLAD similarities per scene. This might take a little, but gets cached for later use.")
                self.dense_vlad_sim = np.zeros((len(self.kf_data.keyframes), len(self.kf_data.keyframes)))
                total_kf = len(self.kf_data.keyframes)
                # 按 retrieval_ratio 仅检索每行前 top-k（Faiss GPU k-select 上限由工具函数处理）
                topk_req = max(1, int(np.ceil(self.params.preprocessing.retrieval_ratio * total_kf)))
                for i in tqdm.tqdm(range(total_kf), total=total_kf, desc="Sampling neighborhoods"):
                    # 先排除 vicinal 近邻，构造允许检索集合 allow
                    if self.remove_vicinal_kf and self.vicinal_window > 0:
                        w = int(self.vicinal_window)
                        lo = max(0, i - w)
                        hi = min(total_kf, i + w)
                        allow_left = np.arange(0, lo, dtype=np.int64)
                        allow_right = np.arange(hi, total_kf, dtype=np.int64)
                        allow = np.concatenate([allow_left, allow_right]) if allow_left.size + allow_right.size > 0 else np.arange(0, total_kf, dtype=np.int64)
                    else:
                        allow = np.arange(0, total_kf, dtype=np.int64)

                    dist, idcs = compute_cosine_sim(
                        qu=self.kf_data.global_desc[i],
                        db=self.kf_data.global_desc[allow],
                        norm_descs=True,
                        use_gpu=torch.cuda.is_available(),
                        k=topk_req,
                    )
                    # 将 allow 的局部索引映射回全局索引
                    idcs = allow[idcs.squeeze(0)]
                    dist = dist.squeeze(0)
                    self.dense_vlad_sim[i, idcs] = dist
                    self.evaluated_kf_idcs.append(i)
            
                torch.save(torch.from_numpy(self.dense_vlad_sim), vlad_sim_path)
            else:
                print("Extracting dense VLAD similarities across all considered scenes per split. This will take a while but gets cached for later use.")
                overall_num_keyframes = sum([len(kfs) for kfs in self.kf_data.keyframes.values()])
                self.dense_vlad_sim = np.zeros((overall_num_keyframes, overall_num_keyframes))
                # 计算逐场景累积偏移，与 global_desc 的拼接顺序一致，避免切片错位
                lens = [len(self.kf_data.keyframes[s]) for s in range(len(self.kf_data.sequences))]
                import numpy as _np
                cum_offsets = _np.cumsum([0] + lens).tolist()
                for scene_idx, scene in enumerate(self.kf_data.sequences):
                    scene_len = lens[scene_idx]
                    scene_idx_offset = cum_offsets[scene_idx]
                    scene_global_desc = self.kf_data.global_desc[scene_idx_offset:scene_idx_offset+scene_len]
                    assert scene_global_desc.shape[0] == scene_len, "Scene global desc shape mismatch length of scene"

                    # 场景内：按比例检索前 top-k
                    topk_req_scene = max(1, int(np.ceil(self.params.preprocessing.retrieval_ratio * scene_len)))
                    for i in tqdm.tqdm(range(scene_len), total=scene_len, desc="Sampling neighborhoods"):
                        # 场景内先排除 vicinal，再在合法集合里 top-k
                        if self.remove_vicinal_kf and self.vicinal_window > 0:
                            w = int(self.vicinal_window)
                            lo = max(0, i - w)
                            hi = min(scene_len, i + w)
                            allow_left = np.arange(0, lo, dtype=np.int64)
                            allow_right = np.arange(hi, scene_len, dtype=np.int64)
                            allow_local = np.concatenate([allow_left, allow_right]) if allow_left.size + allow_right.size > 0 else np.arange(0, scene_len, dtype=np.int64)
                        else:
                            allow_local = np.arange(0, scene_len, dtype=np.int64)

                        dist, idcs = compute_cosine_sim(
                            qu=scene_global_desc[i],
                            db=scene_global_desc[allow_local],
                            norm_descs=True,
                            use_gpu=torch.cuda.is_available(),
                            k=topk_req_scene,
                        )
                        # 映射回全局索引写入 dense_vlad_sim
                        idcs = allow_local[idcs.squeeze(0)] + scene_idx_offset
                        dist = dist.squeeze(0)
                        self.dense_vlad_sim[i + scene_idx_offset, idcs] = dist
                        self.evaluated_kf_idcs.append(i + scene_idx_offset)
                
                torch.save(torch.from_numpy(self.dense_vlad_sim), vlad_sim_path)
        print("Done with extracting neighborhoods")

        if self.scene_wise and not self.cross_seq_loops:
            self.scene_vlad_sim = dict()
            for scene_idx in np.unique(self.kf_data.sample2scene):
                scene_filter = self.kf_data.sample2scene == scene_idx
                self.scene_vlad_sim[scene_idx] = self.dense_vlad_sim[scene_filter, :][:,scene_filter]

            # 建立“全局索引→场景内局部索引”映射，避免依赖可能失效的 scene_idx_offsets
            self.global2local = np.empty(len(self.kf_data.sample2scene), dtype=np.int64)
            self.scene_global_indices = {}
            for scene_idx in np.unique(self.kf_data.sample2scene):
                gidxs = np.nonzero(self.kf_data.sample2scene == scene_idx)[0]
                self.scene_global_indices[scene_idx] = gidxs
                # local index 为该场景内的相对位置；便于 __getitem__ O(1) 查询
                self.global2local[gidxs] = np.arange(len(gidxs), dtype=np.int64)


    def __len__(self):
        # 返回可被 DataLoader 迭代的样本数量（与 dense_vlad_sim 构建时记录一致）
        return len(self.evaluated_kf_idcs)

    def __getitem__(self, idx):
        """
        取样：给定全局索引 idx，返回一个 PyG Data（一个邻域小图）。
        - 节点：查询帧及其前 top-k 高相似度邻居；
        - 边：邻域节点两两连边（去自环）；
        - 特征：边相似度、相对位姿；
        - 标签：是否真回环；同时标记与查询相关的边（query_edges）。
        """

        edge_list, edge_feat_list, global_edge_list, edge_gt_list, edge_rel_poses = list(), list(), list(), list(), list()
        pot_loop_edges, query_edges = list(), list()

        if self.scene_wise and not self.cross_seq_loops:
            scene_idx = self.kf_data.sample2scene[idx]
            # Use robust global->local mapping instead of offsets
            try:
                local_idx = int(self.global2local[idx])
            except Exception:
                # Fallback: compute on the fly (slower but safe)
                gidxs = np.nonzero(self.kf_data.sample2scene == scene_idx)[0]
                local_idx = int(np.where(gidxs == idx)[0][0])

            # Given the idx of the query frame, extract the top-k similar frames
            scene_len = len(self.kf_data.keyframes[scene_idx])
            topk = min(int(self.params.preprocessing.retrieval_ratio * scene_len), 1000)
            # 允许集合大小（vicinal 抑制后）
            if self.remove_vicinal_kf and self.vicinal_window > 0:
                w = int(self.vicinal_window)
                lo = max(0, local_idx - w)
                hi = min(scene_len, local_idx + w)
                allow_left = np.arange(0, lo, dtype=np.int64)
                allow_right = np.arange(hi, scene_len, dtype=np.int64)
                allow_local = np.concatenate([allow_left, allow_right]) if allow_left.size + allow_right.size > 0 else np.arange(0, scene_len, dtype=np.int64)
            else:
                allow_local = np.arange(0, scene_len, dtype=np.int64)
            neighborhood_ind = np.argpartition(self.scene_vlad_sim[scene_idx][local_idx, :], topk)[-topk:]
            neighborhood_ind = np.append(neighborhood_ind, local_idx)
            target_topk = int(topk)
            allow_size = int(len(allow_local))
        else:
            topk = min(int(self.params.preprocessing.retrieval_ratio * len(self.kf_data.keyframes)), 1000)
            scene_idx = self.kf_data.sample2scene[idx]
            scene_filter = self.kf_data.sample2scene == scene_idx if not self.cross_seq_loops else np.ones(len(self.kf_data.keyframes), dtype=bool)
            # 候选采样：取与查询同场景（或全局）的高相似度前 top-k，作为邻域节点
            neighborhood_ind = np.argpartition(self.dense_vlad_sim[idx, scene_filter], topk)[-topk:]

            # if not considering cross-seq edges, translate indices based on scene-wise offsets
            if not self.cross_seq_loops:
                neighborhood_ind = neighborhood_ind + self.kf_data.scene_idx_offsets[scene_idx]
            neighborhood_ind = np.append(neighborhood_ind, idx)
            # 估计允许集合大小（按场景长度与 vicinal 窗口近似计算）
            if not self.cross_seq_loops:
                gidxs = np.nonzero(self.kf_data.sample2scene == scene_idx)[0]
                scene_len = int(len(gidxs))
                # local idx within scene
                try:
                    local_idx = int(np.where(gidxs == idx)[0][0])
                except Exception:
                    local_idx = 0
                if self.remove_vicinal_kf and self.vicinal_window > 0:
                    w = int(self.vicinal_window)
                    lo = max(0, local_idx - w)
                    hi = min(scene_len, local_idx + w)
                    allow_left = np.arange(0, lo, dtype=np.int64)
                    allow_right = np.arange(hi, scene_len, dtype=np.int64)
                    allow_local = np.concatenate([allow_left, allow_right]) if allow_left.size + allow_right.size > 0 else np.arange(0, scene_len, dtype=np.int64)
                else:
                    allow_local = np.arange(0, scene_len, dtype=np.int64)
                target_topk = int(min(int(self.params.preprocessing.retrieval_ratio * scene_len), 1000))
                allow_size = int(len(allow_local))
            else:
                target_topk = int(topk)
                allow_size = int(len(self.kf_data.keyframes))

        sorted_indices = np.sort(neighborhood_ind)
        diffs = np.diff(sorted_indices)
        cluster_boundaries = np.where(diffs > 1)[0]
        clusters = np.split(sorted_indices, cluster_boundaries + 1)
        
        # 将连续索引划分为簇（相邻帧为同簇），用于设置 pot_loop_edges（跨簇=1，同簇=0）
        cluster_dict = {}
        for i, cluster in enumerate(clusters):
            for node in cluster.tolist():
                cluster_dict[node] = i

        # 基于邻域节点创建完全有向图（去自环）
        if self.scene_wise:
            # 场景内版本
            for i_rel, i in enumerate(neighborhood_ind):
                for j_rel, j in enumerate(neighborhood_ind):
                    if i != j:
                        # global_edge_list.append([i, j])
                        edge_list.append([i_rel, j_rel])
                        edge_feat_list.append(float(self.scene_vlad_sim[scene_idx][i, j]))
                        edge_gt_list.append(self.kf_data.gt_loop_matrix[scene_idx][i, j])
                        edge_rel_poses.append(torch.from_numpy(self.kf_data.compute_rel_trafo_scene(i, j, scene_idx)))
                        if cluster_dict[i] == cluster_dict[j]:
                            pot_loop_edges.append(0)
                        else:    
                            pot_loop_edges.append(1)

                        # 标记与查询节点相连的边，训练/评估中可对其单独加权
                        if i == local_idx or j == local_idx:
                            query_edges.append(1)
                        else:
                            query_edges.append(0)

            node_feats = self.kf_data.kp_descriptor_matrix[scene_idx][neighborhood_ind, :, :].reshape(-1, 
                                                                                                     self.params.preprocessing.kp[self.kp_method].num_kp * self.params.preprocessing.kp[self.kp_method].desc_dim)
            node_poses = self.kf_data.pose_matrix[scene_idx][neighborhood_ind, :, :].reshape(-1, 4*4)
            node_kps = self.kf_data.kp_matrix[scene_idx][neighborhood_ind, :, :].reshape(-1, self.params.preprocessing.kp[self.kp_method].num_kp*2)
            

        else:
            # 全局版本
            for i_rel, i in enumerate(neighborhood_ind):
                for j_rel, j in enumerate(neighborhood_ind):
                    if i != j:
                        global_edge_list.append([i, j])
                        edge_list.append([i_rel, j_rel])
                        edge_feat_list.append(float(self.dense_vlad_sim[i, j]))
                        edge_gt_list.append(self.kf_data.gt_loop_matrix[i, j])
                        edge_rel_poses.append(torch.from_numpy(self.kf_data.compute_rel_trafo(i, j)))
                        if cluster_dict[i] == cluster_dict[j]:
                            pot_loop_edges.append(0)
                        else:    
                            pot_loop_edges.append(1)

                        if i == idx or j == idx:
                            query_edges.append(1)
                        else:
                            query_edges.append(0)

            node_feats = self.kf_data.kp_descriptor_matrix[neighborhood_ind, :, :].reshape(-1, self.params.preprocessing.kp[self.kp_method].num_kp * self.desc_dim)
            node_poses = self.kf_data.pose_matrix[neighborhood_ind, :, :].reshape(-1, 4*4)
            node_kps = self.kf_data.kp_matrix[neighborhood_ind, :, :].reshape(-1, self.params.preprocessing.kp[self.kp_method].num_kp*2)

        edge_feats = torch.tensor(edge_feat_list, dtype=torch.float32).unsqueeze(1)
        edge_gt = torch.tensor(edge_gt_list, dtype=torch.int32).contiguous()
        edges = torch.tensor(edge_list, dtype=torch.long).contiguous().T
        edge_rel_poses = torch.cat(edge_rel_poses).reshape(-1, 4*4).to(torch.float32)
        pot_loop_edges = torch.tensor(pot_loop_edges, dtype=torch.int32).contiguous()
        query_edges = torch.tensor(query_edges, dtype=torch.int32).contiguous()

        nbr_final_size = int(len(np.unique(neighborhood_ind)))

        data = torch_geometric.data.Data(node_feats=node_feats,
                                        node_kps=node_kps,
                                        node_poses=node_poses,
                                        edge_index=edges,
                                        edge_attr=edge_feats,
                                        rel_poses=edge_rel_poses,
                                        pot_loop_edges=pot_loop_edges,
                                        query_edges=query_edges,
                                        y=edge_gt,
                                        target_topk=torch.tensor([target_topk], dtype=torch.int32),
                                        allow_size=torch.tensor([allow_size], dtype=torch.int32),
                                        nbr_final_size=torch.tensor([nbr_final_size], dtype=torch.int32),
                                        #  batch_idx=idx,
                                        )
            
        return data
