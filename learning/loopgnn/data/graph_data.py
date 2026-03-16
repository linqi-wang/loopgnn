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
    """Characterizes a graph dataset to torch geometric."""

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

        if params.main.dataset == "td2":
            self.kf_data = TD2Keyframes(self.dataset_path, 
                                        kp_method=self.kp_method,
                                        split=self.split, 
                                        seqs=self.scenes, 
                                        cross_seq_loops=self.cross_seq_loops, 
                                        scene_wise=self.scene_wise)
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
                                        scene_wise=self.scene_wise)
        elif params.main.dataset == "HAUD":
            self.kf_data = TD2Keyframes(self.dataset_path, 
                                        kp_method=self.kp_method,
                                        split=self.split, 
                                        seqs=self.scenes, 
                                        cross_seq_loops=self.cross_seq_loops, 
                                        scene_wise=self.scene_wise)
        elif params.main.dataset == "HAUD1":
            self.kf_data = TD2Keyframes(self.dataset_path, 
                                        kp_method=self.kp_method,
                                        split=self.split, 
                                        seqs=self.scenes, 
                                        cross_seq_loops=self.cross_seq_loops, 
                                        scene_wise=self.scene_wise)

        self.kf_data.load_kp_descriptors(os.path.join(self.params.paths.project, "data")) 

        # Use cluster count from config to stay consistent with cached c_centers.pt
        self.vlad = VLAD(num_clusters=self.params.preprocessing.kp[self.kp_method].vlad_clusters, 
                         desc_dim=self.desc_dim, 
                         dist_mode=self.params.preprocessing.kp[self.kp_method].vlad_dist_mode, 
                         vlad_mode=self.params.preprocessing.kp[self.kp_method].vlad_mode, 
                         cache_dir=os.path.join(params.paths.project, "data", params.main.dataset, self.kp_method))
        # Following LoopGNN Sec. 3.1, pre-compute VLAD similarities for top-k loop candidates.
        self.vlad.fit(train_descs=None)
        print("Loaded VLAD weights")
        
        self.global_descriptor_path = os.path.join(params.paths.project, "data", params.main.dataset, self.kp_method, f"{params.main.dataset}_{self.split}_global_descriptors.pt")
        if os.path.exists(self.global_descriptor_path):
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
        
        # go through all scenes and create highly connected cliques, through VLAD
        self.evaluated_kf_idcs = []

        # sample neighborhoods through VLAD retrieval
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
                # request only the top-k neighbors according to retrieval_ratio (GPU k-select cap handled in utility)
                topk_req = max(1, int(np.ceil(self.params.preprocessing.retrieval_ratio * total_kf)))
                for i in tqdm.tqdm(range(total_kf), total=total_kf, desc="Sampling neighborhoods"):
                    dist, idcs = compute_cosine_sim(qu=self.kf_data.global_desc[i],
                                            db=self.kf_data.global_desc,
                                            norm_descs=True, use_gpu=torch.cuda.is_available(), k=topk_req)
                    self.dense_vlad_sim[i, idcs] = dist
                    # self.dense_vlad_sim[idcs, i] = dist
                    
                    # remove immediate neighbors to focus on more diverse correspondences
                    if self.remove_vicinal_kf:
                        self.dense_vlad_sim[i, i-20:i+20] = 0.0
                    self.evaluated_kf_idcs.append(i)
            
                torch.save(torch.from_numpy(self.dense_vlad_sim), vlad_sim_path)
            else:
                print("Extracting dense VLAD similarities across all considered scenes per split. This will take a while but gets cached for later use.")
                overall_num_keyframes = sum([len(kfs) for kfs in self.kf_data.keyframes.values()])
                self.dense_vlad_sim = np.zeros((overall_num_keyframes, overall_num_keyframes))
                # TODO: needs adaptation to scene-wise / non-scene-wise case
                for scene_idx, scene in enumerate(self.kf_data.sequences):
                    scene_len = len(self.kf_data.keyframes[scene_idx])
                    scene_idx_offset = self.kf_data.scene_idx_offsets[scene_idx]
                    scene_global_desc = self.kf_data.global_desc[0+scene_idx_offset:scene_len+scene_idx_offset]
                    assert scene_global_desc.shape[0] == scene_len, "Scene global desc shape mismatch length of scene"

                    # per-scene top-k according to retrieval_ratio
                    topk_req_scene = max(1, int(np.ceil(self.params.preprocessing.retrieval_ratio * scene_len)))
                    for i in tqdm.tqdm(range(scene_len), total=scene_len, desc="Sampling neighborhoods"):
                        dist, idcs = compute_cosine_sim(qu=scene_global_desc[i],
                                                db=scene_global_desc,
                                                norm_descs=True, use_gpu=torch.cuda.is_available(), k=topk_req_scene)
                        self.dense_vlad_sim[i+scene_idx_offset, idcs+scene_idx_offset] = dist
                        
                        # remove immediate neighbors to focus on more diverse correspondences
                        if self.remove_vicinal_kf:
                            self.dense_vlad_sim[i+scene_idx_offset, i-20+scene_idx_offset:i+20+scene_idx_offset] = 0.0
                        self.evaluated_kf_idcs.append(i+scene_idx_offset)
                
                torch.save(torch.from_numpy(self.dense_vlad_sim), vlad_sim_path)
        print("Done with extracting neighborhoods")

        if self.scene_wise and not self.cross_seq_loops:
            self.scene_vlad_sim = dict()
            for scene_idx in np.unique(self.kf_data.sample2scene):
                scene_filter = self.kf_data.sample2scene == scene_idx
                self.scene_vlad_sim[scene_idx] = self.dense_vlad_sim[scene_filter, :][:,scene_filter]


    def __len__(self):
        return len(self.evaluated_kf_idcs)

    def __getitem__(self, idx):
        """
        Source a batch by index
        Args:
            idx: some index used by dataloader to identify a batch

        Returns:
            data: torch_geometric.data.Data (one batch of multiple frames, not a batch of batches in the torch sense)
        """

        edge_list, edge_feat_list, global_edge_list, edge_gt_list, edge_rel_poses = list(), list(), list(), list(), list()
        pot_loop_edges, query_edges = list(), list()

        if self.scene_wise and not self.cross_seq_loops:
            scene_idx = self.kf_data.sample2scene[idx]
            local_idx = idx - self.kf_data.scene_idx_offsets[scene_idx]

            # Given the idx of the query frame, extract the top-k similar frames
            topk = min(int(self.params.preprocessing.retrieval_ratio * len(self.kf_data.keyframes[scene_idx])), 1000)
            neighborhood_ind = np.argpartition(self.scene_vlad_sim[scene_idx][local_idx, :], topk)[-topk:]
            neighborhood_ind = np.append(neighborhood_ind, local_idx)
        else:
            topk = min(int(self.params.preprocessing.retrieval_ratio * len(self.kf_data.keyframes)), 1000)
            scene_idx = self.kf_data.sample2scene[idx]
            scene_filter = self.kf_data.sample2scene == scene_idx if not self.cross_seq_loops else np.ones(len(self.kf_data.keyframes), dtype=bool)
            # Reproduces the candidate mining strategy from LoopGNN Sec. 3.1 by retrieving
            # high-similarity frames before constructing the interaction graph.
            neighborhood_ind = np.argpartition(self.dense_vlad_sim[idx, scene_filter], topk)[-topk:]

            # if not considering cross-seq edges, translate indices based on scene-wise offsets
            if not self.cross_seq_loops:
                neighborhood_ind = neighborhood_ind + self.kf_data.scene_idx_offsets[scene_idx]
            neighborhood_ind = np.append(neighborhood_ind, idx)

        sorted_indices = np.sort(neighborhood_ind)
        diffs = np.diff(sorted_indices)
        cluster_boundaries = np.where(diffs > 1)[0]
        clusters = np.split(sorted_indices, cluster_boundaries + 1)
        
        # assign nodes to clusters
        cluster_dict = {}
        for i, cluster in enumerate(clusters):
            for node in cluster.tolist():
                cluster_dict[node] = i

        # create interconnected graph among query_idx and its closest neighbors
        if self.scene_wise:
            # do this per scene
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

                        # mark edges incident to the query node (local index)
                        if i == local_idx or j == local_idx:
                            query_edges.append(1)
                        else:
                            query_edges.append(0)

            node_feats = self.kf_data.kp_descriptor_matrix[scene_idx][neighborhood_ind, :, :].reshape(-1, 
                                                                                                      self.params.preprocessing.kp[self.kp_method].num_kp * self.params.preprocessing.kp[self.kp_method].desc_dim)
            node_poses = self.kf_data.pose_matrix[scene_idx][neighborhood_ind, :, :].reshape(-1, 4*4)
            node_kps = self.kf_data.kp_matrix[scene_idx][neighborhood_ind, :, :].reshape(-1, self.params.preprocessing.kp[self.kp_method].num_kp*2)
            

        else:
            # perform this globally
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

        data = torch_geometric.data.Data(node_feats=node_feats,
                                        node_kps=node_kps,
                                        node_poses=node_poses,
                                        edge_index=edges,
                                        edge_attr=edge_feats,
                                        rel_poses=edge_rel_poses,
                                        pot_loop_edges=pot_loop_edges,
                                        query_edges=query_edges,
                                        y=edge_gt,
                                        #  batch_idx=idx,
                                        )
            
        return data
