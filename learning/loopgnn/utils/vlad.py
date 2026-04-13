""" 
Adapted from AnyLoc (https://github.com/AnyLoc/AnyLoc/blob/a9fda68c55083f765b019df148a1b67614f90ee2/utilities.py#L624), 2025.

本模块实现传统 VLAD（Vector of Locally Aggregated Descriptors）聚合流程，
提供从局部描述子构建全局向量、缓存聚类中心、支持软/硬分配等功能。
相比 `models/netvlad.py` 的差异：
- 这里是非神经网络版，实现离线聚类 + VLAD 编码；
- 支持预计算缓存与多种距离度量，便于在工具脚本中复用。
"""
import os
import random
from typing import List, Literal, Tuple, Union

import einops as ein
import faiss
import faiss.contrib.torch_utils
import fast_pytorch_kmeans as fpk
import numpy as np
import torch
import tqdm
import transformers as hft
from PIL import Image
from torch import nn
from torch.nn import functional as F


class VLAD:
    """
        An implementation of VLAD algorithm given database and query
        descriptors.
        
        Constructor arguments:
        - num_clusters:     Number of cluster centers for VLAD
        - desc_dim:         Descriptor dimension. If None, then it is
                            inferred when running `fit` method.
        - intra_norm:       If True, intra normalization is applied
                            when constructing VLAD
        - norm_descs:       If True, the given descriptors are 
                            normalized before training and predicting 
                            VLAD descriptors. Different from the
                            `intra_norm` argument.
        - dist_mode:        Distance mode for KMeans clustering for 
                            vocabulary (not residuals). Must be in 
                            {'euclidean', 'cosine'}.
        - vlad_mode:        Mode for descriptor assignment (to cluster
                            centers) in VLAD generation. Must be in
                            {'soft', 'hard'}
        - soft_temp:        Temperature for softmax (if 'vald_mode' is
                            'soft') for assignment
        - cache_dir:        Directory to cache the VLAD vectors. If
                            None, then no caching is done. If a str,
                            then it is assumed as the folder path. Use
                            absolute paths.
        
        Notes:
        - Arandjelovic, Relja, and Andrew Zisserman. "All about VLAD."
            Proceedings of the IEEE conference on Computer Vision and 
            Pattern Recognition. 2013.
    """
    # 说明：
    # 本类在训练/推理阶段承担“把一张图的局部描述子聚合成一个全局向量”的工作。
    # 典型流程：
    #   1) fit()：用训练集的局部描述子做 KMeans 聚类，得到聚类中心（视觉词典）。
    #   2) generate_res_vec()：计算每个描述子到各聚类中心的残差（q-c）。
    #   3) generate()：按 hard/soft 分配，把同一簇的残差向量相加得到 VLAD；最后 L2 归一化。
    #   4) generate_multi() / fit_and_generate()：批量处理多张图并堆叠结果。
    # 设计目标：在保证数值稳定的同时，减少磁盘与显存的搬运开销；因此增加了设备对齐逻辑与磁盘缓存。
    def __init__(self, num_clusters: int, 
                desc_dim: Union[int, None]=None, 
                intra_norm: bool=True, norm_descs: bool=True, 
                dist_mode: str="cosine", vlad_mode: str="hard", 
                soft_temp: float=1.0, 
                cache_dir: Union[str,None]=None) -> None:
        # num_clusters：聚类中心（视觉词汇）数量，决定 VLAD 向量长度。
        # desc_dim：单个局部描述子的维度。如果不传，会在 fit 阶段自动推断。
        # intra_norm：是否对每个聚类分量执行 “intra-normalization”，降低主导聚类影响。
        # norm_descs：构建词汇时是否将输入描述子 L2 归一化。
        # dist_mode：KMeans 的距离度量方式，可选 'cosine' 或 'euclidean'。
        # vlad_mode：VLAD 聚合时的分配策略，'hard' 表示硬分配，'soft' 表示 softmax 权重。
        # soft_temp：softmax 温度，数值越小越接近硬分配。
        # cache_dir：缓存目录，用于保存聚类中心和中间特征，避免重复训练。
        self.num_clusters = num_clusters
        self.desc_dim = desc_dim
        self.intra_norm = intra_norm
        self.norm_descs = norm_descs
        self.mode = dist_mode
        self.vlad_mode = str(vlad_mode).lower()
        assert self.vlad_mode in ['soft', 'hard']
        self.soft_temp = soft_temp
        # Set in the training phase
        self.c_centers = None
        self.kmeans = None
        # Set the caching
        self.cache_dir = cache_dir
        if self.cache_dir is not None:
            # 将用户传入的路径展开为绝对路径，并在必要时创建目录。
            self.cache_dir = os.path.abspath(os.path.expanduser(
                    self.cache_dir))
            if not os.path.exists(self.cache_dir):
                os.makedirs(self.cache_dir)
                print(f"Created cache directory: {self.cache_dir}")
            else:
                print("Warning: Cache directory already exists: " \
                        f"{self.cache_dir}")
        else:
            print("VLAD caching is disabled.")
    
    def can_use_cache_vlad(self):
        """
            Checks if the cache directory is a valid cache directory.
            For it to be valid, it must exist and should at least
            include the cluster centers file.
            
            Returns:
            - True if the cache directory is valid
            - False if 
                - the cache directory doesn't exist
                - exists but doesn't contain the cluster centers
                - no caching is set in constructor
        """
        # 该函数主要用于快速判断是否可以跳过重新聚类，直接加载历史 c_centers。
        if self.cache_dir is None:
            return False
        if not os.path.exists(self.cache_dir):
            return False
        if os.path.exists(f"{self.cache_dir}/c_centers.pt"):
            return True
        else:
            return False
    
    def can_use_cache_ids(self, 
                cache_ids: Union[List[str], str, None],
                only_residuals: bool=False) -> bool:
        """
            Checks if the given cache IDs exist in the cache directory
            and returns True if all of them exist.
            The cache is stored in the following files:
            - c_centers.pt:     Cluster centers
            - `cache_id`_r.pt:  Residuals for VLAD
            - `cache_id`_l.pt:  Labels for VLAD (hard assignment)
            - `cache_id`_s.pt:  Soft assignment for VLAD
            
            The function returns False if cache cannot be used or if
            any of the cache IDs are not found. If all cache IDs are
            found, then True is returned.
            
            This function is mainly for use outside the VLAD class.
        """
        # cache_id 对应一次 VLAD 运行的标识，例如某个数据集子集的特征。
        # 如果全部缓存文件存在，就可以直接加载 residuals / labels，节省大量时间。
        if not self.can_use_cache_vlad():
            return False
        if cache_ids is None:
            return False
        if isinstance(cache_ids, str):
            cache_ids = [cache_ids]
        for cache_id in cache_ids:
            # `_r.pt`：存储残差向量，VLAD 核心数据。
            if not os.path.exists(
                    f"{self.cache_dir}/{cache_id}_r.pt"):
                return False
            if self.vlad_mode == "hard" and not os.path.exists(
                    f"{self.cache_dir}/{cache_id}_l.pt") and not \
                        only_residuals:
                # 硬分配模式下需要标签文件（每个描述子所属的聚类）。
                return False
            if self.vlad_mode == "soft" and not os.path.exists(
                    f"{self.cache_dir}/{cache_id}_s.pt") and not \
                        only_residuals:
                # 软分配模式下需要 soft assignment 权重。
                return False
        return True
    
    # Generate cluster centers
    def fit(self, train_descs: Union[np.ndarray, torch.Tensor, None]):
        """
            Using the training descriptors, generate the cluster 
            centers (vocabulary). Function expects all descriptors in
            a single list (see `fit_and_generate` for a batch of 
            images).
            If the cache directory is valid, then retrieves cluster
            centers from there (the `train_descs` are ignored). 
            Otherwise, stores the cluster centers in the cache 
            directory (if using caching).
            
            Parameters:
            - train_descs:  Training descriptors of shape 
                            [num_train_desc, desc_dim]. If None, then
                            caching should be valid (else ValueError).
        """
        # 功能：训练 VLAD 的聚类中心（视觉词典）。
        # - 若 cache_dir 下已有 c_centers.pt，则直接加载并复用（保持与缓存一致）。
        # - 否则用 fast_pytorch_kmeans 拟合聚类中心并保存。
        # Clustering to create vocabulary
        # fast_pytorch_kmeans 提供 GPU 加速的 KMeans 实现。
        self.kmeans = fpk.KMeans(self.num_clusters, mode=self.mode)
        # Check if cache exists
        if self.can_use_cache_vlad():
            print("Using cached cluster centers:", 
                    f"{self.cache_dir}/c_centers.pt")
            self.c_centers = torch.load(
                    f"{self.cache_dir}/c_centers.pt")
            self.kmeans.centroids = self.c_centers
            if self.desc_dim is None:
                self.desc_dim = self.c_centers.shape[1]
                print(f"Desc dim set to {self.desc_dim}")
        else:
            if train_descs is None:
                raise ValueError("No training descriptors given")
            if type(train_descs) == np.ndarray:
                # 若输入为 numpy，先转换为 float32 torch.Tensor，便于 KMeans 使用。
                train_descs = torch.from_numpy(train_descs).\
                    to(torch.float32)
            if self.desc_dim is None:
                self.desc_dim = train_descs.shape[1]
            if self.norm_descs:
                # 根据配置对描述子做 L2 归一化，保证聚类时仅关注方向信息。
                train_descs = F.normalize(train_descs)
            self.kmeans.fit(train_descs)
            self.c_centers = self.kmeans.centroids
            print("Cluster centers generated")
            if self.cache_dir is not None:
                print("Caching cluster centers")
                # 以 torch.save 形式持久化，下次初始化时可直接加载。
                torch.save(self.c_centers, 
                        f"{self.cache_dir}/c_centers.pt")
    
    def fit_and_generate(self, 
                train_descs: Union[np.ndarray, torch.Tensor]) \
                -> torch.Tensor:
        """
            Given a batch of descriptors over images, `fit` the VLAD
            and generate the global descriptors for the training
            images. Use only when there are a fixed number of 
            descriptors in each image.
            
            Parameters:
            - train_descs:  Training image descriptors of shape
                            [num_imgs, num_descs, desc_dim]. There are
                            'num_imgs' images, each image has 
                            'num_descs' descriptors and each 
                            descriptor is 'desc_dim' dimensional.
            
            Returns:
            - train_vlads:  The VLAD vectors of all training images.
                            Shape: [num_imgs, num_clusters*desc_dim]
        """
        # 功能：一步完成“拟合 + 批量生成”。
        # - 先把所有图片的局部描述子展平（n*k, d）去拟合聚类中心；
        # - 再逐图 generate()，堆叠成 [n_img, C*D]。
        # Generate vocabulary
        # 首先将所有图像的描述子展平到同一列表，再调用 fit 构建聚类中心。
        all_descs = ein.rearrange(train_descs, "n k d -> (n k) d")
        self.fit(all_descs)
        # For each image, stack VLAD
        # 对每张图像单独执行 generate，并堆叠为 [num_imgs, num_clusters*desc_dim]。
        return torch.stack([self.generate(tr) for tr in train_descs])
    
    def generate(self, query_descs: Union[np.ndarray, torch.Tensor],
                cache_id: Union[str, None]=None) -> torch.Tensor:
        """
            Given the query descriptors, generate a VLAD vector. Call
            `fit` before using this method. Use this for only single
            images and with descriptors stacked. Use function
            `generate_multi` for multiple images.
            
            Parameters:
            - query_descs:  Query descriptors of shape [n_q, desc_dim]
                            where 'n_q' is number of 'desc_dim' 
                            dimensional descriptors in a query image.
            - cache_id:     If not None, then the VLAD vector is
                            constructed using the residual and labels
                            from this file.
            
            Returns:
            - n_vlas:   Normalized VLAD: [num_clusters*desc_dim]
        """
        # 功能：对“单张图”的局部描述子构建 VLAD 向量。
        # 关键步骤：
        #  - generate_res_vec() 得到残差张量 residuals[q, c, d]；
        #  - hard/soft 两种分配策略把残差在簇内求和；
        #  - 最后返回 C*D 的一维向量（默认经过 intra-norm）。
        residuals = self.generate_res_vec(query_descs, cache_id)
        # 准备用于聚类分配/相似度计算的浮点描述子（不影响上游传入的对象）
        if isinstance(query_descs, np.ndarray):
            qdesc = torch.from_numpy(query_descs).to(torch.float32)
        else:
            qdesc = query_descs
            if not torch.is_floating_point(qdesc):
                qdesc = qdesc.to(torch.float32)
        # Un-normalized VLAD vector: [c*d,]
        # 这里使用扁平向量存储每个聚类的累积残差，后续会按照 (cluster, dim) 块填充。
        un_vlad = torch.zeros(self.num_clusters * self.desc_dim)
        if self.vlad_mode == 'hard':
            # 硬分配：每个 q 选择距离最近的聚类中心 c，累加 residuals[q, c, :]
            # Get labels for assignment of descriptors
            if cache_id is not None and self.can_use_cache_vlad() \
                    and os.path.isfile(
                        f"{self.cache_dir}/{cache_id}_l.pt"):
                labels = torch.load(
                        f"{self.cache_dir}/{cache_id}_l.pt")
            else:
                labels = self.kmeans.predict(qdesc)   # [q]
                # 将每个描述子分配到最邻近的聚类中心。
                if cache_id is not None and self.can_use_cache_vlad():
                    torch.save(labels, 
                            f"{self.cache_dir}/{cache_id}_l.pt")
            # Create VLAD from residuals and labels
            # used_clusters = set(labels.numpy())
            used_clusters = labels.unique()
            for k in used_clusters:
                # Sum of residuals for the descriptors in the cluster
                #  Shape:[q, c, d]  ->  [q', d] -> [d]
                cd_sum = residuals[labels==k,k].sum(dim=0)
                if self.intra_norm:
                    # intra_norm: 对每个聚类内部做 L2 归一化，避免大 cluster 影响过大。
                    cd_sum = F.normalize(cd_sum, dim=0)
                un_vlad[k*self.desc_dim:(k+1)*self.desc_dim] = cd_sum
        else:       # Soft cluster assignment
            # 软分配：用 cos 相似度经 softmax 得到 [q, c] 权重，再加权 residuals 后按 c 求和。
            # Cosine similarity: 1 = close, -1 = away
            if cache_id is not None and self.can_use_cache_vlad() \
                    and os.path.isfile(
                        f"{self.cache_dir}/{cache_id}_s.pt"):
                soft_assign = torch.load(
                        f"{self.cache_dir}/{cache_id}_s.pt")
            else:
                cos_sims = F.cosine_similarity( # [q, c]
                        ein.rearrange(qdesc, "q d -> q 1 d"), 
                        ein.rearrange(self.c_centers, "c d -> 1 c d"), 
                        dim=2)
                # 温度越低，softmax 越尖锐；越高则越平均。
                soft_assign = F.softmax(self.soft_temp*cos_sims, 
                        dim=1)
                if cache_id is not None and self.can_use_cache_vlad():
                    torch.save(soft_assign, 
                            f"{self.cache_dir}/{cache_id}_s.pt")
            # Soft assignment scores (as probabilities): [q, c]
            for k in range(0, self.num_clusters):
                w = ein.rearrange(soft_assign[:, k], "q -> q 1 1")
                # Sum of residuals for all descriptors (for cluster k)
                cd_sum = ein.rearrange(w * residuals, 
                            "q c d -> (q c) d").sum(dim=0)  # [d]
                if self.intra_norm:
                    cd_sum = F.normalize(cd_sum, dim=0)
                un_vlad[k*self.desc_dim:(k+1)*self.desc_dim] = cd_sum
        # Normalize the VLAD vector
        # 最后一步将拼接后的向量整体 L2 归一化，得到最终全局描述子。
        n_vlad = F.normalize(un_vlad, dim=0)
        return n_vlad
    
    def generate_multi(self, 
            multi_query: Union[np.ndarray, torch.Tensor, list],
            cache_ids: Union[List[str], None]=None) \
            -> Union[torch.Tensor, list]:
        """
            Given query descriptors from multiple images, generate
            the VLAD for them.
            
            Parameters:
            - multi_query:  Descriptors of shape [n_imgs, n_kpts, d]
                            There are 'n_imgs' and each image has
                            'n_kpts' keypoints, with 'd' dimensional
                            descriptor each. If a List (can then have
                            different number of keypoints in each 
                            image), then the result is also a list.
            - cache_ids:    Cache IDs for the VLAD vectors. If None,
                            then no caching is done (stored or 
                            retrieved). If a list, then the length
                            should be 'n_imgs' (one per image).
            
            Returns:
            - multi_res:    VLAD descriptors for the queries
        """
        if cache_ids is None:
            # 若未指定 cache_ids，则与输入列表长度匹配，默认为 None（不缓存）。
            cache_ids = [None] * len(multi_query)
        res = []
        for (q, c) in zip(multi_query, cache_ids):   
            # 逐个图像调用 generate，可以根据 cache_id 命中缓存。
            res.append(self.generate(q, c))
        # res = [self.generate(q, c) \
        #         for (q, c) in zip(multi_query, cache_ids)]
        try:    # Most likely pytorch
            res = torch.stack(res)
        except TypeError:
            try:    # Otherwise numpy
                res = np.stack(res)
            except TypeError:
                # 若输入长度不齐（例如每张图像的描述子数量不同），保持列表形式返回。
                pass    # Let it remain as a list
        return res
    
    def generate_res_vec(self, 
                query_descs: Union[np.ndarray, torch.Tensor],
                cache_id: Union[str, None]=None) -> torch.Tensor:
        """
            Given the query descriptors, generate a VLAD vector. Call
            `fit` before using this method. Use this for only single
            images and with descriptors stacked. Use function
            `generate_multi` for multiple images.
            
            Parameters:
            - query_descs:  Query descriptors of shape [n_q, desc_dim]
                            where 'n_q' is number of 'desc_dim' 
                            dimensional descriptors in a query image.
            - cache_id:     If not None, then the VLAD vector is
                            constructed using the residual and labels
                            from this file.
            
            Returns:
            - residuals:    Residual vector: shape [n_q, n_c, d]
        """
        # 功能：把 [q, d] 的局部描述子与聚类中心 [c, d] 做两两相减，得到残差 [q, c, d]。
        # 细节：
        #  - 支持 numpy/torch 输入，必要时转换为 float32 torch.Tensor；
        #  - 可选 L2 归一化；
        #  - 与 generate() 一致地做设备对齐，避免 CPU/GPU 混用。
        assert self.kmeans is not None
        assert self.c_centers is not None
        # Compute residuals (all query to cluster): [q, c, d]
        if cache_id is not None and self.can_use_cache_vlad() and \
                os.path.isfile(f"{self.cache_dir}/{cache_id}_r.pt"):
            residuals = torch.load(
                    f"{self.cache_dir}/{cache_id}_r.pt")
        else:
            if isinstance(query_descs, np.ndarray):
                # numpy -> torch，确保后续操作保持 float32 精度。
                query_descs = torch.from_numpy(query_descs).to(torch.float32)
            else:
                # torch.Tensor: 仅当非浮点类型（如 ORB 的 uint8）时转换为 float32
                assert isinstance(query_descs, torch.Tensor), "query_descs must be torch.Tensor or np.ndarray"
                if not torch.is_floating_point(query_descs):
                    query_descs = query_descs.to(torch.float32)
            if self.norm_descs:
                query_descs = F.normalize(query_descs)
            # residuals[q, c, d] = descriptor_q - center_c
            residuals = ein.rearrange(query_descs, "q d -> q 1 d") \
                    - ein.rearrange(self.c_centers, "c d -> 1 c d")
            if cache_id is not None and self.can_use_cache_vlad():
                cid_dir = f"{self.cache_dir}/"\
                        f"{os.path.split(cache_id)[0]}"
                if not os.path.isdir(cid_dir):
                    # 某些 cache_id 可能包含子文件夹（如 splitA/image001），需提前创建。
                    os.makedirs(cid_dir)
                    print(f"Created directory: {cid_dir}")
                torch.save(residuals, 
                        f"{self.cache_dir}/{cache_id}_r.pt")
        # print("residuals",residuals.shape)
        return residuals

    def generate_multi_res_vec(self, 
            multi_query: Union[np.ndarray, torch.Tensor, list],
            cache_ids: Union[List[str], None]=None) \
            -> Union[torch.Tensor, list]:
        """
            Given query descriptors from multiple images, generate
            the VLAD for them.
            
            Parameters:
            - multi_query:  Descriptors of shape [n_imgs, n_kpts, d]
                            There are 'n_imgs' and each image has
                            'n_kpts' keypoints, with 'd' dimensional
                            descriptor each. If a List (can then have
                            different number of keypoints in each 
                            image), then the result is also a list.
            - cache_ids:    Cache IDs for the VLAD vectors. If None,
                            then no caching is done (stored or 
                            retrieved). If a list, then the length
                            should be 'n_imgs' (one per image).
                            
            Returns:
            - multi_res:    VLAD descriptors for the queries
        """
        if cache_ids is None:
            cache_ids = [None] * len(multi_query)
        res = [self.generate_res_vec(q, c) \
                for (q, c) in zip(multi_query, cache_ids)]
        try:    # Most likely pytorch
            res = torch.stack(res)
        except TypeError:
            try:    # Otherwise numpy
                res = np.stack(res)
            except TypeError:
                pass    # Let it remain as a list
        return res
    

def get_top_k_recall(top_k: List[int], db: torch.Tensor,
        qu: torch.Tensor, gt_pos: np.ndarray, method: str = "cosine",
        norm_descs: bool = True, use_gpu: bool = False,
        use_percentage: bool = True, sub_sample_db: int = 1,
        sub_sample_qu: int = 1) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
        Given a database and query (or queries), get the top 'k'
        retrievals (closest in database for each query) as indices (in
        database), distances, and recalls.
        
        Parameters:
        - top_k:    List of 'k' values for recall calculation. Eg:
                    `list(range(1, 11))`.
        - db:       Database descriptors of shape [n_db, d_dim].
        - qu:       Query descriptors of shape [n_qu, d_dim]. If only
                    one query (n_qu = 1), then shape [d_dim].
        - gt_pos:   Ground truth for retrievals. Should be object type
                    with gt_pos[i] having true database items 
                    (indices) for the query 'i' (in `qu`).
        - method:   Method for faiss search. In {'cosine', 'l2'}.
        - norm_descs:   If True, the descriptors are normalized in 
                        function.
        - use_gpu:  True if indexing (search) should be on GPU.
        - use_percentage:   If True, the recalls are returned as a
                            percentage (of queries resolved).
        - sub_sample_db:    Sub-sample database samples from the
                            ground truth 'gt_pos'
        - sub_sample_qu:    Sub-sample query samples from the ground
                            truth 'gt_pos'
        
        Returns:
        - distances:    The distances of queries to retrievals. The
                        shape is [n_qu, max(top_k)]. It is the 
                        distance (as specified in `method`) with the
                        database item retrieved (index in `indices`).
                        Sorted by distance.
        - indices:      Indices of the database items retrieved. The
                        shape is [n_qu, max(top_k)]. Sorted by 
                        distance.
        - recalls:      A dictionary with keys as top_k integers, and
                        values are the recall (number or percentage)
                        of correct retrievals for queries.
    """
    # 功能：用 Faiss 在 db 中找到每个 query 的前 k 个近邻，并按照 numpy 的 gt_pos 计算 recall。
    # 关键点：
    #  - 根据 use_gpu 决定把 db/qu 放到 cuda 或 cpu，保持与 Faiss 索引一致；
    #  - index.search 返回的结果若是 torch.Tensor，需要 .cpu().numpy() 后再用于 numpy 的 gt_pos；
    #  - k_req 取 top_k 的最大值，避免重复检索。
    # 确保 db/qu 为 torch.Tensor，并移动到目标设备（Faiss 要求张量与索引在同一设备）。
    if not torch.is_tensor(db):
        db = torch.as_tensor(db)
    if not torch.is_tensor(qu):
        qu = torch.as_tensor(qu)
    if len(qu.shape) == 1:
        qu = qu.unsqueeze(0)
    target_device = 'cuda' if (use_gpu and torch.cuda.is_available()) else 'cpu'
    db = db.to(target_device, dtype=torch.float32, non_blocking=True)
    qu = qu.to(target_device, dtype=torch.float32, non_blocking=True)
    if norm_descs:
        db = F.normalize(db)
        qu = F.normalize(qu)
    D = db.shape[1]
    if method == "cosine":
        index = faiss.IndexFlatIP(D)
    elif method == "l2":
        index = faiss.IndexFlatL2(D)
    else:
        raise NotImplementedError(f"Method: {method}")
    if use_gpu and torch.cuda.is_available():
        try:
            res = faiss.StandardGpuResources()
            # 限制临时显存（默认约 1.5GB 太大，容易 OOM）
            try:
                tmp_mb = int(os.getenv("LOOPGNN_FAISS_TEMP_MEM_MB", "512"))
                res.setTempMemory(tmp_mb * 1024 * 1024)
            except Exception:
                pass
            # 可选：使用半精度以进一步降低显存占用
            co = faiss.GpuClonerOptions()
            use_fp16 = str(os.getenv("LOOPGNN_FAISS_FP16", "0")).lower() in ("1", "true", "yes")
            co.useFloat16 = use_fp16
            co.useFloat16CoarseQuantizer = use_fp16
            index = faiss.index_cpu_to_gpu(res, 0, index, co)
        except Exception as e:
            print("[warn] Faiss GPU index failed; using CPU index:", e)
            use_gpu = False
    # 建索引并检索：GPU 情况下受 2048 的 k-select 上限约束。
    index.add(db)
    k_req = max(top_k)
    if use_gpu:
        k_req = min(k_req, 2048)
    distances, indices = index.search(qu, k_req)
    recalls = dict(zip(top_k, [0]*len(top_k)))
    # print(qu.shape, indices.shape)
    # 调试输出（已注释以避免刷屏）
    # print(f"DEBUG INFO: gt_pos shape: {gt_pos.shape}")
    # print(f"DEBUG INFO: indices shape: {indices.shape}")
    # print(f"DEBUG INFO: Max index in indices: {indices.max()}")
    # print(f"DEBUG INFO: indices sample: {indices[0]}")

    # 转为 numpy 以便用 numpy 的 gt_pos 做索引与统计。
    idx_np = indices.detach().cpu().numpy() if torch.is_tensor(indices) else indices
    for k in top_k:
        recalls[k] = np.sum(gt_pos[idx_np[:, :k]]) / min(np.sum(gt_pos), k)
    dist_np = distances.detach().cpu().numpy() if torch.is_tensor(distances) else distances
    return dist_np, idx_np, recalls

# def compute_cosine_sim(qu: torch.Tensor, db: torch.Tensor, norm_descs: bool=True):
#     if len(qu.shape) == 1:
#         qu = qu.unsqueeze(0)
#     if norm_descs:
#         db = F.normalize(db)
#         qu = F.normalize(qu)
#     dist = torch.nn.functional.cosine_similarity(qu, db)
#     return dist


def compute_cosine_sim(qu: torch.Tensor, db: torch.Tensor, method: str = "cosine", use_gpu: bool = False, norm_descs: bool = True, k: int | None = None):
    """在 db 中查询 qu 的前 k 个近邻（按余弦或 L2），返回 (distances, indices)。
    注意：本函数仅做“单次批量检索”，不含 GT 统计。设备选择逻辑与上面的 get_top_k_recall 一致。
    """
    if len(qu.shape) == 1:
        qu = qu.unsqueeze(0)
    if norm_descs:
        db = F.normalize(db)
        qu = F.normalize(qu)
    D = db.shape[1]
    if method == "cosine":
        index = faiss.IndexFlatIP(D)
    elif method == "l2":
        index = faiss.IndexFlatL2(D)
    else:
        raise NotImplementedError(f"Method: {method}")
    if use_gpu:
        try:
            res = faiss.StandardGpuResources()
            try:
                tmp_mb = int(os.getenv("LOOPGNN_FAISS_TEMP_MEM_MB", "512"))
                res.setTempMemory(tmp_mb * 1024 * 1024)
            except Exception:
                pass
            co = faiss.GpuClonerOptions()
            use_fp16 = str(os.getenv("LOOPGNN_FAISS_FP16", "0")).lower() in ("1", "true", "yes")
            co.useFloat16 = use_fp16
            co.useFloat16CoarseQuantizer = use_fp16
            index = faiss.index_cpu_to_gpu(res, 0, index, co)
        except Exception as e:
            print("[warn] Faiss GPU index failed; using CPU index:", e)
            use_gpu = False
    # Retrieval count: full db on CPU; cap on GPU or when k is provided
    index.add(db)
    if k is None:
        k_req = db.shape[0] if not use_gpu else min(db.shape[0], 2048)
    else:
        k_req = int(k)
        if use_gpu:
            k_req = min(k_req, 2048)
        k_req = max(1, min(k_req, db.shape[0]))
    distances, indices = index.search(qu, k_req)

    return distances, indices

def compute_retrieval_recall(dataset, eval_ratios: List[float] = [0.01, 0.02, 0.05, 0.10, 0.20]):
    """
    计算帧级检索召回（VLAD 全局向量），支持 scene_wise 与非 scene_wise 两种组织方式。

    参数：
    - dataset:     TD2Keyframes/NCLTKeyframes 等数据适配器实例
    - eval_ratios: 评估的 top-k 比例列表（相对于当前评估集合的大小）

    返回：
    - sum_recall:  每个比例对应的平均召回率（0~1）
    """
    assert dataset is not None, "Dataset is None -> please provide a keyframe dataset instance"

    # 结果累积容器（按比例）
    recall_overall = {r: [] for r in eval_ratios}

    scene_wise = getattr(dataset, "scene_wise", False)

    gpu_failed_once = False
    if scene_wise:
        # Robust offsets: derive per-scene offsets directly from lengths
        # instead of trusting dataset.scene_idx_offsets, which may be
        # stale if the on-disk frames were trimmed/renumbered after a
        # previous cache was created. This mirrors the order used by
        # TD2Keyframes.generate_descriptors (concatenate per scene).
        try:
            len_per_scene = [len(dataset.keyframes[s]) for s in range(len(dataset.keyframes))]
        except Exception:
            # Fallback when keyframes is a dict
            try:
                keys = sorted(list(dataset.keyframes.keys()))
                len_per_scene = [len(dataset.keyframes[k]) for k in keys]
            except Exception:
                len_per_scene = []
        import numpy as _np
        cum_offsets = _np.cumsum([0] + (len_per_scene if len_per_scene else [0])).tolist()
        # 按场景独立评估，避免把 2D 的 gt_loop_matrix 当作 1D 向量导致统计异常
        for scene_idx in range(len(dataset.keyframes)):
            scene_len = len(dataset.keyframes[scene_idx])
            if scene_len <= 0:
                continue
            # per-scene top-k 阈值（按比例，且若使用 GPU Faiss 则不超过 2048）
            eval_threshs = [max(1, int(r * scene_len)) for r in eval_ratios]
            if torch.cuda.is_available():
                eval_threshs = [min(t, 2048) for t in eval_threshs]

            # 从全局描述子中切出当前场景的片段
            # 依照场景长度累积计算偏移，避免 scene_idx_offsets 失配
            try:
                offset = cum_offsets[scene_idx]
            except Exception:
                # 最后兜底：按前面场景长度累加
                offset = sum(len(dataset.keyframes[s]) for s in range(scene_idx))
            db = dataset.global_desc[offset: offset + scene_len]

            prog = tqdm.tqdm(range(scene_len), total=scene_len, desc="Computing recall over all frames")
            for q_local in prog:
                # 每 5 帧评估一次，兼顾速度与统计稳定性
                if q_local % 5 != 0:
                    continue
                qu = db[q_local]
                gt_vec = dataset.gt_loop_matrix[scene_idx][q_local]  # 形状 [scene_len]
                try:
                    _, _, recall = get_top_k_recall(
                        top_k=eval_threshs,
                        db=db,
                        qu=qu,
                        gt_pos=gt_vec,
                        method="cosine",
                        use_gpu=(torch.cuda.is_available() and not gpu_failed_once),
                    )
                except Exception as e:
                    if not gpu_failed_once:
                        print("[warn] Faiss GPU retrieval failed; switching to CPU for the rest:", e)
                    gpu_failed_once = True
                    _, _, recall = get_top_k_recall(
                        top_k=eval_threshs,
                        db=db,
                        qu=qu,
                        gt_pos=gt_vec,
                        method="cosine",
                        use_gpu=False,
                    )
                for rat, topk in zip(eval_ratios, eval_threshs):
                    recall_overall[rat].append(float(recall[topk]))
    else:
        # 非 scene_wise：按全局索引评估
        num_samples = getattr(dataset, "num_keyframes", len(dataset.keyframes))
        eval_threshs = [max(1, int(r * num_samples)) for r in eval_ratios]
        if torch.cuda.is_available():
            eval_threshs = [min(t, 2048) for t in eval_threshs]

        prog = tqdm.tqdm(range(num_samples), total=num_samples, desc="Computing recall over all frames")
        for query_idx in prog:
            if query_idx % 5 != 0:
                continue
            try:
                _, _, recall = get_top_k_recall(
                    top_k=eval_threshs,
                    db=dataset.global_desc,
                    qu=dataset.global_desc[query_idx],
                    gt_pos=dataset.gt_loop_matrix[query_idx],
                    method="cosine",
                    use_gpu=(torch.cuda.is_available() and not gpu_failed_once),
                )
            except Exception as e:
                if not gpu_failed_once:
                    print("[warn] Faiss GPU retrieval failed; switching to CPU for the rest:", e)
                gpu_failed_once = True
                _, _, recall = get_top_k_recall(
                    top_k=eval_threshs,
                    db=dataset.global_desc,
                    qu=dataset.global_desc[query_idx],
                    gt_pos=dataset.gt_loop_matrix[query_idx],
                    method="cosine",
                    use_gpu=False,
                )
            for rat, topk in zip(eval_ratios, eval_threshs):
                recall_overall[rat].append(float(recall[topk]))

    # 平均召回（保证分母>0）
    sum_recall = {}
    for rat in eval_ratios:
        vals = recall_overall[rat]
        sum_recall[rat] = float(sum(vals) / max(1, len(vals)))
    return sum_recall
