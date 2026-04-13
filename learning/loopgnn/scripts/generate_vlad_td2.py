import os
import time
from typing import List, Tuple

import hydra
import numpy as np
import torch
import tqdm
from loopgnn.data.td2_keyframes import TD2Keyframes
from loopgnn.utils.keypoints import get_extractor
from loopgnn.utils.vlad import VLAD, compute_retrieval_recall, get_top_k_recall
from omegaconf import DictConfig, OmegaConf

# -----------------------------------------------------------------------------
# 本脚本对应论文中“全局描述子预计算”步骤：
# - 读取 TD2 数据集关键帧；
# - 使用配置指定的关键点提取器（ORB/SuperPoint/xFeat...）生成局部描述子；
# - 通过传统 VLAD 聚合得到全局向量，作为 LoopGNN “全局分支”的输入缓存；
# - 将结果写入磁盘供 train/inference 脚本复用，避免每次训练都重新提取特征。
# 这一步相当于论文图 3 中“Global Descriptor Pipeline”的离线部分。
# -----------------------------------------------------------------------------

# set seed
np.random.seed(42)
torch.manual_seed(42)

@hydra.main(version_base=None, config_path="../../config", config_name="config_HAUD")
def main(params: DictConfig):

    # ------------------------- 关键点提取准备 ------------------------------
    # Load keypoint extractor model
    # LoopGNN 论文在预处理阶段会根据 kp_method 选择局部特征 (Sec. 3.1)。
    # 这里读取 hydra 配置中的关键点数量、描述子维度，并实例化对应提取器。
    num_kp = params.preprocessing.kp[params.main.kp_method].num_kp
    desc_dim = params.preprocessing.kp[params.main.kp_method].desc_dim
    extractor = get_extractor(params.main.kp_method, device=params.main.device, max_num_keypoints=num_kp)
    img_size = params.preprocessing.img_size

    dataset_path = params.paths.data[params.main.dataset]

    train_scenes = params.data[params.main.dataset].train
    test_scenes = params.data[params.main.dataset].test

    # print("dataset_path:", dataset_path)
    # print("train_scenes:", train_scenes)
    # print("test_scenes:", test_scenes)
    # print("scene_wise train:", params.preprocessing.scene_wise["train"])
    # print("scene_wise test:", params.preprocessing.scene_wise["test"])
    # print("cross_seq_loops train:", params.preprocessing.cross_seq_loops["train"])
    # print("cross_seq_loops test:", params.preprocessing.cross_seq_loops["test"])

    stride = int(getattr(params.preprocessing, 'keyframe_stride', 1))
    data_train = TD2Keyframes(dataset_path, 
                              split="train", 
                              seqs=train_scenes, 
                              scene_wise=params.preprocessing.scene_wise["train"], 
                              cross_seq_loops=params.preprocessing.cross_seq_loops["train"],
                              keyframe_stride=stride)
    data_test = TD2Keyframes(dataset_path, 
                             split="test", 
                             seqs=test_scenes, 
                             scene_wise=params.preprocessing.scene_wise["test"], 
                             cross_seq_loops=params.preprocessing.cross_seq_loops["test"],
                             keyframe_stride=stride)

    # print("len(data_train.keyframes):", len(data_train.keyframes))
    # print("len(data_test.keyframes):", len(data_test.keyframes))

    save_path = os.path.join(params.paths.project, "data", params.main.dataset, params.main.kp_method)
    os.makedirs(save_path, exist_ok=True)

    data_train.kp_method = params.main.kp_method
    data_test.kp_method = params.main.kp_method

    # --------------------- 局部描述子生成 ------------------------
    # generate_descriptors 会：
    # 1. 为每帧图像提取 num_kp 个关键点；
    # 2. 按 desc_dim 填充到固定形状，方便后续 Tensor 操作；
    # 3. 可选择重算或读取缓存（recompute_desc）。
    # 结果 matrix 形状约为 [num_frames, num_kp, desc_dim]。
    train_descriptor_matrix, train_kp = data_train.generate_descriptors(extractor, num_kp, img_size, params.main.device, recompute=params.main.recompute_desc)
    test_descriptor_matrix, test_kp = data_test.generate_descriptors(extractor, num_kp, img_size, params.main.device, recompute=params.main.recompute_desc)

    print("train_descriptor_matrix.shape:", train_descriptor_matrix.shape)
    print("test_descriptor_matrix.shape:", test_descriptor_matrix.shape)
    print("train_kp.shape:", train_kp.shape)
    print("test_kp.shape:", test_kp.shape)

    vlad = VLAD(num_clusters=params.preprocessing.kp[params.main.kp_method].vlad_clusters, 
                desc_dim=desc_dim, 
                dist_mode=params.preprocessing.kp[params.main.kp_method].vlad_dist_mode, 
                vlad_mode=params.preprocessing.kp[params.main.kp_method].vlad_mode, 
                cache_dir=os.path.join(params.paths.project, "data", params.main.dataset, params.main.kp_method))

    start = time.time()
    # adjust the number of considered samples to fit into GPU memory (original: 10)
    # 训练聚类中心：将所有训练描述子打平送入 VLAD.fit。
    # 这里每隔 30 个采样，权衡精度与显存开销。
    vlad.fit(data_train.kp_descriptor_matrix.reshape(-1, train_descriptor_matrix.shape[-1])[::30]) 
    end = time.time()
    print(f"Fitting took {end-start} seconds")

    start = time.time()
    global_train_descriptors = []
    global_test_descriptors = []
    for i in tqdm.tqdm(range(train_descriptor_matrix.shape[0]), total=train_descriptor_matrix.shape[0]):
        non_nan_mask = ~torch.isnan(train_descriptor_matrix[i].reshape(-1, desc_dim)).any(dim=1)
        single_keyframe_descriptors = train_descriptor_matrix[i].reshape(-1, desc_dim)[non_nan_mask]
        # generate_multi 接收 [1, num_desc, desc_dim]，输出聚合后的全局向量。
        # 这是论文中“将局部描述子聚合为全局 token”的具体实现。
        global_train_descriptors.append(vlad.generate_multi(single_keyframe_descriptors.unsqueeze(0)))
    
    for i in tqdm.tqdm(range(test_descriptor_matrix.shape[0]), total=test_descriptor_matrix.shape[0]):
        non_nan_mask = ~torch.isnan(test_descriptor_matrix[i].reshape(-1, desc_dim)).any(dim=1)
        single_keyframe_descriptors = test_descriptor_matrix[i].reshape(-1, desc_dim)[non_nan_mask]
        global_test_descriptors.append(vlad.generate_multi(single_keyframe_descriptors.unsqueeze(0)))
    

    # ------------------- 写入磁盘供训练/推理使用 -------------------
    data_train.add_global_descriptors(torch.stack(global_train_descriptors).squeeze(1),
                                      save_path=os.path.join(save_path, f"{params.main.dataset}_train_global_descriptors.pt"))
    data_test.add_global_descriptors(torch.stack(global_test_descriptors).squeeze(1), 
                                     save_path=os.path.join(save_path, f"{params.main.dataset}_test_global_descriptors.pt"))
    end = time.time()
    print(f"Generating global descriptors at {(len(data_test.keyframes))/(end-start)}Hz")

    recall = compute_retrieval_recall(data_test)
    print(recall)



if __name__ == "__main__":
    main()
# Silence noisy Pydantic v2 warnings from third-party deps (e.g., wandb)
try:
    import warnings
    from pydantic._internal._generate_schema import UnsupportedFieldAttributeWarning
    warnings.filterwarnings("ignore", category=UnsupportedFieldAttributeWarning)
except Exception:
    pass
