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
# 本脚本在 RUT-PT 数据集上预计算 LoopGNN 的全局描述子（对应论文中的“全局分支离线阶段”）：
# - 读取 RUT-PT 关键帧；
# - 使用配置指定的关键点提取器（ORB/SuperPoint/xFeat...）生成局部描述子；
# - 通过传统 VLAD 聚合得到全局向量，作为 LoopGNN “全局分支”的输入缓存；
# - 将结果写入磁盘供 train/inference 脚本复用，避免每次训练都重新提取特征。
# 这一步对应论文图 3 中“Global Descriptor Pipeline”的离线部分。
# -----------------------------------------------------------------------------

# set seed
np.random.seed(42)
torch.manual_seed(42)

@hydra.main(version_base=None, config_path="../../config", config_name="config_HAUD")
def main(params: DictConfig):

    # ------------------------- 关键点提取准备 ------------------------------
    # 读取 Hydra 配置中的关键点数量、描述子维度，并实例化对应提取器。
    num_kp = params.preprocessing.kp[params.main.kp_method].num_kp
    desc_dim = params.preprocessing.kp[params.main.kp_method].desc_dim
    extractor = get_extractor(params.main.kp_method, device=params.main.device, max_num_keypoints=num_kp)
    print(f"Using kp_method={params.main.kp_method}, extractor={extractor.__class__.__name__}, num_kp={num_kp}, desc_dim={desc_dim}")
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

    data_train = TD2Keyframes(dataset_path, 
                              split="train", 
                              seqs=train_scenes, 
                              scene_wise=params.preprocessing.scene_wise["train"], 
                              cross_seq_loops=params.preprocessing.cross_seq_loops["train"])
    data_test = TD2Keyframes(dataset_path, 
                             split="test", 
                             seqs=test_scenes, 
                             scene_wise=params.preprocessing.scene_wise["test"], 
                             cross_seq_loops=params.preprocessing.cross_seq_loops["test"])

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
                                      save_path=os.path.join(save_path, f"{params.main.dataset}_train_HAUD1_global_descriptors.pt"))
    data_test.add_global_descriptors(torch.stack(global_test_descriptors).squeeze(1), 
                                     save_path=os.path.join(save_path, f"{params.main.dataset}_test_HAUD1_global_descriptors.pt"))
    end = time.time()
    print(f"Generating global descriptors at {(len(data_test.keyframes))/(end-start)}Hz")

    # recall = compute_retrieval_recall(data_test)
    # print(recall)# ==========================================
    # 修复版评估代码：按序列单独切片评估
    # ==========================================
    
    print("\n" + "="*20 + " SCENE-WISE EVALUATION " + "="*20)
    
    # 1. 准备好所有特征的大数组 (Size: 4285)
    all_test_descriptors = torch.stack(global_test_descriptors).squeeze(1)
    
    current_idx = 0 # 切片游标

    # 2. 遍历你 config 里的每一个测试序列 (如 sequence_08, sequence_09, sequence_10)
    for i, seq_name in enumerate(test_scenes):
        
        # 获取当前序列的长度 (例如 Sequence 08 是 1000 帧)
        # 注意：这里依赖于 data_test.keyframes 是字典结构 (scene_wise=True)
        num_frames = len(data_test.keyframes[i])
        
        print(f"\n>>>> 正在评估序列: {seq_name} (帧数: {num_frames})")
        
        # --- 核心步骤 A: 切片 ---
        # 从 4285 个总特征中，切出属于当前序列的那一段
        scene_descs = all_test_descriptors[current_idx : current_idx + num_frames]
        
        # 更新游标，为下一个序列做准备
        current_idx += num_frames
        
        # --- 核心步骤 B: 创建临时数据集 ---
        # 我们临时创建一个只包含 "sequence_08" 的数据集对象
        # 关键参数 scene_wise=False：让它把这 1000 个真值当成一个整体，而不是字典
        sub_dataset = TD2Keyframes(
            dataset_path, 
            split="test", 
            seqs=[seq_name],    # 只加载这一个序列！
            scene_wise=False,   # 重要！单序列内部不需要分块
            cross_seq_loops=params.preprocessing.cross_seq_loops["test"]
        )
        sub_dataset.kp_method = params.main.kp_method
        
        # --- 核心步骤 C: 注入特征并计算 ---
        sub_dataset.add_global_descriptors(scene_descs)
        
        try:
            # 现在，特征数是 1000，真值数也是 1000，完美匹配！
            recall = compute_retrieval_recall(sub_dataset)
            print(f"✅ {seq_name} 评估结果:\n{recall}")
        except Exception as e:
            print(f"❌ {seq_name} 评估出错: {e}")
            import traceback
            traceback.print_exc()

    print("="*60 + "\n")




if __name__ == "__main__":
    main()
