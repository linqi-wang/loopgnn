import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve
from torchmetrics import Precision, Recall

# 本文件封装 LoopGNN 评估常用的两项指标，贯穿训练日志与论文实验表格：
# 1. compute_max_recall：在保持精度=1 的前提下，找到最大可能的召回率（对应论文 Table 1/2 中的 Max Recall@Precision=1）。
#    训练脚本和推理脚本会调用它来监控模型是否会误判（precision < 1 时立即停止）。
# 2. eval：同时返回平均精度（Average Precision, AP/mAP）和上述最大召回率，用于 inference_vlad.py、inference_loopgnn.py 之类的评估脚本。
# 指标实现使用 torchmetrics（支持 GPU Tensor）与 sklearn（方便处理 numpy 数组），便于从 LoopGNN 前向结果直接得到论文中的评价指标。


def compute_max_recall(pred_tensor, gt_tensor):
    """
    compute the maximum recall at precision 1
    """
    # pred_tensor: 模型输出的概率（torch.Tensor, shape=[N]），通常来自 LoopGNN 前向结果。
    # gt_tensor:   Ground truth 二值标签（torch.Tensor, shape=[N]），表示是否真实回环。
    # 函数返回单个标量，代表在 precision 保持 1 的条件下可达到的最大 recall。
    # torchmetrics 的 Precision/Recall 模块可以在 GPU 上直接处理张量。
    recall = Recall(task="binary").to(pred_tensor.device)
    precision = Precision(task="binary").to(pred_tensor.device)
    req_prec = 1.0
    mr = 0
    # 遍历不同阈值，寻找既满足精度=1 又能最大化召回的点。
    # 注意：如果阈值太低导致出现假阳性，精度会下降到 <1，此时循环提前终止。
    for thresh in np.linspace(0, 1, 100):
        binary_preds = (pred_tensor > thresh).float()
        rec = recall(binary_preds, gt_tensor)
        prec = precision(binary_preds, gt_tensor)
        if rec >= mr and prec == req_prec:
            mr = rec
        else:
            # 一旦精度跌破 1，后续阈值只会更低，精度无法恢复为 1，因此直接跳出。
            break
    return mr


def eval(scores, labels):
    '''
    compute average precision and maximum recall at precision 1
    Based on: https://github.com/jarvisyjw/GV-Bench/blob/a3df94638d706bbdb9d98e9e24f0e3638aa6fab2/main.py
    Args:
        scores: np.array
        labels: np.array
        
    Return:
        precision: np.array
        recall: np.array
    
    '''
    # mAP
    # average_precision_score 接受 numpy 向量，内部会计算整个 Precision-Recall 曲线的面积。
    average_precision = average_precision_score(labels, scores)
    precision, recall, TH = precision_recall_curve(labels, scores)
    # max recall @ 100% precision
    # 找到所有 precision=1 的点，取对应 recall 的最大值，与 compute_max_recall 思路一致。
    idx = np.where(precision == 1.0)
    recall_max = np.max(recall[idx])
    # 注意：scores/labels 为 numpy 数组，常见用法是在 inference 脚本中先将 torch.Tensor.cpu().numpy() 后传入本函数。
    # 返回值 average_precision, recall_max 与论文里的“AP / MaxRec@1.0”字段一一对应。
    # 返回 tuple：(平均精度, 满足精度=1 条件下的最大召回)。
    return average_precision, recall_max
