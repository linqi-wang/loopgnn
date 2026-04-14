import os
from collections import defaultdict

import hydra
import kornia
import numpy as np
import torch
import wandb
from omegaconf import DictConfig, OmegaConf
from torcheval.metrics import BinaryAUPRC, BinaryRecallAtFixedPrecision, Mean
from tqdm import tqdm

# import warnings
# from pydantic.warnings import UnsupportedFieldAttributeWarning
# warnings.filterwarnings("error", category=UnsupportedFieldAttributeWarning)


# Silence noisy Pydantic v2 warnings from third-party deps (e.g., wandb)
try:
    import warnings
    from pydantic._internal._generate_schema import UnsupportedFieldAttributeWarning
    warnings.filterwarnings("ignore", category=UnsupportedFieldAttributeWarning)
except Exception:
    pass

# -----------------------------------------------------------------------------
# LoopGNN 主训练脚本，对应论文 Sec. 3.3“Training Details”与实验部分。
# - 载入 Hydra 配置（数据路径、关键点类型、GNN 结构等）
# - 构建 GraphDataset，将 VLAD 召回的候选帧转化为图结构
# - 执行 LoopGNN 前向，优化二元交叉熵，评价 AP / Recall 指标
# - 可选保存到 wandb 与 checkpoint
# 初学者可将本脚本流程与论文图 3 的训练阶段对照理解，修改模型时在此衔接新模块。
# -----------------------------------------------------------------------------

torch.multiprocessing.set_start_method('spawn', force=True)
import torch.nn.functional as F
import torch.utils.data
import torch_geometric.data
from loopgnn.data.graph_data import GraphDataset
from loopgnn.models.network import LoopGNN
from loopgnn.utils.metrics import compute_max_recall

torch.cuda.empty_cache()

class LoopGNNTrainer:

    def __init__(self, params: DictConfig):
        # params: Hydra 解析后的配置，包含数据、预处理、GNN 结构等超参。

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.params = params
        self.epochs = params.gnn.num_epochs
        self.epoch = 0
        print(f"Initializing LoopGNN training with {self.params.main.kp_method} KPs and depth {self.params.gnn.depth}")

        self.gnn = LoopGNN(self.params)
        # Define model checkpoint to continue training
        # chckpt = torch.load(os.path.join(params.paths.models, params.predict.checkpoint), map_location=self.device)
        # missing_keys, unexpected_keys = self.gnn.load_state_dict(chckpt, strict=False)
        self.gnn = self.gnn.to(self.device)
        # 上述构造与论文中“全局 + 局部双分支”模型一致；若要替换后端，可从 LoopGNN 类入手。
        

        self.train_scenes = params.data[params.main.dataset].train
        self.test_scenes = params.data[params.main.dataset].test

        self.train_graphdata = GraphDataset(self.params, self.train_scenes, split='train')
        self.train_graph_loader = torch_geometric.loader.DataLoader(self.train_graphdata, batch_size=self.params.gnn.batch_size, num_workers=1, shuffle=True)

        self.val_graphdata = GraphDataset(self.params, self.test_scenes, split='test')
        self.val_graph_loader = torch_geometric.loader.DataLoader(self.val_graphdata, batch_size=self.params.gnn.batch_size, num_workers=1, shuffle=True)
    

    def train(self):
        """
        训练主循环说明（含损失函数细化）：

        记 edge（二分类，是否为回环）预测得分为 p∈(0,1)，由网络末层 Sigmoid 给出。
        本脚本优化的目标是二元交叉熵（BCE）的加权和：

        1) bce_all：对“当前小图”里所有候选边的 BCE；
           - 类不平衡通过 `pos_weight`（配置 gnn.pos_weight）在样本级实现：
             当 y=1（真回环）时，该边的样本权重=pos_weight，否则=1。
           - 作用方向：
             • y=1：梯度将 p↑；pos_weight>1 时进一步放大该梯度（更“重视”正例）。
             • y=0：梯度将 p↓。
           - 典型影响：正负极度不均衡时可提高召回（Recall），但 pos_weight 过大可能牺牲精度（Precision）。

        2) bce_qe：只在“与查询节点相连”的边（query_edges==1）子集上再做一次 BCE；
           - 用 `loop_weight`（配置 gnn.loop_weight）线性放大该项，形成：
             total = bce_all + loop_weight * bce_qe。
           - 作用范围：仅限“查询帧相关”的边；
           - 作用方向：loop_weight↑ 将显著增强对查询相关真回环的学习力度，通常提高基于查询的召回；
             但若过大，可能导致对非查询边的权衡不足（有轻微过拟合查询边的风险）。

        3) 累积梯度（gradient accumulation）：
           - 每个 micro-batch 的 loss 会被除以 accum_steps，以保持与单步更新同量级的梯度；
             这只影响数值缩放，不改变最优解的“收敛域”。

        4) 验证阶段：仅使用标准 BCE（不加 loop_weight 分支），以便观测模型在“无额外查询加权”时的泛化表现；
           同时在查询子集上统计 AUPRC 与 Max-Recall@Precision=1.0 指标供对齐论文表格。

        收敛域/方向与可调建议：
        - pos_weight：决定“类平衡”的方向与幅度；随数据集正负比例动态调整（例如设为 N_neg/N_pos）通常更稳。
        - loop_weight：决定“查询边”在目标函数中的相对权重；小数据或查询真例稀疏时可更大并做 warmup，
          大数据或查询覆盖充分时可适当减小，防止过拟合。
        - 若出现 Sigmoid 饱和（梯度接近 0）或数值不稳，建议切换为 logits 版：
          • 模型去掉 Sigmoid；
          • 损失改为 BCEWithLogitsLoss(pos_weight=...)
          这样在极端概率区间梯度更稳定。
        """
        torch.cuda.empty_cache()

        # Optimizer (Adam or AdamW via config)
        opt_name = str(getattr(self.params.gnn, 'optimizer', 'adam')).lower()
        if opt_name == 'adamw':
            optimizer = torch.optim.AdamW(
                self.gnn.parameters(),
                lr=float(self.params.gnn.lr),
                weight_decay=float(self.params.gnn.weight_decay),
                betas=(self.params.gnn.beta_low, self.params.gnn.beta_high),
            )
        else:
            optimizer = torch.optim.Adam(
                self.gnn.parameters(),
                lr=float(self.params.gnn.lr),
                weight_decay=float(self.params.gnn.weight_decay),
                betas=(self.params.gnn.beta_low, self.params.gnn.beta_high),
            )

        # LR scheduler (default to ReduceLROnPlateau on val/loss if configured)
        self.scheduler = None
        sched_cfg = getattr(self.params.gnn, 'scheduler', None)
        if sched_cfg is not None and hasattr(sched_cfg, 'type'):
            sched_type = str(sched_cfg.type).lower()
            if sched_type == 'reduce_on_plateau':
                self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer,
                    mode='min',
                    factor=float(getattr(sched_cfg, 'factor', 0.5)),
                    patience=int(getattr(sched_cfg, 'patience', 2)),
                    threshold=float(getattr(sched_cfg, 'threshold', 1e-4)),
                    cooldown=int(getattr(sched_cfg, 'cooldown', 0)),
                    min_lr=float(getattr(sched_cfg, 'min_lr', 1e-6)),
                )
            elif sched_type == 'cosine':
                self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=int(getattr(sched_cfg, 't_max', self.epochs)),
                    eta_min=float(getattr(sched_cfg, 'eta_min', 1e-6)),
                )

        average_precision = BinaryAUPRC()
        maximum_recall = BinaryRecallAtFixedPrecision(min_precision=1.0)
        # 辅助指标：放宽到 Precision>=0.99 时的最大召回，帮助判断“阈值过严”导致的 Recall=0
        maximum_recall_p99 = BinaryRecallAtFixedPrecision(min_precision=0.99)

        def _cm_counts(scores: torch.Tensor, labels: torch.Tensor, thr: float):
            """Compute confusion matrix counts at threshold thr on CPU tensors.
            scores, labels are 1-D CPU tensors of equal length with float/bool labels {0,1}.
            Returns: TP, FP, TN, FN, pos, neg
            """
            if scores.numel() == 0:
                return 0, 0, 0, 0, 0, 0
            pred_pos = scores >= thr
            lbl_pos = labels == 1
            tp = int((pred_pos & lbl_pos).sum().item())
            fp = int((pred_pos & (~lbl_pos)).sum().item())
            tn = int(((~pred_pos) & (~lbl_pos)).sum().item())
            fn = int(((~pred_pos) & lbl_pos).sum().item())
            pos = int(lbl_pos.sum().item())
            neg = int((~lbl_pos).sum().item())
            return tp, fp, tn, fn, pos, neg

        # Mirrors the training protocol in LoopGNN Sec. 3.3: optimize BCE on candidate loops
        # while tracking precision/recall metrics on the mined query edges.
        print(f"Training GNN: topk{self.params.preprocessing.retrieval_ratio}, b{self.params.gnn.batch_size}, lr{self.params.gnn.lr}, wd{self.params.gnn.weight_decay}, beta{self.params.gnn.beta_low, self.params.gnn.beta_high}")
        for epoch in range(self.epochs):
            self.epoch += 1
            
            if self.params.gnn.train:
                self.gnn.train()

                metrics = defaultdict(list)
                train_progress = tqdm(self.train_graph_loader, dynamic_ncols=True, mininterval=0.1)
                train_loss = 0.0
                # train_graph_loader 逐批返回 torch_geometric.data.Data，包含：
                # node_feats, edge_attr, query_edges 等，与 LoopGNN.forward 输入保持一致。

            # if self.epoch >= 3:
            #         # freeze main GNN parameters
            #         for name, param in self.gnn.named_parameters():
            #             if "conv" in name or "edge" in name or "netvlad" in name:
            #                 param.requires_grad = False

                # Gradient accumulation setup
                accum_steps = int(getattr(self.params.gnn, 'accum_steps', 1))
                accum_steps = max(1, accum_steps)
                micro_count = 0

                # Clear grads at the start of an accumulation window
                optimizer.zero_grad(set_to_none=True)

                # Aggregate per-epoch predictions and labels on query edges for diagnostic metrics
                train_scores_epoch: list[torch.Tensor] = []
                train_labels_epoch: list[torch.Tensor] = []
                # Per-step qe_pos diagnostics and neighborhood stats
                train_qe_pos_counts: list[int] = []
                train_qe_tot_counts: list[int] = []
                train_allow_sizes: list[int] = []
                train_topk_targets: list[int] = []
                train_nbr_sizes: list[int] = []

                for train_it, data in enumerate(train_progress):
                    
                    data = data.to(self.device)
                    out = self.gnn.forward(data)
                
                    pred_scores = out[0].squeeze(-1)

                    # 预测分数 pred_scores∈(0,1)，来源：网络末层 Sigmoid
                    # 数值稳定性：若出现 NaN，直接将当步损失置 0 跳过（常见于上游输入异常或极端溢出）。
                    if torch.isnan(pred_scores).any():
                        print("observed NaNs in network output")
                        # Keep a tensor scalar to ensure .item() and backward() are valid
                        binary_loss = torch.tensor(0.0, device=pred_scores.device, requires_grad=True)
                    else:
                        loop_w = float(getattr(self.params.gnn, 'loop_weight', 1.0))
                        # positive class weighting for BCE on edges and query-edges
                        # pos_weight>1 时将正例的“贡献”放大，缓解正负不平衡；
                        # 对应作用方向：梯度在 y=1 的边上被线性放大，从而推动 p 更快接近 1。
                        pos_w = float(getattr(self.params.gnn, 'pos_weight', 1.0))
                        # 用来判断边是否为正样本（回环边），如果边是正样本，那么该边的权重会设置为 pos_w，如果边是负样本，那么该边的权重会设置为 1.0
                        per_edge_w = torch.where(data.y == 1, torch.tensor(pos_w, device=pred_scores.device, dtype=pred_scores.dtype), torch.tensor(1.0, device=pred_scores.device, dtype=pred_scores.dtype))
                        # 所有候选边的 BCE（样本级加权），pred_scores：模型的预测输出，data.y.float()：真实标签，weight=per_edge_w：根据标签动态调整每条边的权重
                        bce_all = F.binary_cross_entropy(pred_scores, data.y.float(), weight=per_edge_w)
                        qe_mask = (data.query_edges == 1)
                        #如果有查询边，那么 bce_qe 就是查询边的加权损失；如果没有查询边，bce_qe 就是 0
                        if torch.any(qe_mask):
                            qe_w = per_edge_w[qe_mask]
                            # pred_scores[qe_mask] 是查询边的预测分数，
                            # data.y[qe_mask].float() 是查询边的真实标签，weight=qe_w 将查询相关边的权重应用到交叉熵损失计算中
                            bce_qe = F.binary_cross_entropy(pred_scores[qe_mask], data.y[qe_mask].float(), weight=qe_w)
                        else:
                            bce_qe = torch.tensor(0.0, device=pred_scores.device)
                        # 总损失 = 全边 BCE + loop_weight × 查询边 BCE
                        # 收敛方向：
                        #  - bce_all：推动所有真回环边 p→1、非回环边 p→0；
                        #  - loop_weight×bce_qe：额外增强“与查询相关”的边的梯度（通常提高查询召回）。
                        binary_loss = bce_all + loop_w * bce_qe
                        # 注：若希望“作用范围更窄/更广”，可改变 qe_mask 的定义，或给不同边再引入分组权重。
                    
                    # Scale loss by accumulation steps
                    # 为了在做梯度累积时保持与单步更新同等量级的梯度，这里对 loss 做 1/accum_steps 缩放。
                    # 这不会改变优化目标的收敛域，只影响数值尺度与显存占用。
                    loss = binary_loss / accum_steps
                
                    average_precision.update(pred_scores[data.query_edges == 1], data.y[data.query_edges == 1])
                    maximum_recall.update(pred_scores[data.query_edges == 1], data.y[data.query_edges == 1])
                    maximum_recall_p99.update(pred_scores[data.query_edges == 1], data.y[data.query_edges == 1])

                    # Collect for confusion matrices at end of epoch (CPU to save GPU memory)
                    try:
                        qe_mask = (data.query_edges == 1)
                        train_scores_epoch.append(pred_scores[qe_mask].detach().cpu())
                        train_labels_epoch.append(data.y[qe_mask].detach().cpu())
                    except Exception:
                        pass

                    # 每 10 个 batch 上传一次 Step 级的 Loss，避免太频繁拖慢速度
                    if train_it % 10 == 0:
                        wandb.log({
                            "train/step_loss": binary_loss.item(), 
                            "epoch": epoch,
                            "custom_step": (epoch * len(self.train_graph_loader)) + train_it
                        })
                    
                    train_loss += binary_loss.item()

                    # Update progress bar description and postfix for single-line refresh
                    train_progress.set_description(f"Loss: {binary_loss.item():.4f}")
                    try:
                        qe_mask_dbg = (data.query_edges == 1)
                        pos_dbg = int(torch.sum(data.y[qe_mask_dbg]).item())
                        tot_dbg = int(torch.sum(qe_mask_dbg).item())
                        train_qe_pos_counts.append(pos_dbg)
                        train_qe_tot_counts.append(tot_dbg if tot_dbg > 0 else 0)
                        # neighborhood stats (if provided by dataset)
                        try:
                            train_allow_sizes.append(int(getattr(data, 'allow_size', torch.tensor([-1]))[0].detach().cpu().item()))
                            train_topk_targets.append(int(getattr(data, 'target_topk', torch.tensor([-1]))[0].detach().cpu().item()))
                            train_nbr_sizes.append(int(getattr(data, 'nbr_final_size', torch.tensor([-1]))[0].detach().cpu().item()))
                        except Exception:
                            pass
                        train_progress.set_postfix({"qe_pos": f"{pos_dbg}/{tot_dbg}"})
                    except Exception:
                        pass

                    try:
                        # Backward on scaled loss
                        loss.backward()
                        micro_count += 1

                        # Step optimizer every accum_steps micro-batches
                        if micro_count % accum_steps == 0:
                            optimizer.step()
                            optimizer.zero_grad(set_to_none=True)
                    except Exception as e:
                        # 若因显存/数值导致异常，回退到只依赖主 BCE 的反传，尽量不中断训练。
                        print(e, "Error in backward pass, reducing to just binary loss")
                        (binary_loss / accum_steps).backward()
                        micro_count += 1
                        if micro_count % accum_steps == 0:
                            optimizer.step()
                            optimizer.zero_grad(set_to_none=True)

                    # break episode after max_it_epoch iterations (<=0 disables)
                    try:
                        max_it = int(getattr(self.params.gnn, 'max_it_epoch', -1))
                    except Exception:
                        max_it = -1
                    if max_it > 0 and train_it > max_it:
                        break
                # Flush leftover gradients if the last accumulation window is incomplete
                if micro_count % accum_steps != 0:
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                metrics['train/loss'] = train_loss / train_it
                # torcheval returns (recall, threshold) for BinaryRecallAtFixedPrecision
                train_ap = average_precision.compute().item()
                mr_tuple = maximum_recall.compute()
                try:
                    train_mr = float(mr_tuple[0].item())
                    train_thr_at_prec = float(mr_tuple[1].item())
                except Exception:
                    # Fallback if API changes: only recall available
                    train_mr = float(mr_tuple if not torch.is_tensor(mr_tuple) else mr_tuple.item())
                    train_thr_at_prec = 0.5
                # 同步计算 P=0.99 的阈值（训练侧）
                try:
                    mr_tuple_p99 = maximum_recall_p99.compute()
                    metrics['train/thr_at_prec_p99'] = float(mr_tuple_p99[1].item()) if isinstance(mr_tuple_p99, (tuple, list)) else float('nan')
                except Exception:
                    pass
                metrics['train/avgprec'] = train_ap
                metrics['train/max_rec'] = train_mr
                metrics['train/thr_at_prec'] = train_thr_at_prec

                average_precision.reset()
                maximum_recall.reset()
                maximum_recall_p99.reset()

                # (verbosity reduced) Skip detailed train pos/neg score stats; keep essential metrics only
                try:
                    tr_scores = torch.cat(train_scores_epoch) if len(train_scores_epoch) > 0 else torch.tensor([])
                    tr_labels = torch.cat(train_labels_epoch) if len(train_labels_epoch) > 0 else torch.tensor([])
                    if tr_scores.numel() > 0 and tr_labels.numel() == tr_scores.numel():
                        metrics['train/qe_pos_ratio'] = float((tr_labels == 1).float().mean().item())
                except Exception:
                    pass

                # (verbosity reduced) Skip per-epoch qe_pos quartiles and neighborhood-size metrics

                # Print train confusion matrices after epoch
                try:
                    tr_scores = torch.cat(train_scores_epoch) if len(train_scores_epoch) > 0 else torch.tensor([])
                    tr_labels = torch.cat(train_labels_epoch) if len(train_labels_epoch) > 0 else torch.tensor([])
                    tp, fp, tn, fn, pos, neg = _cm_counts(tr_scores, tr_labels, thr=0.50)
                    tqdm.write(f"[TRAIN CM] thr=0.50 -> TP:{tp} FP:{fp} TN:{tn} FN:{fn} (pos={pos}, neg={neg})")
                    tp, fp, tn, fn, pos, neg = _cm_counts(tr_scores, tr_labels, thr=float(train_thr_at_prec))
                    tqdm.write(f"[TRAIN CM] thr@prec=1.0 ({train_thr_at_prec:.4f}) -> TP:{tp} FP:{fp} TN:{tn} FN:{fn}")
                    # 额外打印：查询边分数的 max_pos/max_neg，快速判断是否“负例分高于正例”
                    try:
                        if tr_scores.numel() > 0:
                            pos_mask = (tr_labels == 1)
                            neg_mask = (tr_labels == 0)
                            max_pos = float(tr_scores[pos_mask].max().item()) if torch.any(pos_mask) else float('nan')
                            max_neg = float(tr_scores[neg_mask].max().item()) if torch.any(neg_mask) else float('nan')
                            tqdm.write(f"[TRAIN DBG] qe max_pos={max_pos:.4f}, max_neg={max_neg:.4f}")
                            metrics['train/qe_max_pos'] = max_pos
                            metrics['train/qe_max_neg'] = max_neg
                    except Exception:
                        pass
                except Exception:
                    pass


            if self.params.gnn.eval:
                self.gnn.eval()

                with torch.no_grad():
                    
                    val_progress = tqdm(self.val_graph_loader, dynamic_ncols=True, mininterval=0.1)
                    val_loss = 0.0
                    val_scores_epoch: list[torch.Tensor] = []
                    val_labels_epoch: list[torch.Tensor] = []
                    val_qe_pos_counts: list[int] = []
                    val_qe_tot_counts: list[int] = []
                    val_allow_sizes: list[int] = []
                    val_topk_targets: list[int] = []
                    val_nbr_sizes: list[int] = []

                    for val_it, data in enumerate(val_progress):
                        
                        data = data.to(self.device)
                        out = self.gnn.forward(data)

                        pred_scores = out[0].squeeze(-1)

                        # Debug: show query-edge positives; keep progress bar intact
                        try:
                            qe_mask = (data.query_edges == 1)
                            pos = int(torch.sum(data.y[qe_mask]).item())
                            tot = int(torch.sum(qe_mask).item())
                            val_qe_pos_counts.append(pos)
                            val_qe_tot_counts.append(tot if tot > 0 else 0)
                            try:
                                val_allow_sizes.append(int(getattr(data, 'allow_size', torch.tensor([-1]))[0].detach().cpu().item()))
                                val_topk_targets.append(int(getattr(data, 'target_topk', torch.tensor([-1]))[0].detach().cpu().item()))
                                val_nbr_sizes.append(int(getattr(data, 'nbr_final_size', torch.tensor([-1]))[0].detach().cpu().item()))
                            except Exception:
                                pass
                        except Exception:
                            pos, tot = 0, 0

                        # try: 
                        if not torch.isnan(pred_scores).any():
                            binary_loss = F.binary_cross_entropy(pred_scores, data.y.float())
                            if torch.sum(data.query_edges == 1) > 0:
                                average_precision.update(pred_scores[data.query_edges == 1], data.y[data.query_edges == 1])
                                maximum_recall.update(pred_scores[data.query_edges == 1], data.y[data.query_edges == 1])
                                maximum_recall_p99.update(pred_scores[data.query_edges == 1], data.y[data.query_edges == 1])
                                try:
                                    qe_mask = (data.query_edges == 1)
                                    val_scores_epoch.append(pred_scores[qe_mask].detach().cpu())
                                    val_labels_epoch.append(data.y[qe_mask].detach().cpu())
                                except Exception:
                                    pass
                            
                        else:
                            # NaN encountered: skip metric updates and use zero loss tensor for logging
                            print("observed NaNs in validation output; using zero loss for this batch")
                            binary_loss = torch.tensor(0.0, device=pred_scores.device)
                        # 验证阶段只进行正向与指标统计，确保与论文报告的 AP/Recall 数值对齐。

                        loss = binary_loss
                        
                        val_loss += loss.item()

                        # Update progress bar description/postfix so it ‘moves’ and shows positives
                        val_progress.set_description(f"Loss: {loss.item():.4f}")
                        try:
                            val_progress.set_postfix({"qe_pos": f"{pos}/{tot}"})
                        except Exception:
                            pass
                        try:
                            max_it = int(getattr(self.params.gnn, 'max_it_epoch', -1))
                        except Exception:
                            max_it = -1
                        if max_it > 0 and val_it > max_it:
                            break

                    metrics['val/loss'] = val_loss / val_it
                    val_ap = average_precision.compute().item()
                    mr_tuple = maximum_recall.compute()
                    try:
                        val_mr = float(mr_tuple[0].item())
                        val_thr_at_prec = float(mr_tuple[1].item())
                    except Exception:
                        val_mr = float(mr_tuple if not torch.is_tensor(mr_tuple) else mr_tuple.item())
                        val_thr_at_prec = 0.5
                    metrics['val/avgprec'] = val_ap
                    metrics['val/max_rec'] = val_mr
                    average_precision.reset()
                    maximum_recall.reset()
                    # 计算/记录 Recall@Prec=0.99（辅助判断）
                    try:
                        mr_tuple_p99 = maximum_recall_p99.compute()
                        val_mr_p99 = float(mr_tuple_p99[0].item()) if isinstance(mr_tuple_p99, (tuple, list)) else float(mr_tuple_p99)
                        metrics['val/max_rec_p99'] = val_mr_p99
                    except Exception:
                        pass
                    maximum_recall_p99.reset()

                    # (verbosity reduced) Skip per-epoch validation qe_pos quartiles and neighborhood-size metrics

                    # Epoch-level score distribution diagnostics (validation, query edges)
                    try:
                        v_scores = torch.cat(val_scores_epoch) if len(val_scores_epoch) > 0 else torch.tensor([])
                        v_labels = torch.cat(val_labels_epoch) if len(val_labels_epoch) > 0 else torch.tensor([])
                        if v_scores.numel() > 0 and v_labels.numel() == v_scores.numel():
                            pos_scores = v_scores[v_labels == 1]
                            neg_scores = v_scores[v_labels == 0]
                        # (verbosity reduced) Skip detailed validation pos/neg score stats and margin; keep qe_pos_ratio
                            metrics['val/qe_pos_ratio'] = float((v_labels == 1).float().mean().item())
                    except Exception:
                        pass

                    # Print val confusion matrices after epoch
                    try:
                        v_scores = torch.cat(val_scores_epoch) if len(val_scores_epoch) > 0 else torch.tensor([])
                        v_labels = torch.cat(val_labels_epoch) if len(val_labels_epoch) > 0 else torch.tensor([])
                        tp, fp, tn, fn, pos, neg = _cm_counts(v_scores, v_labels, thr=0.50)
                        tqdm.write(f"[VAL   CM] thr=0.50 -> TP:{tp} FP:{fp} TN:{tn} FN:{fn} (pos={pos}, neg={neg})")
                        tp, fp, tn, fn, pos, neg = _cm_counts(v_scores, v_labels, thr=float(val_thr_at_prec))
                        tqdm.write(f"[VAL   CM] thr@prec=1.0 ({val_thr_at_prec:.4f}) -> TP:{tp} FP:{fp} TN:{tn} FN:{fn}")
                        try:
                            if v_scores.numel() > 0:
                                pos_mask = (v_labels == 1)
                                neg_mask = (v_labels == 0)
                                max_pos = float(v_scores[pos_mask].max().item()) if torch.any(pos_mask) else float('nan')
                                max_neg = float(v_scores[neg_mask].max().item()) if torch.any(neg_mask) else float('nan')
                                tqdm.write(f"[VAL   DBG] qe max_pos={max_pos:.4f}, max_neg={max_neg:.4f}")
                                metrics['val/qe_max_pos'] = max_pos
                                metrics['val/qe_max_neg'] = max_neg
                        except Exception:
                            pass
                    except Exception:
                        pass
            
            tqdm.write(f"Epoch {epoch}:")
            tqdm.write('train/avgprec: ' + str(metrics['train/avgprec']))
            tqdm.write('train/max_rec: ' + str(metrics['train/max_rec']))
            tqdm.write('val/avgprec: ' + str(metrics['val/avgprec'])) if self.params.gnn.eval else None
            tqdm.write('val/max_rec: ' + str(metrics['val/max_rec'])) if self.params.gnn.eval else None
            # (verbosity reduced) Skip qe_pos and neighborhood diagnostics prints

            # Step scheduler and log current LR
            try:
                current_lr = optimizer.param_groups[0]['lr']
            except Exception:
                current_lr = float(self.params.gnn.lr)
            metrics['train/lr'] = current_lr

            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    ref_loss = metrics['val/loss'] if self.params.gnn.eval else metrics['train/loss']
                    self.scheduler.step(ref_loss)
                else:
                    self.scheduler.step()

            wandb.log(metrics)
            
            if epoch > -1 and self.params.gnn.save_checkpoint:
                checkpoint_folder = os.path.join(self.params.paths.checkpoints,
                                               wandb.run.name)
                if not os.path.exists(checkpoint_folder):
                    os.makedirs(checkpoint_folder, exist_ok=True)
                # 每轮保存 state_dict，便于与论文 ablation 对照，或供 inference_loopgnn.py 调用。
                torch.save(self.gnn.state_dict(), os.path.join(checkpoint_folder, f"gnn_ep{epoch}.pth"))

            del metrics


@hydra.main(version_base=None, config_path="../../config", config_name="config_HAUD")
def main(params: DictConfig):

    wandb.init(project="[loopgnn]",
            #entity="wlinqi-ocean-university-of-china-org",
            config=OmegaConf.to_container(params),
            mode="online" if params.main.wandb else "disabled",
            )
    # wandb 用于记录损失和指标，与论文表格中的结果保持可追溯；若不需要可在配置中关闭。

    if params.main.wandb:
        wandb_run_name = wandb.run.name

    trainer = LoopGNNTrainer(params)
    trainer.train()

    wandb.run.finish()

if __name__ == "__main__":
    main()
