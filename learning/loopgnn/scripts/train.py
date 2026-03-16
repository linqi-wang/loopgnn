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

                for train_it, data in enumerate(train_progress):
                    
                    data = data.to(self.device)
                    out = self.gnn.forward(data)
                
                    pred_scores = out[0].squeeze(-1)

                    if torch.isnan(pred_scores).any():
                        print("observed NaNs in network output")
                        binary_loss = 0.0
                    else:
                        loop_w = float(getattr(self.params.gnn, 'loop_weight', 1.0))
                        # positive class weighting for BCE on edges and query-edges
                        pos_w = float(getattr(self.params.gnn, 'pos_weight', 1.0))
                        per_edge_w = torch.where(data.y == 1, torch.tensor(pos_w, device=pred_scores.device, dtype=pred_scores.dtype), torch.tensor(1.0, device=pred_scores.device, dtype=pred_scores.dtype))
                        bce_all = F.binary_cross_entropy(pred_scores, data.y.float(), weight=per_edge_w)
                        qe_mask = (data.query_edges == 1)
                        if torch.any(qe_mask):
                            qe_w = per_edge_w[qe_mask]
                            bce_qe = F.binary_cross_entropy(pred_scores[qe_mask], data.y[qe_mask].float(), weight=qe_w)
                        else:
                            bce_qe = torch.tensor(0.0, device=pred_scores.device)
                        binary_loss = bce_all + loop_w * bce_qe
                        # 第一项：所有候选边的 BCE；第二项：只针对包含查询帧的边加权 0.2，
                        # 对应论文中“针对查询-候选对的精调”策略，提升高价值边的学习力度。
                    
                    # Scale loss by accumulation steps
                    loss = binary_loss / accum_steps
                
                    average_precision.update(pred_scores[data.query_edges == 1], data.y[data.query_edges == 1])
                    maximum_recall.update(pred_scores[data.query_edges == 1], data.y[data.query_edges == 1])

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
                        # 若因显存导致异常，回退到只依赖主 BCE 的反传。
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
                metrics['train/avgprec'] = train_ap
                metrics['train/max_rec'] = train_mr

                average_precision.reset()
                maximum_recall.reset()

                # Print train confusion matrices after epoch
                try:
                    tr_scores = torch.cat(train_scores_epoch) if len(train_scores_epoch) > 0 else torch.tensor([])
                    tr_labels = torch.cat(train_labels_epoch) if len(train_labels_epoch) > 0 else torch.tensor([])
                    tp, fp, tn, fn, pos, neg = _cm_counts(tr_scores, tr_labels, thr=0.50)
                    tqdm.write(f"[TRAIN CM] thr=0.50 -> TP:{tp} FP:{fp} TN:{tn} FN:{fn} (pos={pos}, neg={neg})")
                    tp, fp, tn, fn, pos, neg = _cm_counts(tr_scores, tr_labels, thr=float(train_thr_at_prec))
                    tqdm.write(f"[TRAIN CM] thr@prec=1.0 ({train_thr_at_prec:.4f}) -> TP:{tp} FP:{fp} TN:{tn} FN:{fn}")
                except Exception:
                    pass


            if self.params.gnn.eval:
                self.gnn.eval()

                with torch.no_grad():
                    
                    val_progress = tqdm(self.val_graph_loader, dynamic_ncols=True, mininterval=0.1)
                    val_loss = 0.0
                    val_scores_epoch: list[torch.Tensor] = []
                    val_labels_epoch: list[torch.Tensor] = []

                    for val_it, data in enumerate(val_progress):
                        
                        data = data.to(self.device)
                        out = self.gnn.forward(data)

                        pred_scores = out[0].squeeze(-1)

                        # Debug: show query-edge positives; keep progress bar intact
                        try:
                            qe_mask = (data.query_edges == 1)
                            pos = int(torch.sum(data.y[qe_mask]).item())
                            tot = int(torch.sum(qe_mask).item())
                        except Exception:
                            pos, tot = 0, 0

                        # try: 
                        if not torch.isnan(pred_scores).any():
                            binary_loss = F.binary_cross_entropy(pred_scores, data.y.float())
                            if torch.sum(data.query_edges == 1) > 0:
                                average_precision.update(pred_scores[data.query_edges == 1], data.y[data.query_edges == 1])
                                maximum_recall.update(pred_scores[data.query_edges == 1], data.y[data.query_edges == 1])
                                try:
                                    qe_mask = (data.query_edges == 1)
                                    val_scores_epoch.append(pred_scores[qe_mask].detach().cpu())
                                    val_labels_epoch.append(data.y[qe_mask].detach().cpu())
                                except Exception:
                                    pass
                            
                        else:
                            print(f"observed NaNs in network output {torch.isnan(pred_scores).any()}, {torch.isnan(data.y).any()}")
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

                    # Print val confusion matrices after epoch
                    try:
                        v_scores = torch.cat(val_scores_epoch) if len(val_scores_epoch) > 0 else torch.tensor([])
                        v_labels = torch.cat(val_labels_epoch) if len(val_labels_epoch) > 0 else torch.tensor([])
                        tp, fp, tn, fn, pos, neg = _cm_counts(v_scores, v_labels, thr=0.50)
                        tqdm.write(f"[VAL   CM] thr=0.50 -> TP:{tp} FP:{fp} TN:{tn} FN:{fn} (pos={pos}, neg={neg})")
                        tp, fp, tn, fn, pos, neg = _cm_counts(v_scores, v_labels, thr=float(val_thr_at_prec))
                        tqdm.write(f"[VAL   CM] thr@prec=1.0 ({val_thr_at_prec:.4f}) -> TP:{tp} FP:{fp} TN:{tn} FN:{fn}")
                    except Exception:
                        pass
            
            tqdm.write(f"Epoch {epoch}:")
            tqdm.write('train/avgprec: ' + str(metrics['train/avgprec']))
            tqdm.write('train/max_rec: ' + str(metrics['train/max_rec']))
            tqdm.write('val/avgprec: ' + str(metrics['val/avgprec'])) if self.params.gnn.eval else None
            tqdm.write('val/max_rec: ' + str(metrics['val/max_rec'])) if self.params.gnn.eval else None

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
