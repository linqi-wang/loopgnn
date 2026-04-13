import os
import re
from typing import Tuple

import hydra
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch_geometric
from omegaconf import DictConfig, OmegaConf
from torcheval.metrics import BinaryAUPRC, BinaryRecallAtFixedPrecision

from loopgnn.data.graph_data import GraphDataset
from loopgnn.models.network import LoopGNN


# 屏蔽第三方库（如 wandb）带来的 Pydantic v2 告警
try:
    import warnings
    from pydantic._internal._generate_schema import UnsupportedFieldAttributeWarning
    warnings.filterwarnings("ignore", category=UnsupportedFieldAttributeWarning)
except Exception:
    pass


def _collect_scores(
    params: DictConfig,
    split: str = "test",
    only_query_edges: bool = True,
    max_batches: int | None = None,
    scenes_override: list | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """遍历数据集并收集模型最后一层的边分类分数与标签。

    返回 (pos_scores, neg_scores)，均为 1D numpy 数组。
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1) 数据集（支持只选定部分序列）
    scenes = params.data[params.main.dataset][split]
    if scenes_override is not None:
        # 允许字符串或列表；统一转为字符串列表
        if isinstance(scenes_override, (str, int)):
            scenes = [str(scenes_override)]
        else:
            scenes = [str(s) for s in scenes_override]
    dataset = GraphDataset(params, scenes, split=split)
    loader = torch_geometric.loader.DataLoader(
        dataset, batch_size=1, num_workers=2, shuffle=False
    )

    # 2) 模型 + checkpoint
    model = LoopGNN(params).to(device)
    ckpt_path = getattr(params.inference, "checkpoint", None)
    if ckpt_path and os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location=device)
        try:
            model.load_state_dict(state, strict=False)
        except Exception:
            # 兼容部分权重名变化
            missing, unexpected = model.load_state_dict(state, strict=False)
    model.eval()

    pos_scores, neg_scores = [], []

    with torch.no_grad():
        for i, data in enumerate(loader):
            data = data.to(device)
            out = model.forward(data)[0].squeeze(-1)

            y = data.y.detach().float()
            s = out.detach()

            if only_query_edges and hasattr(data, "query_edges"):
                mask = (data.query_edges == 1)
                y, s = y[mask], s[mask]

            # 过滤 NaN
            valid = ~torch.isnan(s)
            y, s = y[valid].cpu(), s[valid].cpu()

            if y.numel() > 0:
                pos_scores.append(s[y == 1])
                neg_scores.append(s[y == 0])

            if max_batches is not None and i + 1 >= int(max_batches):
                break

    # 拼接为 1D numpy
    pos = torch.cat(pos_scores) if len(pos_scores) else torch.tensor([])
    neg = torch.cat(neg_scores) if len(neg_scores) else torch.tensor([])
    return pos.numpy(), neg.numpy()


def _plot_hist(pos: np.ndarray, neg: np.ndarray, save_path: str, thr: float = 0.5):
    plt.figure(figsize=(8, 4))
    bins = np.linspace(0, 1, 31)
    # 归一化密度直方图
    plt.hist(neg, bins=bins, density=True, alpha=0.6, label=f"neg (n={len(neg)})")
    plt.hist(pos, bins=bins, density=True, alpha=0.6, label=f"pos (n={len(pos)})")
    plt.axvline(thr, color="k", linestyle="--", label=f"thr={thr}")
    plt.xlabel("Predicted edge score")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=800)
    plt.close()


def _infer_epoch_from_ckpt(path: str | None) -> str:
    if not path:
        return ""
    m = re.search(r"ep(\d+)", os.path.basename(path))
    return f"_ep{m.group(1)}" if m else ""


@hydra.main(version_base=None, config_path="../../config", config_name="config_HAUD1")
def main(params: DictConfig):
    # 从 OmegaConf 读取可视化参数，支持在配置文件或命令行覆盖（例如 +viz.split=test）
    def _get(path, default=None):
        try:
            val = OmegaConf.select(params, path)
            return default if val is None else val
        except Exception:
            return default

    split = str(_get("viz.split", "test"))
    only_query = bool(_get("viz.only_query", True))
    max_batches = _get("viz.max_batches", None)
    seqs = _get("viz.seqs", None)
    # 兼容单值或逗号分隔字符串
    if isinstance(seqs, str) and "," in seqs:
        seqs = [s.strip() for s in seqs.split(",") if len(s.strip()) > 0]

    pos, neg = _collect_scores(
        params,
        split=split,
        only_query_edges=only_query,
        max_batches=max_batches,
        scenes_override=seqs,
    )

    # 评估 AP 与“precision=1 的最大召回”阈值（用于参考，不强制画在图上）
    if pos.size + neg.size == 0:
        print("No edges collected to visualize.")
        return
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones_like(pos), np.zeros_like(neg)])
    ap = BinaryAUPRC().update(torch.from_numpy(scores), torch.from_numpy(labels)).compute().item()
    br = BinaryRecallAtFixedPrecision(min_precision=1.0)
    rec, thr_at_prec = br.update(torch.from_numpy(scores), torch.from_numpy(labels)).compute()
    rec = float(rec.item()) if torch.is_tensor(rec) else float(rec)
    thr_at_prec = float(thr_at_prec.item()) if torch.is_tensor(thr_at_prec) else float(thr_at_prec)
    print(f"AP={ap:.4f}, max_rec@prec=1.0={rec:.4f}, thr_at_prec1={thr_at_prec:.4f}")

    # 保存图片
    ep_tag = _infer_epoch_from_ckpt(getattr(params.inference, "checkpoint", None))
    out_dir = os.path.join(params.paths.project, "viz")
    # 将选定序列（若有）拼到文件名，便于区分
    seq_tag = ""
    try:
        if isinstance(seqs, (list, tuple)) and len(seqs) == 1:
            seq_tag = f"_seq{str(seqs[0])}"
        elif isinstance(seqs, (list, tuple)) and len(seqs) > 1:
            seq_tag = f"_seq{len(seqs)}"
        elif isinstance(seqs, (str, int)):
            seq_tag = f"_seq{str(seqs)}"
    except Exception:
        pass

    out_path = os.path.join(out_dir, f"score_hist_{split}{seq_tag}{ep_tag}.png")
    thr = float(_get("viz.thr", 0.5))
    _plot_hist(pos, neg, out_path, thr=thr)
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
