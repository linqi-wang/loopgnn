import os
import random
from dataclasses import dataclass
from typing import List, Tuple

import hydra
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision as tv
from omegaconf import DictConfig, OmegaConf
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from loopgnn.data.td2_keyframes import TD2Keyframes
from loopgnn.models.netvlad import NetVLAD
from loopgnn.utils.vlad import compute_retrieval_recall

# AMP 兼容导入：优先 torch.amp，回退到 torch.cuda.amp，再不行则禁用
try:
    from torch.amp import autocast, GradScaler
    AMP_USES_DEVICE_ARG = True
except Exception:
    try:
        from torch.cuda.amp import autocast, GradScaler  # type: ignore
        AMP_USES_DEVICE_ARG = False
    except Exception:
        autocast = None
        AMP_USES_DEVICE_ARG = False
        class GradScaler:  # 轻量回退：在 CPU 或极旧环境下禁用 AMP
            def __init__(self, *args, **kwargs):
                pass
            def scale(self, x):
                return x
            def step(self, opt):
                opt.step()
            def update(self):
                pass


# --------------------------- Defaults & utils -------------------------------

def _get(params: DictConfig, key: str, default):
    try:
        val = OmegaConf.select(params, key)
        return default if val is None else val
    except Exception:
        return default


@dataclass
class NetVLADCfg:
    backbone: str = "resnet34"
    cluster_size: int = 64
    out_dim: int | None = None  # 若为 None，直接使用 C*K 展平
    lr: float = 1e-4
    weight_decay: float = 1e-4
    batch_size: int = 8
    num_epochs: int = 10
    freeze_backbone_epochs: int = 1
    img_size: int = 512
    eval_every: int = 1
    temperature: float = 0.07
    max_pairs_per_scene: int | None = None
    use_amp: bool = True


def load_netvlad_cfg(params: DictConfig) -> NetVLADCfg:
    d = NetVLADCfg()
    d.backbone = _get(params, "netvlad.backbone", d.backbone)
    d.cluster_size = int(_get(params, "netvlad.cluster_size", d.cluster_size))
    d.out_dim = _get(params, "netvlad.out_dim", d.out_dim)
    d.lr = float(_get(params, "netvlad.lr", d.lr))
    d.weight_decay = float(_get(params, "netvlad.weight_decay", d.weight_decay))
    d.batch_size = int(_get(params, "netvlad.batch_size", d.batch_size))
    d.num_epochs = int(_get(params, "netvlad.num_epochs", d.num_epochs))
    d.freeze_backbone_epochs = int(_get(params, "netvlad.freeze_backbone_epochs", d.freeze_backbone_epochs))
    d.img_size = int(_get(params, "netvlad.img_size", d.img_size))
    d.eval_every = int(_get(params, "netvlad.eval_every", d.eval_every))
    d.temperature = float(_get(params, "netvlad.temperature", d.temperature))
    d.max_pairs_per_scene = _get(params, "netvlad.max_pairs_per_scene", d.max_pairs_per_scene)
    d.use_amp = bool(_get(params, "netvlad.use_amp", d.use_amp))
    return d


# ------------------------- Dataset: positive pairs --------------------------

class NetVLADPairsDataset(Dataset):
    """Return positive image pairs (q, p) using GT loop matrix.
    If a frame has no GT loop, fall back to a nearby frame (+/- 10 indices).
    """

    def __init__(self, td2: TD2Keyframes, img_size: int, max_pairs_per_scene: int | None = None):
        self.td2 = td2
        self.img_size = img_size
        self.max_pairs_per_scene = max_pairs_per_scene
        self.pairs: List[Tuple[str, str]] = []

        # Build per-scene positive pairs
        for scene_idx in range(len(td2.sequences)):
            scene_len = len(td2.keyframes[scene_idx])
            gt = td2.gt_loop_matrix[scene_idx]
            paths = [td2.keyframes[scene_idx][i]["left_image"] for i in range(scene_len)]
            local_pairs = []
            for i in range(scene_len):
                pos = np.where(gt[i] == 1)[0]
                if len(pos) > 0:
                    j = int(random.choice(pos))
                    local_pairs.append((paths[i], paths[j]))
                else:
                    j = min(scene_len - 1, i + 10)
                    if i != j:
                        local_pairs.append((paths[i], paths[j]))
            if self.max_pairs_per_scene is not None:
                random.shuffle(local_pairs)
                local_pairs = local_pairs[: int(self.max_pairs_per_scene)]
            self.pairs.extend(local_pairs)

        self.tx = tv.transforms.Compose(
            [
                tv.transforms.ToPILImage(),
                tv.transforms.Resize(self.img_size, interpolation=tv.transforms.InterpolationMode.BILINEAR),
                tv.transforms.CenterCrop(self.img_size),
                tv.transforms.ToTensor(),
                tv.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self):
        return len(self.pairs)

    def _imread(self, path: str) -> torch.Tensor:
        import cv2

        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return self.tx(img)

    def __getitem__(self, idx):
        a, b = self.pairs[idx]
        return self._imread(a), self._imread(b)


# -------------------------- Model: CNN + NetVLAD ----------------------------

class NetVLADEncoder(nn.Module):
    def __init__(self, backbone: str = "resnet50", cluster_size: int = 64, out_dim: int | None = None):
        super().__init__()
        if backbone.lower() == "resnet18":
            base = tv.models.resnet18(weights=tv.models.ResNet18_Weights.IMAGENET1K_V1)
            C = 512
        elif backbone.lower() == "resnet34":
            base = tv.models.resnet34(weights=tv.models.ResNet34_Weights.IMAGENET1K_V1)
            C = 512
        else:
            base = tv.models.resnet50(weights=tv.models.ResNet50_Weights.IMAGENET1K_V2)
            C = 2048
        # trunk 到 layer4 的特征图
        self.trunk = nn.Sequential(*list(base.children())[:-2])
        self.netvlad = NetVLAD(num_clusters=cluster_size, dim=C, normalize_input=True)
        self.proj = None
        if out_dim is not None:
            self.proj = nn.Linear(cluster_size * C, out_dim)

    @torch.no_grad()
    def init_clusters(self, imgs: torch.Tensor, device: torch.device, num_desc_samples: int = 100000):
        """Initialize NetVLAD clusters with KMeans on random conv descriptors."""
        self.eval()
        feats = self.trunk(imgs.to(device))  # [N, C, H, W]
        C = feats.shape[1]
        desc = feats.permute(0, 2, 3, 1).reshape(-1, C)
        if desc.shape[0] > num_desc_samples:
            idx = torch.randperm(desc.shape[0])[:num_desc_samples]
            desc = desc[idx]
        kmeans = KMeans(n_clusters=self.netvlad.num_clusters, n_init=10)
        kmeans.fit(desc.cpu().numpy())
        clsts = kmeans.cluster_centers_.astype(np.float32)
        self.netvlad.init_params(clsts, desc.cpu().numpy())
        # 注意：init_params 使用 numpy -> torch.from_numpy，会把参数放在 CPU。
        # 必须将 NetVLAD 的可学习参数移回与模型一致的设备（GPU/CPU）。
        self.netvlad.to(device)
        # 显式确保权重在目标设备上（兼容某些旧版 PyTorch 的 .to 未覆盖 param.data 的情况）。
        if hasattr(self.netvlad, "centroids") and isinstance(self.netvlad.centroids, torch.nn.Parameter):
            self.netvlad.centroids.data = self.netvlad.centroids.data.to(device)
        if hasattr(self.netvlad, "conv"):
            self.netvlad.conv.weight.data = self.netvlad.conv.weight.data.to(device)
            if self.netvlad.conv.bias is not None:
                self.netvlad.conv.bias.data = self.netvlad.conv.bias.data.to(device)

    def forward(self, x):
        z = self.trunk(x)
        v = self.netvlad(z)  # [N, K*C]
        if self.proj is not None:
            v = self.proj(v)
        v = F.normalize(v, dim=1)
        return v


# ------------------------------- Loss ---------------------------------------

def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    """SimCLR-style NT-Xent with in-batch negatives. z1/z2 are [B, D], pairs aligned by index."""
    z = torch.cat([z1, z2], dim=0)  # [2B, D]
    z = F.normalize(z, dim=1)
    logits = z @ z.t() / temperature  # [2B, 2B]
    B2 = logits.shape[0]
    mask = torch.eye(B2, dtype=torch.bool, device=z.device)
    # FP16 下 -1e9 会溢出，使用当前 dtype 的最小有限值（或安全值）
    try:
        fill_val = torch.finfo(logits.dtype).min
        # 对于 float16，finfo.min≈-65504，更安全
    except Exception:
        fill_val = -1e4
    logits = logits.masked_fill(mask, fill_val)
    labels = torch.arange(0, B2, device=z.device)
    labels = (labels + (B2 // 2)) % B2  # positive index for each sample
    loss = F.cross_entropy(logits, labels)
    return loss


# ----------------------------- Training loop --------------------------------

def _descriptor_dir(params: DictConfig) -> str:
    return os.path.join(
        params.paths.project,
        "data",
        params.main.dataset,
        "netvlad_e2e",
    )


def export_descriptors(model: NetVLADEncoder, params: DictConfig, split: str, device: torch.device):
    model.eval()
    dataset_path = params.paths.data[params.main.dataset]
    seqs = params.data[params.main.dataset][split]
    stride = int(getattr(params, 'preprocessing', {}).get('keyframe_stride', 1)) if hasattr(params, 'preprocessing') else 1
    td = TD2Keyframes(dataset_path, split=split, seqs=seqs, scene_wise=True, cross_seq_loops=params.preprocessing.cross_seq_loops[split], keyframe_stride=stride)

    # image loader matching train transforms
    tx = tv.transforms.Compose(
        [
            tv.transforms.ToPILImage(),
            tv.transforms.Resize(_get(params, "netvlad.img_size", 320), interpolation=tv.transforms.InterpolationMode.BILINEAR),
            tv.transforms.CenterCrop(_get(params, "netvlad.img_size", 320)),
            tv.transforms.ToTensor(),
            tv.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    def _imread(path: str) -> torch.Tensor:
        import cv2

        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return tx(img)

    with torch.no_grad():
        # scene-wise导出，保持与现有评估兼容
        all_desc = []
        for scene_idx in range(len(td.sequences)):
            paths = [td.keyframes[scene_idx][i]["left_image"] for i in range(len(td.keyframes[scene_idx]))]
            scene_desc = []
            for p in tqdm(paths, desc=f"Export {split}/scene{scene_idx}"):
                x = _imread(p).unsqueeze(0).to(device)
                v = model(x).squeeze(0).cpu()
                scene_desc.append(v)
            scene_desc = torch.stack(scene_desc, dim=0)
            all_desc.append(scene_desc)

        # 拼接为统一张量，按现有脚本的保存习惯写入
        out = torch.cat(all_desc, dim=0)
        os.makedirs(_descriptor_dir(params), exist_ok=True)
        torch.save(out, os.path.join(_descriptor_dir(params), f"{params.main.dataset}_{split}_global_descriptors.pt"))


@hydra.main(version_base=None, config_path="../../config", config_name="config_HAUD")
def main(params: DictConfig):
    cfg = load_netvlad_cfg(params)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build TD2Keyframes to enumerate images and GT loops
    dataset_path = params.paths.data[params.main.dataset]
    train_scenes = params.data[params.main.dataset].train
    test_scenes = params.data[params.main.dataset].test

    # NetVLAD 训练采用 scene_wise=True（按场景成对采样），此时必须关闭 cross_seq_loops
    cross_train = bool(_get(params, "preprocessing.cross_seq_loops.train", False))
    if cross_train:
        print("[NetVLAD-E2E] cross_seq_loops(train)=True 与 scene_wise=True 冲突，已自动关闭 cross-seq loops 以按场景采样正例。")
    td_train = TD2Keyframes(
        dataset_path,
        split="train",
        seqs=train_scenes,
        scene_wise=True,
        cross_seq_loops=False,
        keyframe_stride=stride,
    )
    train_ds = NetVLADPairsDataset(td_train, img_size=cfg.img_size, max_pairs_per_scene=cfg.max_pairs_per_scene)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=4,
        drop_last=True,
        pin_memory=True,
        persistent_workers=True,
    )

    # Model
    model = NetVLADEncoder(cfg.backbone, cfg.cluster_size, cfg.out_dim).to(device)

    # Init clusters with a small random batch
    init_imgs = []
    for i in range(min(8, len(train_ds))):
        a, _ = train_ds[i]
        init_imgs.append(a)
    init_imgs = torch.stack(init_imgs, dim=0)
    model.init_clusters(init_imgs, device)

    # Optim + AMP
    optim = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    amp_enabled = bool(cfg.use_amp and torch.cuda.is_available())
    try:
        scaler = GradScaler('cuda', enabled=amp_enabled)
    except TypeError:
        scaler = GradScaler(enabled=amp_enabled)

    # Optionally freeze backbone for first few epochs
    def set_backbone_requires_grad(flag: bool):
        for p in model.trunk.parameters():
            p.requires_grad = flag

    set_backbone_requires_grad(cfg.freeze_backbone_epochs <= 0)

    for epoch in range(cfg.num_epochs):
        if epoch == cfg.freeze_backbone_epochs:
            set_backbone_requires_grad(True)

        model.train()
        running = 0.0
        pbar = tqdm(train_loader, dynamic_ncols=True)
        for imgs_a, imgs_b in pbar:
            imgs_a = imgs_a.to(device, non_blocking=True)
            imgs_b = imgs_b.to(device, non_blocking=True)
            # 兼容 torch.amp.autocast 与 torch.cuda.amp.autocast
            if autocast is not None:
                try:
                    ctx = autocast('cuda', enabled=amp_enabled)
                except TypeError:
                    ctx = autocast(enabled=amp_enabled)
            else:
                ctx = torch.autocast('cuda', enabled=False)
            with ctx:
                z1 = model(imgs_a)
                z2 = model(imgs_b)
                loss = nt_xent_loss(z1, z2, temperature=cfg.temperature)
            optim.zero_grad(set_to_none=True)
            if amp_enabled:
                scaler.scale(loss).backward()
                scaler.step(optim)
                scaler.update()
            else:
                loss.backward()
                optim.step()
            running += float(loss.item())
            pbar.set_description(f"Epoch {epoch} | Loss {loss.item():.4f}")
        # 在 epoch 结束清理缓存，降低碎片化风险
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        print(f"Epoch {epoch}: train loss={running/len(train_loader):.4f}")

        # Export descriptors & evaluate every eval_every epochs
        if (epoch + 1) % cfg.eval_every == 0 or (epoch + 1) == cfg.num_epochs:
            export_descriptors(model, params, split="test", device=device)
            # Wrap a light dataset-like object for compute_retrieval_recall
            td_test = TD2Keyframes(dataset_path, split="test", seqs=test_scenes, scene_wise=True, cross_seq_loops=params.preprocessing.cross_seq_loops["test"], keyframe_stride=stride)
            # Inject descriptors we just exported
            gdesc_path = os.path.join(_descriptor_dir(params), f"{params.main.dataset}_test_global_descriptors.pt")
            td_test.add_global_descriptors(torch.load(gdesc_path, weights_only=True))
            recall = compute_retrieval_recall(td_test)
            print("[NetVLAD-E2E] scene-wise retrieval recall:", recall)

        # Save checkpoint
        ckpt_dir = os.path.join(params.paths.project, "learning/loopgnn/checkpoints_netvlad")
        os.makedirs(ckpt_dir, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(ckpt_dir, f"netvlad_{cfg.backbone}_K{cfg.cluster_size}_ep{epoch}.pth"))


if __name__ == "__main__":
    main()
