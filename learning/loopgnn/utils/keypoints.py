import os
import sys

# 本文件统一封装多种局部特征与描述子提取器，供 LoopGNN 数据预处理阶段使用。
# 设计目标：
# 1. 提供一致的接口（forward 返回 keypoints, descriptors），方便切换不同算法；
# 2. 兼容第三方实现（如 xFeat、SuperPoint、ALIKED、OpenCV 的 ORB/SIFT 等）；
# 3. 支持从路径或张量读取图像，并在必要时做前处理（裁剪、缩放、归一化）。
# 初学者阅读时可以关注不同提取器的 preprocess / forward 实现，理解它们如何调用底层库。

# 将项目根目录加入 Python 搜索路径，确保后续可以导入 matching 等子模块。
# Project root (three levels up from this file)
base_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../"))
if base_path not in sys.path:
    sys.path.append(base_path)
"""
Ensure the in-repo package `imm/matching` is importable as top-level `matching`.
Some submodules use absolute imports `matching.*`, so we expose it.
"""
imm_path = os.path.join(base_path, "imm")
if imm_path not in sys.path:
    sys.path.append(imm_path)
import importlib, importlib.util, types
try:
    import matching  # noqa: F401
except ImportError:
    # Load imm/matching as a top-level package named 'matching'
    matching_pkg_dir = os.path.join(imm_path, 'matching')
    init_file = os.path.join(matching_pkg_dir, '__init__.py')
    spec = importlib.util.spec_from_file_location(
        'matching', init_file, submodule_search_locations=[matching_pkg_dir]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules['matching'] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)

# using to_numpy from matching.utils below; avoid early heavy third-party import

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
import torchvision.transforms as tfm
from matching import THIRD_PARTY_DIR, BaseMatcher
from matching.utils import add_to_path, to_numpy
from PIL import Image
#from imm.matching.third_party.LiftFeat.models.liftfeat_wrapper import LiftFeat as _LiftFeat
#from matching.third_party.LiftFeat.models.liftfeat_wrapper import LiftFeat

# add various keypoint model classes
# 将第三方实现（如 accelerated_features、LightGlue、XFeat）临时加入模块路径，
# 这样我们可以像导入本地包一样直接引用其内部的提取器类。
add_to_path(THIRD_PARTY_DIR.joinpath("accelerated_features"))
from matching.im_models import handcrafted
from matching.im_models.lightglue import ALIKED, LightGlueBase, SuperPoint
from modules.xfeat import XFeat
 
#from matching.im_models.liftfeat import LiftFeat
# Prefer importing via the in-repo `matching` package (already available) to avoid
# relying on a top-level `imm` package on sys.path.
from matching.third_party.LiftFeat.models.liftfeat_wrapper import LiftFeat, MODEL_PATH

# add_to_path(THIRD_PARTY_DIR.joinpath("LiftFeat"), insert=0)
# from models.liftfeat_wrapper import LiftFeat, MODEL_PATH

class LiftFeatExtractor():
    def __init__(self, device="cpu", max_num_keypoints=4096, *args, **kwargs):
        self.device = device
        self.max_num_keypoints = max_num_keypoints
        self.model = LiftFeat() # 默认会加载 weights
        # 说明：本提取器 forward 返回 CPU 张量（kpts, descs）。
        # 下游（如 TD2/NCLT 的 generate_descriptors）会统一在调用处 .to(device)，
        # 这样避免在这里把结果搬回 GPU 又在后续拼接/保存时搬回 CPU 的额外拷贝成本。

    # def preprocess(self, img: torch.Tensor) -> torch.Tensor:
    #     # xFeat 底层期望输入形状为 [B, C, H, W]。
    #     # 若上游传入的是单张图像 [C, H, W]，需要扩维至批量格式。
    #     while img.ndim < 4:
    #         img = img.unsqueeze(0)
    #     return self.model.parse_input(img)
    
    @staticmethod
    def load_image(path: str | Path, cut_below: int | None = None, resize: int | tuple | None = None):
        import cv2
        img = cv2.imread(str(path))  # BGR
        if img is None:
            raise FileNotFoundError(path)
        # 与 xFeatExtractor 保持一致：可选将图像下方区域置零，避免下部干扰
        if isinstance(cut_below, int) and cut_below >= 0 and cut_below < img.shape[0]:
            img[cut_below:, :, :] = 0
        if resize is not None:
            if isinstance(resize, int):
                resize = (resize, resize)
            img = cv2.resize(img, resize, interpolation=cv2.INTER_AREA)
        return img  # numpy H×W×C

    @torch.inference_mode()
    def forward(self, img):
        # 支持 torch.Tensor 或 numpy
        if isinstance(img, torch.Tensor):
            img = to_numpy(img).transpose(1, 2, 0)  # C,H,W -> H,W,C（RGB）
            import cv2
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        assert isinstance(img, np.ndarray), "LiftFeat requires numpy ndarray BGR"

        # 1) LiftFeat 返回字典，不是元组
        data = self.model.extract(img)   # {'descriptors': descs, 'keypoints': kpts, 'scores': scores}

        # 2) 取回 keypoints / descriptors / scores，并搬到 CPU
        kpts = data["keypoints"].detach().cpu().to(torch.float32)
        descs = data["descriptors"].detach().cpu().to(torch.float32)
        scores = data.get("scores", None)
        if torch.is_tensor(scores):
            scores = scores.detach().cpu().to(torch.float32)

        # 2.1) 先按分数排序，再做空间均衡选点，避免只保留上半区域
        H = img.shape[0]
        N = descs.shape[0]
        num_kp = self.max_num_keypoints
        if N > 0:
            if scores is not None and scores.numel() == N:
                order = torch.argsort(scores, descending=True)
            else:
                order = torch.arange(N)

            kpts_ord = kpts[order]
            descs_ord = descs[order]

            # 上下均衡：一半配额来自上半，一半来自下半，不足相互补齐，再用剩余高分补满
            top_mask = kpts_ord[:, 1] < (H / 2)
            bot_mask = ~top_mask
            top_idx = torch.nonzero(top_mask, as_tuple=False).squeeze(1)
            bot_idx = torch.nonzero(bot_mask, as_tuple=False).squeeze(1)

            quota_top = num_kp // 2
            sel_top = top_idx[:quota_top]
            sel_bot = bot_idx[: (num_kp - sel_top.numel())]
            sel = torch.cat([sel_top, sel_bot], dim=0)

            if sel.numel() < num_kp:
                remaining_pool = torch.arange(N)
                mask_remaining = torch.ones(N, dtype=torch.bool)
                mask_remaining[sel] = False
                remaining = remaining_pool[mask_remaining]
                fill = remaining[: (num_kp - sel.numel())]
                sel = torch.cat([sel, fill], dim=0)

            kpts = kpts_ord[sel]
            descs = descs_ord[sel]
 
        # # 单图提取（注意：liftfeat_wrapper 的接口需确认 extract 返回 kpts, descs）
        # kpts, descs = self.model.extract(img)  # 期望: kpts: [N,2], descs: [N,D]
        # kpts = torch.from_numpy(kpts).to(torch.float32)
        # descs = torch.from_numpy(descs).to(torch.float32)

        # 3) 填充/截断到固定行数（保持返回在 CPU，供下游统一 .to(device)）
        if descs.shape[0] < num_kp:
            pad_k = num_kp - descs.shape[0]
            kpts = torch.cat([kpts, torch.full((pad_k, 2), float('nan'))], dim=0)
            descs = torch.cat([descs, torch.full((pad_k, descs.shape[1]), float('nan'))], dim=0)
        elif descs.shape[0] > num_kp:
            kpts = kpts[:num_kp]
            descs = descs[:num_kp]
        # 保证连续内存，返回 CPU tensors
        return kpts.contiguous(), descs.contiguous()


class xFeatExtractor():
    """xFeat 的封装：支持稀疏/半稠密关键点检测，输出 PyTorch 张量格式。"""
    def __init__(self, device="cpu", max_num_keypoints=4096, mode="sparse", *args, **kwargs):
        assert mode in ["sparse", "semi-dense"]

        self.model = XFeat()
        self.max_num_keypoints = max_num_keypoints
        self.mode = mode
        self.device = device

    def preprocess(self, img: torch.Tensor) -> torch.Tensor:
        # xFeat 底层期望输入形状为 [B, C, H, W]。
        # 若上游传入的是单张图像 [C, H, W]，需要扩维至批量格式。
        while img.ndim < 4:
            img = img.unsqueeze(0)
        return self.model.parse_input(img)

    @staticmethod
    def load_image(path: str | Path, cut_below: int | None = None, resize: int | Tuple = None) -> torch.Tensor:
        if isinstance(resize, int):
            resize = (resize, resize)
        img = tfm.ToTensor()(Image.open(path).convert("RGB"))
        # blank out the bottom part of the image
        # 可选：将图像下方区域置零（默认关闭）
        if cut_below is not None:
            img[:,cut_below:] = 0
        if resize is not None:
            img = tfm.Resize(resize, antialias=True)(img)
        return img

    @torch.inference_mode()
    def forward(self, img):
        # forward 支持传入路径或 tensor，便于直接用于数据集推理。
        if isinstance(img, (str, Path)):
            img = BaseMatcher.load_image(img)

        assert isinstance(img, torch.Tensor), f"Expected torch.Tensor, got {type(img)}"
        img = img.to(self.device)
        
        img = self.preprocess(img)

        if self.mode == "semi-dense":
            # 半稠密模式返回每个像素的响应，需指定最多保留的关键点数量。
            output = self.model.detectAndComputeDense(img, top_k=self.max_num_keypoints)
        elif self.mode in ["sparse", "lighterglue"]:
            # 稀疏模式与 LighterGlue 兼容的接口，返回 (结果, 中间状态) 的第一个元素。
            output = self.model.detectAndCompute(img, top_k=self.max_num_keypoints)[0]

        else:
            raise ValueError(f'unsupported mode for xfeat: {self.mode}. Must choose from ["sparse", "semi-dense"]')

        return (
            output["keypoints"].squeeze(),
            output["descriptors"].squeeze(),
        )
    

class ORBExtractor():
    """OpenCV ORB 的简单封装，便于与其他模型统一接口。"""
    def __init__(self, device="cpu", max_num_keypoints=512,  *args, **kwargs):
        self.det_descr = cv2.ORB_create(max_num_keypoints)
        # ORB 默认采用汉明距离匹配，这里保留 bf matcher 以便后续扩展（虽然当前 forward 未使用）。
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.k_neighbors = 2

    @staticmethod
    def load_image(path: str | Path, cut_below: int | None = None, resize: int | Tuple = None) -> torch.Tensor:
        """Load RGB image as torch.Tensor [C,H,W]; optional resize.
        与 xFeat/SuperPoint 的 load_image 保持一致，便于上游统一调用。
        """
        if isinstance(resize, int):
            resize = (resize, resize)
        img = tfm.ToTensor()(Image.open(path).convert("RGB"))
        if cut_below is not None:
            img[:, cut_below:] = 0
        if resize is not None:
            img = tfm.Resize(resize, antialias=True)(img)
        return img

    @staticmethod
    def preprocess(im_tensor: torch.Tensor) -> np.ndarray:
        # convert tensors to np 255-based for openCV
        # ORB 接受 uint8 灰度图；此处先转为 numpy，再归一化到 [0,255]。
        im_arr = to_numpy(im_tensor).transpose(1, 2, 0)
        im = cv2.cvtColor(im_arr, cv2.COLOR_RGB2GRAY)
        im = cv2.normalize(im, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")

        return im

    @torch.inference_mode()
    def forward(self, img):

        img = self.preprocess(img)

        # find the keypoints and descriptors with ORB
        keypoints, descriptors = self.det_descr.detectAndCompute(img, None)

        kp_tensor = torch.from_numpy(np.array([kp.pt for kp in keypoints], dtype=np.float32))
        # ORB 描述子为 uint8（汉明空间），直接转换为 torch.uint8 / torch.int 会在后续匹配时使用。
        desc_tensor = torch.from_numpy(descriptors)
        
        return (
            kp_tensor,
            desc_tensor
        )    


class SIFTExtractor():
    """OpenCV SIFT 的封装，流程与 ORB 类似但使用浮点描述子。"""
    def __init__(self, device="cpu", max_num_keypoints=2048,  *args, **kwargs):
        self.det_descr = cv2.SIFT_create(max_num_keypoints)
        # SIFT 常搭配 L2 或余弦度量，这里保留 BFMatcher 作为扩展点。
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.k_neighbors = 2

    @staticmethod
    def load_image(path: str | Path, cut_below: int | None = None, resize: int | Tuple = None) -> torch.Tensor:
        """Load RGB image as torch.Tensor [C,H,W]; optional resize.
        使得 TD2Keyframes.generate_descriptors 可以统一调用 extractor.load_image。
        """
        if isinstance(resize, int):
            resize = (resize, resize)
        img = tfm.ToTensor()(Image.open(path).convert("RGB"))
        if cut_below is not None:
            img[:, cut_below:] = 0
        if resize is not None:
            img = tfm.Resize(resize, antialias=True)(img)
        return img

    @staticmethod
    def preprocess(im_tensor: torch.Tensor) -> np.ndarray:
        # convert tensors to np 255-based for openCV
        im_arr = to_numpy(im_tensor).transpose(1, 2, 0)
        im = cv2.cvtColor(im_arr, cv2.COLOR_RGB2GRAY)
        im = cv2.normalize(im, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")

        return im

    @torch.inference_mode()
    def forward(self, img):

        img = self.preprocess(img)

        # find the keypoints and descriptors with ORB
        keypoints, descriptors = self.det_descr.detectAndCompute(img, None)
        kp_tensor = torch.from_numpy(np.array([kp.pt for kp in keypoints], dtype=np.float32))
        # SIFT 描述子为 128 维 float32，适合与 VLAD / NetVLAD 等连续空间方法配合。
        desc_tensor = torch.from_numpy(descriptors)

        return (
            kp_tensor,
            desc_tensor
        )



class SuperpointExtractor(LightGlueBase):
    """SuperPoint + LightGlue 基类组合，实现端到端关键点与描述子推理。"""
    def __init__(self, device="cpu", max_num_keypoints=2048, *args, **kwargs):
        super().__init__(device, **kwargs)
        self.model = SuperPoint(max_num_keypoints=max_num_keypoints).eval().to(self.device)
        self.max_num_keypoints = max_num_keypoints
        self.device = device

    def preprocess(self, img: torch.Tensor) -> torch.Tensor:
        # return a [B, C, Hs, W] tensor
        # for sparse/semidense, want [C, H, W]
        # LightGlue 基类同样要求批量维度，因此处理逻辑与 xFeat 类似。
        while img.ndim < 4:
            img = img.unsqueeze(0)
        return img

    @staticmethod
    def load_image(path: str | Path, cut_below: int | None = None, resize: int | Tuple = None) -> torch.Tensor:
        if isinstance(resize, int):
            resize = (resize, resize)
        img = tfm.ToTensor()(Image.open(path).convert("RGB"))
        # 可选：将图像下方区域置零（默认关闭）
        if cut_below is not None:
            img[:,cut_below:] = 0
        if resize is not None:
            img = tfm.Resize(resize, antialias=True)(img)
        return img

    @torch.inference_mode()
    def forward(self, img):
        if isinstance(img, (str, Path)):
            img = LightGlueBase.load_image(img)

        assert isinstance(img, torch.Tensor), f"Expected torch.Tensor, got {type(img)}"
        img = img.to(self.device)
        
        img = self.preprocess(img)

        # LightGlue 封装的 SuperPoint 接口接收 dict 输入，返回包含关键点/描述子的字典。
        output = self.model.forward({"image": img})

        return (
            output["keypoints"].squeeze(),
            output["descriptors"].squeeze(),
        )


class ALIKEDExtractor(LightGlueBase):
    """ALIKED（轻量局部特征）提取器，接口与 SuperPoint 封装保持一致。"""
    def __init__(self, device="cpu", max_num_keypoints=2048, *args, **kwargs):
        super().__init__(device, **kwargs)
        self.model = ALIKED(max_num_keypoints=max_num_keypoints).eval().to(self.device)
        self.max_num_keypoints = max_num_keypoints
        self.device = device

    def preprocess(self, img: torch.Tensor) -> torch.Tensor:
        # return a [B, C, Hs, W] tensor
        # for sparse/semidense, want [C, H, W]
        # ALIKED 同样基于批量输入，因此重用批量化逻辑。
        while img.ndim < 4:
            img = img.unsqueeze(0)
        return img

    @staticmethod
    def load_image(path: str | Path, cut_below: int | None = None, resize: int | Tuple = None) -> torch.Tensor:
        if isinstance(resize, int):
            resize = (resize, resize)
        img = tfm.ToTensor()(Image.open(path).convert("RGB"))
        # 可选：将图像下方区域置零（默认关闭）
        if cut_below is not None:
            img[:,cut_below:] = 0
        if resize is not None:
            img = tfm.Resize(resize, antialias=True)(img)
        return img

    @torch.inference_mode()
    def forward(self, img):
        if isinstance(img, (str, Path)):
            img = LightGlueBase.load_image(img)

        assert isinstance(img, torch.Tensor), f"Expected torch.Tensor, got {type(img)}"
        img = img.to(self.device)
        
        img = self.preprocess(img)

        # ALIKED 输出格式与 SuperPoint 相同，均包含关键点/描述子字典。
        output = self.model.forward({"image": img})

        return (
            output["keypoints"].squeeze(),
            output["descriptors"].squeeze(),
        )

    


def get_extractor(extractor_name="xfeat", device="cpu", max_num_keypoints=2048, *args, **kwargs):
    """
    根据字符串选择对应的特征提取器，保持与配置文件中 `params.preprocessing.kp` 选项一致。
    - extractor_name: 关键字匹配不同算法；例如 'xfeat', 'orb', 'superpoint'。
    - device: 目标硬件（'cpu' or 'cuda'），某些模型会自动加载到 GPU。
    - max_num_keypoints: 控制稀疏算法的关键点上限。
    该工厂函数便于在训练/推理脚本中按名称动态创建提取器。
    """
    if "xfeat" in extractor_name:
        # 支持 xFeat 稀疏 / 半稠密两种模式（通过名字是否包含 star 判定）。
        kwargs["mode"] = "semi-dense" if "star" in extractor_name else "sparse"
        return xFeatExtractor(device, max_num_keypoints=max_num_keypoints, *args, **kwargs)
    elif "orb" in extractor_name:
        # OpenCV ORB：适合嵌入式或需求简单的场景。
        return ORBExtractor(device, max_num_keypoints, *args, **kwargs)
    elif "sift" in extractor_name:
        # 使用本文件内定义的 SIFT 封装，避免依赖 matching.im_models.handcrafted 下的实现不存在
        return SIFTExtractor(device, max_num_keypoints, *args, **kwargs)
    elif "tiny-roma" in extractor_name:
        from matching.im_models import roma
        # Tiny-Roma matcher：包含匹配策略，可直接输出匹配关系。
        return roma.TinyRomaMatcher(device, max_num_keypoints, *args, **kwargs)
    elif "superpoint" in extractor_name:
        # 返回本文件内的 SuperpointExtractor 封装（基于 LightGlueBase）
        return SuperpointExtractor(device, max_num_keypoints, *args, **kwargs)
    elif "aliked" in extractor_name:
        # 返回本文件内的 ALIKEDExtractor 封装
        return ALIKEDExtractor(device, max_num_keypoints, *args, **kwargs)
    elif "liftfeat" in extractor_name:
        return LiftFeatExtractor(device, max_num_keypoints=max_num_keypoints, *args, **kwargs)
    
