# 该文件实现了一个基于图像特征的 LoopGNN 变体，核心流程是：
# 1. 通过自定义的 ResNetEncoder 将输入图像（节点）编码为 512 维语义向量；
# 2. 计算候选回环边两端图像特征的差异，得到边特征；
# 3. 使用一个简单的前馈神经网络判断该候选边是否为真实回环。
# 文件保留了与原始 LoopGNN 代码一致的导入与结构，方便初学者对比学习。

import copy
from typing import List, Optional, Set

import kornia
import torch
import torch.nn as nn
import torch.nn.functional as F
import tqdm
from loopgnn.models.netvlad import NetVLAD, NetVLADLoupe
from torch import Tensor
from torch_geometric.nn.conv import GATConv, GATv2Conv, MessagePassing, GENConv, TransformerConv
from torch_scatter import gather_csr, scatter, segment_csr
from torch_sparse import SparseTensor

# 上述导入中有些模块在当前实现里未直接使用，但保留它们是为了与项目其他文件保持一致性，
# 避免初学者在参考时因缺少导入而感到困惑；如果希望清理，可将多余导入注释掉。

# 定义直接基于图像编码的 LoopGNN 变体，使用自建 ResNet 产生节点特征


import os
import numpy as np
from PIL import Image
from torch.utils import data
import torch
import torch.nn as nn
import torchvision.models as models
from torch.autograd import Variable
import torchvision.transforms as transforms
from torchvision.utils import save_image, make_grid
import torchvision

import json

import matplotlib.pyplot as plt

# 以上导入为数据预处理、可视化和模型构建提供工具。
# 在本文件的主流程中并非全部使用，但初学者在实践拓展代码时可能需要这些库。


# ---------------------- convolution dims helper functions  ----------------------

def conv2D_output_size(img_size, padding, kernel_size, stride):
    # compute output shape of conv2D
    outshape = (np.floor((img_size[0] + 2 * padding[0] - (kernel_size[0] - 1) - 1) / stride[0] + 1).astype(int),
                np.floor((img_size[1] + 2 * padding[1] - (kernel_size[1] - 1) - 1) / stride[1] + 1).astype(int))
    return outshape

def convtrans2D_output_size(img_size, padding, kernel_size, stride):
    # compute output shape of conv2D
    outshape = ((img_size[0] - 1) * stride[0] - 2 * padding[0] + kernel_size[0],
                (img_size[1] - 1) * stride[1] - 2 * padding[1] + kernel_size[1])
    return outshape

# ----------------------    ----------------------


def imshow(img):
    npimg = img.cpu().numpy()
    plt.axis('off')
    plt.imshow(np.transpose(npimg, (1, 2, 0)))
    plt.show()


class ResNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ResNetBlock, self).__init__()
        # 第一层卷积：3x3 卷积核，保持特征图尺寸（padding=1）
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        # 第二层卷积：同样的配置，负责进一步提取语义信息
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            # 当输入输出通道数不一致时，通过 1x1 卷积调整通道数以便残差相加
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        
    def forward(self, x):
        # identity 保存捷径分支的特征，供残差连接使用
        identity = self.shortcut(x)
        # 主干分支依次卷积 + BN + ReLU
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        # 与捷径分支元素相加，实现残差学习
        out += identity
        return F.relu(out)

class ResNetEncoder(nn.Module):
    def __init__(self):
        super(ResNetEncoder, self).__init__()
        # 初始卷积层：将 RGB 图像映射到 64 通道特征
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        # 最大池化进一步降低分辨率，扩大感受野
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # 两个自定义残差块，用于逐步提升特征表示能力
        self.resblock1 = ResNetBlock(64, 64)
        self.resblock2 = ResNetBlock(64, 512)
        
        # 平均池化将空间维度压缩为 1x1，并用全连接层输出固定长度向量
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, 512)
        
    def forward(self, x):
        # 预处理阶段：卷积 + BN + ReLU
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)
        x = self.resblock1(x)
        x = self.resblock2(x)
        # 池化压缩空间维度
        x = self.avgpool(x)
        # 展平后通过全连接层得到最终节点特征
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x
        
def tempsigmoid(x):
    nd=3.0 
    temp=nd/torch.log(torch.tensor(9.0)) 
    return torch.sigmoid(x/(temp)) 


import torch
import torch.nn as nn
import torch.nn.functional as F



class LoopGNN(nn.Module):
    def __init__(self, params):
        super().__init__()

        self.params = params
        # 该版本可被视作 LoopGNN 的简化实验：直接比较“图像级检索 + MLP 分类”与论文提出的
        # “局部特征 + GNN 推理”之间的性能差距。在 ablation 中常用来验证局部分支的重要性。
        # depth 表示 GNN 聚合的层数；本变体不显式使用 GNN，但保留该参数以兼容配置文件
        self.depth = params.gnn.depth
        self.node_feat_dim = params.gnn.node_feat_dim
        # K 是相机内参矩阵，这里读取后未直接使用，可用于扩展几何相关模块
        self.K = torch.tensor(params.data[params.main.dataset].intrinsics).reshape(3,3)
        self.kp_method = params.main.kp_method
        # num_kp / desc_dim 表示每帧保留的关键点数量及其描述子维度，图像分支不依赖该信息
        # 但保留读取逻辑有助于与关键点分支共享同一配置结构
        self.num_kp = params.preprocessing.kp[self.kp_method].num_kp
        self.desc_dim = params.preprocessing.kp[self.kp_method].desc_dim
        
        # 自定义 ResNet 用于直接编码图像
        self.resnet = ResNetEncoder()

        # 边分类器：输入为两端节点特征的差值，输出回环概率
        self.edge_classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
    def forward(self, data):

        node_feats, node_kp, edge_index, edge_attr, pot_loop_edges = (
            data.node_feats,
            data.node_kps,
            data.edge_index,
            data.edge_attr,
            data.pot_loop_edges,
        )

        # node_feats 形状通常为 [节点数, 3*512*512]，reshape 后得到 [节点数, 3, 512, 512]
        # 这里假定节点图像已被统一 resize，为初学者在构建数据管线时提供参考
        # 将图像节点解码为 512 维语义向量
        update_node_feats = self.resnet.forward(node_feats.reshape(-1, 3, 512, 512))

        # 利用边索引取出成对节点的特征，并计算差值作为边的表示
        # 对于回环检测来说，若两个节点来自同一场景，它们的语义差异应较小
        edge_feats = update_node_feats[edge_index[0]] - update_node_feats[edge_index[1]]
        # 计算候选回环边的特征差并做二分类
        edge_scores = self.edge_classifier(edge_feats)

        # 返回列表以保持与原始 LoopGNN 前向接口一致
        return [edge_scores]
    
        
