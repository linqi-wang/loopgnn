import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors
import numpy as np

# 实现 NetVLAD 及其 Loupe 变体，用于把局部特征聚合成全局描述子。
# 初学者可将其理解为“可学习的 Bag-of-Words”：通过可训练的聚类中心把大量局部描述子压缩成固定长度向量，
# 既保留了全局语义，又能与后续图神经网络结构对接。

# based on https://github.com/lyakaap/NetVLAD-pytorch/blob/master/netvlad.py
class NetVLAD(nn.Module):
    """NetVLAD layer implementation"""

    def __init__(self, num_clusters=64, dim=128, 
                 normalize_input=True, vladv2=False):
        # 该构造函数会根据描述子维度及聚类数量初始化卷积权重和聚类中心。
        # 在训练过程中，这些参数会被网络学习，从而找到最适合任务的视觉词汇表。
        """
        Args:
            num_clusters : int
                The number of clusters
            dim : int
                Dimension of descriptors
            alpha : float
                Parameter of initialization. Larger value is harder assignment.
            normalize_input : bool
                If true, descriptor-wise L2 normalization is applied to input.
            vladv2 : bool
                If true, use vladv2 otherwise use vladv1
        """
        super(NetVLAD, self).__init__()
        self.num_clusters = num_clusters
        self.dim = dim
        self.alpha = 0
        self.vladv2 = vladv2
        self.normalize_input = normalize_input
        # 1x1 卷积充当“软聚类器”：输入每个位置的描述子，输出与各聚类中心的相似度 logits。
        self.conv = nn.Conv2d(dim, num_clusters, kernel_size=(1, 1), bias=vladv2)
        # 聚类中心作为可学习参数，初始化为随机值，训练中逐渐收敛到稳定的局部模式。
        self.centroids = nn.Parameter(torch.rand(num_clusters, dim))

    def init_params(self, clsts, traindescs):
        #TODO replace numpy ops with pytorch ops
        if self.vladv2 == False:
            # clsts：通过 k-means 等方法预先离线得到的聚类中心。
            # 由于不同中心的尺度可能不一致，先做 L2 归一化，便于后续计算余弦相似度。
            clstsAssign = clsts / np.linalg.norm(clsts, axis=1, keepdims=True)
            dots = np.dot(clstsAssign, traindescs.T)
            dots.sort(0)
            dots = dots[::-1, :] # sort, descending

            # alpha 控制 softmax 的尖锐程度，差距越大表示聚类越容易区分。
            self.alpha = (-np.log(0.01) / np.mean(dots[0,:] - dots[1,:])).item()
            self.centroids = nn.Parameter(torch.from_numpy(clsts))
            self.conv.weight = nn.Parameter(torch.from_numpy(self.alpha*clstsAssign).unsqueeze(2).unsqueeze(3))
            self.conv.bias = None
        else:
            knn = NearestNeighbors(n_jobs=-1) #TODO faiss?
            knn.fit(traindescs)
            del traindescs
            dsSq = np.square(knn.kneighbors(clsts, 2)[1])
            del knn
            self.alpha = (-np.log(0.01) / np.mean(dsSq[:,1] - dsSq[:,0])).item()
            self.centroids = nn.Parameter(torch.from_numpy(clsts))
            del clsts, dsSq

            self.conv.weight = nn.Parameter(
                (2.0 * self.alpha * self.centroids).unsqueeze(-1).unsqueeze(-1)
            )
            self.conv.bias = nn.Parameter(
                - self.alpha * self.centroids.norm(dim=1)
            )

    def forward(self, x):
        N, C = x.shape[:2]

        if self.normalize_input:
            # 对每个描述子做归一化，消除尺度差异；若输入来自 CNN，一般建议保持开启。
            x = F.normalize(x, p=2, dim=1)  # across descriptor dim

        # soft-assignment
        # conv 输出形状 [N, num_clusters, H, W]，view 后展平成 [N, num_clusters, H*W]
        soft_assign = self.conv(x).view(N, self.num_clusters, -1)
        # 对每个空间位置在聚类维度执行 softmax，得到概率分布。
        soft_assign = F.softmax(soft_assign, dim=1)

        # 将输入描述子展平为 [N, C, H*W]，便于与 soft_assign 对应相乘。
        x_flatten = x.view(N, C, -1)
        
        # calculate residuals to each clusters
        vlad = torch.zeros([N, self.num_clusters, C], dtype=x.dtype, layout=x.layout, device=x.device)
        # 遍历每个聚类中心，累积当前输入与中心的残差
        for C in range(self.num_clusters): # slower than non-looped, but lower memory usage 
            residual = x_flatten.unsqueeze(0).permute(1, 0, 2, 3) - \
                    self.centroids[C:C+1, :].expand(x_flatten.size(-1), -1, -1).permute(1, 2, 0).unsqueeze(0)
            residual *= soft_assign[:,C:C+1,:].unsqueeze(2)
            vlad[:,C:C+1,:] = residual.sum(dim=-1)

        # 该归一化称为“内部归一化”，可缓解某些聚类主导所有能量的问题。
        vlad = F.normalize(vlad, p=2, dim=2)  # intra-normalization
        vlad = vlad.view(x.size(0), -1)  # flatten
        # 最终输出每个样本的 L2 归一化向量，方便后续计算相似度或送入全连接层。
        vlad = F.normalize(vlad, p=2, dim=1)  # L2 normalize

        return vlad
    

class NetVLADLoupe(nn.Module):
    """
    Original Tensorflow implementation: https://github.com/antoine77340/LOUPE
    Taken from: LCDNet, Cattaneo et al. 2022 (https://github.com/robot-learning-freiburg/LCDNet/blob/main/models/backbone3D/NetVlad.py)
    """
    def __init__(self, feature_size, cluster_size, output_dim,
                 gating=True, add_norm=True, is_training=True, normalization='batch'):
        super(NetVLADLoupe, self).__init__()
        self.feature_size = feature_size
        self.output_dim = output_dim
        self.is_training = is_training
        self.gating = gating
        self.add_batch_norm = add_norm
        self.cluster_size = cluster_size
        # normalization 决定使用哪种归一化：batch / instance / group，可根据 batch 大小调整稳定性。
        if normalization == 'instance':
            norm = lambda x: nn.LayerNorm(x)
        elif normalization == 'group':
            norm = lambda x: nn.GroupNorm(8, x)
        else:
            norm = lambda x: nn.BatchNorm1d(x)
        self.softmax = nn.Softmax(dim=-1)
        self.cluster_weights = nn.Parameter(torch.randn(feature_size, cluster_size) * 1 / math.sqrt(feature_size))
        self.cluster_weights2 = nn.Parameter(torch.randn(1, feature_size, cluster_size) * 1 / math.sqrt(feature_size))
        self.hidden1_weights = nn.Parameter(
            torch.randn(cluster_size * feature_size, output_dim) * 1 / math.sqrt(feature_size))
        # 以上三个可学习矩阵分别对应于：
        # cluster_weights：计算软分配；
        # cluster_weights2：生成聚类中心的期望（类似 NetVLAD 中的 centroids）；
        # hidden1_weights：将拼接后的向量映射到期望的输出维度。

        if add_norm:
            self.cluster_biases = None
            self.bn1 = norm(cluster_size)
        else:
            self.cluster_biases = nn.Parameter(torch.randn(cluster_size) * 1 / math.sqrt(feature_size))
            self.bn1 = None

        self.bn2 = norm(output_dim)

        if gating:
            # 当 gating=True 时启用上下文门控，通过学习到的掩码过滤不重要的特征维度。
            self.context_gating = GatingContext(output_dim, add_batch_norm=add_norm, normalization=normalization)

    def forward(self, x):
        # x = x.transpose(1, 3).contiguous()
        batch_size = x.shape[0]
        feature_size = x.shape[-1]
        x = x.view((batch_size, -1, feature_size))
        max_samples = x.shape[1]
        # 类似全连接层的 soft assignment：shape [batch, max_samples, cluster_size]
        activation = torch.matmul(x, self.cluster_weights)
        if self.add_batch_norm:
            # Loupe 原实现对 logits 做 BN，再 reshape 回原形状。
            activation = activation.view(-1, self.cluster_size)
            activation = self.bn1(activation)
            activation = activation.view(-1, max_samples, self.cluster_size)
        else:
            activation = activation + self.cluster_biases
        activation = self.softmax(activation)

        a_sum = activation.sum(-2, keepdim=True)
        a = a_sum * self.cluster_weights2

        activation = torch.transpose(activation, 2, 1)
        x = x.view((-1, max_samples, self.feature_size))
        # 乘积相当于把各描述子按权重累加，得到 cluster_size 个聚合向量。
        vlad = torch.matmul(activation, x)
        vlad = torch.transpose(vlad, 2, 1).contiguous()
        vlad0 = vlad - a

        vlad1 = F.normalize(vlad0, dim=1, p=2, eps=1e-6)
        vlad2 = vlad1.view((-1, self.cluster_size * self.feature_size))
        vlad = F.normalize(vlad2, dim=1, p=2, eps=1e-6)

        vlad = torch.matmul(vlad, self.hidden1_weights)

        vlad = self.bn2(vlad)

        if self.gating:
            # 可选的门控机制进一步选择性激活通道
            vlad = self.context_gating(vlad)

        return vlad


class GatingContext(nn.Module):
    """
    Original Tensorflow implementation: https://github.com/antoine77340/LOUPE
    """
    def __init__(self, dim, add_batch_norm=True, normalization='batch'):
        super(GatingContext, self).__init__()
        self.dim = dim
        self.add_batch_norm = add_batch_norm
        if normalization == 'instance':
            norm = lambda x: nn.LayerNorm(x)
        elif normalization == 'group':
            norm = lambda x: nn.GroupNorm(8, x)
        else:
            norm = lambda x: nn.BatchNorm1d(x)
        # gating_weights 是一个方阵，用于生成与输入同维度的门控 logits。
        self.gating_weights = nn.Parameter(torch.randn(dim, dim) * 1 / math.sqrt(dim))
        self.sigmoid = nn.Sigmoid()

        if add_batch_norm:
            self.gating_biases = None
            self.bn1 = norm(dim)
        else:
            self.gating_biases = nn.Parameter(torch.randn(dim) * 1 / math.sqrt(dim))
            self.bn1 = None

    def forward(self, x):
        # 先与 gating_weights 相乘，得到每个通道的响应强度。
        gates = torch.matmul(x, self.gating_weights)

        if self.add_batch_norm:
            gates = self.bn1(gates)
        else:
            gates = gates + self.gating_biases

        gates = self.sigmoid(gates)

        # 与原特征逐元素相乘，相当于执行 learnable 的通道注意力，保留重要特征并抑制噪声。
        activation = x * gates

        # 返回 gating 后的特征向量，维度保持与输入一致。
        return activation

# 提示：LoopGNN 中在多处调用 NetVLADLoupe（见 network.py），将节点级局部描述子转化为全局 token。
# 若需要尝试其他聚合方式（例如 Attention Pooling、Transformer Pooling），可基于本文件扩展或替换相关模块。
