import copy
from typing import List, Optional, Set

import kornia
import torch
import torch.nn as nn
import torch.nn.functional as F
import tqdm
from loopgnn.models.netvlad import NetVLAD, NetVLADLoupe
from loopgnn.models.salad import SALADLikeAggregator
from torch import Tensor
from torch_geometric.nn.conv import (GATConv, GATv2Conv, GENConv,
                                     MessagePassing, TransformerConv)
from torch_scatter import gather_csr, scatter, segment_csr
from torch_sparse import SparseTensor

# 定义 LoopGNN 主干中涉及的多种图神经网络层与辅助模块。
# 本文件主要完成以下任务：
# 1. 提供若干图神经网络（GNN）层的封装（TripletGCN、GAT、GENConv、TransformerConv）；
# 2. 构建 LoopGNN 主模型，将全局 NetVLAD 特征与图结构信息结合；
# 3. 通过边分类器输出候选回环的置信度。
# 初学者在阅读时可重点关注数据张量的形状变化，以及图神经网络的消息传递机制。


def build_mlp(dim_list, activation='relu', do_bn=False,
              dropout=0, on_last=False):
    # 按给定维度构造 MLP，用于节点或边特征映射。
    # dim_list：包含每层输入输出维度的整数列表，例如 [64, 128, 256]。
    # activation：隐藏层使用的激活函数，默认为 ReLU。
    # do_bn：是否在每个线性层后添加 BatchNorm，有助于稳定训练。
    # dropout：dropout 概率，>0 时会在各层间插入 Dropout。
    # on_last：是否在最后一层仍应用激活/BN；有些场景需要保留非线性。
    layers = []
    for i in range(len(dim_list) - 1):
        dim_in, dim_out = dim_list[i], dim_list[i + 1]
        layers.append(torch.nn.Linear(dim_in, dim_out))
        final_layer = (i == len(dim_list) - 2)
        if not final_layer or on_last:
            if do_bn:
                layers.append(torch.nn.BatchNorm1d(dim_out))
            if activation == 'relu':
                layers.append(torch.nn.ReLU())
            elif activation == 'leakyrelu':
                layers.append(torch.nn.LeakyReLU())
        if dropout > 0:
            layers.append(torch.nn.Dropout(p=dropout))
    return torch.nn.Sequential(*layers)


class TripletGCN(MessagePassing):
    def __init__(self, node_feat_dim, edge_feat_dim, hidden_feat_dim, aggr='mean', dropout_r=0.1, with_bn=True):
        super().__init__(aggr=aggr)
        # print('============================')
        # print('aggr:',aggr)
        # print('============================')
        # TripletGCN 继承自 torch_geometric 的 MessagePassing，实现自定义的消息传播逻辑。
        # 它通过“节点A-边-节点B”三元组合来更新节点和边的特征。
        self.node_feat_dim = node_feat_dim
        self.edge_feat_dim = edge_feat_dim
        self.hidden_feat_dim = hidden_feat_dim
        self.nn1 = build_mlp([node_feat_dim*2+edge_feat_dim, hidden_feat_dim, hidden_feat_dim*2+edge_feat_dim],
                             do_bn=with_bn, on_last=True)
        self.nn2 = build_mlp([hidden_feat_dim, hidden_feat_dim, node_feat_dim], do_bn=with_bn)
        self.dropout = torch.nn.Dropout(p=dropout_r)
        self.reset_parameter()

    def reset_parameter(self):
        pass

    def forward(self, x, edge_feat, edge_index):
        # x: [节点数, 节点特征维度]
        # edge_feat: [边数, 边特征维度]
        # edge_index: [2, 边数]，存储每条边的起始节点和目标节点索引
        # propagate 会调用 message -> aggregate -> update（三部曲），此处 update 使用默认实现（直接返回 message 输出）。
        gcn_x, gcn_e = self.propagate(edge_index,x=x, edge_feature=edge_feat)
        # 将原始节点特征与 GNN 输出相加，形成残差连接，帮助稳定训练。
        gcn_x = x + self.nn2(gcn_x)
        return gcn_x, gcn_e

    def message(self, x_i, x_j, edge_feature):
        # message 阶段对每条边进行处理：
        # x_i 表示目标节点特征，x_j 表示源节点特征（与 edge_index 配套），edge_feature 为边特征。
        # 首先将两端节点与边特征拼接，然后送入 nn1 得到更丰富的表征。
        x = torch.cat([x_i, edge_feature, x_j], dim=1)
        x = self.nn1(x)  # .view(b,-1)
        x =  self.dropout(x)
        new_x_i = x[:, :self.hidden_feat_dim]
        new_e = x[:, self.hidden_feat_dim:(self.hidden_feat_dim+self.edge_feat_dim)]
        new_x_j = x[:, (self.hidden_feat_dim+self.edge_feat_dim):]
        # 将两个节点更新量求和以实现双向信息融合
        x = new_x_i+new_x_j
        return [x, new_e]

    def aggregate(self, x: Tensor, index: Tensor,
                  ptr: Optional[Tensor] = None,
                  dim_size: Optional[int] = None) -> Tensor:
        # aggregate 负责将 message 阶段返回的列表按节点聚合。
        # x[0] 对应节点消息，通过 scatter 在节点维度上执行求均值/求和（由 aggr 控制）。
        # x[1]（边特征）不需要聚合，直接原样返回。
        x[0] = scatter(x[0], index, dim=self.node_dim,
                       dim_size=dim_size, reduce=self.aggr)
        return x


class TripletGCNModel(torch.nn.Module):
    """ A sequence of scene graph convolution layers  """

    def __init__(self, num_layers, **kwargs):
        super().__init__()
        self.num_layers = num_layers
        self.gconvs = torch.nn.ModuleList()

        for _ in range(self.num_layers):
            self.gconvs.append(TripletGCN(**kwargs))

    def forward(self, node_feature, edge_feature, edges_indices):
        # 逐层堆叠 TripletGCN，用 ReLU 激若启用 GNN，多轮消息传递后边特征已被压缩
        # node_feature: [节点数, 节点维度]；edge_feature: [边数, 边维度]
        # edges_indices: [2, 边数]
        for i in range(self.num_layers):
            node_feature, edge_feature = self.gconvs[i](
                node_feature, edge_feature, edges_indices)
            if i < (self.num_layers-1):
                node_feature = torch.nn.functional.relu(node_feature)
                edge_feature = torch.nn.functional.relu(edge_feature)
        return node_feature, edge_feature


class GAT(torch.nn.Module):
    def __init__(self, num_layers, dropout, **kwargs):
        super(GAT, self).__init__()
        # 图注意力网络封装：使用 torch_geometric.nn.GATConv。
        # kwargs 通常包含 in_channels/out_channels/heads 等超参数。
        self.num_layers = num_layers
        self.dropout = dropout
        self.gconvs = torch.nn.ModuleList()

        for _ in range(self.num_layers):
            self.gconvs.append(GATConv(**kwargs))

    def forward(self, x, edge_index):
        # 多层级联：每层使用 ELU 激活并在训练阶段施加 Dropout。
        # x: [节点数, 节点特征维度]；edge_index: [2, 边数]
        for i in range(self.num_layers):
            x = F.elu(self.gconvs[i](x, edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x
    
class GenConv(torch.nn.Module):
    def __init__(self, num_layers, dropout, **kwargs):
        super(GenConv, self).__init__()
        # GENConv 是 DeepGCN 提出的广义卷积操作，适合捕捉复杂图结构。
        self.num_layers = num_layers
        self.dropout = dropout
        self.gconvs = torch.nn.ModuleList()

        for _ in range(self.num_layers):
            self.gconvs.append(GENConv(**kwargs))

    def forward(self, x, edge_index):
        for i in range(self.num_layers):
            x = F.elu(self.gconvs[i](x, edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x
    

class TransConv(torch.nn.Module):
    def __init__(self, num_layers, dropout, **kwargs):
        super(TransConv, self).__init__()
        self.num_layers = num_layers
        self.dropout = dropout
        self.gconvs = torch.nn.ModuleList()

        for _ in range(self.num_layers):
            self.gconvs.append(TransformerConv(**kwargs))

    def forward(self, x, edge_index):
        # TransformerConv 将自注意力引入图卷积，适合处理长程依赖。
        for i in range(self.num_layers):
            x = F.elu(self.gconvs[i](x, edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x
#把输入范围 [-3, 3] 映射到 [0.1, 0.9],解决sigmoid的饱和问题（temperature）        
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
        # LoopGNN 结构拆解：
        # - Global branch: 使用 NetVLADLoupe 将关键点描述子压缩为场景级 token；
        # - Local branch: 使用 GAT 等图卷积在候选回环图上聚合上下文；
        # - Fusion & classifier: 将节点与边特征融合，输出回环概率。
        # 该实现与论文 Fig.2 / Sec.3.2 的模块命名一一对应，方便对照阅读。
        # Implements the LoopGNN dual-branch embedding pipeline (global VLAD + local GNN)
        # described in Sec. 3.2 of the LoopGNN paper.
        self.depth = params.gnn.depth
        self.node_feat_dim = params.gnn.node_feat_dim
        # 相机内参矩阵 K，后续可用于几何约束若启用 GNN，多轮消息传递后边特征已被压缩h.Tensor。
        self.K = torch.tensor(params.data[params.main.dataset].intrinsics).reshape(3,3)
        self.kp_method = params.main.kp_method
        self.num_kp = params.preprocessing.kp[self.kp_method].num_kp
        self.desc_dim = params.preprocessing.kp[self.kp_method].desc_dim
        self.aggregation_type = str(getattr(params.gnn, "aggregation_type", "netvlad")).lower()
        
        # NetVLADLoupe 将每个节点的局部描述子集合压缩成定长的全局特征向量。
        # feature_size: 单个描述子的维度；cluster_size: 聚类中心数量；。output_dim: 输出维度
        # 这里的输出维度设置为 num_kp * 2，对应论文中全局 token 的大小。
        if self.aggregation_type == "netvlad":
            self.node_aggregator = NetVLADLoupe(feature_size=self.desc_dim,
                                                cluster_size=params.gnn.netvlad.dim,
                                                output_dim=self.num_kp * 2,
                                                add_norm=False,
                                                )
            aggregator_output_dim = self.num_kp * 2
        elif self.aggregation_type == "salad":
            salad_cfg = params.gnn.salad
            self.node_aggregator = SALADLikeAggregator(
                input_dim=self.desc_dim,
                num_clusters=int(salad_cfg.num_clusters),
                cluster_dim=int(salad_cfg.cluster_dim),
                hidden_dim=int(salad_cfg.hidden_dim),
                global_dim=int(salad_cfg.global_dim),
                sinkhorn_iters=int(salad_cfg.sinkhorn_iters),
                dropout=float(salad_cfg.dropout),
            )
            aggregator_output_dim = self.node_aggregator.output_dim

            salad_ckpt = str(getattr(salad_cfg, "checkpoint", "")).strip()
            if salad_ckpt:
                try:
                    state = torch.load(salad_ckpt, map_location="cpu", weights_only=True)
                    missing, unexpected = self.node_aggregator.load_state_dict(state, strict=False)
                    print(f"Loaded SALAD aggregator checkpoint from {salad_ckpt}")
                    if missing:
                        print(f"[SALAD] missing keys: {missing}")
                    if unexpected:
                        print(f"[SALAD] unexpected keys: {unexpected}")
                except Exception as exc:
                    print(f"[warn] Failed to load SALAD checkpoint {salad_ckpt}: {exc}")
        else:
            raise ValueError(f"Unsupported gnn.aggregation_type: {self.aggregation_type}")
    
        # node_encoder 将聚合输出映射到 GNN 节点特征维度。
        # 结构为两层线性层，中间夹 ReLU；也可以理解为降维和非线性变换。
        self.node_encoder = nn.Sequential(
            nn.Linear(aggregator_output_dim, max(aggregator_output_dim // 2, params.gnn.node_feat_dim)),
            nn.ReLU(),
            nn.Linear(max(aggregator_output_dim // 2, params.gnn.node_feat_dim), params.gnn.node_feat_dim)
        )

        if self.depth == 0:
            # 当 GNN 深度为 0 时，仅使用节点特征和原始边特征直接分类，因此 edge_classifier 需要接收拼接后的高维输入。
            self.edge_classifier = nn.Sequential(
                nn.Linear(int(params.gnn.node_feat_dim * 2 + params.gnn.edge_feat_dim), int(params.gnn.node_feat_dim * 2)),
                nn.ReLU(inplace=True),
                nn.Linear(int(params.gnn.node_feat_dim * 2), int(params.gnn.node_feat_dim * 2)),
                nn.ReLU(inplace=True),
                nn.Linear(int(params.gnn.node_feat_dim * 2), params.gnn.node_feat_dim),
                nn.ReLU(inplace=True),
                nn.Linear(params.gnn.node_feat_dim, params.gnn.node_feat_dim // 2),
                nn.ReLU(inplace=True),
                nn.Linear(params.gnn.node_feat_dim // 2, params.gnn.node_feat_dim // 4),
                nn.ReLU(inplace=True),
                nn.Linear(params.gnn.node_feat_dim // 4, params.gnn.node_feat_dim // 8),
                nn.ReLU(inplace=True),
                nn.Linear(params.gnn.node_feat_dim // 8, 1),
                nn.Sigmoid()
            )
        elif self.depth > 0:
            # 若启用 GNN，多轮消息传递后边特征已被压缩，下游分类器可以更轻量。
            self.edge_classifier = nn.Sequential(
                nn.Linear(params.gnn.edge_feat_dim, 16),
                nn.ReLU(inplace=True),
                nn.Linear(16, 1),
                nn.Sigmoid()
            )

        # edge_encoder 将输入的几何/语义边特征（通常是一维距离或相似度）映射到更高维空间，
        # 以便在后续与节点特征进行融合。
        self.edge_encoder = nn.Sequential(
            nn.Linear(1, 8),
            nn.ReLU(),
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, params.gnn.edge_feat_dim),
            
        )

        # self.gconv_net = TripletGCNModel(num_layers=params.gnn.depth,
        #                                     node_feat_dim=params.gnn.node_feat_dim,
        #                                     edge_feat_dim=params.gnn.edge_feat_dim,
        #                                     hidden_feat_dim=params.gnn.hidden_feat_dim,
        #                                     aggr=params.gnn.aggr,
        #                                     dropout_r=params.gnn.dropout_rate,
        #                                     )
        
        # self.inter_gconv_net = TripletGCNModel(num_layers=params.gnn.depth,
        #                             node_feat_dim=params.gnn.node_feat_dim,
        #                             edge_feat_dim=params.gnn.edge_feat_dim,
        #                             hidden_feat_dim=params.gnn.hidden_feat_dim,
        #                             aggr=params.gnn.aggr,
        #                             dropout_r=params.gnn.dropout_rate,
        #                             )
        
        self.gatconv_net = GAT(num_layers=params.gnn.depth, 
                               dropout=params.gnn.dropout_rate,
                               in_channels=params.gnn.node_feat_dim,
                               out_channels=params.gnn.node_feat_dim, 
                               heads=1, 
                               )
        
        # self.gatconv_net = TransConv(num_layers=6, 
        #                 dropout=params.gnn.dropout_rate,
        #                 in_channels=params.gnn.node_feat_dim,
        #                 out_channels=params.gnn.node_feat_dim, 
        #                heads=1, 
        #                 )

        self.pose_threshold = nn.Parameter(torch.tensor(0.0))

        self.downproject_edges = nn.Linear(params.gnn.node_feat_dim * 2 + params.gnn.edge_feat_dim, params.gnn.edge_feat_dim)
        self.downproject_to_kp = nn.Linear(params.gnn.node_feat_dim, self.desc_dim)

        self.fuse_global_local_kp = nn.Sequential(
            nn.Linear(128, 96),
            nn.ReLU(),
            nn.Linear(96, self.desc_dim),
        )
        # self.keypoint_attention  = nn.MultiheadAttention(embed_dim=64, num_heads=1, batch_first=True)

    def forward(self, data):

        node_feats, node_kp, edge_index, edge_attr, pot_loop_edges = (
            data.node_feats,
            data.node_kps,
            data.edge_index,
            data.edge_attr,
            data.pot_loop_edges,
        )

        # reshape node_feats and feed through netvlad layer
        node_kp = node_kp.reshape(-1, self.num_kp, 2)
        # node_feats 原始形状通常为 [节点数, num_kp * desc_dim]，先 reshape 成 [节点数, num_kp, desc_dim]
        # 部分手工特征（如 ORB）可能是 uint8，这里统一转为 float32；若为 uint8，再做 0-1 归一化。
        node_feats_3d = node_feats.reshape(-1, self.num_kp, self.desc_dim)
        if node_feats_3d.dtype == torch.uint8:
            node_feats_3d = node_feats_3d.to(torch.float32) / 255.0
        else:
            node_feats_3d = node_feats_3d.to(torch.float32)
        # torch.nan_to_num 用于将 NaN 填充为 0，避免无效关键点影响聚合。
        node_feats = torch.nan_to_num(node_feats_3d, nan=0.0)
        
        # input_feats = node_feats + self.kp_encoder(node_kp)
        # Node-level local descriptor aggregation.
        # `netvlad`: the original LoopGNN baseline.
        # `salad`: OT-based aggregation with dustbin filtering.
        if self.aggregation_type == "netvlad":
            aggregated_node_feats = self.node_aggregator.forward(node_feats)
        else:
            valid_mask = torch.isfinite(node_feats_3d).all(dim=-1)
            aggregated_node_feats = self.node_aggregator(node_feats, mask=valid_mask)
        # node_encoder 将聚合后的全局特征映射到 GNN 节点表示空间，得到 x（节点嵌入）。
        x = self.node_encoder(aggregated_node_feats)

        # initial_x = copy.copy(x)
        # edge_encoder 处理原始边特征（例如图像间姿态差等），输出维度为 params.gnn.edge_feat_dim。
        edge_feats = self.edge_encoder(edge_attr)

        if self.depth > 0:
            # Aggregates relational evidence across candidate loops (LoopGNN Sec. 3.2.2).
            # 当 depth > 0，说明我们希望通过 GAT 聚合相邻节点的信息，以捕捉候选回环之间的上下文关系。
            x = self.gatconv_net.forward(x, edge_index)
            # 将更新后的节点特征与当前边特征拼接，再压缩到 edge_feat_dim，得到 refined edge feature。
            edge_feats = self.downproject_edges.forward(torch.cat([x[edge_index[0]], x[edge_index[1]], edge_feats], dim=1))
        else:
            # 无 GNN 时直接拼接两端节点嵌入与边特征。
            edge_feats = torch.cat([x[edge_index[0]], x[edge_index[1]], edge_feats], dim=1)

        # 利用融合后的边特征预测回环概率
        # edge_classifier 输出形状为 [边数, 1]，范围在 (0,1)，表示候选回环的置信度。
        edge_scores = self.edge_classifier(edge_feats)
        
        return [edge_scores]
    
        
