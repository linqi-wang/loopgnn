from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _log_sinkhorn(log_scores: torch.Tensor,
                  log_mu: torch.Tensor,
                  log_nu: torch.Tensor,
                  iters: int) -> torch.Tensor:
    """Sinkhorn in log-space for numerical stability."""
    u = torch.zeros_like(log_mu)
    v = torch.zeros_like(log_nu)
    for _ in range(iters):
        u = log_mu - torch.logsumexp(log_scores + v.unsqueeze(0), dim=1)
        v = log_nu - torch.logsumexp(log_scores + u.unsqueeze(1), dim=0)
    return log_scores + u.unsqueeze(1) + v.unsqueeze(0)


class SALADLikeAggregator(nn.Module):
    """
    SALAD-inspired local descriptor aggregation for fixed-size keypoint sets.

    Differences from the original paper:
    - Input is your existing keypoint descriptor tensor [B, K, D], not DINOv2 tokens.
    - The optional graph_context hook is reserved for later GNN-conditioned variants.
    - This module can be used standalone for offline descriptor export or plugged into LoopGNN.
    """

    def __init__(self,
                 input_dim: int,
                 num_clusters: int,
                 cluster_dim: int = 64,
                 hidden_dim: int = 256,
                 global_dim: int = 0,
                 sinkhorn_iters: int = 5,
                 dropout: float = 0.0,
                 intra_norm: bool = True,
                 final_norm: bool = True,
                 graph_context_dim: int = 0):
        super().__init__()
        self.input_dim = int(input_dim)
        self.num_clusters = int(num_clusters)
        self.cluster_dim = int(cluster_dim)
        self.global_dim = int(global_dim)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.intra_norm = bool(intra_norm)
        self.final_norm = bool(final_norm)

        self.score_proj = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, self.num_clusters),
        )
        self.feature_proj = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, self.cluster_dim),
        )
        self.global_proj = None
        if self.global_dim > 0:
            self.global_proj = nn.Sequential(
                nn.Linear(self.input_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(p=dropout),
                nn.Linear(hidden_dim, self.global_dim),
            )

        self.graph_context_proj = None
        if graph_context_dim > 0:
            self.graph_context_proj = nn.Linear(graph_context_dim, self.num_clusters + self.cluster_dim)

        self.dustbin_logit = nn.Parameter(torch.tensor(1.0))

    def _aggregate_single(self,
                          desc: torch.Tensor,
                          mask: torch.Tensor,
                          graph_context: Optional[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        valid_desc = desc[mask]
        if valid_desc.numel() == 0:
            out_dim = self.num_clusters * self.cluster_dim + self.global_dim
            return desc.new_zeros(out_dim), desc.new_zeros(self.num_clusters)

        scores = self.score_proj(valid_desc)
        reduced = self.feature_proj(valid_desc)

        if graph_context is not None and self.graph_context_proj is not None:
            ctx = self.graph_context_proj(graph_context)
            ctx_score = ctx[:self.num_clusters]
            ctx_feat = ctx[self.num_clusters:]
            scores = scores + ctx_score.unsqueeze(0)
            reduced = reduced + ctx_feat.unsqueeze(0)

        dustbin = self.dustbin_logit.expand(scores.size(0), 1)
        log_alpha = torch.cat([scores, dustbin], dim=1)

        num_valid = int(valid_desc.shape[0])
        if num_valid > self.num_clusters:
            dustbin_mass = float(num_valid - self.num_clusters) / float(num_valid)
            cluster_mass = 1.0 / float(num_valid)
            nu = valid_desc.new_full((self.num_clusters + 1,), cluster_mass)
            nu[-1] = dustbin_mass
        else:
            nu = valid_desc.new_full((self.num_clusters + 1,), 1.0 / float(self.num_clusters + 1))
        mu = valid_desc.new_full((num_valid,), 1.0 / float(num_valid))

        log_transport = _log_sinkhorn(
            log_scores=log_alpha,
            log_mu=torch.log(mu),
            log_nu=torch.log(nu),
            iters=self.sinkhorn_iters,
        )
        transport = log_transport.exp()
        assign = transport[:, :self.num_clusters]

        aggregated = assign.transpose(0, 1) @ reduced
        if self.intra_norm:
            aggregated = F.normalize(aggregated, p=2, dim=1)

        descriptor = aggregated.reshape(-1)
        if self.global_proj is not None:
            global_token = self.global_proj(valid_desc.mean(dim=0))
            descriptor = torch.cat([descriptor, global_token], dim=0)

        if self.final_norm:
            descriptor = F.normalize(descriptor, p=2, dim=0)
        cluster_usage = assign.sum(dim=0)
        return descriptor, cluster_usage

    def forward(self,
                local_desc: torch.Tensor,
                mask: Optional[torch.Tensor] = None,
                graph_context: Optional[torch.Tensor] = None,
                return_dict: bool = False):
        if local_desc.ndim != 3:
            raise ValueError(f"Expected [B, K, D], got {tuple(local_desc.shape)}")

        if mask is None:
            mask = torch.isfinite(local_desc).all(dim=-1)
        clean_desc = torch.nan_to_num(local_desc, nan=0.0, posinf=0.0, neginf=0.0).to(torch.float32)

        batch_descriptors = []
        batch_usage = []
        for b in range(clean_desc.size(0)):
            ctx = None if graph_context is None else graph_context[b]
            descriptor, usage = self._aggregate_single(clean_desc[b], mask[b], ctx)
            batch_descriptors.append(descriptor)
            batch_usage.append(usage)

        descriptors = torch.stack(batch_descriptors, dim=0)
        usage = torch.stack(batch_usage, dim=0)
        if return_dict:
            return {
                "global_descriptor": descriptors,
                "cluster_usage": usage,
                "dustbin_logit": self.dustbin_logit.detach().clone(),
            }
        return descriptors

    @property
    def output_dim(self) -> int:
        return self.num_clusters * self.cluster_dim + self.global_dim
