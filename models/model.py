import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, SAGEConv
from torch_geometric.utils import (add_self_loops, remove_self_loops,
                                    to_undirected, coalesce)
from torch import Tensor
from typing import Optional, Tuple


# ---------------------------------------------------------------------------
# Module 1: Adaptive Graph Rewiring
# ---------------------------------------------------------------------------

class AdaptiveGraphRewiring(nn.Module):
    """
    Dynamically rewires the graph during training:
      - Prune edges whose endpoint embeddings are dissimilar below threshold p_thresh
        (noise reduction for heterophilous minority nodes).
      - Inject k_minority virtual edges connecting isolated minority nodes to their
        nearest minority-class neighbours in embedding space.

    The edge mask is computed in a straight-through manner so gradients flow
    through the kept embeddings unchanged.
    """

    def __init__(self, hidden_dim: int, k_minority: int = 5,
                 p_thresh: float = 0.1, tau: float = 0.5):
        super().__init__()
        self.k_minority = k_minority
        self.p_thresh = p_thresh
        self.tau = tau
        self.sim_proj = nn.Linear(hidden_dim, hidden_dim // 2, bias=False)

    def forward(self, z: Tensor, edge_index: Tensor,
                minority_mask: Optional[Tensor] = None) -> Tensor:
        if not self.training:
            return edge_index

        with torch.no_grad():
            z_proj = F.normalize(self.sim_proj(z.detach()), dim=-1)
            src, dst = edge_index
            sim = (z_proj[src] * z_proj[dst]).sum(dim=-1)
            keep = sim > self.p_thresh
            pruned_ei = edge_index[:, keep]

            if minority_mask is not None and minority_mask.any():
                min_idx = minority_mask.nonzero(as_tuple=True)[0]
                if len(min_idx) >= 2:
                    z_min = z_proj[min_idx]
                    cos_sim = z_min @ z_min.T
                    cos_sim.fill_diagonal_(-1.0)
                    k = min(self.k_minority, len(min_idx) - 1)
                    topk = cos_sim.topk(k, dim=-1).indices
                    new_src = min_idx.unsqueeze(1).expand(-1, k).reshape(-1)
                    new_dst = min_idx[topk.reshape(-1)]
                    new_edges = torch.stack([new_src, new_dst], dim=0)
                    pruned_ei = torch.cat([pruned_ei, new_edges], dim=1)

            if pruned_ei.size(1) > 0:
                pruned_ei = coalesce(pruned_ei, num_nodes=z.size(0))
                pruned_ei = to_undirected(pruned_ei, num_nodes=z.size(0))

        return pruned_ei


# ---------------------------------------------------------------------------
# Module 2: Prototypical Contrastive Loss
# ---------------------------------------------------------------------------

class PrototypicalContrastiveModule(nn.Module):
    """
    Maintains an exponential-moving-average prototype bank (one vector per class).
    Computes NT-Xent-style contrastive loss that:
      - Pulls node embeddings toward their class prototype.
      - Pushes them away from all other prototypes.
      - Applies x2 pull strength for minority classes.

    Prototype update:  mu_c <- m*mu_c + (1-m)*mean(z_c)   (momentum m=0.99)
    """

    def __init__(self, num_classes: int, embed_dim: int,
                 temperature: float = 0.1, momentum: float = 0.99):
        super().__init__()
        self.temperature = temperature
        self.momentum = momentum
        self.num_classes = num_classes
        self.register_buffer("proto_init", torch.zeros(num_classes, dtype=torch.bool))
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.register_buffer("prototypes", torch.randn(num_classes, embed_dim))

    @torch.no_grad()
    def update_prototypes(self, z: Tensor, labels: Tensor):
        z_proj = F.normalize(self.proj(z).detach(), dim=-1)
        for c in range(self.num_classes):
            mask = labels == c
            if mask.sum() == 0:
                continue
            mu_c = z_proj[mask].mean(dim=0)
            if not self.proto_init[c]:
                self.prototypes[c] = mu_c
                self.proto_init[c] = True
            else:
                self.prototypes[c] = (self.momentum * self.prototypes[c] +
                                       (1 - self.momentum) * mu_c)
        self.prototypes.data = F.normalize(self.prototypes, dim=-1)

    def forward(self, z: Tensor, labels: Tensor,
                minority_mask: Optional[Tensor] = None) -> Tensor:
        z_proj = F.normalize(self.proj(z), dim=-1)
        protos = F.normalize(self.prototypes.detach(), dim=-1)

        logits = z_proj @ protos.T / self.temperature
        loss = F.cross_entropy(logits, labels, reduction="none")

        if minority_mask is not None:
            w = torch.ones(len(labels), device=z.device)
            w[minority_mask] = 2.0
            loss = (loss * w).mean()
        else:
            loss = loss.mean()

        self.update_prototypes(z, labels)
        return loss


# ---------------------------------------------------------------------------
# Module 3: Hierarchical Difficulty Scheduler
# ---------------------------------------------------------------------------

class HierarchicalDifficultyScheduler:
    """
    Produces per-node soft curriculum weights w_v in [0,1] using cosine annealing
    over the difficulty score rather than hard binary stage thresholds.

    w_v(epoch) = 0.5 * (1 - cos(pi * clip((D_v - D_min) / D_range * progress)))

    where progress ramps from 0 to 1 over total_epochs.
    This gives a smooth gradient of sample inclusion that avoids abrupt transitions
    and prevents easy nodes from being forgotten in later stages.
    """

    def __init__(self, difficulty: Tensor, total_epochs: int, warmup: int = 20):
        self.difficulty = difficulty
        self.total_epochs = total_epochs
        self.warmup = warmup
        d = difficulty
        self.d_min = d.min()
        self.d_range = (d.max() - d.min()).clamp(min=1e-6)

    def get_weights(self, epoch: int) -> Tensor:
        if epoch <= self.warmup:
            progress = 0.0
        else:
            progress = min(1.0, (epoch - self.warmup) / (self.total_epochs - self.warmup))

        normalized = ((self.difficulty - self.d_min) / self.d_range).clamp(0, 1)
        angle = torch.pi * (normalized * progress).clamp(0, 1)
        weights = 0.5 * (1.0 - torch.cos(angle))
        weights = weights.clamp(min=0.1, max=1.0)
        return weights


# ---------------------------------------------------------------------------
# Module 4: Boundary-Aware Margin Loss
# ---------------------------------------------------------------------------

class BoundaryAwareMarginLoss(nn.Module):
    """
    Identifies boundary nodes (high-entropy predictions) and applies an additive
    angular margin m to their logits before softmax — analogous to ArcFace but
    applied selectively to uncertain nodes.

    For boundary node v with true class c:
        loss_v = -log( exp(s_{v,c} - m) / sum_j exp(s_{v,j}) )

    Boundary threshold: entropy(softmax(logits)) > entropy_thresh
    Extra margin is doubled for minority boundary nodes.
    """

    def __init__(self, margin: float = 0.3, entropy_thresh: float = 0.7,
                 scale: float = 16.0):
        super().__init__()
        self.margin = margin
        self.entropy_thresh = entropy_thresh
        self.scale = scale

    def forward(self, logits: Tensor, labels: Tensor,
                minority_mask: Optional[Tensor] = None,
                class_weights: Optional[Tensor] = None) -> Tensor:
        probs = F.softmax(logits.detach(), dim=-1)
        entropy = -(probs * probs.clamp(min=1e-8).log()).sum(dim=-1)
        max_entropy = torch.log(torch.tensor(logits.size(-1), dtype=torch.float,
                                              device=logits.device))
        norm_entropy = entropy / max_entropy.clamp(min=1e-8)
        is_boundary = norm_entropy > self.entropy_thresh

        adjusted_logits = logits.clone()
        if is_boundary.any():
            one_hot = F.one_hot(labels, num_classes=logits.size(-1)).float()
            margin = self.margin * one_hot
            if minority_mask is not None:
                margin[is_boundary & minority_mask] *= 2.0
            adjusted_logits[is_boundary] = (
                logits[is_boundary] - margin[is_boundary] * self.scale
            )

        return F.cross_entropy(adjusted_logits, labels, weight=class_weights)


# ---------------------------------------------------------------------------
# Module 5: Meta-Weight Network
# ---------------------------------------------------------------------------

class MetaWeightNet(nn.Module):
    """
    A 2-layer MLP that maps a 3-dim node feature vector
        [gradient_norm, class_frequency_inv, prediction_entropy]
    to a scalar weight in (0, 1].

    Implements a simplified version of Meta-Weight-Net (Shu et al. 2019) without
    requiring a separate meta-set: we use validation-set gradient information
    approximated by the norm of per-sample gradients on the current mini-batch.

    Usage: call compute_meta_weights(features) to get per-node weights, then
    multiply into the cross-entropy loss before backprop.
    """

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

    def compute_meta_weights(self, logits: Tensor, labels: Tensor,
                              class_freq: Tensor) -> Tensor:
        with torch.no_grad():
            probs = F.softmax(logits.detach(), dim=-1)
            entropy = -(probs * probs.clamp(min=1e-8).log()).sum(dim=-1)
            max_e = torch.log(torch.tensor(logits.size(-1), dtype=torch.float,
                                           device=logits.device)).clamp(min=1e-8)
            norm_entropy = (entropy / max_e).unsqueeze(1)

            freq_inv = (1.0 / class_freq[labels].clamp(min=1e-6)).unsqueeze(1)
            freq_inv = freq_inv / freq_inv.max().clamp(min=1e-6)

            loss_each = F.cross_entropy(logits.detach(), labels,
                                         reduction="none").unsqueeze(1)
            grad_proxy = loss_each / loss_each.max().clamp(min=1e-6)

            features = torch.cat([grad_proxy, freq_inv, norm_entropy], dim=-1)

        return self.net(features).squeeze(-1)


# ---------------------------------------------------------------------------
# Shared building blocks (unchanged interface from base version)
# ---------------------------------------------------------------------------

class StageAdaptiveEmbedding(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, num_stages: int = 3):
        super().__init__()
        self.projections = nn.ModuleList([nn.Linear(in_dim, out_dim) for _ in range(num_stages)])
        self.layer_norms = nn.ModuleList([nn.LayerNorm(out_dim) for _ in range(num_stages)])

    def forward(self, x: Tensor, stage: int) -> Tensor:
        return self.layer_norms[stage](self.projections[stage](x))


class LowRankMultiHeadAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, rank: int = None):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        rank = rank or max(1, int(dim ** 0.5))
        self.W_Q = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, rank, bias=False), nn.Linear(rank, self.head_dim, bias=False))
            for _ in range(num_heads)
        ])
        self.W_K = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, rank, bias=False), nn.Linear(rank, self.head_dim, bias=False))
            for _ in range(num_heads)
        ])
        self.W_V = nn.ModuleList([nn.Linear(dim, self.head_dim) for _ in range(num_heads)])
        self.out_proj = nn.Linear(dim, dim)
        self.scale = self.head_dim ** -0.5

    def forward(self, x: Tensor) -> Tensor:
        heads = []
        for h in range(self.num_heads):
            q, k, v = self.W_Q[h](x), self.W_K[h](x), self.W_V[h](x)
            attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
            heads.append(torch.matmul(attn, v))
        return self.out_proj(torch.cat(heads, dim=-1))


class CurriculumClassifier(nn.Module):
    def __init__(self, hidden_dim: int, num_classes: int, num_stages: int = 3,
                 dropout: float = 0.5):
        super().__init__()
        self.stage_heads = nn.ModuleList([
            nn.Linear(hidden_dim, num_classes) for _ in range(num_stages)
        ])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, stage: int) -> Tensor:
        return self.stage_heads[stage](self.dropout(x))


# ---------------------------------------------------------------------------
# Single-backbone variants (GCN / GAT / SAGE) — now with all 5 new modules
# ---------------------------------------------------------------------------

class _BackboneBase(nn.Module):
    """Shared base for single-backbone variants."""

    def __init__(self, hidden_channels: int, num_classes: int,
                 num_stages: int = 3, dropout: float = 0.5):
        super().__init__()
        self.num_classes = num_classes
        self.dropout = dropout
        self.num_stages = num_stages
        self.stage_embed = StageAdaptiveEmbedding(hidden_channels, hidden_channels, num_stages)
        self.classifier = CurriculumClassifier(hidden_channels, num_classes, num_stages, dropout)
        self.bn = nn.BatchNorm1d(hidden_channels)
        self.proto = PrototypicalContrastiveModule(num_classes, hidden_channels)
        self.boundary_loss = BoundaryAwareMarginLoss()
        self.meta_net = MetaWeightNet()
        self.rewiring = AdaptiveGraphRewiring(hidden_channels)

    def encode(self, x: Tensor, edge_index: Tensor) -> Tensor:
        raise NotImplementedError

    def forward(self, x: Tensor, edge_index: Tensor, stage: int = 2,
                minority_mask: Optional[Tensor] = None) -> Tensor:
        z = self.encode(x, edge_index)
        h = F.relu(self.stage_embed(z, stage))
        return self.classifier(h, stage)

    def get_embedding(self, x: Tensor, edge_index: Tensor, stage: int = 2) -> Tensor:
        z = self.encode(x, edge_index)
        return F.relu(self.stage_embed(z, stage))


class CL3AN_GCN(_BackboneBase):
    def __init__(self, in_channels: int, hidden_channels: int, num_classes: int,
                 num_layers: int = 2, dropout: float = 0.5, num_stages: int = 3):
        super().__init__(hidden_channels, num_classes, num_stages, dropout)
        self.convs = nn.ModuleList([GCNConv(in_channels, hidden_channels)])
        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))

    def encode(self, x: Tensor, edge_index: Tensor) -> Tensor:
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(F.dropout(x, p=self.dropout, training=self.training))
        return self.bn(x)


class CL3AN_GAT(_BackboneBase):
    def __init__(self, in_channels: int, hidden_channels: int, num_classes: int,
                 heads: int = 8, dropout: float = 0.5, num_stages: int = 3):
        super().__init__(hidden_channels, num_classes, num_stages, dropout)
        self.conv1 = GATConv(in_channels, hidden_channels // heads, heads=heads,
                              dropout=dropout, concat=True)
        self.conv2 = GATConv(hidden_channels, hidden_channels, heads=1,
                              dropout=dropout, concat=False)

    def encode(self, x: Tensor, edge_index: Tensor) -> Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.bn(self.conv2(x, edge_index))


class CL3AN_SAGE(_BackboneBase):
    def __init__(self, in_channels: int, hidden_channels: int, num_classes: int,
                 num_layers: int = 2, dropout: float = 0.5, num_stages: int = 3):
        super().__init__(hidden_channels, num_classes, num_stages, dropout)
        self.convs = nn.ModuleList([SAGEConv(in_channels, hidden_channels)])
        for _ in range(num_layers - 1):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels))

    def encode(self, x: Tensor, edge_index: Tensor) -> Tensor:
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(F.dropout(x, p=self.dropout, training=self.training))
        return self.bn(x)


# ---------------------------------------------------------------------------
# CL3AN-GNN: Full dual-path model with all 5 enhanced modules
# ---------------------------------------------------------------------------

class CL3AN_GNN(nn.Module):

    def __init__(self, in_channels: int, hidden_channels: int, num_classes: int,
                 heads: int = 8, num_layers: int = 2, dropout: float = 0.5,
                 num_stages: int = 3, rank: int = None, minority_boost: float = 1.0,
                 rewire_k: int = 5, proto_temp: float = 0.1,
                 margin: float = 0.3, meta_hidden: int = 64):
        super().__init__()
        self.num_classes = num_classes
        self.num_stages = num_stages
        self.dropout = dropout
        self.minority_boost = nn.Parameter(torch.tensor(minority_boost))

        # --- Structural pathway (GCN) ---
        self.gcn_convs = nn.ModuleList([GCNConv(in_channels, hidden_channels)])
        for _ in range(num_layers - 1):
            self.gcn_convs.append(GCNConv(hidden_channels, hidden_channels))

        # --- Semantic pathway (GAT) ---
        self.gat_conv1 = GATConv(in_channels, hidden_channels // heads, heads=heads,
                                  dropout=dropout, concat=True)
        self.gat_conv2 = GATConv(hidden_channels, hidden_channels, heads=1,
                                  dropout=dropout, concat=False)

        self.norm_struct = nn.LayerNorm(hidden_channels)
        self.norm_sem = nn.LayerNorm(hidden_channels)
        self.norm_fused = nn.LayerNorm(hidden_channels)

        # --- Stage-adaptive embedding ---
        self.stage_embed = StageAdaptiveEmbedding(hidden_channels, hidden_channels, num_stages)

        # --- Low-rank multi-head attention ---
        self.lrmha = LowRankMultiHeadAttention(hidden_channels, num_heads=heads, rank=rank)

        # --- Per-stage classifiers ---
        self.classifier = CurriculumClassifier(hidden_channels, num_classes, num_stages, dropout)

        # --- Auxiliary heads for JS divergence ---
        self.struct_cls = nn.Linear(hidden_channels, num_classes)
        self.sem_cls = nn.Linear(hidden_channels, num_classes)

        # === Five novel enhanced modules ===
        self.rewiring = AdaptiveGraphRewiring(hidden_channels, k_minority=rewire_k)
        self.proto_module = PrototypicalContrastiveModule(num_classes, hidden_channels,
                                                          temperature=proto_temp)
        self.boundary_loss = BoundaryAwareMarginLoss(margin=margin)
        self.meta_net = MetaWeightNet(hidden=meta_hidden)
        # HierarchicalDifficultyScheduler is stateful, instantiated in train.py

    # -----------------------------------------------------------------------
    def _gcn_path(self, x: Tensor, edge_index: Tensor) -> Tensor:
        for i, conv in enumerate(self.gcn_convs):
            x = conv(x, edge_index)
            if i < len(self.gcn_convs) - 1:
                x = F.relu(F.dropout(x, p=self.dropout, training=self.training))
        return self.norm_struct(x)

    def _gat_path(self, x: Tensor, edge_index: Tensor) -> Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.gat_conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.norm_sem(self.gat_conv2(x, edge_index))

    def encode(self, x: Tensor, edge_index: Tensor
               ) -> Tuple[Tensor, Tensor, Tensor]:
        z_struct = self._gcn_path(x, edge_index)
        z_sem = self._gat_path(x, edge_index)
        z_fused = self.norm_fused(z_struct + z_sem)
        return z_struct, z_sem, z_fused

    def forward(self, x: Tensor, edge_index: Tensor, stage: int = 2,
                minority_mask: Optional[Tensor] = None) -> Tensor:
        # Module 1: rewire graph based on current embeddings
        with torch.no_grad():
            z_struct_pre = self._gcn_path(x, edge_index)
        rewired_ei = self.rewiring(z_struct_pre, edge_index, minority_mask)

        z_struct, z_sem, z_fused = self.encode(x, rewired_ei)

        h = self.stage_embed(z_fused, stage)
        h = F.relu(h)

        # Low-rank attention refinement
        h = self.lrmha(h.unsqueeze(0)).squeeze(0) + h

        # Module minority boost (Stage 2)
        if minority_mask is not None and stage == 2:
            boost = self.minority_boost * minority_mask.float().unsqueeze(1)
            h = h + boost * h

        return self.classifier(h, stage)

    def get_aux_logits(self, x: Tensor, edge_index: Tensor
                        ) -> Tuple[Tensor, Tensor]:
        z_struct, z_sem, _ = self.encode(x, edge_index)
        return self.struct_cls(z_struct), self.sem_cls(z_sem)

    def get_embedding(self, x: Tensor, edge_index: Tensor,
                       stage: int = 2,
                       minority_mask: Optional[Tensor] = None) -> Tensor:
        _, _, z_fused = self.encode(x, edge_index)
        h = self.stage_embed(z_fused, stage)
        return F.relu(h)