import torch
import torch.nn.functional as F
import numpy as np
from torch_geometric.data import Data
from typing import Optional, Tuple

from utils import evaluate, compute_class_accuracy
from models.model import HierarchicalDifficultyScheduler


STAGE_WEIGHTS = {
    0: (1.0, 0.0, 0.1),
    1: (0.7, 0.3, 0.2),
    2: (0.5, 0.5, 0.1),
}


# ---------------------------------------------------------------------------
# Loss helpers
# ---------------------------------------------------------------------------

def js_divergence(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
    p = F.softmax(p_logits, dim=-1)
    q = F.softmax(q_logits, dim=-1)
    m = 0.5 * (p + q)
    kl_pm = (p * (p.clamp(min=1e-8).log() - m.clamp(min=1e-8).log())).sum(-1).mean()
    kl_qm = (q * (q.clamp(min=1e-8).log() - m.clamp(min=1e-8).log())).sum(-1).mean()
    return 0.5 * (kl_pm + kl_qm)


def orthogonality_loss(z_s: torch.Tensor, z_e: torch.Tensor) -> torch.Tensor:
    z_s = F.normalize(z_s, dim=-1)
    z_e = F.normalize(z_e, dim=-1)
    return torch.norm(z_s.T @ z_e, p="fro") ** 2


def disentanglement_loss(embeds: torch.Tensor, labels: torch.Tensor,
                          num_classes: int) -> torch.Tensor:
    device = embeds.device
    sep = torch.tensor(0., device=device)
    compact = torch.tensor(0., device=device)
    means, count = [], 0
    for c in range(num_classes):
        mask = labels == c
        if mask.sum() < 2:
            continue
        mu_c = embeds[mask].mean(0)
        means.append(mu_c)
        compact += torch.trace(
            torch.cov(embeds[mask].T) +
            1e-6 * torch.eye(embeds.size(1), device=device)
        )
        count += 1
    if len(means) >= 2:
        means_t = torch.stack(means)
        for i in range(len(means_t)):
            for j in range(i + 1, len(means_t)):
                sep += 1.0 / (torch.norm(means_t[i] - means_t[j]) ** 2 + 1e-8)
    return sep + compact / max(count, 1)


def _get_minority_mask(data: Data, device: torch.device) -> Optional[torch.Tensor]:
    if not hasattr(data, "minority_classes"):
        return None
    mask = torch.zeros(data.num_nodes, dtype=torch.bool, device=device)
    for c in data.minority_classes:
        mask |= (data.y == c)
    return mask


def _get_stage_train_mask(data: Data, difficulty: torch.Tensor,
                           stage: int) -> torch.Tensor:
    tau1 = float(torch.quantile(difficulty, 0.33))
    tau2 = float(torch.quantile(difficulty, 0.66))
    if stage == 0:
        mask = data.train_mask & (difficulty <= tau1)
    elif stage == 1:
        mask = data.train_mask & (difficulty > tau1) & (difficulty <= tau2)
    else:
        mask = data.train_mask
    return mask if mask.sum() > 0 else data.train_mask


# ---------------------------------------------------------------------------
# Core: stage loss with all 5 modules integrated
# ---------------------------------------------------------------------------

def compute_stage_loss(model, data: Data, stage: int,
                        class_weights: torch.Tensor,
                        difficulty: torch.Tensor,
                        diff_scheduler: HierarchicalDifficultyScheduler,
                        epoch: int,
                        class_acc: Optional[dict] = None) -> torch.Tensor:

    lc, ld, lr = STAGE_WEIGHTS[stage]
    device = data.x.device
    is_full_gnn = hasattr(model, "get_aux_logits")  # CL3AN_GNN only

    stage_mask = _get_stage_train_mask(data, difficulty, stage)
    minority_mask = _get_minority_mask(data, device)

    # ---- Forward pass ----
    if is_full_gnn:
        logits = model(data.x, data.edge_index, stage=stage,
                       minority_mask=minority_mask)
        struct_logits, sem_logits = model.get_aux_logits(data.x, data.edge_index)
        z_struct, z_sem, z_fused = model.encode(data.x, data.edge_index)
        embeddings = z_fused          # used by proto + disentanglement
    else:
        logits = model(data.x, data.edge_index, stage=stage,
                       minority_mask=minority_mask)
        embeddings = model.get_embedding(data.x, data.edge_index, stage)

    lm = logits[stage_mask]
    ym = data.y[stage_mask]
    em = embeddings[stage_mask]
    min_mask_local = minority_mask[stage_mask] if minority_mask is not None else None

    # ---- Module 5: MetaWeightNet per-node loss weights ----
    class_freq = (torch.bincount(ym, minlength=model.num_classes)
                  .float().clamp(min=1))
    class_freq = class_freq / class_freq.sum()
    meta_w = model.meta_net.compute_meta_weights(
        lm.detach(), ym, class_freq
    )

    # ---- Module 3: HierarchicalDifficultyScheduler smooth curriculum weights ----
    node_w = diff_scheduler.get_weights(epoch).to(device)[stage_mask]
    combined_w = (node_w * meta_w).clamp(min=1e-3)

    # ---- Loss C: curriculum cross-entropy weighted by meta + difficulty + class-acc ----
    t_alpha = [0.9, 0.6, 0.3][stage]
    sample_w = torch.ones(lm.size(0), device=device)
    if class_acc:
        for c, acc in class_acc.items():
            idx = ym == c
            if idx.any():
                sample_w[idx] = t_alpha + (1 - t_alpha) * (1 - acc)
    sample_w = sample_w * combined_w
    base_ce = F.cross_entropy(lm, ym, weight=class_weights, reduction="none")
    loss_c = (base_ce * sample_w).mean()

    # ---- Module 4: BoundaryAwareMarginLoss (Stage 1 and 2) ----
    if stage >= 1:
        loss_boundary = model.boundary_loss(
            lm, ym,
            minority_mask=min_mask_local,
            class_weights=class_weights
        )
    else:
        loss_boundary = torch.tensor(0., device=device)

    # ---- Module 2: PrototypicalContrastiveModule ----
    # Both _BackboneBase (.proto) and CL3AN_GNN (.proto_module) expose this
    proto_module = getattr(model, "proto_module", None) or getattr(model, "proto", None)
    if proto_module is not None:
        loss_proto = proto_module(em, ym, minority_mask=min_mask_local)
    else:
        loss_proto = torch.tensor(0., device=device)

    # ---- Loss D: feature disentanglement (CL3AN_GNN only) ----
    loss_d = torch.tensor(0., device=device)
    if ld > 0 and is_full_gnn:
        orth = orthogonality_loss(z_struct[stage_mask], z_sem[stage_mask])
        dis  = disentanglement_loss(z_fused[stage_mask], ym, model.num_classes)
        js   = js_divergence(struct_logits[stage_mask], sem_logits[stage_mask])
        loss_d = orth + dis + js

    # ---- Loss R: regularisation ----
    loss_r = torch.tensor(0., device=device)
    if lr > 0:
        if stage == 0:
            loss_r = sum(p.norm() for p in model.parameters()) * 1e-4
        elif stage == 1 and is_full_gnn:
            loss_r = orthogonality_loss(z_struct[stage_mask], z_sem[stage_mask])
        elif stage == 2 and minority_mask is not None:
            min_train = stage_mask & minority_mask
            if min_train.any():
                loss_r = -difficulty[min_train].to(device).mean()

    total = (lc * loss_c
             + ld * loss_d
             + lr * loss_r
             + 0.1 * loss_proto
             + 0.05 * loss_boundary)
    return total


# ---------------------------------------------------------------------------
# Stage controller
# ---------------------------------------------------------------------------

class StageController:
    def __init__(self, patience: int = 15, min_epochs_per_stage: int = 20):
        self.stage = 0
        self.patience = patience
        self.min_epochs = min_epochs_per_stage
        self._best = -float("inf")
        self._no_imp = 0
        self._s_epoch = 0

    def step(self, val_bacc: float) -> bool:
        self._s_epoch += 1
        if self._s_epoch < self.min_epochs:
            return False
        if val_bacc > self._best + 1e-4:
            self._best = val_bacc
            self._no_imp = 0
        else:
            self._no_imp += 1
        if self._no_imp >= self.patience and self.stage < 2:
            self.stage += 1
            self._best = -float("inf")
            self._no_imp = 0
            self._s_epoch = 0
            return True
        return False


# ---------------------------------------------------------------------------
# Train / evaluate API
# ---------------------------------------------------------------------------

def train_epoch(model, optimizer, data: Data, stage: int,
                class_weights: torch.Tensor, difficulty: torch.Tensor,
                diff_scheduler: HierarchicalDifficultyScheduler,
                epoch: int, class_acc: Optional[dict] = None) -> float:
    model.train()
    optimizer.zero_grad()
    loss = compute_stage_loss(model, data, stage, class_weights,
                               difficulty, diff_scheduler, epoch, class_acc)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    return loss.item()


@torch.no_grad()
def evaluate_model(model, data: Data, num_classes: int,
                    stage: int = 2) -> Tuple[dict, dict, dict]:
    model.eval()
    minority_mask = _get_minority_mask(data, data.x.device)
    logits = model(data.x, data.edge_index, stage=stage, minority_mask=minority_mask)
    return (evaluate(logits, data.y, data.train_mask, num_classes),
            evaluate(logits, data.y, data.val_mask, num_classes),
            evaluate(logits, data.y, data.test_mask, num_classes))


def train(model, data: Data, num_classes: int, class_weights: torch.Tensor,
          difficulty: torch.Tensor, tau1: float, tau2: float,
          epochs: int = 200, lr: float = 0.01, weight_decay: float = 5e-4,
          patience_early: int = 30, verbose: bool = True) -> dict:

    device = data.x.device
    class_weights = class_weights.to(device)
    difficulty = difficulty.to(device)

    diff_scheduler = HierarchicalDifficultyScheduler(difficulty.cpu(), epochs)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr * 0.01
    )

    stage_ctrl = StageController(patience=15, min_epochs_per_stage=20)
    best_val, best_state, no_imp = -float("inf"), None, 0
    history = {"loss": [], "val_bacc": [], "stage": []}

    for epoch in range(1, epochs + 1):
        _, val_res, _ = evaluate_model(model, data, num_classes, stage=stage_ctrl.stage)

        with torch.no_grad():
            minority_mask = _get_minority_mask(data, device)
            logits_acc = model(data.x, data.edge_index, stage=stage_ctrl.stage,
                               minority_mask=minority_mask)
        class_acc = compute_class_accuracy(logits_acc, data.y, data.train_mask, num_classes)

        loss = train_epoch(model, optimizer, data, stage_ctrl.stage, class_weights,
                           difficulty, diff_scheduler, epoch, class_acc)
        scheduler.step()

        transitioned = stage_ctrl.step(val_res["bacc"])
        if transitioned and verbose:
            print(f"  [Epoch {epoch}] Stage -> {stage_ctrl.stage}")

        history["loss"].append(loss)
        history["val_bacc"].append(val_res["bacc"])
        history["stage"].append(stage_ctrl.stage)

        if val_res["bacc"] > best_val:
            best_val = val_res["bacc"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1

        if verbose and epoch % 50 == 0:
            print(f"  Epoch {epoch:3d} | Stage {stage_ctrl.stage} | "
                  f"Loss {loss:.4f} | Val bAcc {val_res['bacc']:.4f}")

        if no_imp >= patience_early and stage_ctrl.stage == 2:
            if verbose:
                print(f"  Early stop @ epoch {epoch}")
            break

    if best_state:
        model.load_state_dict(best_state)

    _, _, test_res = evaluate_model(model, data, num_classes, stage=2)
    history["test"] = test_res
    history["best_val_bacc"] = best_val
    return history