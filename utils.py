import torch
import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import label_binarize
from scipy import stats
from torch_geometric.data import Data


def compute_difficulty_scores(data: Data, alpha: float = 0.5) -> torch.Tensor:
    y = data.y
    edge_index = data.edge_index
    num_nodes = data.num_nodes

    structural = _structural_marginality(y, edge_index, num_nodes)
    feature = _feature_purity(data)

    scores = alpha * structural + (1 - alpha) * feature
    return scores


def _structural_marginality(y: torch.Tensor, edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    scores = torch.zeros(num_nodes)
    src, dst = edge_index[0], edge_index[1]
    for v in range(num_nodes):
        mask = src == v
        neighbors = dst[mask]
        if len(neighbors) == 0:
            scores[v] = 1.0
            continue
        same_class = (y[neighbors] == y[v]).float().sum()
        scores[v] = 1.0 - same_class / len(neighbors)
    return scores


def _feature_purity(data: Data) -> torch.Tensor:
    x = data.x.numpy()
    y = data.y.numpy()
    num_nodes = data.num_nodes

    try:
        clf = LogisticRegression(max_iter=200, solver="lbfgs", multi_class="auto")
        clf.fit(x, y)
        probs = clf.predict_proba(x)
        purity = torch.tensor(probs.max(axis=1), dtype=torch.float32)
        return 1.0 - purity
    except Exception:
        return torch.zeros(num_nodes)


def compute_curriculum_thresholds(difficulty: torch.Tensor, percentiles=(33, 66)):
    tau1 = float(torch.quantile(difficulty, percentiles[0] / 100.0))
    tau2 = float(torch.quantile(difficulty, percentiles[1] / 100.0))
    return tau1, tau2


def evaluate(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor,
             num_classes: int) -> dict:
    logits = logits[mask].detach().cpu()
    labels = labels[mask].detach().cpu().numpy()
    preds = logits.argmax(dim=1).numpy()
    probs = torch.softmax(logits, dim=1).numpy()

    bacc = balanced_accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="macro", zero_division=0)

    try:
        if num_classes == 2:
            auc = roc_auc_score(labels, probs[:, 1])
        else:
            labels_bin = label_binarize(labels, classes=list(range(num_classes)))
            auc = roc_auc_score(labels_bin, probs, average="macro", multi_class="ovr")
    except ValueError:
        auc = 0.0

    return {"bacc": bacc, "f1": f1, "auc": auc}


def wilcoxon_test(scores_a: list, scores_b: list):
    stat, p = stats.wilcoxon(scores_a, scores_b, alternative="greater")
    diff = np.array(scores_a) - np.array(scores_b)
    d = diff.mean() / (diff.std() + 1e-8)
    return {"statistic": stat, "p_value": p, "cohens_d": d}


def compute_class_accuracy(logits: torch.Tensor, labels: torch.Tensor,
                            mask: torch.Tensor, num_classes: int) -> dict:
    logits = logits[mask].detach().cpu()
    labels = labels[mask].detach().cpu()
    preds = logits.argmax(dim=1)
    acc_per_class = {}
    for c in range(num_classes):
        idx = labels == c
        if idx.sum() == 0:
            continue
        acc_per_class[c] = (preds[idx] == labels[idx]).float().mean().item()
    return acc_per_class


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def format_results(results: dict) -> str:
    return (f"bAcc={results['bacc']:.4f}, "
            f"F1={results['f1']:.4f}, "
            f"AUC={results['auc']:.4f}")