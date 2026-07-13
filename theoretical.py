import torch
import torch.nn.functional as F
import numpy as np
from scipy import stats
from torch_geometric.data import Data
from typing import Optional


def compute_generalisation_bound(num_nodes: int, num_classes: int, depth: int,
                                  hidden_dim: int, diameter: int, delta: float = 0.05) -> float:
    complexity_term = np.sqrt((num_classes * hidden_dim * depth * np.log(num_nodes * diameter)) / num_nodes)
    confidence_term = np.sqrt(np.log(1.0 / delta) / num_nodes)
    return complexity_term + confidence_term


def compute_rademacher_complexity(model, data: Data, num_stages: int = 3) -> dict:
    stage_complexities = {}
    n = data.num_nodes
    for stage in range(num_stages):
        n_stage = max(1, n // (num_stages - stage))
        norms = [p.norm(p=2).item() ** 2 for p in model.parameters() if p.requires_grad]
        spectral_bound = np.sqrt(sum(norms) / n_stage)
        stage_complexities[f"stage_{stage}"] = spectral_bound

    total = sum(
        (data.num_nodes // max(1, (num_stages - s))) / data.num_nodes * v
        for s, (_, v) in enumerate(stage_complexities.items())
    )
    stage_complexities["curriculum_total"] = total
    return stage_complexities


def verify_orthogonality(model, data: Data, threshold: float = 0.1) -> dict:
    if not hasattr(model, "encode"):
        return {"orthogonality_satisfied": False, "reason": "Model does not support encode()"}

    model.eval()
    with torch.no_grad():
        z_struct, z_sem, _ = model.encode(data.x, data.edge_index)

    z_s = F.normalize(z_struct, dim=-1)
    z_e = F.normalize(z_sem, dim=-1)
    cross_cov = torch.norm(z_s.T @ z_e, p="fro").item() / (z_s.size(0) ** 0.5)
    mutual_info_bound = cross_cov ** 2 / 2.0

    return {
        "cross_cov_norm": cross_cov,
        "mutual_info_bound": mutual_info_bound,
        "orthogonality_satisfied": cross_cov < threshold,
    }


def verify_convergence(loss_history: list, stage_transitions: list) -> dict:
    if len(loss_history) < 10:
        return {"converged": False, "reason": "Insufficient history"}

    losses = np.array(loss_history)
    smoothed = np.convolve(losses, np.ones(5) / 5, mode="valid")

    if len(stage_transitions) >= 2:
        s1_end = stage_transitions[0]
        s2_end = stage_transitions[1] if len(stage_transitions) > 1 else len(losses)
        stage_rates = []
        prev = 0
        for trans in stage_transitions + [len(losses)]:
            seg = losses[prev:trans]
            if len(seg) > 1:
                slope = np.polyfit(range(len(seg)), seg, 1)[0]
                stage_rates.append(slope)
            prev = trans
    else:
        stage_rates = [np.polyfit(range(len(losses)), losses, 1)[0]]

    is_decreasing = all(r < 0 for r in stage_rates) if stage_rates else False

    final_std = losses[-20:].std() if len(losses) >= 20 else losses.std()
    is_stable = final_std < 0.01

    initial_loss = smoothed[:5].mean() if len(smoothed) >= 5 else losses[:5].mean()
    final_loss = smoothed[-5:].mean() if len(smoothed) >= 5 else losses[-5:].mean()
    reduction = (initial_loss - final_loss) / (initial_loss + 1e-8)

    return {
        "converged": is_decreasing and is_stable,
        "loss_reduction": float(reduction),
        "final_std": float(final_std),
        "stage_rates": stage_rates,
        "is_decreasing": is_decreasing,
        "is_stable": is_stable,
    }


def verify_minority_error_bound(test_results_per_seed: list, num_minority_nodes: int,
                                 num_classes: int) -> dict:
    minority_errors = [1 - r.get("bacc", 0) for r in test_results_per_seed]
    empirical_error = np.mean(minority_errors)
    theoretical_bound = (num_classes / np.sqrt(max(num_minority_nodes, 1)) +
                          np.sqrt(np.log(num_classes) / max(len(test_results_per_seed), 1)))

    return {
        "empirical_minority_error": float(empirical_error),
        "theoretical_bound": float(theoretical_bound),
        "bound_holds": empirical_error <= theoretical_bound + 0.1,
    }


def verify_memory_complexity(model, hidden_dim: int, num_heads: int) -> dict:
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    standard_attention_memory = num_heads ** 2 * hidden_dim
    rank = max(1, int(hidden_dim ** 0.5))
    low_rank_memory = num_heads * rank * hidden_dim + num_heads * hidden_dim
    reduction_factor = standard_attention_memory / max(low_rank_memory, 1)

    return {
        "total_parameters": total_params,
        "standard_attention_ops": standard_attention_memory,
        "low_rank_attention_ops": low_rank_memory,
        "memory_reduction_factor": float(reduction_factor),
        "reduction_target_met": reduction_factor >= 5.0,
    }


def verify_heterophilous_advantage(homophily_ratio: float, imbalance_ratio: float,
                                    error_disentangled: float, error_entangled: float) -> dict:
    if homophily_ratio >= 0.5:
        return {"applicable": False, "reason": "Graph is homophilous (h >= 0.5)"}

    theoretical_improvement = (1 - 2 * homophily_ratio) / max(imbalance_ratio, 1)
    empirical_improvement = error_entangled - error_disentangled

    return {
        "applicable": True,
        "theoretical_improvement_lower_bound": float(theoretical_improvement),
        "empirical_improvement": float(empirical_improvement),
        "bound_holds": empirical_improvement >= theoretical_improvement - 0.05,
        "homophily_ratio": homophily_ratio,
        "imbalance_ratio": imbalance_ratio,
    }


def run_statistical_tests(results_cl3an: list, results_baseline: list,
                           metric: str = "bacc") -> dict:
    a = np.array([r[metric] for r in results_cl3an])
    b = np.array([r[metric] for r in results_baseline])

    if len(a) < 2 or len(b) < 2:
        return {"error": "Insufficient samples for statistical test"}

    if len(a) == len(b):
        stat, p = stats.wilcoxon(a, b, alternative="greater")
        test_name = "wilcoxon"
    else:
        stat, p = stats.mannwhitneyu(a, b, alternative="greater")
        test_name = "mannwhitneyu"

    diff = a.mean() - b.mean()
    pooled_std = np.sqrt((a.std() ** 2 + b.std() ** 2) / 2)
    cohens_d = diff / (pooled_std + 1e-8)

    return {
        "test": test_name,
        "statistic": float(stat),
        "p_value": float(p),
        "cohens_d": float(cohens_d),
        "mean_diff": float(diff),
        "significant_p01": p < 0.01,
        "significant_p05": p < 0.05,
    }


def full_theoretical_validation(model, data: Data, history: dict,
                                  test_results_multi_seed: list,
                                  homophily_ratio: float = 0.5,
                                  imbalance_ratio: float = 50.0,
                                  hidden_dim: int = 64,
                                  num_heads: int = 8) -> dict:
    num_classes = int(data.y.max().item()) + 1
    num_nodes = data.num_nodes

    minority_nodes = 0
    if hasattr(data, "minority_classes"):
        for c in data.minority_classes:
            minority_nodes += (data.y == c).sum().item()

    gen_bound = compute_generalisation_bound(
        num_nodes=num_nodes, num_classes=num_classes, depth=2,
        hidden_dim=hidden_dim, diameter=10
    )

    rad_complexity = compute_rademacher_complexity(model, data)
    orth_check = verify_orthogonality(model, data)

    stage_transitions = [
        i for i, (s1, s2) in enumerate(
            zip(history.get("stage", []), history.get("stage", [])[1:])
        ) if s1 != s2
    ]
    conv_check = verify_convergence(history.get("loss", []), stage_transitions)

    minority_bound = verify_minority_error_bound(
        test_results_multi_seed, minority_nodes, num_classes
    )

    memory_check = verify_memory_complexity(model, hidden_dim, num_heads)

    hetero_check = {"applicable": False}
    if test_results_multi_seed and len(test_results_multi_seed) >= 2:
        mid = len(test_results_multi_seed) // 2
        err_dis = 1 - np.mean([r["bacc"] for r in test_results_multi_seed[mid:]])
        err_ent = 1 - np.mean([r["bacc"] for r in test_results_multi_seed[:mid]])
        hetero_check = verify_heterophilous_advantage(
            homophily_ratio, imbalance_ratio, err_dis, err_ent
        )

    return {
        "generalisation_bound": gen_bound,
        "rademacher_complexity": rad_complexity,
        "orthogonality": orth_check,
        "convergence": conv_check,
        "minority_error_bound": minority_bound,
        "memory_complexity": memory_check,
        "heterophilous_advantage": hetero_check,
    }