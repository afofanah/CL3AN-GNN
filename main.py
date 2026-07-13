import argparse
import torch
import numpy as np
from collections import defaultdict

from datasets import load_dataset, create_imbalanced_split, compute_class_weights
from models.model import CL3AN_GCN, CL3AN_GAT, CL3AN_SAGE, CL3AN_GNN
from train import train, evaluate_model
from utils import (compute_difficulty_scores, compute_curriculum_thresholds,
                   set_seed, format_results)
from theoretical import full_theoretical_validation, run_statistical_tests


MODEL_REGISTRY = {
    "cl3an_gcn":  CL3AN_GCN,
    "cl3an_gat":  CL3AN_GAT,
    "cl3an_sage": CL3AN_SAGE,
    "cl3an_gnn":  CL3AN_GNN,
}

DATASET_HOMOPHILY = {
    "cora": 0.18, "citeseer": 0.23, "pubmed": 0.21,
    "photo": 0.42, "computers": 0.38, "cs": 0.35, "chameleon": 0.83,
}


def build_model(model_name: str, in_channels: int, hidden_channels: int,
                num_classes: int, args) -> torch.nn.Module:
    name = model_name.lower()
    cls = MODEL_REGISTRY[name]
    shared = dict(in_channels=in_channels, hidden_channels=hidden_channels,
                  num_classes=num_classes, dropout=args.dropout)
    if name == "cl3an_gcn":
        return cls(**shared, num_layers=args.num_layers)
    elif name == "cl3an_gat":
        return cls(**shared, heads=args.heads)
    elif name == "cl3an_sage":
        return cls(**shared, num_layers=args.num_layers)
    elif name == "cl3an_gnn":
        return cls(**shared, heads=args.heads, num_layers=args.num_layers,
                   rank=args.rank, minority_boost=1.0)
    raise ValueError(f"Unknown model: {model_name}")


def run_single_seed(model_name: str, dataset_name: str, seed: int, args, device: torch.device):
    set_seed(seed)

    data = load_dataset(dataset_name)
    data = create_imbalanced_split(data, imbalance_ratio=args.imbalance_ratio, seed=seed)
    data = data.to(device)

    num_classes = int(data.y.max().item()) + 1
    class_weights = compute_class_weights(data).to(device)

    difficulty = compute_difficulty_scores(data.cpu(), alpha=args.alpha).to(device)
    tau1, tau2 = compute_curriculum_thresholds(difficulty.cpu())

    model = build_model(model_name, data.num_features, args.hidden, num_classes, args).to(device)

    history = train(
        model=model, data=data, num_classes=num_classes,
        class_weights=class_weights, difficulty=difficulty,
        tau1=tau1, tau2=tau2, epochs=args.epochs,
        lr=args.lr, weight_decay=args.weight_decay,
        patience_early=args.patience, verbose=args.verbose,
    )

    _, _, test_res = evaluate_model(model, data, num_classes, stage=2)
    return model, data, history, test_res, difficulty


def run_experiment(model_name: str, dataset_name: str, args, device: torch.device) -> dict:
    print(f"\n{'='*60}")
    print(f"Model: {model_name.upper()} | Dataset: {dataset_name.upper()}")
    print(f"IR={args.imbalance_ratio} | Seeds={args.num_seeds} | Epochs={args.epochs}")
    print(f"{'='*60}")

    all_results = []
    last_model = last_data = last_history = None

    for seed in range(args.num_seeds):
        print(f"\n  Seed {seed + 1}/{args.num_seeds}")
        model, data, history, test_res, difficulty = run_single_seed(
            model_name, dataset_name, seed, args, device
        )
        all_results.append(test_res)
        last_model, last_data, last_history = model, data, history

        print(f"  Seed {seed+1} Test -> {format_results(test_res)}")

    metrics = ["bacc", "f1", "auc"]
    summary = {}
    for m in metrics:
        vals = [r[m] for r in all_results]
        summary[m] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    print(f"\n  FINAL ({args.num_seeds} seeds):")
    for m in metrics:
        print(f"  {m.upper()}: {summary[m]['mean']:.4f} +/- {summary[m]['std']:.4f}")

    validation_report = {}
    if args.validate_theory and last_model is not None:
        print("\n  Running theoretical validation...")
        homophily = DATASET_HOMOPHILY.get(dataset_name.lower(), 0.5)
        validation_report = full_theoretical_validation(
            model=last_model, data=last_data, history=last_history,
            test_results_multi_seed=all_results,
            homophily_ratio=homophily, imbalance_ratio=args.imbalance_ratio,
            hidden_dim=args.hidden, num_heads=args.heads,
        )
        _print_theory_report(validation_report)

    return {
        "model": model_name,
        "dataset": dataset_name,
        "summary": summary,
        "all_results": all_results,
        "theory": validation_report,
    }


def _print_theory_report(report: dict):
    print("\n  --- Theoretical Validation ---")
    gen_b = report.get("generalisation_bound", "N/A")
    print(f"  Generalisation bound:      {gen_b:.4f}" if isinstance(gen_b, float) else f"  Generalisation bound: {gen_b}")

    orth = report.get("orthogonality", {})
    print(f"  Orthogonality cross-cov:   {orth.get('cross_cov_norm', 'N/A'):.4f}  "
          f"[{'OK' if orth.get('orthogonality_satisfied') else 'FAIL'}]")

    conv = report.get("convergence", {})
    print(f"  Convergence:               {'YES' if conv.get('converged') else 'NO'} "
          f"(loss reduction={conv.get('loss_reduction', 0):.2%})")

    mem = report.get("memory_complexity", {})
    print(f"  Memory reduction factor:   {mem.get('memory_reduction_factor', 'N/A'):.1f}x "
          f"[target >= 5x: {'OK' if mem.get('reduction_target_met') else 'FAIL'}]")

    mb = report.get("minority_error_bound", {})
    print(f"  Minority error bound:      emp={mb.get('empirical_minority_error', 'N/A'):.4f} "
          f"<= th={mb.get('theoretical_bound', 'N/A'):.4f} "
          f"[{'OK' if mb.get('bound_holds') else 'FAIL'}]")


def compare_models(dataset_name: str, args, device: torch.device):
    model_names = ["cl3an_gcn", "cl3an_gat", "cl3an_sage", "cl3an_gnn"]
    results = {}
    for name in model_names:
        results[name] = run_experiment(name, dataset_name, args, device)

    print(f"\n{'='*60}")
    print(f"COMPARISON on {dataset_name.upper()} (IR={args.imbalance_ratio})")
    print(f"{'='*60}")
    header = f"{'Model':<20} {'bAcc':>12} {'F1':>12} {'AUC':>12}"
    print(header)
    print("-" * 60)
    for name, res in results.items():
        s = res["summary"]
        print(f"{name:<20} "
              f"{s['bacc']['mean']:.4f}±{s['bacc']['std']:.4f}  "
              f"{s['f1']['mean']:.4f}±{s['f1']['std']:.4f}  "
              f"{s['auc']['mean']:.4f}±{s['auc']['std']:.4f}")

    # Statistical test: CL3AN-GNN vs best individual
    gnn_results = results["cl3an_gnn"]["all_results"]
    for baseline_name in ["cl3an_gcn", "cl3an_gat", "cl3an_sage"]:
        b_results = results[baseline_name]["all_results"]
        if len(gnn_results) == len(b_results):
            stat = run_statistical_tests(gnn_results, b_results, metric="bacc")
            sig = "p<0.01" if stat["significant_p01"] else ("p<0.05" if stat["significant_p05"] else "n.s.")
            print(f"\n  CL3AN-GNN vs {baseline_name}: p={stat['p_value']:.4f} "
                  f"d={stat['cohens_d']:.2f} [{sig}]")

    return results


def main():
    parser = argparse.ArgumentParser(description="CL3AN-GNN: Curriculum Learning for Imbalanced Node Classification")

    parser.add_argument("--model", type=str, default="cl3an_gnn",
                        choices=list(MODEL_REGISTRY.keys()) + ["all"],
                        help="Model variant or 'all' to compare all variants")
    parser.add_argument("--dataset", type=str, default="cora",
                        choices=list(DATASET_HOMOPHILY.keys()),
                        help="Dataset name")
    parser.add_argument("--imbalance_ratio", type=float, default=50.0,
                        help="Class imbalance ratio (majority/minority)")
    parser.add_argument("--hidden", type=int, default=64, help="Hidden dimension")
    parser.add_argument("--heads", type=int, default=8, help="Attention heads")
    parser.add_argument("--num_layers", type=int, default=2, help="GNN layers")
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="Weight for structural vs feature difficulty")
    parser.add_argument("--rank", type=int, default=None,
                        help="Low-rank attention rank (default: sqrt(hidden))")
    parser.add_argument("--num_seeds", type=int, default=5)
    parser.add_argument("--validate_theory", action="store_true",
                        help="Run theoretical validation checks")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--gpu", type=int, default=0)

    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if args.model == "all":
        compare_models(args.dataset, args, device)
    else:
        run_experiment(args.model, args.dataset, args, device)


if __name__ == "__main__":
    main()