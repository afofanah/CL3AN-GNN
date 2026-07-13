```markdown
# CL3AN-GNN: Curriculum Learning with Class-Aware Normalization for Imbalanced Node Classification

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12+-ee4c2c.svg)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyG-2.0+-orange.svg)](https://pytorch-geometric.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

**CL3AN-GNN** is a curriculum learning framework for imbalanced node classification on graphs. It addresses the fundamental challenge that majority nodes dominate message passing, causing minority class signals to be statistically diluted. CL3AN-GNN integrates five synergistic modules — hierarchical difficulty scheduling, prototypical contrastive learning, boundary-aware margin loss, feature disentanglement, and meta-weight networks — into a three-stage progressive training strategy.

### Key Features

- **Three-Stage Curriculum**: Progressive training from easy → medium → hard samples, controlled by a `StageController` with automatic stage transitions based on validation balanced accuracy
- **Five Integrated Modules**:
  - *Module 1*: Hierarchical Difficulty Scheduler — smooth curriculum weights per node per epoch
  - *Module 2*: Prototypical Contrastive Module — minority-aware prototype-based contrastive learning
  - *Module 3*: Boundary-Aware Margin Loss — enforces decision boundary separation for minority classes
  - *Module 4*: Feature Disentanglement — orthogonality + JS divergence between structural and semantic embeddings
  - *Module 5*: MetaWeightNet — per-sample meta-learned loss weights based on class frequency
- **Four Model Variants**: GCN, GAT, GraphSAGE, and full CL3AN-GNN backbones
- **Theoretical Validation**: Built-in generalisation bound, orthogonality, convergence, memory complexity, and minority error bound checks
- **Statistical Testing**: Wilcoxon signed-rank tests with Cohen's d for model comparison across seeds

---

## Architecture

```
Input Graph (Node Features + Edge Index)
              │
              ▼
┌─────────────────────────────────────────────────────┐
│              Stage 0: Easy Samples                  │
│         (bottom 33rd percentile by difficulty)      │
│                                                     │
│   Module 5: MetaWeightNet per-node weights          │
│   Module 3: HierarchicalDifficultyScheduler         │
│   Loss C: weighted cross-entropy                    │
│   Loss R: L2 regularisation                         │
└──────────────────────┬──────────────────────────────┘
                       │ StageController (patience=15)
┌──────────────────────┼──────────────────────────────┐
│              Stage 1: Medium Samples                │
│         (33rd–66th percentile by difficulty)        │
│                                                     │
│   + Module 3: BoundaryAwareMarginLoss               │
│   + Module 2: PrototypicalContrastiveModule         │
│   Loss D: orthogonality + disentanglement + JS      │
│   Loss R: orthogonality regularisation              │
└──────────────────────┬──────────────────────────────┘
                       │ StageController (patience=15)
┌──────────────────────┼──────────────────────────────┐
│              Stage 2: All Samples                   │
│         (full training set)                         │
│                                                     │
│   All modules active                                │
│   Loss R: minority difficulty maximisation          │
│   Combined: lc×Lc + ld×Ld + lr×Lr                  │
│           + 0.1×Lproto + 0.05×Lboundary            │
└──────────────────────┬──────────────────────────────┘
                       │
              Node Classification Output
```

### Stage Loss Weights

| Stage | lc (curriculum) | ld (disentangle) | lr (regularise) |
|-------|-----------------|-------------------|-----------------|
| 0     | 1.0             | 0.0               | 0.1             |
| 1     | 0.7             | 0.3               | 0.2             |
| 2     | 0.5             | 0.5               | 0.1             |

---

## Installation

### Requirements

- Python 3.8+
- PyTorch 1.12+
- PyTorch Geometric
- scikit-learn
- numpy
- CUDA (optional, recommended)

### Setup

```bash
# Clone the repository
git clone https://github.com/afofanah/CL3AN-GNN.git
cd CL3AN-GNN

# Create conda environment
conda create -n cl3an python=3.8
conda activate cl3an

# Install PyTorch (adjust cuda version as needed)
pip install torch==1.12.1+cu113 --extra-index-url https://download.pytorch.org/whl/cu113

# Install PyTorch Geometric
pip install torch-geometric

# Install remaining dependencies
pip install numpy scikit-learn matplotlib scipy
```

---

## Datasets

CL3AN-GNN supports the following benchmark datasets, automatically downloaded on first run:

| Dataset   | Type                  | Homophily | Source          |
|-----------|-----------------------|-----------|-----------------|
| Cora      | Citation network      | 0.18      | Auto-downloaded |
| CiteSeer  | Citation network      | 0.23      | Auto-downloaded |
| PubMed    | Citation network      | 0.21      | Auto-downloaded |
| Photo     | Co-purchase graph     | 0.42      | Auto-downloaded |
| Computers | Co-purchase graph     | 0.38      | Auto-downloaded |
| CS        | Co-authorship network | 0.35      | Auto-downloaded |
| Chameleon | Wikipedia (heteroph.) | 0.83      | Auto-downloaded |

Imbalance is applied synthetically via `create_imbalanced_split()` with a configurable `imbalance_ratio` (default: 50:1).

---

## Usage

### Quick Start

```bash
# Train CL3AN-GNN on Cora with default settings (IR=50, 5 seeds)
python main.py

# Train on a specific dataset
python main.py --dataset citeseer

# Train with a specific model variant
python main.py --model cl3an_gat --dataset photo

# Compare all four variants on one dataset
python main.py --model all --dataset computers

# Run with theoretical validation
python main.py --dataset cora --validate_theory --verbose
```

### Full CLI Options

```bash
python main.py \
  --model cl3an_gnn \          # cl3an_gcn | cl3an_gat | cl3an_sage | cl3an_gnn | all
  --dataset cora \             # cora | citeseer | pubmed | photo | computers | cs | chameleon
  --imbalance_ratio 50.0 \     # Majority/minority class ratio
  --hidden 64 \                # Hidden dimension
  --heads 8 \                  # Attention heads (GAT / CL3AN-GNN)
  --num_layers 2 \             # GNN layers (GCN / SAGE / CL3AN-GNN)
  --dropout 0.5 \              # Dropout rate
  --lr 0.01 \                  # Learning rate
  --weight_decay 5e-4 \        # Weight decay
  --epochs 200 \               # Max training epochs
  --patience 30 \              # Early stopping patience
  --alpha 0.5 \                # Structural vs feature difficulty weight
  --rank None \                # Low-rank attention rank (default: sqrt(hidden))
  --num_seeds 5 \              # Number of independent runs
  --validate_theory \          # Run theoretical validation
  --verbose \                  # Print per-epoch logs
  --gpu 0                      # GPU index
```

---

## Model Variants

| Variant      | Class        | Backbone       | Description |
|--------------|--------------|----------------|-------------|
| `cl3an_gcn`  | `CL3AN_GCN`  | GCNConv × L    | GCN backbone with all 5 modules |
| `cl3an_gat`  | `CL3AN_GAT`  | GATConv × H    | GAT backbone with multi-head attention |
| `cl3an_sage` | `CL3AN_SAGE` | SAGEConv × L   | GraphSAGE backbone |
| `cl3an_gnn`  | `CL3AN_GNN`  | Full dual-path | Structural + semantic dual encoder with low-rank attention |

`CL3AN_GNN` is the full model: it adds feature disentanglement (structural vs semantic dual encoding), JS divergence loss, and orthogonality regularisation on top of the shared backbone modules.

---

## Training Pipeline

1. **Difficulty Scoring** — computes per-node difficulty from structural (degree, clustering) and feature (class separability) signals, weighted by `alpha`
2. **Class Weight Computation** — inverse-frequency class weights for minority upweighting
3. **Stage 0** — trains on easy nodes only (bottom tertile by difficulty); L2 regularisation
4. **Stage 1** — transitions automatically when Val bAcc plateaus; adds medium nodes, boundary loss, prototypical contrastive loss, disentanglement
5. **Stage 2** — full training set; all modules active; minority difficulty maximisation regularisation
6. **Early Stopping** — patience-based on Val balanced accuracy within Stage 2
7. **Best Model Restore** — restores best Val bAcc checkpoint before final test evaluation

---

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **bAcc** | Balanced accuracy — mean per-class recall |
| **F1**   | Macro-averaged F1 score |
| **AUC**  | Macro-averaged one-vs-rest AUC |

Results reported as **mean ± std** across `num_seeds` independent runs.

Statistical comparison (CL3AN-GNN vs each baseline):
- Wilcoxon signed-rank test
- Cohen's d effect size
- Significance thresholds: p<0.01, p<0.05

---

## Theoretical Validation

When `--validate_theory` is set, CL3AN-GNN automatically checks:

| Check | Description |
|-------|-------------|
| **Generalisation Bound** | Rademacher complexity-based bound |
| **Orthogonality** | Cross-covariance norm between structural and semantic embeddings |
| **Convergence** | Loss reduction over training history |
| **Memory Complexity** | Memory reduction factor vs dense attention (target ≥ 5×) |
| **Minority Error Bound** | Empirical minority error vs theoretical upper bound |

---

## Output Structure

```
CL3AN-GNN/
├── models/
│   └── model.py              # CL3AN_GCN, CL3AN_GAT, CL3AN_SAGE, CL3AN_GNN,
│                             # HierarchicalDifficultyScheduler, MetaWeightNet,
│                             # PrototypicalContrastiveModule, BoundaryAwareMarginLoss
├── datasets.py               # Dataset loading + imbalanced split generation
├── train.py                  # compute_stage_loss, StageController, train, evaluate_model
├── main.py                   # Entry point + CLI + model comparison
├── utils.py                  # Difficulty scoring, metrics, seed setting
└── theoretical.py            # full_theoretical_validation, run_statistical_tests
```

---

## Citation

If you use this code in your research, please cite:

```bibtex
@article{fofanah2025cl3an,
  title={CL3AN-GNN: Curriculum Learning with Class-Aware Normalization 
         for Imbalanced Node Classification on Graphs},
  author={Fofanah, Abdul Joseph and others},
  year={2025}
}
```

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## Contact

For questions or collaborations, please open an issue on GitHub at
[https://github.com/afofanah/CL3AN-GNN](https://github.com/afofanah/CL3AN-GNN).
```
