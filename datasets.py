import torch
import numpy as np
from torch_geometric.datasets import Planetoid, Amazon, Coauthor, WikipediaNetwork
from torch_geometric.transforms import NormalizeFeatures
from torch_geometric.data import Data
from sklearn.preprocessing import LabelEncoder


DATASET_CONFIGS = {
    "cora":      {"name": "Cora",      "root": "/tmp/datasets/cora",      "cls": "planetoid"},
    "citeseer":  {"name": "Citeseer",  "root": "/tmp/datasets/citeseer",  "cls": "planetoid"},
    "pubmed":    {"name": "PubMed",    "root": "/tmp/datasets/pubmed",    "cls": "planetoid"},
    "photo":     {"name": "Photo",     "root": "/tmp/datasets/photo",     "cls": "amazon"},
    "computers": {"name": "Computers", "root": "/tmp/datasets/computers", "cls": "amazon"},
    "cs":        {"name": "CS",        "root": "/tmp/datasets/cs",        "cls": "coauthor"},
    "chameleon": {"name": "chameleon", "root": "/tmp/datasets/chameleon", "cls": "wikipedia"},
}


def load_dataset(name: str) -> Data:
    cfg = DATASET_CONFIGS[name.lower()]
    transform = NormalizeFeatures()
    if cfg["cls"] == "planetoid":
        dataset = Planetoid(root=cfg["root"], name=cfg["name"], transform=transform)
    elif cfg["cls"] == "amazon":
        dataset = Amazon(root=cfg["root"], name=cfg["name"], transform=transform)
    elif cfg["cls"] == "coauthor":
        dataset = Coauthor(root=cfg["root"], name=cfg["name"], transform=transform)
    elif cfg["cls"] == "wikipedia":
        dataset = WikipediaNetwork(root=cfg["root"], name=cfg["name"], transform=transform)
    return dataset[0]


def create_imbalanced_split(data: Data, imbalance_ratio: float = 50.0,
                             num_minority: int = 3, seed: int = 42,
                             train_ratio: float = 0.7, val_ratio: float = 0.1):
    torch.manual_seed(seed)
    np.random.seed(seed)

    num_nodes = data.num_nodes
    num_classes = int(data.y.max().item()) + 1
    y = data.y.numpy()

    classes = list(range(num_classes))
    np.random.shuffle(classes)
    minority_classes = set(classes[:num_minority])
    majority_classes = set(classes[num_minority:])

    class_indices = {c: np.where(y == c)[0].tolist() for c in range(num_classes)}

    majority_sizes = {c: len(class_indices[c]) for c in majority_classes}
    avg_majority = int(np.mean(list(majority_sizes.values())))
    minority_size = max(1, int(avg_majority / imbalance_ratio))

    selected = {}
    for c in majority_classes:
        idx = class_indices[c]
        np.random.shuffle(idx)
        selected[c] = idx
    for c in minority_classes:
        idx = class_indices[c]
        np.random.shuffle(idx)
        selected[c] = idx[:minority_size]

    all_selected = []
    for c in range(num_classes):
        all_selected.extend(selected[c])
    all_selected = np.array(all_selected)
    np.random.shuffle(all_selected)

    n = len(all_selected)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_idx = torch.tensor(all_selected[:n_train], dtype=torch.long)
    val_idx = torch.tensor(all_selected[n_train:n_train + n_val], dtype=torch.long)
    test_idx = torch.tensor(all_selected[n_train + n_val:], dtype=torch.long)

    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True

    data.train_mask = train_mask
    data.val_mask = val_mask
    data.test_mask = test_mask
    data.minority_classes = torch.tensor(sorted(minority_classes), dtype=torch.long)
    return data


def compute_class_weights(data: Data) -> torch.Tensor:
    y_train = data.y[data.train_mask]
    num_classes = int(data.y.max().item()) + 1
    counts = torch.bincount(y_train, minlength=num_classes).float()
    counts = counts.clamp(min=1)
    weights = counts.sum() / (num_classes * counts)
    return weights