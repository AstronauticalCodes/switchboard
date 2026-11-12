import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from switchboard.config import Settings
from switchboard.embeddings import EmbeddingEncoder, resolve_torch_device
from switchboard.router import STRUCTURAL_FEATURE_DIM, RouterNet, extract_structural_features


@dataclass
class TrainingMetrics:
    samples_total: int
    train_size: int
    val_size: int
    test_size: int
    best_epoch: int
    val_loss: float
    test_accuracy: float
    test_f1: float
    test_precision: float
    test_recall: float
    test_roc_auc: float
    embedding_backend: str
    weights_path: str


def load_routing_dataset(path: Path) -> tuple[list[str], np.ndarray]:
    prompts: list[str] = []
    labels: list[int] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            prompts.append(str(record["prompt"]))
            labels.append(int(record["needs_frontier"]))
    return prompts, np.asarray(labels, dtype=np.float32)


def train_router(
    settings: Settings,
    epochs: int = 40,
    batch_size: int = 32,
    lr: float = 2e-3,
    seed: int = 42,
    backend_override: Literal["sentence_transformers", "hash"] | None = None,
) -> TrainingMetrics:
    torch.manual_seed(seed)
    np.random.seed(seed)

    prompts, labels = load_routing_dataset(settings.train_data_path)
    backend = backend_override or settings.embedding_backend
    encoder = EmbeddingEncoder(
        backend=backend,
        model_name=settings.embedding_model,
        dim=settings.embedding_dim,
    )
    embeddings = encoder.encode_batch(prompts)
    structural = np.stack([extract_structural_features(p) for p in prompts], axis=0)
    features = np.concatenate([embeddings, structural], axis=1).astype(np.float32)

    x_train, x_temp, y_train, y_temp = train_test_split(
        features,
        labels,
        test_size=0.30,
        random_state=seed,
        stratify=labels,
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp,
        y_temp,
        test_size=0.50,
        random_state=seed,
        stratify=y_temp,
    )

    device = resolve_torch_device()
    input_dim = encoder.dim + STRUCTURAL_FEATURE_DIM
    model = RouterNet(input_dim=input_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    criterion = nn.BCEWithLogitsLoss()

    train_ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    x_val_t = torch.from_numpy(x_val).to(device)
    y_val_t = torch.from_numpy(y_val).to(device)
    x_test_t = torch.from_numpy(x_test).to(device)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, epochs + 1):
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(x_val_t)
            val_loss = float(criterion(val_logits, y_val_t).item())
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        test_probs = torch.sigmoid(model(x_test_t)).cpu().numpy()
    test_preds = (test_probs >= 0.5).astype(np.int32)
    y_test_int = y_test.astype(np.int32)

    settings.router_weights_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "input_dim": input_dim,
            "embedding_dim": encoder.dim,
        },
        settings.router_weights_path,
    )

    metrics = TrainingMetrics(
        samples_total=len(prompts),
        train_size=len(x_train),
        val_size=len(x_val),
        test_size=len(x_test),
        best_epoch=best_epoch,
        val_loss=round(best_val_loss, 4),
        test_accuracy=round(float(accuracy_score(y_test_int, test_preds)), 4),
        test_f1=round(float(f1_score(y_test_int, test_preds, zero_division=0)), 4),
        test_precision=round(float(precision_score(y_test_int, test_preds, zero_division=0)), 4),
        test_recall=round(float(recall_score(y_test_int, test_preds, zero_division=0)), 4),
        test_roc_auc=round(float(roc_auc_score(y_test_int, test_probs)), 4),
        embedding_backend=backend,
        weights_path=str(settings.router_weights_path),
    )

    metrics_path = settings.router_weights_path.parent / "router_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(asdict(metrics), handle, indent=2)

    return metrics
