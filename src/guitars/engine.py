from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from . import models
from .config import CLASSES, SEED
from .data import CROP_SCALE, build_transform, describe_augmentation, split_images
from .metrics import confusion_matrix, macro_f1, per_class


@dataclass
class Phase:
    name: str
    epochs: int
    patience: int
    lr: float
    frozen: bool = False


@dataclass
class RunConfig:
    model: str
    augment: bool = False
    crop_scale: tuple[float, float] = CROP_SCALE
    batch_size: int | None = None
    phases: list[Phase] = field(default_factory=list)
    score_test: bool = True


def cnn_config(augment: bool = False, epochs: int = 12, patience: int = 3, lr: float = 1e-3, **kwargs) -> RunConfig:
    return RunConfig("base_cnn", augment, phases=[Phase("train", epochs, patience, lr)], **kwargs)


def finetune_config(model: str, augment: bool = False, head_lr: float = 1e-3, tune_lr: float = 1e-4, **kwargs) -> RunConfig:
    phases = [Phase("head", 4, 2, head_lr, frozen=True), Phase("tune", 10, 3, tune_lr)]
    return RunConfig(model, augment, phases=phases, **kwargs)


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def class_weights(targets: list[int]) -> torch.Tensor:
    counts = torch.bincount(torch.tensor(targets), minlength=len(CLASSES)).float()
    return counts.sum() / (len(CLASSES) * counts)


def loaders(config: RunConfig, batch_size: int) -> tuple[DataLoader, DataLoader, DataLoader]:
    size = models.input_size(config.model)
    mean, std = models.normalization(config.model)
    train_tf = build_transform(size, mean, std, train=True, augment=config.augment, crop_scale=config.crop_scale)
    eval_tf = build_transform(size, mean, std)
    return (
        DataLoader(split_images("train", train_tf), batch_size=batch_size, shuffle=True),
        DataLoader(split_images("val", eval_tf), batch_size=batch_size),
        DataLoader(split_images("test", eval_tf), batch_size=batch_size),
    )


def run_epoch(model, loader, criterion, device, optimizer=None, frozen_head=None) -> tuple[float, float, np.ndarray]:
    training = optimizer is not None
    model.train(training)
    if frozen_head is not None:
        model.eval()
        frozen_head.train()
    total_loss, targets_seen, predictions_seen = 0.0, [], []
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, targets)
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * targets.size(0)
        targets_seen += targets.tolist()
        predictions_seen += logits.argmax(dim=1).tolist()
    matrix = confusion_matrix(targets_seen, predictions_seen)
    return total_loss / len(targets_seen), float(np.trace(matrix) / matrix.sum()), matrix


@torch.inference_mode()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    targets, probabilities = [], []
    for images, labels in loader:
        probabilities.append(torch.softmax(model(images.to(device)), dim=1).cpu())
        targets.append(labels)
    return torch.cat(targets).numpy(), torch.cat(probabilities).numpy()


def snapshot(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def fit(config: RunConfig, out: Path, device: torch.device) -> dict:
    batch_size = config.batch_size or models.BATCH_SIZE[config.model]
    seed_everything()
    train_loader, val_loader, test_loader = loaders(config, batch_size)
    weights = class_weights(train_loader.dataset.targets).to(device)
    model = models.create(config.model).to(device)
    head = models.head_of(model)
    criterion = nn.CrossEntropyLoss(weight=weights)
    history = []
    best = {"val_macro_f1": -1.0, "epoch": 0, "phase": None, "state": None}

    for phase in config.phases:
        for parameter in model.parameters():
            parameter.requires_grad = True
        if phase.frozen:
            for parameter in model.parameters():
                parameter.requires_grad = False
            for parameter in head.parameters():
                parameter.requires_grad = True
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if config.model == "base_cnn":
            optimizer = torch.optim.Adam(trainable, lr=phase.lr)
        else:
            optimizer = torch.optim.AdamW(trainable, lr=phase.lr, weight_decay=1e-4)
        frozen_head = head if phase.frozen else None
        stale = 0
        for epoch in range(1, phase.epochs + 1):
            if device.type == "cuda":
                torch.cuda.empty_cache()
            train_loss, train_acc, _ = run_epoch(model, train_loader, criterion, device, optimizer, frozen_head)
            val_loss, val_acc, matrix = run_epoch(model, val_loader, criterion, device, frozen_head=frozen_head)
            val_f1 = macro_f1(matrix)
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "val_macro_f1": val_f1,
                    "phase": phase.name,
                }
            )
            print(f"{phase.name} {epoch} train_acc {train_acc:.3f} val_acc {val_acc:.3f} val_macro_f1 {val_f1:.3f}", flush=True)
            if val_f1 > best["val_macro_f1"]:
                best = {"val_macro_f1": val_f1, "epoch": epoch, "phase": phase.name, "state": snapshot(model)}
                stale = 0
            else:
                stale += 1
                if stale >= phase.patience:
                    break
        (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    torch.save({key: best[key] for key in ("epoch", "phase", "val_macro_f1")} | {"model": best["state"]}, out / "best.pt")
    model.load_state_dict(best["state"])
    metrics = {
        "model": config.model,
        "image_size": models.input_size(config.model),
        "batch_size": batch_size,
        "device": str(device),
        "seed": SEED,
        "best_epoch": best["epoch"],
        "best_phase": best["phase"],
        "best_val_macro_f1": best["val_macro_f1"],
        "phases": [asdict(phase) for phase in config.phases],
        "class_weights": dict(zip(CLASSES, weights.cpu().tolist())),
        "augmentation": describe_augmentation(config.augment, config.crop_scale),
    }
    if config.score_test:
        metrics |= test_scores(model, test_loader, criterion, device, out)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def test_scores(model, loader, criterion, device, out: Path) -> dict:
    test_loss, test_acc, matrix = run_epoch(model, loader, criterion, device)
    (out / "confusion_test.json").write_text(json.dumps({"labels": list(CLASSES), "matrix": matrix.tolist()}), encoding="utf-8")
    print(f"test_acc {test_acc:.4f} test_macro_f1 {macro_f1(matrix):.4f}", flush=True)
    return {"test_loss": test_loss, "test_acc": test_acc, "test_macro_f1": macro_f1(matrix), "per_class": per_class(matrix)}


def score_saved(out: Path, model_name: str, device: torch.device) -> dict:
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    if "test_acc" in metrics:
        return metrics
    model = models.load(model_name, out / "best.pt", device)
    size = models.input_size(model_name)
    mean, std = models.normalization(model_name)
    loader = DataLoader(split_images("test", build_transform(size, mean, std)), batch_size=metrics["batch_size"])
    weights = class_weights(split_images("train").targets).to(device)
    metrics |= test_scores(model, loader, nn.CrossEntropyLoss(weight=weights), device, out)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def train(config: RunConfig, out: Path, device: torch.device) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    try:
        return fit(config, out, device)
    except torch.OutOfMemoryError:
        if config.batch_size == 1:
            raise
        torch.cuda.empty_cache()
        config.batch_size = max(1, (config.batch_size or models.BATCH_SIZE[config.model]) // 2)
        print(f"out of memory, retrying with batch {config.batch_size}", flush=True)
        return fit(config, out, device)
