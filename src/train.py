"""Train one guitar-shape classifier and write curves, a confusion matrix, and metrics.

Architectures:
  mobilenet_v3_small  ImageNet weights, head first, then a fine-tune
  scratch_cnn         five-stride convolutional network, trained from scratch
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

FAMILIES = ["stratocaster", "telecaster", "les_paul", "sg", "offset"]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Letterbox:
    def __init__(self, size: int = 224, fill=(0, 0, 0)):
        self.size = size
        self.fill = fill

    def __call__(self, image: Image.Image) -> Image.Image:
        image = image.convert("RGB")
        width, height = image.size
        scale = self.size / max(width, height)
        resized = image.resize((max(1, int(width * scale)), max(1, int(height * scale))), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (self.size, self.size), self.fill)
        canvas.paste(resized, ((self.size - resized.width) // 2, (self.size - resized.height) // 2))
        return canvas


class GuitarFolder(Dataset):
    def __init__(self, root: Path, transform):
        self.transform = transform
        self.samples = []
        for label, name in enumerate(FAMILIES):
            folder = root / name
            if not folder.exists():
                continue
            for path in sorted(folder.iterdir()):
                if path.suffix.lower() in IMAGE_SUFFIXES:
                    self.samples.append((path, label))
        if not self.samples:
            raise FileNotFoundError(f"No images under {root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
            tensor = self.transform(image)
        return tensor, label, str(path)


def build_transforms():
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.75, 1.0), ratio=(0.75, 1.33)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            Letterbox(224),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


class ScratchCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()

        def block(in_channels: int, out_channels: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )

        self.features = nn.Sequential(
            block(3, 32),
            block(32, 64),
            block(64, 128),
            block(128, 256),
            block(256, 256),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(inputs))


def build_model(arch: str, num_classes: int) -> nn.Module:
    if arch == "scratch_cnn":
        return ScratchCNN(num_classes)
    if arch == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model
    if arch == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    raise ValueError(arch)


def set_backbone_trainable(model: nn.Module, arch: str, trainable: bool) -> None:
    if arch == "mobilenet_v3_small":
        for parameter in model.features.parameters():
            parameter.requires_grad = trainable
    elif arch == "resnet18":
        for name, parameter in model.named_parameters():
            if not name.startswith("fc."):
                parameter.requires_grad = trainable
    else:
        for parameter in model.parameters():
            parameter.requires_grad = True


def run_epoch(model, loader, criterion, optimizer, device) -> dict:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    total = 0
    for images, labels, _paths in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return {"loss": total_loss / max(total, 1), "accuracy": correct / max(total, 1)}


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    labels_all = []
    preds_all = []
    conf_all = []
    paths_all = []
    for images, labels, paths in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probabilities = torch.softmax(logits, dim=1)
        confidence, predicted = probabilities.max(dim=1)
        labels_all.extend(labels.tolist())
        preds_all.extend(predicted.cpu().tolist())
        conf_all.extend(confidence.cpu().tolist())
        paths_all.extend(paths)
    return labels_all, preds_all, conf_all, paths_all


def confusion(labels, preds, num_classes: int) -> list[list[int]]:
    matrix = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for label, pred in zip(labels, preds):
        matrix[label][pred] += 1
    return matrix


def per_class_f1(matrix: list[list[int]]) -> dict:
    scores = {}
    f1_values = []
    for index, name in enumerate(FAMILIES):
        tp = matrix[index][index]
        fp = sum(matrix[row][index] for row in range(len(FAMILIES))) - tp
        fn = sum(matrix[index]) - tp
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        scores[name] = {"precision": precision, "recall": recall, "f1": f1, "support": sum(matrix[index])}
        f1_values.append(f1)
    scores["macro_f1"] = sum(f1_values) / len(f1_values)
    return scores


def threshold_stats(labels, preds, confidences, threshold: float = 0.8) -> dict:
    total = len(labels)
    accepted = [confidence >= threshold for confidence in confidences]
    correct_accepted = sum(label == pred and keep for label, pred, keep in zip(labels, preds, accepted))
    n_accepted = sum(accepted)
    return {
        "threshold": threshold,
        "rejection_rate": 1.0 - (n_accepted / total if total else 0.0),
        "accuracy_if_reject_counts_as_wrong": correct_accepted / total if total else 0.0,
        "accuracy_on_accepted": correct_accepted / n_accepted if n_accepted else 0.0,
        "accepted": n_accepted,
        "total": total,
    }


def draw_curves(history: list[dict], dest: Path) -> None:
    width, height = 880, 320
    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    panels = [
        (20, 20, 420, 290, "loss", "loss", (180, 40, 40), (40, 90, 180)),
        (460, 20, 860, 290, "accuracy", "accuracy", (180, 40, 40), (40, 90, 180)),
    ]
    for left, top, right, bottom, key, title, train_color, val_color in panels:
        draw.rectangle((left, top, right, bottom), outline=(40, 40, 40))
        draw.text((left + 8, top + 4), title, fill=(0, 0, 0))
        values = [row[f"train_{key}"] for row in history] + [row[f"val_{key}"] for row in history]
        lo, hi = min(values), max(values)
        if hi - lo < 1e-6:
            hi = lo + 1.0
        plot_left, plot_top, plot_right, plot_bottom = left + 16, top + 28, right - 12, bottom - 16

        def xy(index: int, value: float) -> tuple[int, int]:
            x = plot_left + (plot_right - plot_left) * (index / max(len(history) - 1, 1))
            y = plot_bottom - (plot_bottom - plot_top) * ((value - lo) / (hi - lo))
            return int(x), int(y)

        for prefix, color in (("train", train_color), ("val", val_color)):
            points = [xy(i, row[f"{prefix}_{key}"]) for i, row in enumerate(history)]
            if len(points) >= 2:
                draw.line(points, fill=color, width=2)
        draw.text((left + 8, bottom - 16), "red = train, blue = val", fill=(80, 80, 80))
    image.save(dest)


def draw_confusion(matrix: list[list[int]], dest: Path) -> None:
    cell = 72
    left_margin, top_margin = 110, 36
    size = left_margin + cell * len(FAMILIES) + 16
    height = top_margin + cell * len(FAMILIES) + 28
    image = Image.new("RGB", (size, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    peak = max(max(row) for row in matrix) or 1
    short = {"stratocaster": "Strat", "telecaster": "Tele", "les_paul": "LP", "sg": "SG", "offset": "Offset"}
    for col, name in enumerate(FAMILIES):
        draw.text((left_margin + col * cell + 8, 8), short[name], fill=(0, 0, 0))
    for row, name in enumerate(FAMILIES):
        draw.text((8, top_margin + row * cell + 24), short[name], fill=(0, 0, 0))
        for col in range(len(FAMILIES)):
            value = matrix[row][col]
            shade = int(255 - 200 * (value / peak))
            color = (shade, shade, 255) if row == col else (255, shade, shade)
            x = left_margin + col * cell
            y = top_margin + row * cell
            draw.rectangle((x, y, x + cell - 4, y + cell - 4), fill=color, outline=(80, 80, 80))
            draw.text((x + 8, y + 24), str(value), fill=(0, 0, 0))
    image.save(dest)


def train_one(model, train_loader, val_loader, device, epochs, lr, patience, stage_name, history, best_state, best_acc):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    stale = 0
    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = run_epoch(model, val_loader, criterion, None, device)
        scheduler.step()
        row = {
            "stage": stage_name,
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
        }
        history.append(row)
        print(
            f"{stage_name} {epoch:02d}  train {train_metrics['accuracy']:.3f}/{train_metrics['loss']:.3f}  "
            f"val {val_metrics['accuracy']:.3f}/{val_metrics['loss']:.3f}",
            flush=True,
        )
        if val_metrics["accuracy"] > best_acc + 1e-4:
            best_acc = val_metrics["accuracy"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                print(f"early stop at {stage_name} epoch {epoch}", flush=True)
                break
    return best_state, best_acc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--arch", choices=["mobilenet_v3_small", "scratch_cnn", "resnet18"], required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        total_mem = torch.cuda.get_device_properties(0).total_memory
    else:
        gpu_name = "cpu"
        total_mem = 0
    batch_size = args.batch_size or (64 if total_mem >= 10 * (1024**3) else 32)
    train_tf, eval_tf = build_transforms()
    train_set = GuitarFolder(args.data / "train", train_tf)
    val_set = GuitarFolder(args.data / "val", eval_tf)
    test_set = GuitarFolder(args.data / "test", eval_tf)
    loader_kwargs = {"num_workers": args.num_workers, "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, **loader_kwargs)

    model = build_model(args.arch, len(FAMILIES)).to(device)
    history = []
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    best_acc = -1.0

    if args.arch == "scratch_cnn":
        set_backbone_trainable(model, args.arch, True)
        best_state, best_acc = train_one(
            model, train_loader, val_loader, device, epochs=30, lr=1e-3, patience=5,
            stage_name="scratch", history=history, best_state=best_state, best_acc=best_acc,
        )
    else:
        set_backbone_trainable(model, args.arch, False)
        best_state, best_acc = train_one(
            model, train_loader, val_loader, device, epochs=8, lr=1e-3, patience=5,
            stage_name="head", history=history, best_state=best_state, best_acc=best_acc,
        )
        model.load_state_dict(best_state)
        set_backbone_trainable(model, args.arch, True)
        best_state, best_acc = train_one(
            model, train_loader, val_loader, device, epochs=22, lr=1e-4, patience=5,
            stage_name="finetune", history=history, best_state=best_state, best_acc=best_acc,
        )

    model.load_state_dict(best_state)
    labels, preds, confidences, paths = predict(model, test_loader, device)
    matrix = confusion(labels, preds, len(FAMILIES))
    scores = per_class_f1(matrix)
    accuracy = sum(label == pred for label, pred in zip(labels, preds)) / max(len(labels), 1)
    mistakes = []
    for label, pred, confidence, path in zip(labels, preds, confidences, paths):
        if label != pred:
            mistakes.append(
                {
                    "path": path,
                    "true": FAMILIES[label],
                    "pred": FAMILIES[pred],
                    "confidence": confidence,
                }
            )
    mistakes.sort(key=lambda row: row["confidence"], reverse=True)

    args.outdir.mkdir(parents=True, exist_ok=True)
    draw_curves(history, args.outdir / "curves.png")
    draw_confusion(matrix, args.outdir / "confusion_matrix.png")
    torch.save(
        {"arch": args.arch, "classes": FAMILIES, "state_dict": best_state, "val_accuracy": best_acc},
        args.outdir / "best.pt",
    )
    (args.outdir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    metrics = {
        "arch": args.arch,
        "device": gpu_name,
        "batch_size": batch_size,
        "seed": args.seed,
        "best_val_accuracy": best_acc,
        "test_accuracy": accuracy,
        "test_macro_f1": scores["macro_f1"],
        "per_class": {name: scores[name] for name in FAMILIES},
        "confusion_matrix": matrix,
        "class_order": FAMILIES,
        "threshold_0_8": threshold_stats(labels, preds, confidences, 0.8),
        "n_train": len(train_set),
        "n_val": len(val_set),
        "n_test": len(test_set),
        "high_confidence_mistakes": mistakes[:12],
    }
    (args.outdir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({"arch": args.arch, "test_accuracy": accuracy, "macro_f1": scores["macro_f1"], "device": gpu_name}, indent=2))


if __name__ == "__main__":
    main()
