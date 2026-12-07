import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.transforms import functional as TF

from guitars.config import CLASS_TITLES, CLASSES, EXPORTS, MODEL_TITLES, MODELS, RESULTS, ROOT, SPLITS
from guitars.data import JITTER, ROTATION, build_transform
from guitars.sources import read_manifest

OUT = ROOT / "report" / "figures"
VIDEO = ROOT / "docs" / "demo_vgg16.mp4"
SHORT = {name: CLASS_TITLES[name] for name in CLASSES} | {"les_paul": "Les Paul", "stratocaster": "Strat", "telecaster": "Tele", "superstrat": "Superstrat"}

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight"})


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(figure, name: str) -> None:
    figure.savefig(OUT / f"{name}.pdf")
    figure.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(figure)
    print(OUT / f"{name}.pdf")


def square(path: Path, size: int = 300, upright: bool = False) -> Image.Image:
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image) if upright else image
        return ImageOps.fit(image.convert("RGB"), (size, size))


def examples() -> None:
    rows = read_manifest()
    rng = random.Random(4)
    figure, axes = plt.subplots(2, 6, figsize=(12, 4.4))
    for column, name in enumerate(CLASSES):
        boxed = [row for row in rows if row["class"] == name and row["origin"] == "box" and row["split"] == "test"]
        folder = [row for row in rows if row["class"] == name and row["origin"] == "folder"]
        for row_index, pool in enumerate((boxed, folder)):
            row = rng.choice(pool)
            axis = axes[row_index, column]
            axis.imshow(square(ROOT / row["path"]))
            axis.set_title(f"{CLASS_TITLES[name]}\nset {row['dataset']}, {row['origin']}", fontsize=8)
            axis.axis("off")
    save(figure, "examples")


def counts() -> None:
    summary = load_json(SPLITS / "summary.json")
    titles = [SHORT[name] for name in CLASSES]
    x = np.arange(len(CLASSES))
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 3))
    for offset, split in zip((-0.27, 0, 0.27), ("train", "val", "test")):
        heights = [summary["per_class"][split][name] for name in CLASSES]
        bars = left.bar(x + offset, heights, 0.27, label=split)
        if split == "train":
            left.bar_label(bars, fontsize=7)
    left.set_xticks(x, titles)
    left.set_ylabel("images")
    left.set_title("Split sizes after deduplication")
    left.legend(frameon=False)
    boxed = [summary["boxed_per_class"][name] for name in CLASSES]
    folder = [summary["folder_per_class"][name] for name in CLASSES]
    right.bar(x, folder, 0.6, label="folder label")
    right.bar(x, boxed, 0.6, bottom=folder, label="one YOLO body box")
    right.set_xticks(x, titles)
    right.set_title("Label source")
    right.legend(frameon=False)
    save(figure, "counts")


def augmentation() -> None:
    random.seed(0)
    torch.manual_seed(0)
    row = next(row for row in read_manifest() if row["split"] == "train" and row["class"] == "stratocaster" and row["origin"] == "box")
    with Image.open(ROOT / row["path"]) as image:
        image = image.convert("RGB")
    base = image.resize((224, 224))
    jitter = TF.adjust_hue(TF.adjust_saturation(TF.adjust_contrast(TF.adjust_brightness(base, 1.2), 1.2), 1.2), JITTER["hue"])
    combined = build_transform(224, (0, 0, 0), (1, 1, 1), train=True, augment=True)(image)
    panels = [
        ("resize 224", base),
        ("flip (used)", TF.hflip(base)),
        ("crop 0.75-1", TF.resized_crop(image, int(image.height * 0.1), int(image.width * 0.05), int(image.height * 0.85), int(image.width * 0.9), [224, 224])),
        ("colour jitter", jitter),
        (f"rotate {ROTATION}", TF.rotate(base, ROTATION)),
        ("all four", TF.to_pil_image(combined.clamp(0, 1))),
    ]
    figure, axes = plt.subplots(1, 6, figsize=(12, 2.4))
    for axis, (title, panel) in zip(axes, panels):
        axis.imshow(panel)
        axis.set_title(title)
        axis.axis("off")
    save(figure, "augmentation")


def curves() -> None:
    figure, axes = plt.subplots(1, 5, figsize=(13, 2.6), sharey=True)
    for axis, name in zip(axes, MODELS):
        history = load_json(RESULTS / name / "history.json")
        steps = np.arange(1, len(history) + 1)
        axis.plot(steps, [row["train_acc"] for row in history], label="train acc")
        axis.plot(steps, [row["val_macro_f1"] for row in history], label="val macro-F1")
        phases = [row.get("phase") for row in history]
        if "tune" in phases:
            axis.axvline(phases.index("tune") + 0.5, color="0.6", linestyle="--", linewidth=1)
        best = int(np.argmax([row["val_macro_f1"] for row in history]))
        axis.scatter([best + 1], [history[best]["val_macro_f1"]], color="black", zorder=3, s=14)
        axis.set_title(MODEL_TITLES[name])
        axis.set_xlabel("epoch")
        axis.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    axes[0].set_ylabel("score")
    axes[0].legend(frameon=False, loc="upper left")
    save(figure, "curves")


def confusions() -> None:
    figure, axes = plt.subplots(1, 5, figsize=(14, 3.1))
    for axis, name in zip(axes, MODELS):
        matrix = np.array(load_json(RESULTS / name / "confusion_test.json")["matrix"])
        axis.imshow(matrix, cmap="Blues", vmin=0, vmax=75)
        ticks = [SHORT[c] for c in CLASSES]
        axis.set_xticks(range(6), ticks, rotation=60, ha="right")
        axis.set_yticks(range(6), ticks if name == MODELS[0] else [""] * 6)
        for i in range(6):
            for j in range(6):
                if matrix[i, j]:
                    axis.text(j, i, matrix[i, j], ha="center", va="center", fontsize=7, color="white" if matrix[i, j] > 40 else "black")
        axis.set_title(MODEL_TITLES[name])
        axis.spines[:].set_visible(False)
    axes[0].set_ylabel("true class")
    save(figure, "confusion")


def coverage_curve(targets, probabilities):
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == targets
    thresholds = np.linspace(0, 0.99, 100)
    coverage = np.array([(confidence >= t).mean() for t in thresholds])
    accepted = np.array([correct[confidence >= t].mean() if (confidence >= t).any() else np.nan for t in thresholds])
    return thresholds, coverage, accepted


def thresholds() -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for axis, dataset, title in zip(axes, ("test", "tomlee"), ("Public test split (450)", "Tom Lee store photos (667)")):
        saved = np.load(RESULTS / "evaluation" / f"{dataset}_probabilities.npz")
        for name in MODELS[1:]:
            t, coverage, accepted = coverage_curve(saved["targets"], saved[name])
            axis.plot(coverage, accepted, label=MODEL_TITLES[name])
            index = int(np.argmin(np.abs(t - 0.9)))
            axis.scatter([coverage[index]], [accepted[index]], s=16, color=axis.lines[-1].get_color(), zorder=3)
        axis.set_xlabel("coverage (share of photos given a label)")
        axis.set_title(title)
        axis.set_xlim(0, 1.02)
    axes[0].set_ylabel("accuracy on labelled photos")
    axes[1].legend(frameon=False, loc="lower left")
    save(figure, "threshold")


def tomlee_examples() -> None:
    saved = np.load(RESULTS / "evaluation" / "tomlee_probabilities.npz")
    probabilities, targets, paths = saved["vgg16"], saved["targets"], saved["paths"]
    rng = np.random.default_rng(7)
    figure, axes = plt.subplots(2, 6, figsize=(12, 5.4))
    for column, target in enumerate(range(6)):
        members = np.flatnonzero(targets == target)
        right = [i for i in members if probabilities[i].argmax() == target]
        wrong = [i for i in members if probabilities[i].argmax() != target]
        for row, pool in enumerate((right, wrong)):
            axis = axes[row, column]
            axis.axis("off")
            if not pool:
                continue
            index = int(rng.choice(pool))
            predicted = int(probabilities[index].argmax())
            confidence = probabilities[index].max()
            shown = CLASS_TITLES[CLASSES[predicted]] if confidence >= 0.9 else "Unknown"
            with Image.open(ROOT / str(paths[index])) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
                image.thumbnail((400, 400))
            axis.imshow(image)
            colour = "black" if predicted == target else "firebrick"
            axis.set_title(f"true {CLASS_TITLES[CLASSES[target]]}\n{shown} ({confidence:.2f})", fontsize=8, color=colour)
    save(figure, "tomlee_examples")


def app_frames() -> None:
    import cv2

    capture = cv2.VideoCapture(str(VIDEO))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    picks = (1.5, 3.5, 4.5, 7.5, 8.5, 10.5)
    figure, axes = plt.subplots(1, len(picks), figsize=(12, 4.6))
    for axis, pick in zip(axes, picks):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(total * pick / 12))
        ok, frame = capture.read()
        if ok:
            axis.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        axis.axis("off")
    figure.subplots_adjust(wspace=0.03)
    save(figure, "app_frames")


def latency() -> None:
    quant = {row["model"]: row["test_acc"] for row in load_json(EXPORTS / "quant_test.json")}
    float_acc = {name: load_json(RESULTS / name / "metrics.json")["test_acc"] for name in MODELS}
    npu = {"base_cnn": 2.92, "resnet18": 7.41, "vgg16": 36.08}
    cpu = {"base_cnn": 1.76, "mobilenet_v3_small": 4.21, "resnet18": 16.12, "vgg16": 119.92, "convnext_tiny": 263.50}
    figure, axis = plt.subplots(figsize=(5.2, 3))
    for name in MODELS:
        axis.scatter(cpu[name], float_acc[name], marker="o", color="tab:blue")
        axis.annotate(MODEL_TITLES[name], (cpu[name], float_acc[name]), textcoords="offset points", xytext=(5, -10), fontsize=7)
        if name in npu:
            axis.scatter(npu[name], quant[name], marker="s", color="tab:orange")
            axis.plot([npu[name], cpu[name]], [quant[name], float_acc[name]], color="0.8", linewidth=0.8, zorder=0)
    axis.scatter([], [], marker="o", color="tab:blue", label="CPU, float32, 4 threads")
    axis.scatter([], [], marker="s", color="tab:orange", label="NPU, int8")
    axis.axvline(33, color="0.5", linestyle="--", linewidth=1)
    axis.text(34, 0.6, "33 ms budget", fontsize=7, color="0.4")
    axis.set_xscale("log")
    axis.set_xlabel("latency on OPPO Reno10 (ms, log scale)")
    axis.set_ylabel("test accuracy")
    axis.legend(frameon=False, loc="center right")
    save(figure, "latency")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for make in (examples, counts, augmentation, curves, confusions, thresholds, tomlee_examples, app_frames, latency):
        make()


if __name__ == "__main__":
    main()
