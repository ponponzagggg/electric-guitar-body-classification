import argparse

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from guitars import models
from guitars.config import CLASS_TITLES, CLASSES, MODELS, RESULTS
from guitars.data import build_transform, split_images


def target_layer(name: str, model: nn.Module) -> nn.Module:
    if name == "resnet18":
        return model.layer4
    if name == "base_cnn":
        return model.features[-2]
    if name == "vgg16":
        return model.features[29]
    return model.features[-1]


class GradCAM:
    def __init__(self, model: nn.Module, layer: nn.Module) -> None:
        self.model = model
        self.activations = None
        self.gradients = None
        layer.register_forward_hook(self.keep_activations)

    def keep_activations(self, _module, _inputs, output) -> None:
        self.activations = output
        output.register_hook(self.keep_gradients)

    def keep_gradients(self, gradient) -> None:
        self.gradients = gradient

    def __call__(self, image: torch.Tensor) -> tuple[np.ndarray, int, float]:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(image[None])
        probabilities = logits.detach().softmax(dim=1)[0]
        predicted = int(probabilities.argmax())
        logits[0, predicted].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=image.shape[1:], mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.detach().cpu().numpy(), predicted, float(probabilities[predicted])


def choose(cam: GradCAM, images, errors: int = 6, per_class_errors: int = 2):
    correct, wrong = {}, []
    for index in range(len(images)):
        tensor, target = images[index]
        heatmap, predicted, confidence = cam(tensor)
        record = (index, target, predicted, confidence, heatmap)
        if predicted == target:
            correct.setdefault(target, record)
        else:
            wrong.append(record)
    wrong.sort(key=lambda record: -record[3])
    shown, used = [], {}
    for record in wrong:
        if used.get(record[1], 0) < per_class_errors and len(shown) < errors:
            shown.append(record)
            used[record[1]] = used.get(record[1], 0) + 1
    return [correct[target] for target in sorted(correct)], shown


def draw(axis, path, record, size: int) -> None:
    _, target, predicted, confidence, heatmap = record
    with Image.open(path) as image:
        axis.imshow(image.convert("RGB").resize((size, size)))
    axis.imshow(heatmap, cmap="jet", alpha=0.4)
    colour = "black" if target == predicted else "firebrick"
    axis.set_title(f"true {CLASS_TITLES[CLASSES[target]]}\npred {CLASS_TITLES[CLASSES[predicted]]} {confidence:.2f}", fontsize=8, color=colour)
    axis.axis("off")


def main() -> None:
    parser = argparse.ArgumentParser(description="Grad-CAM on test images for one checkpoint.")
    parser.add_argument("model", nargs="?", default="vgg16", choices=MODELS)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.load(args.model, device=device)
    for module in model.modules():
        if isinstance(module, nn.ReLU):
            module.inplace = False
    size = models.input_size(args.model)
    images = split_images("test", build_transform(size, *models.normalization(args.model)))
    cam = GradCAM(model, target_layer(args.model, model))
    wrapped = [(images[i][0].to(device), images[i][1]) for i in range(len(images))]
    correct, wrong = choose(cam, wrapped)

    rows = [correct, wrong]
    figure, axes = plt.subplots(2, 6, figsize=(12, 5.2))
    for row, records in zip(axes, rows):
        for axis in row:
            axis.axis("off")
        for axis, record in zip(row, records):
            draw(axis, images.items[record[0]][0], record, size)
    figure.tight_layout()
    out = RESULTS / "gradcam"
    out.mkdir(parents=True, exist_ok=True)
    figure.savefig(out / f"{args.model}.png", dpi=160)
    figure.savefig(out / f"{args.model}.pdf")
    print(out / f"{args.model}.png")


if __name__ == "__main__":
    main()
