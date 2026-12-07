import argparse

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.models.convnext import LayerNorm2d

from guitars import models
from guitars.cli import parse_models
from guitars.config import EXPORTS, MODELS, ROOT
from guitars.sources import read_manifest

CALIBRATION_IMAGES = 100


def channels_first_convnext(model: nn.Module) -> nn.Module:
    for block in model.modules():
        if block.__class__.__name__ != "CNBlock":
            continue
        conv, _, norm, expand, gelu, project, _ = list(block.block)
        dim, hidden = conv.out_channels, expand.out_features
        expand_conv = nn.Conv2d(dim, hidden, 1)
        expand_conv.weight.data.copy_(expand.weight.detach().view(hidden, dim, 1, 1))
        expand_conv.bias.data.copy_(expand.bias.detach())
        project_conv = nn.Conv2d(hidden, dim, 1)
        project_conv.weight.data.copy_(project.weight.detach().view(dim, hidden, 1, 1))
        project_conv.bias.data.copy_(project.bias.detach())
        channel_norm = LayerNorm2d(dim, eps=norm.eps)
        channel_norm.weight.data.copy_(norm.weight.detach())
        channel_norm.bias.data.copy_(norm.bias.detach())
        block.block = nn.Sequential(conv, channel_norm, expand_conv, gelu, project_conv)
    return model


def calibration(size: int) -> np.ndarray:
    rows = [row for row in read_manifest() if row["split"] == "train"]
    chosen = rows[:: max(1, len(rows) // CALIBRATION_IMAGES)][:CALIBRATION_IMAGES]
    images = []
    for row in chosen:
        with Image.open(ROOT / row["path"]) as image:
            resized = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        images.append(np.asarray(resized, dtype=np.float32) / 255.0)
    return np.stack(images)


def export(name: str) -> None:
    model = models.load(name)
    for module in model.modules():
        if isinstance(module, nn.ReLU):
            module.inplace = False
    size = models.input_size(name)
    sample = torch.randn(1, 3, size, size)
    suffix = ""
    if name == "convnext_tiny":
        with torch.no_grad():
            reference = model(sample)
            channels_first_convnext(model)
            gap = (reference - model(sample)).abs().max().item()
        if gap > 1e-4:
            raise SystemExit(f"channels-first ConvNeXt differs from the checkpoint by {gap:.2e}")
        suffix = "_nchw"
    EXPORTS.mkdir(parents=True, exist_ok=True)
    path = EXPORTS / f"{name}{suffix}.onnx"
    torch.onnx.export(model, (sample,), str(path), input_names=["input"], output_names=["logits"], opset_version=18, dynamo=False, external_data=False)
    np.save(EXPORTS / f"{name}_calib.npy", calibration(size))
    print(f"{name}: {path.name} {path.stat().st_size / 1e6:.1f} MB", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export checkpoints to ONNX with a calibration set for int8 conversion.")
    for name in parse_models(parser, MODELS).models:
        export(name)


if __name__ == "__main__":
    main()
