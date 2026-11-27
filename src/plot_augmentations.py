"""One training guitar under each augmentation used in train.py."""

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import functional as F

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "raw" / "werner" / "guitars" / "fender_stratocaster" / "000026.jpg"


def letterbox(image: Image.Image, size: int = 224) -> Image.Image:
    image = image.convert("RGB")
    width, height = image.size
    scale = size / max(width, height)
    resized = image.resize((max(1, int(width * scale)), max(1, int(height * scale))), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    canvas.paste(resized, ((size - resized.width) // 2, (size - resized.height) // 2))
    return canvas


def main() -> None:
    image = Image.open(SOURCE).convert("RGB")
    original = letterbox(image)
    # Narrowest legal RandomResizedCrop window: area scale 0.75 and width/height 0.75.
    crop_width = int(round(image.height * 0.75))
    crop = F.resized_crop(
        image,
        top=0,
        left=image.width - crop_width,
        height=image.height,
        width=crop_width,
        size=[224, 224],
    )
    flipped = F.hflip(original)
    # Upper end of the ColorJitter ranges, so the change is visible at figure size.
    coloured = F.adjust_hue(F.adjust_saturation(F.adjust_contrast(F.adjust_brightness(original, 1.2), 1.2), 1.2), 0.02)
    rotated = F.rotate(original, 10)
    combined = F.rotate(F.adjust_hue(F.adjust_saturation(F.adjust_contrast(F.adjust_brightness(F.hflip(crop), 1.2), 1.2), 1.2), 0.02), 10)

    panels = [
        ("Original", original),
        ("Crop", crop),
        ("Flip", flipped),
        ("Colour", coloured),
        ("Rotation", rotated),
        ("Combined", combined),
    ]
    fig, axes = plt.subplots(1, 6, figsize=(7.15, 1.48))
    for axis, (title, panel) in zip(axes, panels):
        axis.imshow(panel)
        axis.set_title(title, fontsize=8)
        axis.axis("off")
    fig.tight_layout(pad=0.25)
    dest = ROOT / "results" / "figure_aug.pdf"
    fig.savefig(dest)
    fig.savefig(dest.with_suffix(".png"), dpi=160)
    print(dest)


if __name__ == "__main__":
    main()
