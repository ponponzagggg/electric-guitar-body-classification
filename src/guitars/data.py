from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

from .config import CLASSES, ROOT, TOMLEE
from .sources import list_images, read_manifest

CROP_SCALE = (0.75, 1.0)
CROP_RATIO = (0.75, 4 / 3)
FLIP_P = 0.5
JITTER = {"brightness": 0.2, "contrast": 0.2, "saturation": 0.2, "hue": 0.02}
ROTATION = 10


class GuitarImages(Dataset):
    def __init__(self, items: list[tuple[Path, int]], transform=None, upright: bool = False) -> None:
        self.items = items
        self.transform = transform
        self.upright = upright

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        path, target = self.items[index]
        with Image.open(path) as image:
            if self.upright:
                image = ImageOps.exif_transpose(image)
            image = image.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, target

    @property
    def targets(self) -> list[int]:
        return [target for _, target in self.items]


def split_images(split: str, transform=None) -> GuitarImages:
    if split not in {"train", "val", "test"}:
        raise ValueError(split)
    rows = [row for row in read_manifest() if row["split"] == split]
    items = [(ROOT / row["path"], CLASSES.index(row["class"])) for row in rows]
    return GuitarImages(items, transform)


def tomlee_images(transform=None, root: Path = TOMLEE) -> GuitarImages:
    items = []
    for target, name in enumerate(CLASSES):
        items += [(path, target) for path in list_images(root / name)]
    return GuitarImages(items, transform, upright=True)


def build_transform(
    size: int,
    mean: tuple[float, ...],
    std: tuple[float, ...],
    train: bool = False,
    augment: bool = False,
    crop_scale: tuple[float, float] = CROP_SCALE,
) -> transforms.Compose:
    if train and augment:
        steps = [
            transforms.RandomResizedCrop(size, scale=crop_scale, ratio=CROP_RATIO),
            transforms.RandomHorizontalFlip(p=FLIP_P),
            transforms.ColorJitter(**JITTER),
            transforms.RandomRotation(ROTATION, fill=0),
        ]
    elif train:
        steps = [transforms.Resize((size, size)), transforms.RandomHorizontalFlip(p=FLIP_P)]
    else:
        steps = [transforms.Resize((size, size))]
    return transforms.Compose([*steps, transforms.ToTensor(), transforms.Normalize(mean, std)])


def describe_augmentation(augment: bool, crop_scale: tuple[float, float] = CROP_SCALE) -> dict:
    if not augment:
        return {"enabled": False, "train": {"resize": True, "horizontal_flip_p": FLIP_P}, "eval": "resize"}
    return {
        "enabled": True,
        "train": {
            "random_resized_crop": {"scale": list(crop_scale), "ratio": list(CROP_RATIO)},
            "horizontal_flip_p": FLIP_P,
            "color_jitter": dict(JITTER),
            "rotation_degrees": ROTATION,
            "fill": 0,
        },
        "eval": "resize",
    }
