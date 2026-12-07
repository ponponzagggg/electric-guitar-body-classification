from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from .config import MANIFEST, RAW, ROOT

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

ALIASES = {
    "stratocaster": "stratocaster",
    "fender stratocaster": "stratocaster",
    "01 stratocasters": "stratocaster",
    "telecaster": "telecaster",
    "fender telecaster": "telecaster",
    "03 telecaster": "telecaster",
    "les paul": "les_paul",
    "lespaul": "les_paul",
    "gibson les paul": "les_paul",
    "02 les pauls": "les_paul",
    "sg": "sg",
    "gibson sg": "sg",
    "06 sg": "sg",
    "superstrat": "superstrat",
    "offset": "offset",
    "fender offset": "offset",
    "jazzmaster": "offset",
    "jaguar": "offset",
    "fender jazzmaster": "offset",
    "fender jaguar": "offset",
    "fender jazzmaster jaguar": "offset",
}

PART_LABELS = {
    "h pickup",
    "hh pickup",
    "hs pickup",
    "hsh pickup",
    "ss pickup",
    "ssh pickup",
    "sss pickup",
    "importantguitar",
    "importantguitarmarked",
}

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Sample:
    dataset: int
    path: Path
    kind: str
    guitars: tuple[tuple[str, Box], ...]
    folder_name: str


def normalize_name(name: str) -> str:
    return " ".join(name.replace("_", "-").lower().replace("-", " ").split())


def canonical(name: str) -> str | None:
    return ALIASES.get(normalize_name(name))


def is_body(name: str) -> bool:
    return normalize_name(name) not in PART_LABELS


def relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def yolo_names(dataset: int) -> list[str] | None:
    path = RAW / str(dataset) / "files" / "data.yaml"
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip().startswith("names:"):
            values = line.split(":", 1)[1].strip().strip("[]")
            return [value.strip().strip("'").strip('"') for value in values.split(",")]
    raise SystemExit(f"missing class names in {path}")


def to_box(values: list[float]) -> Box:
    if len(values) == 4:
        return values[0], values[1], values[2], values[3]
    xs, ys = values[0::2], values[1::2]
    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
    return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1


def yolo_objects(path: Path, names: list[str]) -> list[tuple[str, Box]]:
    if not path.exists():
        return []
    objects = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        values = [float(value) for value in parts[1:]]
        objects.append((names[int(float(parts[0]))], to_box(values)))
    return objects


def list_images(folder: Path) -> list[Path]:
    images = [
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES and "labels" not in path.parts
    ]
    return sorted(images, key=lambda path: path.as_posix().lower())


def pixel_hash(path: Path) -> str | None:
    try:
        with Image.open(path) as image:
            image.load()
            digest = hashlib.sha256()
            digest.update(f"{image.mode}:{image.width}:{image.height}:".encode())
            digest.update(image.tobytes())
            return digest.hexdigest()
    except OSError:
        return None


def read_manifest(path: Path = MANIFEST) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))
