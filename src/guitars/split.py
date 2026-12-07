from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict

from .config import CLASSES, RAW, SEED, SPLITS
from .sources import (
    Sample,
    canonical,
    is_body,
    list_images,
    pixel_hash,
    relative,
    yolo_names,
    yolo_objects,
)

DATASETS = (1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13)
EVAL_PER_CLASS = 75
FIELDS = ("dataset", "path", "class", "split", "origin", "x", "y", "w", "h")


def order(sample: Sample) -> tuple[int, str]:
    return sample.dataset, sample.path.as_posix().lower()


def collect(dataset: int) -> list[Sample]:
    images = list_images(RAW / str(dataset))
    names = yolo_names(dataset)
    if names is None:
        return [Sample(dataset, path, "folder", (), path.parent.name) for path in images]
    samples = []
    for path in images:
        if "images" not in path.parts:
            continue
        objects = yolo_objects(path.parents[1] / "labels" / f"{path.stem}.txt", names)
        bodies = tuple((name, box) for name, box in objects if is_body(name))
        samples.append(Sample(dataset, path, "box", bodies, ""))
    return samples


def label(sample: Sample) -> str | None:
    if sample.kind == "folder":
        return canonical(sample.folder_name)
    if len(sample.guitars) != 1:
        return None
    return canonical(sample.guitars[0][0])


def pick(group: list[Sample]) -> Sample | None:
    group = sorted(group, key=order)
    boxed = [sample for sample in group if sample.kind == "box"]
    candidates = boxed or group
    if any(sample.kind == "box" and len(sample.guitars) != 1 for sample in candidates):
        return None
    labels = {label(sample) for sample in candidates}
    if len(labels) != 1 or None in labels:
        return None
    return candidates[0]


def dedupe(samples: list[Sample]) -> tuple[list[Sample], dict]:
    groups = defaultdict(list)
    unreadable = 0
    for sample in samples:
        digest = pixel_hash(sample.path)
        if digest is None:
            unreadable += 1
        else:
            groups[digest].append(sample)
    kept = [chosen for chosen in map(pick, groups.values()) if chosen is not None]
    stats = {
        "compiled": len(samples),
        "unreadable": unreadable,
        "pixel_groups": len(groups),
        "duplicate_images_removed": len(samples) - unreadable - len(groups),
        "rejected_groups": len(groups) - len(kept),
        "kept": len(kept),
    }
    return kept, stats


def pools(samples: list[Sample]) -> dict[str, dict[str, list[Sample]]]:
    result = {kind: {name: [] for name in CLASSES} for kind in ("box", "folder")}
    for sample in samples:
        result[sample.kind][label(sample)].append(sample)
    for kind in result.values():
        for items in kind.values():
            items.sort(key=order)
    return result


def eval_size(boxed: dict[str, list[Sample]], folder_offset: list[Sample]) -> tuple[int, list[Sample]]:
    others = [name for name in CLASSES if name != "offset"]
    if all(len(boxed[name]) >= EVAL_PER_CLASS * 2 for name in others):
        k = EVAL_PER_CLASS
    else:
        k = min(len(boxed[name]) for name in others) // 3
    borrowed = folder_offset[: max(0, k * 3 - len(boxed["offset"]))]
    k = min(k, (len(boxed["offset"]) + len(borrowed)) // 3)
    if k < 1:
        raise SystemExit(f"not enough boxed photos: { {name: len(boxed[name]) for name in CLASSES} }")
    return k, borrowed


def assign(groups: dict[str, dict[str, list[Sample]]], rng: random.Random) -> tuple[list[tuple[Sample, str]], int]:
    k, borrowed = eval_size(groups["box"], groups["folder"]["offset"])
    borrowed_ids = {id(sample) for sample in borrowed}
    rows = []
    for name in CLASSES:
        items = groups["box"][name] + (borrowed if name == "offset" else [])
        rng.shuffle(items)
        rows += [(sample, "test") for sample in items[:k]]
        rows += [(sample, "val") for sample in items[k : 2 * k]]
        rows += [(sample, "train") for sample in items[2 * k :]]
    for name in CLASSES:
        rows += [(sample, "train") for sample in groups["folder"][name] if id(sample) not in borrowed_ids]
    return rows, k


def to_row(sample: Sample, split: str) -> dict[str, str]:
    x, y, w, h = sample.guitars[0][1] if sample.kind == "box" else (0.5, 0.5, 1.0, 1.0)
    return {
        "dataset": str(sample.dataset),
        "path": relative(sample.path),
        "class": label(sample),
        "split": split,
        "origin": sample.kind,
        "x": f"{x:.6f}",
        "y": f"{y:.6f}",
        "w": f"{w:.6f}",
        "h": f"{h:.6f}",
    }


def validate(rows: list[dict[str, str]], k: int) -> None:
    seen = set()
    counts = {split: Counter() for split in ("train", "val", "test")}
    for row in rows:
        if row["path"] in seen or row["class"] not in CLASSES:
            raise SystemExit(f"invalid row {row['path']}")
        seen.add(row["path"])
        if row["split"] != "train" and row["class"] != "offset" and row["origin"] != "box":
            raise SystemExit(f"{row['split']} {row['class']} is not a boxed photo")
        counts[row["split"]][row["class"]] += 1
    for split in ("val", "test"):
        if any(counts[split][name] != k for name in CLASSES):
            raise SystemExit(f"uneven {split}: {dict(counts[split])}")


def holdout_id(rows: list[dict[str, str]]) -> str:
    lines = sorted(f"{row['split']} {row['class']} {row['path']}" for row in rows if row["split"] != "train")
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def build() -> tuple[list[dict[str, str]], dict]:
    samples = [sample for dataset in DATASETS for sample in collect(dataset)]
    kept, stats = dedupe(samples)
    groups = pools(kept)
    assigned, k = assign(groups, random.Random(SEED))
    rows = sorted((to_row(sample, split) for sample, split in assigned), key=lambda row: (row["split"], row["class"], row["path"]))
    validate(rows, k)
    summary = {
        "seed": SEED,
        "datasets": list(DATASETS),
        "classes": list(CLASSES),
        "eval_target_per_class": EVAL_PER_CLASS,
        "k_per_class": k,
        "offset_eval_from_folders": sum(1 for sample, split in assigned if split != "train" and sample.kind == "folder"),
        "holdout_id": holdout_id(rows),
        **stats,
        "boxed_per_class": {name: len(groups["box"][name]) for name in CLASSES},
        "folder_per_class": {name: len(groups["folder"][name]) for name in CLASSES},
        "splits": dict(Counter(row["split"] for row in rows)),
        "per_class": {
            split: dict(Counter(row["class"] for row in rows if row["split"] == split))
            for split in ("train", "val", "test")
        },
    }
    return rows, summary


def save(rows: list[dict[str, str]], summary: dict) -> None:
    SPLITS.mkdir(parents=True, exist_ok=True)
    with (SPLITS / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (SPLITS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
