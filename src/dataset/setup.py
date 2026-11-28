from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "datasets"
OUT = ROOT / "data" / "splits"
DATASETS = range(7, 14)
CLASS_ORDER = ("stratocaster", "telecaster", "les_paul", "sg", "superstrat", "offset")
CLASS_OF = {
    "stratocaster": "stratocaster",
    "telecaster": "telecaster",
    "les paul": "les_paul",
    "lespaul": "les_paul",
    "sg": "sg",
    "superstrat": "superstrat",
    "offset": "offset",
    "fender offset": "offset",
    "jazzmaster": "offset",
    "jaguar": "offset",
}
PARTS = {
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
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
FIELDS = ("dataset", "path", "class", "split", "fold", "x", "y", "w", "h")
SEED = 42
TEST_FRACTION = 0.1
FOLDS = 5


@dataclass(frozen=True)
class Sample:
    dataset: int
    path: Path
    guitars: tuple[tuple[str, tuple[float, float, float, float]], ...]


def key_name(name: str) -> str:
    return " ".join(name.replace("_", "-").lower().replace("-", " ").split())


def canonical(name: str) -> str | None:
    return CLASS_OF.get(key_name(name))


def load_names(dataset: int) -> list[str] | None:
    yaml_path = RAW / str(dataset) / "files" / "data.yaml"
    if not yaml_path.exists():
        return None
    for line in yaml_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip().startswith("names:"):
            raw = line.split(":", 1)[1].strip().strip("[]")
            return [part.strip().strip("'").strip('"') for part in raw.split(",")]
    raise SystemExit(f"missing class names in {yaml_path}")


def box_of(nums: list[float]) -> tuple[float, float, float, float]:
    if len(nums) == 4:
        return (nums[0], nums[1], nums[2], nums[3])
    xs = nums[0::2]
    ys = nums[1::2]
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    return ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)


def read_objects(path: Path, names: list[str]) -> list[tuple[str, tuple[float, float, float, float]]]:
    if not path.exists():
        return []
    found = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        nums = [float(value) for value in parts[1:]]
        found.append((names[int(float(parts[0]))], box_of(nums)))
    return found


def images_under(dataset: int, require_images_dir: bool) -> list[Path]:
    base = RAW / str(dataset) / "files"
    found = []
    for path in base.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if "labels" in path.parts:
            continue
        if require_images_dir and "images" not in path.parts:
            continue
        found.append(path)
    found.sort(key=lambda path: path.as_posix().lower())
    return found


def collect_dataset(dataset: int) -> list[Sample]:
    names = load_names(dataset)
    if names is None:
        full = (0.5, 0.5, 1.0, 1.0)
        return [Sample(dataset, path, ((path.parent.name, full),)) for path in images_under(dataset, False)]
    samples = []
    for path in images_under(dataset, True):
        objects = read_objects(path.parents[1] / "labels" / f"{path.stem}.txt", names)
        guitars = tuple((name, box) for name, box in objects if key_name(name) not in PARTS)
        samples.append(Sample(dataset, path, guitars))
    return samples


def collect() -> list[Sample]:
    samples = []
    for dataset in DATASETS:
        samples.extend(collect_dataset(dataset))
    return samples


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


def single_key(sample: Sample) -> str | None:
    if len(sample.guitars) != 1:
        return None
    return key_name(sample.guitars[0][0])


def dedupe(samples: list[Sample]) -> tuple[list[Sample], dict]:
    groups = defaultdict(list)
    unreadable = 0
    for sample in samples:
        digest = pixel_hash(sample.path)
        if digest is None:
            unreadable += 1
            continue
        groups[digest].append(sample)
    kept = []
    extra = 0
    conflict_groups = 0
    conflict_images = 0
    for group in groups.values():
        group.sort(key=lambda sample: (sample.dataset, sample.path.as_posix().lower()))
        labels = {single_key(sample) for sample in group}
        labels.discard(None)
        if len(labels) > 1:
            conflict_groups += 1
            conflict_images += len(group)
            continue
        usable = [sample for sample in group if single_key(sample) and canonical(sample.guitars[0][0])]
        kept.append((usable or group)[0])
        extra += len(group) - 1
    stats = {
        "compiled": len(samples),
        "unreadable": unreadable,
        "duplicate_groups": sum(1 for group in groups.values() if len(group) > 1),
        "duplicate_images_removed": extra,
        "label_conflict_groups": conflict_groups,
        "label_conflict_images_removed": conflict_images,
        "after_dedupe": len(kept),
    }
    return kept, stats


def group_by_class(samples: list[Sample]) -> dict[str, list[Sample]]:
    grouped = {name: [] for name in CLASS_ORDER}
    for sample in samples:
        grouped[canonical(sample.guitars[0][0])].append(sample)
    return grouped


def class_counts(samples: list[Sample]) -> dict[str, int]:
    return {name: len(items) for name, items in group_by_class(samples).items()}


def holdout(samples: list[Sample], rng: random.Random) -> tuple[list[Sample], list[Sample]]:
    grouped = group_by_class(samples)
    total = sum(len(grouped[name]) for name in CLASS_ORDER)
    target = int(total * TEST_FRACTION + 0.5)
    exact = {name: len(grouped[name]) * TEST_FRACTION for name in CLASS_ORDER}
    counts = {name: int(exact[name]) for name in CLASS_ORDER}
    left = target - sum(counts.values())
    rank = sorted(
        CLASS_ORDER,
        key=lambda name: (exact[name] - counts[name], -CLASS_ORDER.index(name)),
        reverse=True,
    )
    for name in rank:
        if left <= 0:
            break
        if counts[name] < len(grouped[name]):
            counts[name] += 1
            left -= 1
    test = []
    rest = []
    for name in CLASS_ORDER:
        items = grouped[name][:]
        rng.shuffle(items)
        test.extend(items[: counts[name]])
        rest.extend(items[counts[name] :])
    return test, rest


def balance(samples: list[Sample], rng: random.Random) -> tuple[dict[int, list[Sample]], int]:
    grouped = group_by_class(samples)
    cap = min(len(grouped[name]) for name in CLASS_ORDER) // FOLDS * FOLDS
    if cap < FOLDS:
        counts = {name: len(grouped[name]) for name in CLASS_ORDER}
        raise SystemExit(f"not enough images to fill {FOLDS} equal folds: {counts}")
    folds = {index: [] for index in range(FOLDS)}
    for name in CLASS_ORDER:
        items = grouped[name][:]
        rng.shuffle(items)
        for index, sample in enumerate(items[:cap]):
            folds[index % FOLDS].append(sample)
    return folds, cap


def check(pool: list[Sample], test: list[Sample], folds: dict[int, list[Sample]], cap: int) -> None:
    per_fold = cap // FOLDS
    if len(test) != int(len(pool) * TEST_FRACTION + 0.5):
        raise SystemExit("test split is not 10% of the pool")
    seen = set()
    for sample in test:
        if sample.path in seen or len(sample.guitars) != 1 or canonical(sample.guitars[0][0]) is None:
            raise SystemExit("invalid test sample")
        seen.add(sample.path)
    for samples in folds.values():
        counts = Counter(canonical(sample.guitars[0][0]) for sample in samples)
        if any(counts[name] != per_fold for name in CLASS_ORDER):
            raise SystemExit(f"uneven fold: {dict(counts)}")
        for sample in samples:
            if sample.path in seen or len(sample.guitars) != 1:
                raise SystemExit("invalid fold sample")
            seen.add(sample.path)


def record(sample: Sample, split: str, fold: int | None) -> dict[str, str]:
    _name, (x, y, w, h) = sample.guitars[0]
    return {
        "dataset": str(sample.dataset),
        "path": sample.path.relative_to(ROOT).as_posix(),
        "class": canonical(sample.guitars[0][0]),
        "split": split,
        "fold": "" if fold is None else str(fold),
        "x": f"{x:.6f}",
        "y": f"{y:.6f}",
        "w": f"{w:.6f}",
        "h": f"{h:.6f}",
    }


def write(rows: list[dict[str, str]], summary: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    compiled = collect()
    unique, dedupe_stats = dedupe(compiled)
    one = [sample for sample in unique if len(sample.guitars) == 1]
    pool = [sample for sample in one if canonical(sample.guitars[0][0])]
    rng = random.Random(SEED)
    test, rest = holdout(pool, rng)
    folds, cap = balance(rest, rng)
    check(pool, test, folds, cap)
    rows = [record(sample, "test", None) for sample in test]
    for index in range(FOLDS):
        rows.extend(record(sample, "cv", index) for sample in folds[index])
    rows.sort(key=lambda row: (row["split"] != "test", row["fold"], row["class"], row["path"]))
    per_fold = cap // FOLDS
    summary = {
        "seed": SEED,
        "datasets": list(DATASETS),
        "classes": list(CLASS_ORDER),
        "test_fraction": TEST_FRACTION,
        "folds": FOLDS,
        "duplicate_rule": "same mode, width, height, and every pixel value",
        **dedupe_stats,
        "guitar_count": dict(Counter(str(len(sample.guitars)) for sample in unique)),
        "one_guitar": len(one),
        "dropped_guitar_count": len(unique) - len(one),
        "pool": len(pool),
        "dropped_class": len(one) - len(pool),
        "pool_per_class": class_counts(pool),
        "pool_per_dataset": dict(sorted(Counter(sample.dataset for sample in pool).items())),
        "test": len(test),
        "test_per_class": class_counts(test),
        "after_test_per_class": class_counts(rest),
        "cv_per_class": cap,
        "per_fold_per_class": per_fold,
        "cv": cap * len(CLASS_ORDER),
        "dropped_for_balance": {name: len(items) - cap for name, items in group_by_class(rest).items()},
    }
    write(rows, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
