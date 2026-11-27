"""Build the five-family pilot split from public guitar-image folders.

Source labels are mapped with a fixed table. Mustang, ES, Explorer, Flying V,
and Firebird are counted and dropped. Superstrat is not present in these
sources. Near-duplicates are removed before a stratified image-level split.
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = ROOT / "data" / "raw"
RAW = RAW_ROOT / "werner"
OUT = ROOT / "data" / "processed" / "pilot"
SEED = 42
# 16x16 difference hash. A distance of 8 is about 3% of the bits.
# An 8x8 hash with distance 4 treated different white-background
# catalogue shots (a black offset and a blue Stratocaster) as duplicates.
HASH_SIZE = 16
NEAR_DUP_MAX_DISTANCE = 8
FAMILIES = ["stratocaster", "telecaster", "les_paul", "sg", "offset"]

# None means the source class is out of scope for this pilot.
LABEL_MAP = {
    "fender_stratocaster": "stratocaster",
    "fender-stratocaster": "stratocaster",
    "01_stratocasters": "stratocaster",
    "stratocaster": "stratocaster",
    "fender_telecaster": "telecaster",
    "fender-telecaster": "telecaster",
    "03_telecaster": "telecaster",
    "telecaster": "telecaster",
    "gibson_les_paul": "les_paul",
    "gibson-les-paul": "les_paul",
    "02_les_pauls": "les_paul",
    "les_paul": "les_paul",
    "lespaul": "les_paul",
    "gibson_sg": "sg",
    "gibson-sg": "sg",
    "06_sg": "sg",
    "sg": "sg",
    "fender_jaguar": "offset",
    "fender-jaguar": "offset",
    "fender_jazzmaster": "offset",
    "fender-jazzmaster": "offset",
    "jaguar": "offset",
    "jazzmaster": "offset",
    "fender_mustang": None,
    "fender-mustang": None,
    "mustang": None,
    "gibson_es": None,
    "gibson-es-335": None,
    "gibson_es-335": None,
    "07_es": None,
    "es": None,
    "es-335": None,
    "gibson_explorer": None,
    "gibson-explorer": None,
    "04_explorer": None,
    "explorer": None,
    "gibson_flying_v": None,
    "gibson-flying-v": None,
    "05_flying_v": None,
    "flying_v": None,
    "flying-v": None,
    "gibson_firebird": None,
    "gibson-firebird": None,
    "firebird": None,
}

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def dhash(path: Path) -> int | None:
    try:
        with Image.open(path) as im:
            im = im.convert("L").resize((HASH_SIZE + 1, HASH_SIZE), Image.Resampling.LANCZOS)
            pixels = list(im.getdata())
    except Exception:
        return None
    bits = 0
    width = HASH_SIZE + 1
    for row in range(HASH_SIZE):
        for col in range(HASH_SIZE):
            left = pixels[row * width + col]
            right = pixels[row * width + col + 1]
            bits = (bits << 1) | int(left > right)
    return bits


def image_size(path: Path) -> tuple[int, int] | None:
    try:
        with Image.open(path) as im:
            return im.size
    except Exception:
        return None


def iter_images(folder: Path):
    if not folder.exists():
        return
    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            yield path


def source_of(path: Path) -> str:
    try:
        rel = path.relative_to(RAW_ROOT)
    except ValueError:
        return "unknown"
    return rel.parts[0]


def class_key(path: Path) -> str:
    # Folder name immediately above the file, normalised.
    return path.parent.name.strip().lower().replace(" ", "_")


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover() -> list[dict]:
    records = []
    raw_counts = Counter()
    unmapped = Counter()
    for path in iter_images(RAW):
        key = class_key(path)
        source = source_of(path)
        raw_counts[f"{source}/{key}"] += 1
        if key not in LABEL_MAP:
            unmapped[f"{source}/{key}"] += 1
            continue
        family = LABEL_MAP[key]
        size = image_size(path)
        if size is None:
            continue
        records.append(
            {
                "path": path,
                "source": source,
                "source_class": key,
                "family": family,
                "width": size[0],
                "height": size[1],
            }
        )
    return records, raw_counts, unmapped


def dedupe(records: list[dict]) -> tuple[list[dict], dict]:
    # Prefer larger images when two files collide.
    records = sorted(records, key=lambda row: row["width"] * row["height"], reverse=True)
    exact_seen = {}
    kept = []
    exact_removed = 0
    near_removed = 0
    conflicts = []
    corrupt = 0
    for row in records:
        digest = file_md5(row["path"])
        if digest in exact_seen:
            exact_removed += 1
            previous = exact_seen[digest]
            if previous["family"] != row["family"] and previous["family"] and row["family"]:
                conflicts.append(
                    {
                        "kept": str(previous["path"].relative_to(ROOT)),
                        "dropped": str(row["path"].relative_to(ROOT)),
                        "kept_family": previous["family"],
                        "dropped_family": row["family"],
                        "kind": "exact",
                    }
                )
            continue
        perceptual = dhash(row["path"])
        if perceptual is None:
            corrupt += 1
            continue
        match = None
        for previous in kept:
            if (previous["hash"] ^ perceptual).bit_count() <= NEAR_DUP_MAX_DISTANCE:
                match = previous
                break
        if match is not None:
            near_removed += 1
            if match["family"] != row["family"] and match["family"] and row["family"]:
                conflicts.append(
                    {
                        "kept": str(match["path"].relative_to(ROOT)),
                        "dropped": str(row["path"].relative_to(ROOT)),
                        "kept_family": match["family"],
                        "dropped_family": row["family"],
                        "kind": "near",
                    }
                )
            continue
        row = dict(row)
        row["hash"] = perceptual
        row["md5"] = digest
        exact_seen[digest] = row
        kept.append(row)
    stats = {
        "exact_duplicates_removed": exact_removed,
        "near_duplicates_removed": near_removed,
        "unreadable_removed": corrupt,
        "cross_label_conflicts": conflicts[:30],
        "cross_label_conflict_count": len(conflicts),
    }
    return kept, stats


def stratified_split(records: list[dict]) -> dict[str, list[dict]]:
    rng = random.Random(SEED)
    by_family = defaultdict(list)
    for row in records:
        if row["family"] is None:
            continue
        by_family[row["family"]].append(row)
    splits = {"train": [], "val": [], "test": []}
    for family in FAMILIES:
        items = list(by_family[family])
        rng.shuffle(items)
        n = len(items)
        if n == 0:
            continue
        n_test = max(1, round(n * 0.15)) if n >= 3 else 1
        n_val = max(1, round(n * 0.15)) if n >= 3 else 0
        if n_test + n_val >= n:
            n_test = 1 if n > 1 else 0
            n_val = 1 if n > 2 else 0
        splits["test"].extend(items[:n_test])
        splits["val"].extend(items[n_test : n_test + n_val])
        splits["train"].extend(items[n_test + n_val :])
    return splits


def median(values: list[int]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2


def write_split(splits: dict[str, list[dict]]) -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    for split_name, rows in splits.items():
        for row in rows:
            dest_dir = OUT / split_name / row["family"]
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / f"{row['source']}__{row['path'].stem}{row['path'].suffix.lower()}"
            if dest.exists():
                dest = dest_dir / f"{row['source']}__{row['md5'][:8]}{row['path'].suffix.lower()}"
            shutil.copy2(row["path"], dest)
            row["dest"] = str(dest.relative_to(ROOT))


def contact_sheet(splits: dict[str, list[dict]]) -> dict:
    rng = random.Random(SEED)
    notes = {}
    sheet_paths = []
    cell = 160
    cols = 5
    rows_n = 4
    for family in FAMILIES:
        pool = [row for row in splits["train"] + splits["val"] + splits["test"] if row["family"] == family]
        chosen = pool[:]
        rng.shuffle(chosen)
        chosen = chosen[: cols * rows_n]
        sheet = Image.new("RGB", (cols * cell, rows_n * cell + 24), (255, 255, 255))
        draw = ImageDraw.Draw(sheet)
        draw.text((4, 2), family, fill=(0, 0, 0))
        for index, row in enumerate(chosen):
            try:
                with Image.open(row["path"]) as im:
                    im = im.convert("RGB")
                    im.thumbnail((cell - 4, cell - 4))
                    x = (index % cols) * cell + 2
                    y = 24 + (index // cols) * cell + 2
                    sheet.paste(im, (x, y))
            except Exception:
                continue
        dest = OUT / f"spotcheck_{family}.jpg"
        dest.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(dest, quality=85)
        sheet_paths.append(str(dest.relative_to(ROOT)))
        notes[family] = {
            "sampled": len(chosen),
            "sheet": str(dest.relative_to(ROOT)),
        }
    return {"per_class": notes, "sheets": sheet_paths}


def main() -> None:
    records, raw_counts, unmapped = discover()
    in_scope = [row for row in records if row["family"] in FAMILIES]
    dropped = [row for row in records if row["family"] is None]
    kept, dedupe_stats = dedupe(in_scope)
    splits = stratified_split(kept)
    write_split(splits)
    widths = [row["width"] for row in kept]
    heights = [row["height"] for row in kept]
    square = sum(1 for row in kept if row["width"] == row["height"])
    summary = {
        "seed": SEED,
        "families": FAMILIES,
        "superstrat_images": 0,
        "split": "stratified image-level 70/15/15",
        "instrument_level_split": False,
        "near_duplicate_hamming_max": NEAR_DUP_MAX_DISTANCE,
        "raw_folder_counts": dict(sorted(raw_counts.items())),
        "unmapped_folders": dict(sorted(unmapped.items())),
        "in_scope_before_dedupe": dict(Counter(row["family"] for row in in_scope)),
        "out_of_scope_dropped": dict(Counter(row["source_class"] for row in dropped)),
        "out_of_scope_total": len(dropped),
        **dedupe_stats,
        "after_dedupe": dict(Counter(row["family"] for row in kept)),
        "after_dedupe_total": len(kept),
        "split_counts": {
            name: dict(Counter(row["family"] for row in rows)) for name, rows in splits.items()
        },
        "split_totals": {name: len(rows) for name, rows in splits.items()},
        "size": {
            "width_min": min(widths) if widths else 0,
            "width_median": median(widths),
            "width_max": max(widths) if widths else 0,
            "height_min": min(heights) if heights else 0,
            "height_median": median(heights),
            "height_max": max(heights) if heights else 0,
            "fraction_square": (square / len(kept)) if kept else 0.0,
        },
        "sources_present": sorted({row["source"] for row in records}),
        "spotcheck": contact_sheet(splits),
    }
    # Hashes are not JSON friendly if left on rows; they were not copied into summary.
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ["after_dedupe", "split_totals", "out_of_scope_total", "size", "sources_present"]}, indent=2))


if __name__ == "__main__":
    main()
