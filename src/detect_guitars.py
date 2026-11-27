"""Detect guitars with YOLO-World and write boxed replicas, then optional crops.

Originals in data/processed/pilot and data/raw/Tomlee_dataset are left untouched.

Stage 1, boxed replicas and a detection manifest:

    py -3.11 src/detect_guitars.py

Stage 2, primary-guitar crops from that manifest:

    py -3.11 src/detect_guitars.py --crops

The largest box is the primary guitar. Other guitars are drawn and recorded,
and they are not saved as extra labeled images. Images with no box are skipped
at crop time.

YOLO-World's single-class scores on these photos usually sit between about
0.01 and 0.15, so the detector threshold is 0.01. A threshold of 0.25 drops
true guitars, including clean catalogue shots.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "data" / "processed" / "pilot"
TOMLEE = ROOT / "data" / "raw" / "Tomlee_dataset"
BOXED = ROOT / "data" / "processed" / "boxed"
CROPS = ROOT / "data" / "processed" / "crops"
DETECT = ROOT / "data" / "processed" / "detect"
MANIFEST = DETECT / "detections.jsonl"
SUMMARY = DETECT / "summary.json"

MODEL_NAME = "yolov8s-worldv2.pt"
MODEL_PATH = ROOT / "models" / MODEL_NAME
PROMPT = "guitar"
PAD = 0.04
SPLITS = ("train", "val", "test")
TOMLEE_CLASSES = ("stratocaster", "telecaster", "les_paul", "sg", "superstrat", "offset")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SHEET_COLS = 5
SHEET_ROWS = 4
SHEET_CELL = 180
SHEET_CAPTION = 36


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect guitars, draw boxes, then crop the primary guitar.")
    parser.add_argument(
        "--crops",
        action="store_true",
        help="Crop the largest box using detections.jsonl. Does not run the detector.",
    )
    parser.add_argument("--conf", type=float, default=0.01)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--batch", type=int, default=4)
    return parser.parse_args()


def load_font(size: int) -> ImageFont.ImageFont:
    for path in (Path(r"C:\Windows\Fonts\segoeui.ttf"), Path(r"C:\Windows\Fonts\arial.ttf")):
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def list_images() -> list[dict]:
    items = []
    for split in SPLITS:
        split_dir = PILOT / split
        if not split_dir.is_dir():
            continue
        for class_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
            for path in sorted(class_dir.iterdir()):
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                    items.append(
                        {
                            "dataset": "werner",
                            "path": path,
                            "relative_path": path.relative_to(PILOT).as_posix(),
                            "class": class_dir.name,
                        }
                    )
    for name in TOMLEE_CLASSES:
        class_dir = TOMLEE / name
        if not class_dir.is_dir():
            continue
        for path in sorted(class_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                items.append(
                    {
                        "dataset": "tomlee",
                        "path": path,
                        "relative_path": path.relative_to(TOMLEE).as_posix(),
                        "class": name,
                    }
                )
    return items


def load_upright(path: Path) -> Image.Image:
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        return image.convert("RGB")


def load_manifest() -> dict[tuple[str, str], dict]:
    records: dict[tuple[str, str], dict] = {}
    if not MANIFEST.exists():
        return records
    with MANIFEST.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            records[(row["dataset"], row["relative_path"])] = row
    return records


def write_manifest(records: dict[tuple[str, str], dict]) -> None:
    DETECT.mkdir(parents=True, exist_ok=True)
    ordered = [records[key] for key in sorted(records)]
    temporary = MANIFEST.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in ordered:
            handle.write(json.dumps(row) + "\n")
    temporary.replace(MANIFEST)


def append_manifest(row: dict) -> None:
    DETECT.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
        handle.flush()


def output_path(root: Path, record: dict) -> Path:
    return root / record["dataset"] / record["relative_path"]


def source_path(record: dict) -> Path:
    if record["dataset"] == "werner":
        return PILOT / record["relative_path"]
    return TOMLEE / record["relative_path"]


def save_image(image: Image.Image, dest: Path, quality: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    suffix = dest.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        image.save(dest, format="JPEG", quality=quality)
    elif suffix == ".png":
        image.save(dest, format="PNG")
    elif suffix == ".webp":
        image.save(dest, format="WEBP", quality=quality)
    else:
        image.save(dest)


def boxes_from_result(result, width: int, height: int) -> list[dict]:
    detected = getattr(result, "boxes", None)
    if detected is None or len(detected) == 0:
        return []
    coords = detected.xyxy.cpu().numpy()
    confidences = detected.conf.cpu().numpy()
    boxes = []
    for xyxy, confidence in zip(coords, confidences):
        x1, y1, x2, y2 = (float(value) for value in xyxy)
        x1 = min(max(0.0, x1), float(width))
        y1 = min(max(0.0, y1), float(height))
        x2 = min(max(0.0, x2), float(width))
        y2 = min(max(0.0, y2), float(height))
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if area <= 1.0:
            continue
        boxes.append(
            {
                "xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                "confidence": round(float(confidence), 4),
                "area": round(area, 2),
                "primary": False,
            }
        )
    if not boxes:
        return []
    primary = max(boxes, key=lambda box: (box["area"], box["confidence"]))
    primary["primary"] = True
    return boxes


def draw_boxes(image: Image.Image, boxes: list[dict]) -> Image.Image:
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    stroke = max(2, min(width, height) // 150)
    font = load_font(max(14, stroke * 5))
    for box in sorted(boxes, key=lambda item: item["primary"]):
        color = (0, 170, 0) if box["primary"] else (255, 140, 0)
        x1, y1, x2, y2 = box["xyxy"]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=stroke)
        label = "primary" if box["primary"] else f"{box['confidence']:.2f}"
        text_x = x1 + stroke
        text_y = y1 + stroke
        bbox = draw.textbbox((text_x, text_y), label, font=font)
        draw.rectangle(bbox, fill=(0, 0, 0))
        draw.text((text_x, text_y), label, fill=color, font=font)
    return canvas


def to_bgr(image: Image.Image) -> np.ndarray:
    # Ultralytics treats numpy input as OpenCV BGR.
    return np.ascontiguousarray(np.asarray(image)[:, :, ::-1])


def load_model():
    try:
        from ultralytics import YOLOWorld
    except ImportError as error:
        raise SystemExit(
            "Ultralytics is required. From the project folder run:\n"
            "  python -m pip install ultralytics"
        ) from error
    model = YOLOWorld(str(MODEL_PATH))
    model.set_classes([PROMPT])
    return model


def predict_images(model, images: list[Image.Image], conf: float, iou: float):
    arrays = [to_bgr(image) for image in images]
    try:
        return model.predict(
            arrays,
            conf=conf,
            iou=iou,
            imgsz=640,
            device="cpu",
            verbose=False,
            save=False,
        )
    except Exception:
        results = []
        for array in arrays:
            results.extend(
                model.predict(
                    array,
                    conf=conf,
                    iou=iou,
                    imgsz=640,
                    device="cpu",
                    verbose=False,
                    save=False,
                )
            )
        return results


def record_for(item: dict, image: Image.Image, boxes: list[dict], conf: float, iou: float) -> dict:
    return {
        "dataset": item["dataset"],
        "relative_path": item["relative_path"],
        "class": item["class"],
        "width": image.width,
        "height": image.height,
        "conf": conf,
        "iou": iou,
        "boxes": boxes,
        "multi": len(boxes) >= 2,
    }


def detect(conf: float, iou: float, batch_size: int) -> dict[tuple[str, str], dict]:
    items = list_images()
    done = load_manifest()
    if any(row.get("conf") != conf or row.get("iou") != iou for row in done.values()):
        done = {}
        if MANIFEST.exists():
            MANIFEST.unlink()
    pending = []
    for item in items:
        key = (item["dataset"], item["relative_path"])
        boxed = output_path(BOXED, item)
        if key in done and boxed.exists():
            continue
        pending.append(item)
    print(f"images={len(items)} already_done={len(items) - len(pending)} pending={len(pending)}", flush=True)
    if pending:
        model = load_model()
        processed = 0
        for start in range(0, len(pending), batch_size):
            chunk = pending[start : start + batch_size]
            loaded = []
            images = []
            for item in chunk:
                try:
                    images.append(load_upright(item["path"]))
                    loaded.append(item)
                except Exception as error:
                    row = {
                        "dataset": item["dataset"],
                        "relative_path": item["relative_path"],
                        "class": item["class"],
                        "width": 0,
                        "height": 0,
                        "conf": conf,
                        "iou": iou,
                        "boxes": [],
                        "multi": False,
                        "error": str(error),
                    }
                    done[(item["dataset"], item["relative_path"])] = row
                    append_manifest(row)
                    print(f"unreadable {item['dataset']}/{item['relative_path']}: {error}", flush=True)
            if not loaded:
                continue
            results = predict_images(model, images, conf, iou)
            if len(results) != len(loaded):
                raise RuntimeError(f"Detector returned {len(results)} results for {len(loaded)} images")
            for item, image, result in zip(loaded, images, results):
                boxes = boxes_from_result(result, image.width, image.height)
                boxed = draw_boxes(image, boxes)
                save_image(boxed, output_path(BOXED, item), quality=85)
                row = record_for(item, image, boxes, conf, iou)
                done[(item["dataset"], item["relative_path"])] = row
                append_manifest(row)
                processed += 1
                if processed % 20 == 0 or processed == len(pending):
                    print(
                        f"{processed}/{len(pending)} {item['dataset']}/{item['relative_path']} boxes={len(boxes)}",
                        flush=True,
                    )
    write_manifest(done)
    summary = build_summary(done, conf, iou)
    write_summary(summary)
    write_review_sheets(done)
    print(json.dumps(summary["datasets"], indent=2), flush=True)
    return done


def count_group(rows: list[dict]) -> dict:
    zero_paths = [
        f"{row['dataset']}/{row['relative_path']}" for row in rows if not row.get("boxes")
    ]
    return {
        "images": len(rows),
        "zero": len(zero_paths),
        "one": sum(1 for row in rows if len(row.get("boxes") or []) == 1),
        "multi": sum(1 for row in rows if len(row.get("boxes") or []) >= 2),
        "zero_paths": zero_paths,
    }


def build_summary(records: dict[tuple[str, str], dict], conf: float, iou: float) -> dict:
    rows = list(records.values())
    datasets = {}
    for name in ("werner", "tomlee"):
        datasets[name] = count_group([row for row in rows if row["dataset"] == name])
    return {
        "model": MODEL_NAME,
        "prompt": PROMPT,
        "conf": conf,
        "iou": iou,
        "pad": PAD,
        "datasets": datasets,
        "images": sum(group["images"] for group in datasets.values()),
        "zero": sum(group["zero"] for group in datasets.values()),
        "one": sum(group["one"] for group in datasets.values()),
        "multi": sum(group["multi"] for group in datasets.values()),
    }


def write_summary(summary: dict) -> None:
    DETECT.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def draw_sheet_boxes(thumb: Image.Image, boxes: list[dict], width: int, height: int) -> Image.Image:
    if width <= 0 or height <= 0 or not boxes:
        return thumb
    scale_x = thumb.width / width
    scale_y = thumb.height / height
    draw = ImageDraw.Draw(thumb)
    for box in sorted(boxes, key=lambda item: item["primary"]):
        color = (0, 170, 0) if box["primary"] else (255, 140, 0)
        x1, y1, x2, y2 = box["xyxy"]
        draw.rectangle(
            [x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y],
            outline=color,
            width=3,
        )
    return thumb


def write_review_sheets(records: dict[tuple[str, str], dict]) -> None:
    rows = list(records.values())
    write_contact_sheet(
        [row for row in rows if not row.get("boxes")],
        "misses",
        DETECT / "review_miss.jpg",
    )
    write_contact_sheet(
        [row for row in rows if len(row.get("boxes") or []) >= 2],
        "multi",
        DETECT / "review_multi.jpg",
    )


def write_contact_sheet(records: list[dict], title: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    font = load_font(16)
    small = load_font(12)
    if not records:
        sheet = Image.new("RGB", (900, 80), (255, 255, 255))
        draw = ImageDraw.Draw(sheet)
        draw.text((12, 28), f"{title}: none", fill=(0, 0, 0), font=font)
        sheet.save(dest, quality=85)
        return
    chosen = list(records)
    random.Random(42).shuffle(chosen)
    total = len(chosen)
    chosen = chosen[: SHEET_COLS * SHEET_ROWS]
    header = 28
    width = SHEET_COLS * SHEET_CELL
    height = header + SHEET_ROWS * (SHEET_CELL + SHEET_CAPTION)
    sheet = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    draw.text((4, 4), f"{title}: showing {len(chosen)} of {total}", fill=(0, 0, 0), font=font)
    for index, record in enumerate(chosen):
        column = index % SHEET_COLS
        row_index = index // SHEET_COLS
        x = column * SHEET_CELL
        y = header + row_index * (SHEET_CELL + SHEET_CAPTION)
        boxed = output_path(BOXED, record)
        try:
            with Image.open(boxed) as image:
                thumb = image.convert("RGB")
                thumb.thumbnail((SHEET_CELL - 8, SHEET_CELL - 8), Image.Resampling.LANCZOS)
                thumb = draw_sheet_boxes(thumb, record.get("boxes") or [], record.get("width") or 1, record.get("height") or 1)
                sheet.paste(thumb, (x + 4, y + 4))
        except Exception:
            pass
        caption = f"{record['dataset']} {Path(record['relative_path']).name}"
        draw.text((x + 4, y + SHEET_CELL), caption[:32], fill=(0, 0, 0), font=small)
    sheet.save(dest, quality=85)


def primary_box(record: dict) -> dict | None:
    boxes = record.get("boxes") or []
    for box in boxes:
        if box.get("primary"):
            return box
    if not boxes:
        return None
    return max(boxes, key=lambda box: (box["area"], box["confidence"]))


def crop_primary(image: Image.Image, box: dict) -> Image.Image | None:
    width, height = image.size
    x1, y1, x2, y2 = box["xyxy"]
    box_w = x2 - x1
    box_h = y2 - y1
    x1 = max(0.0, x1 - PAD * box_w)
    y1 = max(0.0, y1 - PAD * box_h)
    x2 = min(float(width), x2 + PAD * box_w)
    y2 = min(float(height), y2 + PAD * box_h)
    left = int(round(x1))
    top = int(round(y1))
    right = int(round(x2))
    bottom = int(round(y2))
    if right <= left or bottom <= top:
        return None
    return image.crop((left, top, right, bottom))


def write_crops() -> None:
    if not MANIFEST.exists():
        raise SystemExit(f"Missing {MANIFEST}. Run detection before --crops.")
    records = load_manifest()
    written = 0
    skipped = 0
    multi_flagged = 0
    skipped_paths = []
    total = len(records)
    ordered = sorted(records.values(), key=lambda row: (row["dataset"], row["relative_path"]))
    for index, record in enumerate(ordered, start=1):
        box = primary_box(record)
        if box is None:
            skipped += 1
            skipped_paths.append(f"{record['dataset']}/{record['relative_path']}")
            continue
        image = load_upright(source_path(record))
        crop = crop_primary(image, box)
        if crop is None:
            skipped += 1
            skipped_paths.append(f"{record['dataset']}/{record['relative_path']}")
            continue
        save_image(crop, output_path(CROPS, record), quality=95)
        written += 1
        if record.get("multi"):
            multi_flagged += 1
        if index % 50 == 0 or index == total:
            print(f"crops {index}/{total} written={written} skipped={skipped}", flush=True)
    summary = {}
    if SUMMARY.exists():
        summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    summary["crops"] = {
        "pad": PAD,
        "written": written,
        "skipped_no_box": skipped,
        "multi_flagged": multi_flagged,
        "skipped_paths": skipped_paths,
    }
    write_summary(summary)
    counts = {key: value for key, value in summary["crops"].items() if key != "skipped_paths"}
    print(json.dumps(counts, indent=2), flush=True)


def main() -> None:
    args = parse_args()
    if args.crops:
        write_crops()
        return
    detect(args.conf, args.iou, max(1, args.batch))


if __name__ == "__main__":
    main()
