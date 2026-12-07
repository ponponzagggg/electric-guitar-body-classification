import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from guitars.config import CLASSES, TOMLEE, TOMLEE_CROPS
from guitars.sources import list_images

DETECTOR = "yolov8s-worldv2.pt"
PAD = 0.04


def largest_box(result) -> tuple[float, float, float, float] | None:
    if result.boxes is None or len(result.boxes) == 0:
        return None
    boxes = result.boxes.xyxy.cpu().numpy()
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return tuple(float(value) for value in boxes[int(areas.argmax())])


def padded(box, width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    dx, dy = PAD * (x2 - x1), PAD * (y2 - y1)
    return (
        round(max(0.0, x1 - dx)),
        round(max(0.0, y1 - dy)),
        round(min(float(width), x2 + dx)),
        round(min(float(height), y2 + dy)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Crop the largest detected guitar from each Tom Lee photo.")
    parser.add_argument("--source", type=Path, default=TOMLEE)
    parser.add_argument("--out", type=Path, default=TOMLEE_CROPS)
    parser.add_argument("--conf", type=float, default=0.01)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    from ultralytics import YOLOWorld

    detector = YOLOWorld(DETECTOR)
    detector.set_classes(["guitar"])
    report = {"written": 0, "multi": 0, "missed": []}
    for name in CLASSES:
        for path in list_images(args.source / name)[: args.limit]:
            with Image.open(path) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
            result = detector.predict(np.asarray(image)[:, :, ::-1].copy(), conf=args.conf, iou=0.5, imgsz=640, verbose=False)[0]
            box = largest_box(result)
            if box is None:
                report["missed"].append(f"{name}/{path.name}")
                continue
            report["multi"] += int(len(result.boxes) > 1)
            target = args.out / name / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            image.crop(padded(box, *image.size)).save(target, quality=95)
            report["written"] += 1
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "crops.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value if key != "missed" else len(value) for key, value in report.items()}))


if __name__ == "__main__":
    main()
