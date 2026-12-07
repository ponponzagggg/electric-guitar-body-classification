import argparse
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from guitars import models
from guitars.cli import parse_models
from guitars.config import MODELS, RESULTS, ROOT, TOMLEE, TOMLEE_CROPS
from guitars.data import build_transform, split_images, tomlee_images
from guitars.engine import predict
from guitars.metrics import summarize

THRESHOLDS = (0.8, 0.9)


def dataset_for(name: str, model: str):
    size = models.input_size(model)
    transform = build_transform(size, *models.normalization(model))
    if name == "test":
        return split_images("test", transform)
    return tomlee_images(transform, TOMLEE_CROPS if name == "tomlee_crops" else TOMLEE)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score saved checkpoints on the public test split or the Tom Lee store photos.")
    parser.add_argument("dataset", choices=("test", "tomlee", "tomlee_crops"))
    parser.add_argument("--workers", type=int, default=4)
    args = parse_models(parser, MODELS)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = RESULTS / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    report, arrays = {}, {}
    for name in args.models:
        images = dataset_for(args.dataset, name)
        loader = DataLoader(images, batch_size=32, num_workers=args.workers)
        targets, probabilities = predict(models.load(name, device=device), loader, device)
        report[name] = summarize(targets, probabilities)
        report[name]["thresholds"] = {str(t): summarize(targets, probabilities, t) for t in THRESHOLDS}
        for t in THRESHOLDS:
            report[name]["thresholds"][str(t)].pop("per_class")
            report[name]["thresholds"][str(t)].pop("confusion")
        arrays[name] = probabilities
        print(f"{name:20} acc {report[name]['acc']:.3f} macro_f1 {report[name]['macro_f1']:.3f}", flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    paths = [str(path.relative_to(ROOT).as_posix()) for path, _ in images.items]
    np.savez_compressed(out / f"{args.dataset}_probabilities.npz", targets=targets, paths=np.array(paths), **arrays)
    (out / f"{args.dataset}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
