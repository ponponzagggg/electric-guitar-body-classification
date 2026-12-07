import argparse
import json

import torch

from guitars.cli import parse_models
from guitars.config import MODELS, RESULTS, run_dir
from guitars.engine import cnn_config, finetune_config, train


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one or more guitar body classifiers.")
    parser.add_argument("--augment", action="store_true", help="crop, flip, colour jitter and rotation instead of flip only")
    parser.add_argument("--force", action="store_true", help="overwrite an existing best.pt")
    args = parse_models(parser, MODELS)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device}", flush=True)
    summary = []
    for name in args.models:
        out = run_dir(name, args.augment)
        if (out / "best.pt").exists() and not args.force:
            print(f"keeping {out / 'best.pt'}", flush=True)
            continue
        config = cnn_config(args.augment) if name == "base_cnn" else finetune_config(name, args.augment)
        print(f"=== {name} ===", flush=True)
        summary.append(train(config, out, device))
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if summary:
        target = (RESULTS / "aug" if args.augment else RESULTS) / "train_summary.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
