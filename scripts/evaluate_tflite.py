import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from guitars.cli import parse_models
from guitars.config import CLASSES, CNN_MEAN, CNN_STD, EXPORTS, IMAGENET_MEAN, IMAGENET_STD, MODEL_TITLES, ROOT
from guitars.metrics import summarize
from guitars.sources import read_manifest

FILES = {
    "base_cnn": "base_cnn_tf/base_cnn_full_integer_quant.tflite",
    "mobilenet_v3_small": "mobilenet_v3_small_tf/mobilenet_v3_small_full_integer_quant.tflite",
    "resnet18": "resnet18_tf/resnet18_full_integer_quant.tflite",
    "vgg16": "vgg16_tf/vgg16_full_integer_quant.tflite",
    "convnext_tiny": "convnext_tiny_tf/convnext_tiny_nchw_full_integer_quant.tflite",
}


def interpreter(path, reference: bool = False):
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    if not reference:
        try:
            model = Interpreter(model_path=str(path))
            model.allocate_tensors()
            model.invoke()
            return model
        except RuntimeError:
            pass
    model = Interpreter(model_path=str(path), experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    model.allocate_tensors()
    return model


def logits(model, image: np.ndarray) -> np.ndarray:
    source, target = model.get_input_details()[0], model.get_output_details()[0]
    scale, zero = source["quantization"]
    model.set_tensor(source["index"], np.clip(np.round(image / scale + zero), -128, 127).astype(np.int8)[None])
    model.invoke()
    scale, zero = target["quantization"]
    return (model.get_tensor(target["index"])[0].astype(np.float32) - zero) * scale


def softmax(values: np.ndarray) -> np.ndarray:
    exp = np.exp(values - values.max())
    return exp / exp.sum()


def main() -> None:
    parser = argparse.ArgumentParser(description="Score full-integer TFLite files on the test split.")
    parser.add_argument("--out", type=Path, default=EXPORTS / "quant_test.json")
    parser.add_argument("--reference", action="store_true", help="use the reference kernels instead of XNNPACK")
    args = parse_models(parser, FILES)

    rows = [row for row in read_manifest() if row["split"] == "test"]
    targets = [CLASSES.index(row["class"]) for row in rows]
    report = []
    for name in args.models:
        size = 128 if name == "base_cnn" else 224
        mean, std = (CNN_MEAN, CNN_STD) if name == "base_cnn" else (IMAGENET_MEAN, IMAGENET_STD)
        model = interpreter(EXPORTS / FILES[name], args.reference)
        probabilities = []
        for row in rows:
            with Image.open(ROOT / row["path"]) as image:
                pixels = np.asarray(image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
            probabilities.append(softmax(logits(model, (pixels - mean) / std)))
        result = summarize(targets, np.stack(probabilities))
        report.append(
            {
                "model": name,
                "title": MODEL_TITLES[name],
                "file": FILES[name],
                "n": result["n"],
                "test_acc": result["acc"],
                "test_macro_f1": result["macro_f1"],
                "per_class": result["per_class"],
            }
        )
        print(f"{name:20} int8 acc {result['acc']:.3f} macro_f1 {result['macro_f1']:.3f}", flush=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
