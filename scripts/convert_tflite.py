import argparse
import json
import subprocess
import sys

import numpy as np

from guitars import models
from guitars.cli import parse_models
from guitars.config import EXPORTS

CONVERTIBLE = ("base_cnn", "mobilenet_v3_small", "resnet18", "vgg16", "convnext_tiny")
SAVED_MODEL_ONLY = {"vgg16"}


def onnx_path(name: str):
    return EXPORTS / (f"{name}_nchw.onnx" if name == "convnext_tiny" else f"{name}.onnx")


def onnx2tf(name: str, quantize: bool) -> None:
    mean, std = models.normalization(name)
    command = [sys.executable, "-m", "onnx2tf", "-i", str(onnx_path(name)), "-o", str(EXPORTS / f"{name}_tf"), "-v", "error"]
    if quantize:
        command += ["-oiqt", "-qt", "per-channel", "-iqd", "int8", "-oqd", "int8"]
        command += ["-cind", "input", str(EXPORTS / f"{name}_calib.npy"), json.dumps([[[list(mean)]]]), json.dumps([[[list(std)]]])]
    else:
        command += ["-osd"]
    if name == "convnext_tiny":
        command += ["-dsm", "-rtpo", "Erf", "GeLU"]
    print(" ".join(command), flush=True)
    subprocess.run(command, check=True)


def quantize_saved_model(name: str) -> None:
    import tensorflow as tf

    mean, std = (np.array(values, dtype=np.float32).reshape(1, 1, 1, 3) for values in models.normalization(name))
    calibration = (np.load(EXPORTS / f"{name}_calib.npy") - mean) / std

    def representative():
        for image in calibration.astype(np.float32):
            yield [image[None]]

    converter = tf.lite.TFLiteConverter.from_saved_model(str(EXPORTS / f"{name}_tf"))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    out = EXPORTS / f"{name}_tf" / f"{name}_full_integer_quant.tflite"
    out.write_bytes(converter.convert())
    print(f"{out.name} {out.stat().st_size / 1e6:.1f} MB", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert exported ONNX graphs to full-integer TFLite.")
    for name in parse_models(parser, CONVERTIBLE).models:
        if name in SAVED_MODEL_ONLY:
            onnx2tf(name, quantize=False)
            quantize_saved_model(name)
        else:
            onnx2tf(name, quantize=True)


if __name__ == "__main__":
    main()
