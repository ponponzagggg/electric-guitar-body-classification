from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw" / "datasets"
TOMLEE = DATA / "raw" / "Tomlee_dataset"
TOMLEE_CROPS = DATA / "processed" / "crops" / "tomlee"
SPLITS = DATA / "splits"
MANIFEST = SPLITS / "manifest.csv"
RESULTS = ROOT / "results"
EXPORTS = RESULTS / "device_bench"

CLASSES = ("stratocaster", "telecaster", "les_paul", "sg", "superstrat", "offset")
CLASS_TITLES = {
    "stratocaster": "Stratocaster",
    "telecaster": "Telecaster",
    "les_paul": "Les Paul",
    "sg": "SG",
    "superstrat": "Superstrat",
    "offset": "Offset",
}
MODEL_TITLES = {
    "base_cnn": "Base CNN",
    "mobilenet_v3_small": "MobileNetV3-Small",
    "resnet18": "ResNet-18",
    "vgg16": "VGG-16",
    "convnext_tiny": "ConvNeXt-Tiny",
}
MODELS = tuple(MODEL_TITLES)

SEED = 42
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CNN_MEAN = (0.5, 0.5, 0.5)
CNN_STD = (0.5, 0.5, 0.5)


def run_dir(model: str, augment: bool = False) -> Path:
    return RESULTS / "aug" / model if augment else RESULTS / model
