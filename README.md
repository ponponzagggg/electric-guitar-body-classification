# Real-Time Electric Guitar Body-Shape Classification on Android

AIST4010 course project (Fall 2026), Thanapon Maiseaumsook (1155198036).

The project trains image classifiers that name the body-shape family of the single guitar in a camera frame, converts them to 8-bit TensorFlow Lite, and runs them in an Android camera app on an OPPO Reno10 (MediaTek Dimensity 7050). When the top softmax probability is below 0.9 the app shows "Unknown" instead of a guess.

Six classes: **Stratocaster, Telecaster, Les Paul, SG, Superstrat, Offset** (Jazzmaster and Jaguar).

![App frames](report/figures/app_frames.png)

## Results

Public test split: 450 images, 75 per class, never used for training or model selection.

| Model | Params | Test acc. | Macro-F1 | Int8 acc. | Phone CPU fp32 | Phone NPU int8 |
|---|---:|---:|---:|---:|---:|---:|
| Base CNN (scratch, 128 px) | 0.24 M | 0.558 | 0.557 | 0.562 | 1.76 ms | 2.92 ms |
| MobileNetV3-Small | 1.5 M | 0.922 | 0.922 | 0.267 | 4.21 ms | failed |
| ResNet-18 | 11.2 M | 0.940 | 0.940 | 0.938 | 16.12 ms | 7.41 ms |
| VGG-16 | 134.3 M | 0.944 | 0.944 | 0.953 | 119.92 ms | 36.08 ms |
| ConvNeXt-Tiny | 27.8 M | **0.971** | **0.971** | 0.953 | 263.50 ms | failed |

Latency is the LiteRT `benchmark_litert_model` mean of 5 runs after 5 warm-up runs, model only. On 667 photos I took at Tom Lee Music stores (never used in training), accuracy falls to 0.52 to 0.61, as shown in the [report](report/final_report.pdf).

## Repository layout

```
src/guitars/          Python package
  config.py           paths, class list, seeds, normalization constants
  sources.py          raw dataset readers, label aliases, pixel hashing
  split.py            deduplication and the frozen train/val/test split
  data.py             PyTorch datasets and transforms
  models.py           Base CNN and the four ImageNet backbones
  engine.py           training loop, two-phase fine-tuning, test scoring
  metrics.py          confusion matrix, macro-F1, coverage at a threshold
scripts/              command-line entry points (see below)
data/splits/          manifest.csv and summary.json of the frozen split
results/              metrics, histories, confusion matrices, benchmarks
notebooks/            data and result analysis notebooks
android/guitar/       Kotlin camera app (CameraX + TensorFlow Lite)
report/               final report (LaTeX source, figures, PDF)
docs/                 proposal, milestone, slides, demo video, AI-use notes
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -r requirements.txt
pip install -e .
```

The int8 conversion runs in a separate environment because `onnx2tf` and TensorFlow pin their own NumPy and protobuf versions:

```bash
pip install -r requirements-export.txt
pip install -e .
```

## Data

The training data comes from 13 public Roboflow Universe exports plus Christian Werner's guitar archive. Download each export in the format below and extract it to `data/raw/datasets/<id>/files/`.

| Id | Source | Format | Images | Used rows |
|---:|---|---|---:|---:|
| 1 | `swleeyg-gmail-com/guitar-boogie-2` | folder | 2,111 | 986 |
| 2 | Werner archive ([blog](https://www.christianwerner.net/tech/Guitar-classification-revisited/)) | folder | 8,500 | 4,801 |
| 3 | `felipe-zx8mw/guitars-classification` | folder | 6,562 | 3,921 |
| 4 | `university-of-washington-4vqde/guitars-recognition-system` | folder | 3,602 | 2,159 |
| 5 | `gilded-6esmg/gilded` | folder | 1,893 | not used |
| 6 | `swleeyg-gmail-com/guitar-boogie` | YOLOv8 | 2,428 | 144 |
| 7 | `yolov10new/gt-type-detection` | YOLOv8 | 2,203 | 1,002 |
| 8 | `guitars/guitar-detection-2.0` | YOLOv8 | 1,057 | 0 |
| 9 | `guitar-identifier/shape-model-identifier` | YOLOv8 | 603 | 452 |
| 10 | `aiapplied/classification_electric_guitar` | folder | 284 | 74 |
| 11 | `aiapplied/object_guitar` | YOLOv8 | 137 | 85 |
| 12 | `my-projects-iht7n/common-electric-guitar-model-classifier` | YOLOv8 | 104 | 20 |
| 13 | `uninorte-g08zd/guitarra` | YOLOv8 | 90 | 54 |

Set 5 was dropped because its folder names break extraction on Windows and many of its photos cut off the body. Set 8 contributes nothing after the label rules below.

`scripts/build_split.py` turns the raw folders into `data/splits/manifest.csv`:

1. Folder names and YOLO class names are mapped to the six families through `sources.ALIASES`. Jazzmaster and Jaguar become Offset. Pickup-layout boxes are ignored.
2. Exact pixel duplicates (SHA-256 of decoded pixels) are grouped. A group is kept only when it has one unambiguous label, and YOLO images must contain exactly one body box.
3. Validation and test take 75 YOLO-boxed photos per class with seed 42. Only 18 boxed Offset photos survive, so 137 of the 150 Offset evaluation photos are folder-labelled photos from sets 1 and 2.
4. Everything else goes to training: 12,798 images, with Superstrat at 315.

Rebuilding the split gives the committed manifest row for row (`holdout_id` 38cc8aad...).

The Tom Lee store photos (667 Canon EOS 5D Mark II JPEGs, labelled with `scripts/label_tomlee.py`) live in `data/raw/Tomlee_dataset/<class>/` and are used only for evaluation.

## Reproducing the results

```bash
python scripts/build_split.py                    # frozen split
python scripts/train.py                          # five models, flip-only augmentation
python scripts/train.py --augment                # crop, flip, colour, rotation ablation
python scripts/tune.py                           # validation search on the augmented runs
python scripts/evaluate.py test                  # scores and 0.8 / 0.9 threshold coverage
python scripts/evaluate.py tomlee                # Tom Lee store photos
python scripts/crop_guitars.py                   # YOLO-World crops of the store photos
python scripts/evaluate.py tomlee_crops
python scripts/gradcam.py vgg16
python scripts/bench_gpu.py
python scripts/make_figures.py

python scripts/export_onnx.py                    # export environment from here on
python scripts/convert_tflite.py
python scripts/evaluate_tflite.py
powershell scripts/bench_phone.ps1               # needs adb and the LiteRT benchmark binary on the phone
```

Training settings:

| | Base CNN | Fine-tuned backbones |
|---|---|---|
| Input | 128 x 128, mean/std 0.5 | 224 x 224, ImageNet mean/std |
| Optimizer | Adam, lr 1e-3 | AdamW, weight decay 1e-4 |
| Schedule | up to 12 epochs, patience 3 | head only: lr 1e-3, up to 4 epochs, patience 2; then all layers: lr 1e-4, up to 10 epochs, patience 3 |
| Batch | 64 | 64 / 32 / 8 / 8 (MobileNet / ResNet / VGG / ConvNeXt) |
| Loss | class-weighted cross-entropy, `w_c = N / (6 n_c)` | same |
| Selection | best validation macro-F1 | same |

Re-scoring the saved checkpoints with this code reproduces every float test number and confusion matrix in the table. Retraining gives close but not identical curves (Base CNN epoch-1 validation accuracy 0.282 against 0.304 in the saved log) because some cuDNN kernels are non-deterministic. The checkpoints were trained on an RTX 3060 Laptop GPU.

`evaluate_tflite.py` reproduces `quant_test.json` for Base CNN, MobileNetV3-Small, ResNet-18 and VGG-16. MobileNetV3-Small's int8 graph cannot be prepared by XNNPACK, so the script falls back to the reference kernels for it. With XNNPACK, ConvNeXt-Tiny scores 0.942 instead of the stored 0.953; `--reference` forces the reference kernels, which are slow for the larger models. The phone script `bench_phone.ps1` was rebuilt from the flags recorded in `results/device_bench/bench_mean.txt`.

## Android app

`android/guitar` is a single-activity CameraX app. Each 1280 x 720 YUV frame is rotated upright, resized to the model input, normalized and quantized to int8 in Kotlin (`Preprocess.kt`), then run through TensorFlow Lite with the NNAPI delegate, falling back to the CPU (`Model.kt`). A drop-down switches between the four int8 models, and the Record button saves a screen recording to `Movies/Guitar`.

Copy the int8 files from `results/device_bench/*_tf/` into `android/guitar/app/src/main/assets/models/` as `base_cnn.tflite`, `mobilenet_v3_small.tflite`, `resnet18.tflite` and `vgg16.tflite`, then build with Android Studio or `gradlew assembleDebug`.

## Model files

Weights are not in git. The course submission archive contains:

| File | Size |
|---|---:|
| `results/base_cnn/best.pt` | 0.9 MB |
| `results/mobilenet_v3_small/best.pt` | 5.9 MB |
| `results/resnet18/best.pt` | 42.7 MB |
| `results/convnext_tiny/best.pt` | 106.2 MB |
| `results/device_bench/*_tf/*_full_integer_quant.tflite` (all five int8 files) | 169 MB |

The VGG-16 PyTorch checkpoint (512 MB) is left out for size; its int8 file, which the app runs, is included. `python scripts/train.py vgg16` retrains it.

## Report

The final report is in [report/final_report.pdf](report/final_report.pdf) and its source in [report/final_report.tex](report/final_report.tex). The milestone and proposal are in `docs/`.
