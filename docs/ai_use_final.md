# AIST4010 final report: use of AI tools

Thanapon Maiseaumsook, 1155198036

## Tools

- **Cursor** during development (data preparation, training scripts, milestone drafts). See `docs/ai_use.txt` and the `Co-authored-by: Cursor` commit trailer.
- **Kiro (Claude)** for the final submission.

## What Kiro did

- Restructured the Python code into the `src/guitars` package and the `scripts/` entry points, and removed the comments. Rebuilding the split and re-scoring every saved checkpoint with the new code gives the same manifest and the same test numbers.
- Wrote `scripts/evaluate.py`, `gradcam.py`, `make_figures.py`, `crop_guitars.py`, `export_onnx.py`, `convert_tflite.py`, `evaluate_tflite.py` and `bench_phone.ps1`, which replace the earlier one-off scripts.
- Ran these from the existing checkpoints: the Tom Lee store-photo evaluation, the confidence-threshold analysis, the crop and multi-guitar breakdown, Grad-CAM for VGG-16, and the int8 re-scoring checks. No model was retrained for the report.
- Drafted `report/final_report.tex` and `README.md` from the logged results and the proposal, milestone and slides.

## What came from me

- The project idea, the scope, the class list, and the choice of datasets and models.
- The Tom Lee photographs and their labels.
- Running the training, the int8 conversion and the phone benchmarks that produced the logs in `results/`, with Cursor's help on the code.
- Testing the Android app in the store and recording the demo.
- The presentation.

## Graded version

Grade `final_report.pdf`. My own version is `final_report_own.pdf`.
