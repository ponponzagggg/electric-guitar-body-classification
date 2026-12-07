import json
from statistics import mean

import torch

from guitars.config import RESULTS, run_dir
from guitars.engine import cnn_config, finetune_config, score_saved, train

TUNE = RESULTS / "tune"
SEARCH_MODELS = ("mobilenet_v3_small", "resnet18")
CONFIRM_MODELS = ("vgg16", "convnext_tiny")
CNN_TRIALS = {"long_lr1e-3": 1e-3, "long_lr3e-4": 3e-4}
FINETUNE_TRIALS = {
    "crop0.85": {"crop_scale": (0.85, 1.0)},
    "tune_lr3e-5": {"tune_lr": 3e-5},
    "tune_lr3e-4": {"tune_lr": 3e-4},
}


def best_val(out) -> float:
    return json.loads((out / "metrics.json").read_text(encoding="utf-8"))["best_val_macro_f1"]


def run_once(config, out, device) -> None:
    if (out / "metrics.json").exists():
        print(f"keeping {out}", flush=True)
        return
    print(f"=== {config.model} {out.name} ===", flush=True)
    train(config, out, device)


def tune_cnn(device) -> dict:
    trials = {}
    for name, lr in CNN_TRIALS.items():
        out = TUNE / "base_cnn" / "aug" / name
        run_once(cnn_config(True, epochs=20, patience=6, lr=lr, score_test=False), out, device)
        trials[name] = best_val(out)
    chosen = max(trials, key=trials.get)
    tested = score_saved(TUNE / "base_cnn" / "aug" / chosen, "base_cnn", device)
    return {"trials": trials, "chosen": chosen, "test_acc": tested["test_acc"], "test_macro_f1": tested["test_macro_f1"]}


def tune_finetune(device) -> dict:
    trials = {"baseline": {model: best_val(run_dir(model, True)) for model in SEARCH_MODELS}}
    for name, overrides in FINETUNE_TRIALS.items():
        trials[name] = {}
        for model in SEARCH_MODELS:
            out = TUNE / model / "aug" / name
            run_once(finetune_config(model, True, score_test=False, **overrides), out, device)
            trials[name][model] = best_val(out)
    chosen = max(trials, key=lambda name: mean(trials[name].values()))
    result = {"trials": trials, "chosen": chosen, "test": {}}
    if chosen == "baseline":
        return result
    for model in SEARCH_MODELS + CONFIRM_MODELS:
        out = TUNE / model / "aug" / chosen
        run_once(finetune_config(model, True, **FINETUNE_TRIALS[chosen]), out, device)
        tested = score_saved(out, model, device)
        result["test"][model] = {key: tested[key] for key in ("best_val_macro_f1", "test_acc", "test_macro_f1")}
    return result


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary = {"cnn": tune_cnn(device), "finetune": tune_finetune(device)}
    TUNE.mkdir(parents=True, exist_ok=True)
    (TUNE / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
