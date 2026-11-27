"""Redraw the milestone figure from the saved metrics. Does not retrain."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MOB = ROOT / "results" / "mobilenet_v3_small"
SCR = ROOT / "results" / "scratch_cnn"
LABELS = ["Strat", "Tele", "LP", "SG", "Offset"]


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    mob_h = load(MOB / "history.json")
    scr_h = load(SCR / "history.json")
    mob_m = load(MOB / "metrics.json")
    scr_m = load(SCR / "metrics.json")
    print("mobilenet stages", [row["stage"] for row in mob_h].count("head"), "head;",
          [row["stage"] for row in mob_h].count("finetune"), "finetune")
    print("scratch epochs", len(scr_h))

    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.28), gridspec_kw={"width_ratios": [1.05, 1, 1]})
    ax = axes[0]
    ax.plot(range(1, len(mob_h) + 1), [row["val_accuracy"] for row in mob_h], color="#1d4e89", lw=1.4, label="MobileNet")
    ax.plot(range(1, len(scr_h) + 1), [row["val_accuracy"] for row in scr_h], color="#b45309", lw=1.4, label="Scratch CNN")
    ax.set_ylim(0, 1)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy")
    ax.set_title("Validation accuracy")
    ax.legend(frameon=False, fontsize=7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for axis, metrics, title in (
        (axes[1], mob_m, "MobileNetV3-Small"),
        (axes[2], scr_m, "Scratch CNN"),
    ):
        matrix = np.array(metrics["confusion_matrix"], dtype=float)
        axis.imshow(matrix, cmap="Blues")
        axis.set_title(title)
        axis.set_xticks(range(5), LABELS, fontsize=7)
        axis.set_yticks(range(5), LABELS, fontsize=7)
        axis.set_xlabel("Predicted")
        if axis is axes[1]:
            axis.set_ylabel("True")
        peak = matrix.max() or 1
        for row in range(5):
            for col in range(5):
                value = int(matrix[row, col])
                color = "white" if value > peak * 0.55 else "black"
                axis.text(col, row, str(value), ha="center", va="center", fontsize=6.5, color=color)

    fig.tight_layout(pad=0.35)
    dest = ROOT / "results" / "figure_results.pdf"
    fig.savefig(dest)
    fig.savefig(dest.with_suffix(".png"), dpi=160)
    print("wrote", dest)


if __name__ == "__main__":
    main()
