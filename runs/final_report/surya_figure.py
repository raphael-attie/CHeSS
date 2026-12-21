"""Mean IoU of the U-Net, the Res-UNet and Surya on the test images, for the final report (Surya section).

Lines: mean of the trainings of each model; dots: each training. All scores use the test images that
Surya was scored on (60 ACWE images, 22 STRIDE images), on the 512 x 512 grid of the U-Net.

Expects copies of the per-image score files under the folder given as argument:

    wsl/<Surya run>/test_best-val_iou/scored/metrics.csv           (~/dev/surya_workshop/runs_chess on wsl)
    spark/comparison_all/<run>/test_*/metrics.csv                  (~/dev/CHeSS/runs/comparison on the spark)
    spark/resunet_fixed/<run>/test_*/metrics.csv                   (~/dev/CHeSS/runs/resunet_fixed on the spark)

Usage: python runs/final_report/surya_figure.py <folder>   writes surya_scores.png next to this script.
"""

import csv
import glob
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).parent
SETS = [("union", "stride_c0.8_union", "STRIDE union"),
        ("spoca_pruned", "stride_c0.8_spoca_pruned", "STRIDE pruned SPoCA"),
        ("acwe112", "acwe_acwe", "ACWE, 112 images")]
MODELS = [("U-Net", "#257de0"), ("Res-UNet", "#f47230"), ("Surya, first round", "#00b894"), ("Surya, second round", "#f2a600")]


def per_image_iou(path):
    with open(path) as f:
        return {row["date"]: float(row["iou"]) for row in csv.DictReader(f)}


def main(root):
    root = Path(root)
    scores = {}  # (set, model) -> mean IoU of each training
    for name, surya, _ in SETS:
        first = [per_image_iou(root / f"wsl/{surya}_s42/test_best-val_iou/scored/metrics.csv")]
        second = [per_image_iou(root / f"wsl/{surya}_t2_s{s}/test_best-val_iou/scored/metrics.csv") for s in (0, 1)]
        dates = set(first[0])
        nets = {}
        for model, folder, arch in (("U-Net", "comparison_all", "unet"), ("Res-UNet", "resunet_fixed", "resunet")):
            nets[model] = [per_image_iou(glob.glob(str(root / f"spark/{folder}/{name}_std_{arch}_s{s}/test_*/metrics.csv"))[0]) for s in range(3)]
        for model, runs in (("U-Net", nets["U-Net"]), ("Res-UNet", nets["Res-UNet"]), ("Surya, first round", first), ("Surya, second round", second)):
            assert all(dates <= set(r) for r in runs), (name, model)
            scores[name, model] = [np.mean([r[d] for d in dates]) for r in runs]
            print(f"{name:13s} {model:20s} images {len(dates)}  mean {np.mean(scores[name, model]):.3f}  trainings " + ", ".join(f"{v:.3f}" for v in scores[name, model]))

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    width = 0.17
    for i, (model, colour) in enumerate(MODELS):
        x = np.arange(len(SETS)) + (i - 1.5) * (width + 0.02)
        means = [np.mean(scores[name, model]) for name, _, _ in SETS]
        ax.hlines(means, x - width / 2, x + width / 2, color=colour, linewidth=2.5, label=model, zorder=2)
        for xi, (name, _, _) in zip(x, SETS):
            values = scores[name, model]
            ax.scatter(np.full(len(values), xi), values, s=22, color=colour, edgecolor="white", linewidth=0.8, zorder=3)
            ax.text(xi, max(values) + 0.008, f"{np.mean(values):.3f}", ha="center", va="bottom", fontsize=7.5, color="#333333")
    ax.set_xticks(np.arange(len(SETS)), [label for _, _, label in SETS])
    ax.set_ylabel("Mean IoU on the test images")
    ax.set_ylim(0.45, 0.77)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, ncol=4, fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.12), handlelength=1.2, columnspacing=1.0)
    fig.tight_layout()
    fig.savefig(HERE / "surya_scores.png", dpi=200)


if __name__ == "__main__":
    main(sys.argv[1])
