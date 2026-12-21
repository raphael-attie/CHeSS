"""U-Net with a fixed or a per-image standardization of AIA 193, for the final report.

Left: mean IoU on the test images. Right: share of the 71 named filaments of the community dataset
(Reiss et al. 2024) taken for coronal holes. Lines: mean of the three trainings; dots: each training.

Expects, under the folder given as argument:

    old/<t>_std_unet_s<n>/test_*/scores.json      (~/dev/CHeSS/runs/comparison on the spark)
    new/<t>_stdimg_unet_s<n>/test_*/scores.json   (runs/per_image of the per-image worktrees)
    runs_fixed.csv, runs_per_image.csv            (runs.csv of filament_test.py for each)

Usage: python runs/final_report/normalization_figure.py <folder>   writes normalization_scores.png next to this script.
"""

import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).parent
SETS = [("union", "STRIDE union"), ("spoca_pruned", "STRIDE pruned SPoCA"), ("acwe112", "ACWE, 112 images")]
KINDS = [("Fixed standardization", "old", "std", "runs_fixed.csv", "#257de0"),
         ("Per-image standardization", "new", "stdimg", "runs_per_image.csv", "#e8590c")]


def panel(ax, scores, title, ylabel, ylim, fmt):
    ax.set_title(title, fontsize=9, loc="left")
    width = 0.3
    for i, (kind, *_, colour) in enumerate(KINDS):
        x = np.arange(len(SETS)) + (i - 0.5) * (width + 0.04)
        means = [np.mean(scores[name, kind]) for name, _ in SETS]
        ax.hlines(means, x - width / 2, x + width / 2, color=colour, linewidth=2.5, label=kind, zorder=2)
        for xi, (name, _) in zip(x, SETS):
            values = scores[name, kind]
            ax.scatter(np.full(len(values), xi), values, s=22, color=colour, edgecolor="white", linewidth=0.8, zorder=3)
            ax.text(xi, max(values) + (ylim[1] - ylim[0]) * 0.025, fmt.format(np.mean(values)), ha="center", va="bottom",
                    fontsize=7.5, color="#333333")
    ax.set_xticks(np.arange(len(SETS)), [label for _, label in SETS], fontsize=8)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_ylim(*ylim)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)


def main(root):
    root = Path(root)
    iou, filaments = {}, {}
    for kind, folder, tag, runs_csv, _ in KINDS:
        runs = pd.read_csv(root / runs_csv).set_index("run")
        for name, _ in SETS:
            files = [glob.glob(str(root / f"{folder}/{name}_{tag}_unet_s{s}/test_*/scores.json"))[0] for s in range(3)]
            iou[name, kind] = [json.load(open(f))["mean_iou"] for f in files]
            filaments[name, kind] = [runs.loc[f"{name}_{tag}_unet_s{s}", "filaments_percent"] for s in range(3)]
            print(f"{name:13s} {kind:26s} IoU {np.mean(iou[name, kind]):.3f}  filaments {np.mean(filaments[name, kind]):.1f} %")

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
    panel(left, iou, "Agreement with the targets (higher is better)", "Mean IoU on the test images", (0.45, 0.80), "{:.3f}")
    panel(right, filaments, "Filament test (lower is better)", "Named filaments taken for coronal holes (%)", (0, 40), "{:.0f} %")
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(HERE / "normalization_scores.png", dpi=200)


if __name__ == "__main__":
    main(sys.argv[1])
