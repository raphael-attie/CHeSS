"""Figure of the final report: one typical test image per set of targets, with its target and prediction.

Three panels: the STRIDE union and the STRIDE pruned SPoCA targets on the same date, and an
ACWE mask on one of its own test dates, each with the prediction of the network trained on
it (first seed, AIA 193 alone). The STRIDE date is the test image whose IoU, averaged over
the two sets, is the closest to the median; the ACWE image likewise.

Usage, from the repository root, on the machine that has the runs and the caches:
    CUDA_VISIBLE_DEVICES= python runs/final_report/example_figure.py [--res-block] [--acwe acwe112]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from UNet import compare  # noqa: E402
from UNet.predict import draw  # noqa: E402

LABELS = {"union_c0.8": "STRIDE union", "spoca_pruned_c0.8": "STRIDE pruned SPoCA", "acwe": "ACWE", "acwe112": "ACWE"}


def typical(runs):
    """Index of the test image whose IoU, averaged over the runs, is the closest to the median."""
    iou = np.mean([run["metrics"].iou for run in runs], axis=0)
    return int(np.argmin(np.abs(iou - np.median(iou))))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--res-block", action="store_true", help="show the Res-UNet instead of the U-Net")
    parser.add_argument("--acwe", default="acwe", choices=("acwe", "acwe112"), help="ACWE runs to show")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "example_segmentations.png")
    args = parser.parse_args()

    runs = compare.load_runs(Path("runs/comparison"))
    first = {
        targets: min(compare.select(runs, targets, args.res_block), key=lambda run: run["seed"])
        for targets in ("union_c0.8", "spoca_pruned_c0.8", args.acwe)
    }
    stride = typical([first["union_c0.8"], first["spoca_pruned_c0.8"]])
    chosen = {"union_c0.8": stride, "spoca_pruned_c0.8": stride, args.acwe: typical([first[args.acwe]])}

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), constrained_layout=True)
    for ax, (targets, run) in zip(axes, first.items()):
        i = chosen[targets]
        names, images, masks = compare.test_images(run)
        probabilities = np.load(run["test_dir"] / "predictions.npz")["probabilities"]
        draw(ax, images[i], masks[i], probabilities[i].astype(np.float32))
        date = names[i][:10].replace("_", "-")
        ax.set_title(f"{LABELS[targets]}, {date}\nIoU {run['metrics'].iou[i]:.2f}   boundary F1 {run['metrics'].boundary_f1[i]:.2f}")
        print(targets, names[i], f"IoU {run['metrics'].iou[i]:.3f}, median of the set {run['metrics'].iou.median():.3f}")
    fig.savefig(args.output, dpi=130, bbox_inches="tight", pad_inches=0.4)  # margins around the titles


if __name__ == "__main__":
    main()
