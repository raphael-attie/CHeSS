"""ROC and precision-recall curves of the trained networks on their test sets, for the final report.

Every evaluated run kept the probability of each pixel of its test images (predictions.npz).
Sweeping the threshold from 1 to 0 over the pixels of the solar disk, all test images pooled,
gives for each run:

    recall (true positive rate)   share of the target pixels that are marked
    false positive rate           share of the other disk pixels that are marked
    precision                     share of the marked pixels that are in the target

The U-Net runs are those of runs/comparison, the Res-UNet runs those of runs/resunet_fixed
(corrected residual blocks). Output, in runs/final_report:

    roc_curves.npz    the curves of every run, on the grid of thresholds
    roc_scores.csv    area under the ROC curve, average precision and the point at 0.5
    roc_targets.png   AIA 193 alone: one curve per set of targets and network (mean of the three trainings)
    roc_hmi.png       U-Net on the STRIDE sets, with and without the HMI magnetogram

Usage, from the repository root on the spark:
    CUDA_VISIBLE_DEVICES= PYTHONPATH=. python runs/final_report/roc_curves.py
"""

from pathlib import Path

import astropy.units as u
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from astropy.constants import R_sun  # noqa: E402
from astropy.coordinates import get_sun  # noqa: E402
from astropy.time import Time  # noqa: E402

from UNet import compare  # noqa: E402

HERE = Path(__file__).parent
# Evenly spaced in logit from 1e-7 to 1 - 1e-7, with 0 and 1 at the ends and 0.5 in the middle: most
# pixels have a probability very close to 0 or to 1, where a linear grid would lump them together.
THRESHOLDS = np.concatenate([[0], 1 / (1 + np.exp(-np.linspace(-16, 16, 1601))), [1]])
HALF = len(THRESHOLDS) // 2  # index of the threshold 0.5
ROC_MAX = 0.2  # the ROC panel stops at this false positive rate
ARCSEC_PER_PIXEL = 4.0  # 512 x 512 grid of the networks, centred on the disk
SETS = {"union_c0.8": "STRIDE union", "spoca_pruned_c0.8": "STRIDE pruned SPoCA", "acwe112": "ACWE, 112 images"}
COLOURS = {"union_c0.8": "#12a879", "spoca_pruned_c0.8": "#6a4ce2", "acwe112": "#e0443e"}


def disk_masks(names, size):
    """Pixels inside the solar disk of each image, from the apparent radius of the Sun at its date."""
    dates = Time([f"{n[:4]}-{n[5:7]}-{n[8:10]}T{n[12:14]}:{n[15:17]}" for n in names])
    radius = np.arcsin(R_sun / get_sun(dates).distance).to_value(u.arcsec) / ARCSEC_PER_PIXEL
    yy, xx = np.indices((size, size)) - (size - 1) / 2
    return np.hypot(yy, xx)[None] < radius[:, None, None]


def curves(run, cache={}):
    """Counts of marked pixels above each threshold, in and out of the target, on the disk."""
    key = (run["targets"].replace("112", ""), run["inputs"][0])
    if key not in cache:  # the test images of a set do not depend on the network nor on the seed
        names, _, masks = compare.test_images(run)
        cache[key] = names, masks > 0.5, disk_masks(names, masks.shape[-1])
    names, masks, disk = cache[key]
    with np.load(run["test_dir"] / "predictions.npz") as file:
        assert list(file["names"]) == list(names)
        probabilities = file["probabilities"].astype(np.float32)
    above = []
    for selection in (masks & disk, ~masks & disk):
        counts = np.histogram(probabilities[selection], bins=THRESHOLDS)[0]
        above.append(np.append(counts[::-1].cumsum()[::-1], 0))  # pixels at or above each threshold
    true_positives, false_positives = above
    return true_positives, false_positives, int((masks & disk).sum()), int((~masks & disk).sum())


def main():
    runs = [run for run in compare.load_runs(Path("runs/comparison")) if not run["res_block"] and run["inputs"][1]]
    runs += compare.load_runs(Path("runs/resunet_fixed"))
    runs = [run for run in runs if run["targets"] in SETS]
    rows, saved = [], {}
    for run in runs:
        tp, fp, positives, negatives = curves(run)
        recall, fpr = tp / positives, fp / negatives
        precision = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 1.0)
        half = HALF
        network = compare.ARCHITECTURES[run["res_block"]][0]
        name = f"{run['targets']}|{network}|{'hmi' if run['inputs'][0] else 'aia'}|{run['seed']}"
        saved[name] = np.stack([recall, fpr, precision])
        rows.append(
            {
                "targets": run["targets"], "network": network, "hmi": run["inputs"][0], "seed": run["seed"],
                "target_share_of_disk": positives / (positives + negatives),
                "roc_auc": -np.trapezoid(recall, fpr),  # the thresholds rise, so fpr falls from 1 to 0
                "average_precision": -np.sum(np.diff(recall) * precision[:-1]),
                "recall_at_0.5": recall[half], "fpr_at_0.5": fpr[half], "precision_at_0.5": precision[half],
            }
        )  # fmt: skip
        print(rows[-1])
    table = pd.DataFrame(rows).sort_values(["targets", "hmi", "network", "seed"])
    table.to_csv(HERE / "roc_scores.csv", index=False, float_format="%.4f")
    np.savez_compressed(HERE / "roc_curves.npz", thresholds=THRESHOLDS, **saved)
    summary = table.groupby(["targets", "hmi", "network"])[["roc_auc", "average_precision", "target_share_of_disk"]]
    print(summary.agg(["mean", "min", "max"]).round(3).to_string())

    def mean_curve(targets, network, hmi):
        stack = [curve for name, curve in saved.items() if name.startswith(f"{targets}|{network}|{'hmi' if hmi else 'aia'}|")]
        return np.mean(stack, axis=0) if stack else None

    def figure(path, series, title):
        """series: (label, colour, line style, targets, network, hmi) for each curve."""
        fig, (roc, pr) = plt.subplots(1, 2, figsize=(11.5, 5.9))
        for label, colour, style, targets, network, hmi in series:
            curve = mean_curve(targets, network, hmi)
            if curve is None:
                continue
            recall, fpr, precision = curve
            half = HALF
            roc.plot(fpr, recall, color=colour, linestyle=style, linewidth=2, label=label)
            roc.plot(fpr[half], recall[half], "o", color=colour, markersize=7, markeredgecolor="white")
            pr.plot(recall[1:-1], precision[1:-1], color=colour, linestyle=style, linewidth=2)
            pr.plot(recall[half], precision[half], "o", color=colour, markersize=7, markeredgecolor="white")
        roc.set(xlim=(0, ROC_MAX), ylim=(0, 1.005), xlabel="False positive rate\n(share of the disk outside the target that is marked)",
                ylabel="Recall (share of the target that is found)", title=f"ROC curve, up to a false positive rate of {ROC_MAX:g}")  # fmt: skip
        pr.set(xlim=(0, 1), ylim=(0, 1.005), xlabel="Recall (share of the target that is found)",
               ylabel="Precision (share of the marked area that is in the target)", title="Precision-recall curve")  # fmt: skip
        roc.set_xticks(np.linspace(0, ROC_MAX, 5))
        for ax in (roc, pr):
            ax.grid(color="#e6e6e6", linewidth=0.8)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_box_aspect(1)
        handles, labels = roc.get_legend_handles_labels()
        handles.append(plt.Line2D([], [], color="#444444", marker="o", linestyle="", markersize=7, markeredgecolor="white"))
        labels.append("threshold of 0.5 used in this report")
        fig.legend(handles, labels, loc="lower center", ncol=len(series) // 2 + 1, frameon=False, fontsize=10)
        fig.suptitle(title, fontsize=13, y=0.965)
        fig.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.25, wspace=0.22)
        fig.savefig(path, dpi=150)
        plt.close(fig)

    figure(
        HERE / "roc_targets.png",
        [
            (f"{label}, {network}", COLOURS[targets], style, targets, network, False)
            for targets, label in SETS.items()
            for network, style in (("U-Net", "-"), ("Res-UNet", (0, (4, 2))))
        ],
        "Detection of the target pixels at every threshold (AIA 193 alone, mean of the three trainings)",
    )
    figure(
        HERE / "roc_hmi.png",
        [
            (f"{SETS[targets]}, {label}", COLOURS[targets], style, targets, "U-Net", hmi)
            for targets in ("union_c0.8", "spoca_pruned_c0.8")
            for hmi, label, style in ((False, "AIA 193 alone", "-"), (True, "AIA 193 + HMI", (0, (4, 2))))
        ],
        "U-Net on the STRIDE sets, with and without the magnetogram (mean of the three trainings)",
    )


if __name__ == "__main__":
    main()
