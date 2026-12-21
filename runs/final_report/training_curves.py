"""Figures of the final report: how the loss and the IoU evolve during the trainings.

    curves_networks.png   U-Net and Res-UNet on each set of targets (AIA 193 alone)
    curves_hmi.png        U-Net on the two STRIDE sets, with and without the HMI magnetogram

Top row: the loss that the training minimizes (binary cross-entropy + soft Dice loss).
Bottom row: the IoU of the prediction thresholded at 0.5, which is only monitored.
Thick line: validation images, mean of the three trainings, with their range as a band.
Thin dashed line: training images, mean of the three trainings. The validation curves are
smoothed with a running median over SMOOTH epochs, which the report says.

The histories are the history.csv of the runs, in histories/<run>/history.csv; those of the
Res-UNet with the corrected residual blocks, in histories_fixed/, replace the older ones.

Usage, from the repository root: python runs/final_report/training_curves.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).parent
SMOOTH = 5
BLUE, ORANGE, GREY, GREEN = "#257de0", "#f47230", "#7d7d74", "#12a879"
SETS = {"union": "STRIDE union", "spoca_pruned": "STRIDE pruned SPoCA", "acwe112": "ACWE, 112 images"}


def histories(name):
    """history.csv of the three trainings of a configuration, such as "union_std_unet"."""
    frames = []
    for seed in range(3):
        paths = [HERE / folder / f"{name}_s{seed}" / "history.csv" for folder in ("histories_fixed", "histories")]
        frames.append(pd.read_csv(next(path for path in paths if path.exists())))
    return frames


def draw(ax, frames, quantity, colour, label):
    """Validation (thick, with the range of the three trainings) and training (thin, dashed) curves."""
    validation = pd.concat([frame[f"val_{quantity}"] for frame in frames], axis=1)
    validation = validation.rolling(SMOOTH, center=True, min_periods=1).median()
    training = pd.concat([frame[quantity] for frame in frames], axis=1).mean(axis=1)
    epochs = validation.index + 1
    ax.fill_between(epochs, validation.min(axis=1), validation.max(axis=1), color=colour, alpha=0.18, linewidth=0)
    ax.plot(epochs, validation.mean(axis=1), color=colour, linewidth=2, label=label)
    ax.plot(epochs, training, color=colour, linewidth=1, linestyle=(0, (4, 2)))


def figure(path, columns, title):
    """columns: (title, [(run name, colour, label), ...]) for each column of panels."""
    fig, axes = plt.subplots(2, len(columns), figsize=(4.6 * len(columns), 7.2 if len(columns) > 2 else 7.6), sharex=True, sharey="row", squeeze=False)
    for column, (name, series) in zip(axes.T, columns):
        for run, colour, label in series:
            frames = histories(run)
            draw(column[0], frames, "loss", colour, label)
            draw(column[1], frames, "iou", colour, label)
        column[0].set_title(name, fontsize=12)
        column[1].set_xlabel("Epoch (one pass over the training images)")
    axes[0, 0].set_ylabel("Loss: cross-entropy + Dice loss\n(what the training minimizes)")
    axes[1, 0].set_ylabel("IoU at the 0.5 threshold\n(monitored, not minimized)")
    axes[0, 0].set_ylim(0, 1.6)
    axes[1, 0].set_ylim(0, 0.9)
    for ax in axes.flat:
        ax.grid(color="#e6e6e6", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(1, 100)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles += [plt.Line2D([], [], color="#444444", linewidth=2), plt.Line2D([], [], color="#444444", linewidth=1, linestyle=(0, (4, 2)))]
    labels += ["validation images (band: range of the 3 trainings)", "training images"]
    fig.legend(handles, labels, loc="lower center", ncol=4 if len(columns) > 2 else 2, frameon=False, fontsize=10)
    fig.subplots_adjust(left=0.3 / len(columns), right=0.98, top=0.88, bottom=0.14 if len(columns) > 2 else 0.17, wspace=0.08, hspace=0.1)
    fig.suptitle(title, fontsize=13, y=0.97, x=(0.3 / len(columns) + 0.98) / 2)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    figure(
        HERE / "curves_networks.png",
        [(label, [(f"{key}_std_unet", BLUE, "U-Net"), (f"{key}_std_resunet", ORANGE, "Res-UNet")]) for key, label in SETS.items()],
        "Training of the two networks on each set of targets (AIA 193 alone)",
    )
    figure(
        HERE / "curves_hmi.png",
        [
            (label, [(f"{key}_std_unet", GREY, "AIA 193 alone"), (f"{key}_std_hmi_unet", GREEN, "AIA 193 + HMI magnetogram")])
            for key, label in list(SETS.items())[:2]
        ],
        "Training of the U-Net with and without the magnetogram",
    )


if __name__ == "__main__":
    main()
