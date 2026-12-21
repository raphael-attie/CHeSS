"""Train a U-Net to segment coronal holes in AIA 193 images, alone or with HMI magnetograms.

The training and validation sets are those of one set of targets (--target).
Four are the kinds of targets of one selection of the STRIDE CH_Datasets
(--confidence, see README_CH_Datasets.md), the fifth has its own images:

    union          STRIDE or SPoCA
    spoca_pruned   SPoCA features confirmed by STRIDE
    stride         STRIDE alone
    spoca          SPoCA alone
    acwe           ACWE masks, one per hour of four Carrington rotations (make_acwe_dataset.py)

The input is the AIA 193 image. With --hmi, the HMI line-of-sight magnetogram
of CH_Datasets is a second channel of it (UNet/data.py); the ACWE masks have none.
With --standardize, the first layer of the model subtracts from each channel
its median and divides it by its robust standard deviation (data.STANDARD).
With --per-image as well, the AIA 193 channel is standardized with the median and
robust standard deviation of the disk of each image instead.

The loss is a weighted sum of the binary cross-entropy and of the soft Dice
loss (--bce-weight, --dice-weight), and the quality metrics are the IoU and
the Dice coefficient of the thresholded prediction (UNet/losses.py).

The run directory gets the best model by the validation quantity of --monitor
(best.keras), the loss and metrics of every epoch (history.csv and
history.png), the options of the run with the number of images (config.json),
and the most memory the training used (memory.json).

Usage, from the repository root:
    python -m UNet.train [--target union] [--confidence 0.9] [--size 512] [--epochs 50]
    python -m UNet.train --target spoca_pruned --confidence 0.8 --hmi --standardize
    python -m UNet.train --target acwe
"""

import argparse
import json
from pathlib import Path

import keras
import matplotlib
import numpy as np

from UNet import data, losses
from UNet.gpu import add_gpu_argument, configure_gpu, save_peak_memory
from UNet.model import unet_model

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


# Validation quantities that can select the best model, and whether the best is the lowest or
# the highest. The Surya fine-tuning selects on val_loss.
MONITORS = {"val_loss": "min", "val_iou": "max", "val_dice_coef": "max"}


def plot_history(history, path):
    """Left: the loss and its two terms, before weighting. Right: the quality metrics."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, names in zip(axes, (("loss", "bce", "dice_loss"), ("iou", "dice_coef"))):
        for name in names:
            (line,) = ax.plot(history[name], label=f"{name}, training")
            ax.plot(history[f"val_{name}"], "--", color=line.get_color(), label=f"{name}, validation")
        ax.set(xlabel="Epoch")
        ax.grid()
        ax.legend()
    axes[0].set_yscale("log")  # the loss of the first epochs is several times that of the others
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    data.add_target_arguments(parser)
    parser.add_argument("--hmi", action="store_true", help="add the HMI magnetogram as a second input channel")
    parser.add_argument(
        "--standardize",
        action="store_true",
        help="standardize each input channel in the model, with the median and the median absolute deviation "
        "of the training images of CH_Datasets (confidence 0.8)",
    )
    parser.add_argument(
        "--per-image",
        action="store_true",
        help="with --standardize, standardize the AIA 193 channel with the median and the median absolute "
        "deviation of the disk of each image instead (model.DiskStandardization)",
    )
    parser.add_argument("--train-samples", type=int, help="train on that many samples only, evenly spread in time")
    parser.add_argument("--validation-samples", type=int, help="validate on that many samples only, likewise")
    parser.add_argument("--size", type=int, default=512, help="side of the training images, a divisor of 4096")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--bce-weight", type=float, default=1.0, help="weight of the binary cross-entropy in the loss")
    parser.add_argument("--dice-weight", type=float, default=1.0, help="weight of the soft Dice loss in the loss")
    parser.add_argument(
        "--monitor",
        default="val_iou",
        choices=MONITORS,
        help="validation quantity that selects best.keras",
    )
    parser.add_argument(
        "--filters",
        type=int,
        nargs="+",
        default=[64, 128, 256, 512, 1024],
        help="filters of each level of the U-Net, the last one being the bridge",
    )
    parser.add_argument("--res-block", action=argparse.BooleanOptionalAction, default=True, help="residual blocks")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--run-dir",
        type=Path,
        help="default: runs/<target>_c<confidence>_<size>, or runs/acwe_<size>, "
        "with _hmi, _std and _img before the size for --hmi, --standardize and --per-image",
    )
    add_gpu_argument(parser)
    args = parser.parse_args()
    if args.hmi and args.target == "acwe":
        parser.error("--hmi needs one of the STRIDE targets: no magnetograms were paired with the ACWE masks")
    if args.per_image and not args.standardize:
        parser.error("--per-image goes with --standardize")

    configure_gpu(args.gpu_memory)
    keras.utils.set_random_seed(args.seed)

    inputs = "_hmi" * args.hmi + "_std" * args.standardize + "_img" * args.per_image
    run_dir = args.run_dir or Path("runs") / f"{data.target_name(args)}{inputs}_{args.size}"
    run_dir.mkdir(parents=True, exist_ok=True)

    train_samples, train = data.split_dataset(
        args, "train", args.size, args.batch_size, True, args.train_samples, hmi=args.hmi
    )
    validation_samples, validation = data.split_dataset(
        args, "validation", args.size, args.batch_size, n_samples=args.validation_samples, hmi=args.hmi
    )
    print(f"{data.target_name(args)}: {len(train_samples)} training and {len(validation_samples)} validation samples")
    config = vars(args) | {"train_images": len(train_samples), "validation_images": len(validation_samples)}
    (run_dir / "config.json").write_text(json.dumps(config, default=str, indent=2))

    unet = unet_model(
        (args.size, args.size, 1 + args.hmi),
        n_classes=1,
        filters=args.filters,
        res_block=args.res_block,
        input_statistics=data.STANDARD[: 1 + args.hmi] if args.standardize else None,
        per_image=args.per_image,
    )
    unet.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss=losses.bce_dice_loss(args.bce_weight, args.dice_weight),
        # The two terms of the loss before weighting, then the quality metrics. All are of the
        # coronal hole class alone: the background would dominate an accuracy.
        metrics=[losses.bce, losses.dice_loss, losses.iou, losses.dice_coef],
    )
    history = unet.fit(
        train,
        validation_data=validation,
        epochs=args.epochs,
        shuffle=False,  # the training dataset reshuffles itself
        verbose=2,
        callbacks=[
            keras.callbacks.ModelCheckpoint(
                run_dir / "best.keras", monitor=args.monitor, mode=MONITORS[args.monitor], save_best_only=True
            ),
            keras.callbacks.CSVLogger(run_dir / "history.csv"),
        ],
    )
    plot_history(history.history, run_dir / "history.png")
    print(f"Peak memory used, in GB: {save_peak_memory(run_dir / 'memory.json')}")
    best = getattr(np, f"arg{MONITORS[args.monitor]}")(history.history[args.monitor])
    scores = ", ".join(f"{name} {history.history[name][best]:.3f}" for name in ("val_loss", "val_iou", "val_dice_coef"))
    print(f"Best epoch by {args.monitor}: {best + 1} ({scores}). Model: {run_dir / 'best.keras'}")


if __name__ == "__main__":
    main()
