"""Train a U-Net to segment coronal holes in AIA 193 images.

The training and validation sets are those of one selection of the STRIDE
CH_Datasets (--confidence), with one of its kinds of targets (--target, see
README_CH_Datasets.md):

    union          STRIDE or SPoCA
    spoca_pruned   SPoCA features confirmed by STRIDE
    stride         STRIDE alone
    spoca          SPoCA alone

The run directory gets the model with the best validation IoU (best.keras),
the metrics of every epoch (history.csv and history.png) and the options of
the run (config.json).

Usage, from the repository root:
    python -m UNet.train [--target union] [--confidence 0.9] [--size 512] [--epochs 50]
"""

import argparse
import json
from pathlib import Path

import keras
import matplotlib
import tensorflow as tf

from make_stride_datasets import add_dataset_arguments, selection_dir
from UNet import data
from UNet.gpu import add_gpu_argument, configure_gpu
from UNet.model import unet_model

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def bce_dice_loss(y_true, y_pred):
    """Binary cross-entropy plus Dice loss.

    Coronal holes cover a few percent of an image. The Dice term, a ratio of areas, keeps the
    model from settling on "no coronal hole anywhere", which the cross-entropy alone rewards.
    """
    return keras.losses.binary_crossentropy(y_true, y_pred) + keras.losses.dice(y_true, y_pred)


def plot_history(history, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, metric in zip(axes, ("loss", "iou")):
        ax.plot(history[metric], label="training")
        ax.plot(history[f"val_{metric}"], label="validation")
        ax.set(xlabel="Epoch", ylabel=metric)
        ax.grid()
        ax.legend()
    axes[0].set_yscale("log")  # the loss of the first epochs is several times that of the others
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_dataset_arguments(parser)
    parser.add_argument("--target", default="union", choices=data.STRIDE_TARGETS, help="kind of target")
    parser.add_argument("--size", type=int, default=512, help="side of the training images, a divisor of 4096")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--filters",
        type=int,
        nargs="+",
        default=[64, 128, 256, 512, 1024],
        help="filters of each level of the U-Net, the last one being the bridge",
    )
    parser.add_argument("--res-block", action=argparse.BooleanOptionalAction, default=True, help="residual blocks")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-dir", type=Path, help="default: runs/<target>_c<confidence>_<size>")
    add_gpu_argument(parser)
    args = parser.parse_args()

    configure_gpu(args.gpu_memory)
    keras.utils.set_random_seed(args.seed)

    run_dir = args.run_dir or Path("runs") / f"{args.target}_c{args.confidence:g}_{args.size}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))

    dataset_dir = selection_dir(args)
    train_samples, read = data.stride_dataset(dataset_dir, "train", args.target)
    validation_samples, _ = data.stride_dataset(dataset_dir, "validation", args.target)
    print(f"{dataset_dir}: {len(train_samples)} training and {len(validation_samples)} validation samples")
    train = data.make_dataset(train_samples, read, args.size, args.batch_size, training=True)
    validation = data.make_dataset(validation_samples, read, args.size, args.batch_size)

    unet = unet_model((args.size, args.size, 1), n_classes=1, filters=args.filters, res_block=args.res_block)
    unet.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss=bce_dice_loss,
        # IoU of the coronal hole class alone: the background would dominate an accuracy.
        metrics=[keras.metrics.BinaryIoU(target_class_ids=[1], threshold=0.5, name="iou")],
    )
    history = unet.fit(
        train,
        validation_data=validation,
        epochs=args.epochs,
        shuffle=False,  # the training dataset reshuffles itself
        verbose=2,
        callbacks=[
            keras.callbacks.ModelCheckpoint(run_dir / "best.keras", monitor="val_iou", mode="max", save_best_only=True),
            keras.callbacks.CSVLogger(run_dir / "history.csv"),
        ],
    )
    plot_history(history.history, run_dir / "history.png")
    if tf.config.list_physical_devices("GPU"):
        peak = tf.config.experimental.get_memory_info("GPU:0")["peak"]
        print(f"Peak GPU memory used: {peak / 2**30:.1f} GB")
    print(f"Best validation IoU: {max(history.history['val_iou']):.3f}. Model: {run_dir / 'best.keras'}")


if __name__ == "__main__":
    main()
