"""Evaluate a trained model on one split of a set of targets and plot its predictions.

For a sample of the split, a figure shows the AIA 193 image with the
outlines of the target and of the prediction, next to the predicted
probability of coronal hole. metrics.csv gives the IoU and the Dice coefficient
of each prediction, thresholded at 0.5 (UNet/losses.py).

Give the selection (--confidence) the model was trained on: the splits of two
selections differ, so a test map of one can be a training map of the other.
The kind of target (--target) may differ from the one used for training.

Usage, from the repository root:
    python -m UNet.predict runs/union_c0.9_512/best.keras [--target union] [--confidence 0.9] [--split test]
"""

import argparse
from pathlib import Path

import keras
import matplotlib
import numpy as np
import pandas as pd
import sunpy.visualization.colormaps  # noqa: F401 (registers the sdoaia193 colour map)

from make_stride_datasets import SPLITS
from UNet import data, losses
from UNet.gpu import add_gpu_argument, configure_gpu

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402


def plot(path, title, image, mask, probability):
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), constrained_layout=True)
    axes[0].imshow(image, origin="lower", cmap="sdoaia193", norm=LogNorm(0.01, 1, clip=True))
    axes[0].contour(probability, [0.5], colors="red", linewidths=1)
    axes[0].set_title("AIA 193 with the target (cyan) and the prediction (red)")
    shown = axes[1].imshow(probability, origin="lower", cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Predicted probability of coronal hole, and the target (cyan)")
    fig.colorbar(shown, ax=axes[1], shrink=0.8)
    for ax in axes:
        ax.contour(mask, [0.5], colors="cyan", linewidths=1)
        ax.set_axis_off()
    fig.suptitle(title)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", type=Path, help="model saved by UNet.train (.keras)")
    data.add_target_arguments(parser)
    parser.add_argument("--split", default="test", choices=SPLITS)
    parser.add_argument("--figures", type=int, help="plot that many images only, evenly spread in time. Default: all")
    parser.add_argument("--output-dir", type=Path, help="default: <split>_<target>_c<confidence> next to the model")
    add_gpu_argument(parser)
    args = parser.parse_args()

    configure_gpu(args.gpu_memory)

    # compile=False: the training loss is not needed to predict.
    unet = keras.saving.load_model(args.model, compile=False)
    size = unet.input_shape[1]
    samples, dataset = data.split_dataset(args, args.split, size, batch_size=4)
    images, masks = (np.concatenate(batches)[..., 0] for batches in zip(*dataset.as_numpy_iterator()))
    probabilities = unet.predict(images[..., None], batch_size=4, verbose=0)[..., 0]

    ious, dices = (
        keras.ops.convert_to_numpy(metric(masks[..., None], probabilities[..., None]))
        for metric in (losses.iou, losses.dice_coef)
    )

    output_dir = args.output_dir or args.model.parent / f"{args.split}_{data.target_name(args)}"
    output_dir.mkdir(parents=True, exist_ok=True)
    plotted = range(len(samples)) if not args.figures else np.linspace(0, len(samples) - 1, args.figures).round().astype(int)
    rows = []
    for i, ((date, _, _), image, mask, probability, iou, dice) in enumerate(zip(samples, images, masks, probabilities, ious, dices)):
        rows.append(
            {
                "date": date,
                "iou": iou,
                "dice_coef": dice,
                "target_fraction": mask.mean(),
                "predicted_fraction": (probability > 0.5).mean(),
            }
        )
        if i in plotted:
            plot(output_dir / f"{date}.png", f"{date}   IoU {iou:.2f}", image, mask, probability)

    metrics = pd.DataFrame(rows)
    metrics.to_csv(output_dir / "metrics.csv", index=False, float_format="%.4f")
    print(metrics.to_string(index=False, float_format="%.3f"))
    print(f"Mean IoU {metrics.iou.mean():.3f}, mean Dice coefficient {metrics.dice_coef.mean():.3f} over {len(metrics)} images")
    print(f"Figures and metrics.csv: {output_dir}")


if __name__ == "__main__":
    main()
