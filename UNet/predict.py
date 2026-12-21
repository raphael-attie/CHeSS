"""Evaluate a trained model on one split of a set of targets and plot its predictions.

For a sample of the split, a figure shows the AIA 193 image with the outlines
of the target and of the prediction, next to the predicted probability of
coronal hole, and the magnetogram when the model takes it as a second input
channel (trained with --hmi). The output directory also gets:

    metrics.csv       for each image, the IoU and the Dice coefficient of the prediction
                      thresholded at 0.5 (UNet/losses.py), the F1 score of its outline and
                      the areas in pixels of the target, the prediction and their overlap
    scores.json       the scores of the whole split, averaged over the images and from all
                      their pixels pooled together (UNet/scores.py)
    predictions.npz   the names of the images and their predicted probabilities
    memory.json       the most memory the evaluation used

Give the selection (--confidence) the model was trained on: the splits of two
selections differ, so a test map of one can be a training map of the other.
The kind of target (--target) may differ from the one used for training.

Usage, from the repository root:
    python -m UNet.predict runs/union_c0.9_512/best.keras [--target union] [--confidence 0.9] [--split test]
"""

import argparse
import json
from pathlib import Path

import keras
import matplotlib
import numpy as np
import pandas as pd
import sunpy.visualization.colormaps  # noqa: F401 (registers the sdoaia193 colour map)

from make_stride_datasets import SPLITS
from UNet import data, losses, scores
from UNet import model  # noqa: F401 (registers the layers that the saved models use)
from UNet.gpu import add_gpu_argument, configure_gpu, save_peak_memory

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402


HMI_SHOWN = 30  # gauss: the magnetogram is drawn saturated beyond, to show the weak fields


def draw(ax, image, mask, probability):
    """AIA 193 image with the outlines of the target (cyan) and of the prediction (red)."""
    ax.imshow(image, origin="lower", cmap="sdoaia193", norm=LogNorm(0.01, 1, clip=True))
    # The thin prediction over the thick target: both show where they coincide.
    ax.contour(mask, [0.5], colors="cyan", linewidths=1.8)
    ax.contour(probability, [0.5], colors="red", linewidths=0.8)
    ax.set_axis_off()


def plot(path, title, image, mask, probability):
    """Figure of one sample. image: its input channels, of shape (size, size, channels)."""
    n_panels = 1 + image.shape[-1]
    fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, 7), constrained_layout=True)
    draw(axes[0], image[..., 0], mask, probability)
    axes[0].set_title("AIA 193 with the target (cyan) and the prediction (red)")
    if n_panels == 3:
        shown = HMI_SHOWN / data.HMI_MAX
        axes[2].imshow(image[..., 1], origin="lower", cmap="gray", vmin=-shown, vmax=shown)
        axes[2].contour(mask, [0.5], colors="cyan", linewidths=1)
        axes[2].set_axis_off()
        axes[2].set_title(f"HMI magnetogram within ±{HMI_SHOWN} G, and the target (cyan)")
    shown = axes[1].imshow(probability, origin="lower", cmap="gray", vmin=0, vmax=1)
    axes[1].contour(mask, [0.5], colors="cyan", linewidths=1)
    axes[1].set_axis_off()
    axes[1].set_title("Predicted probability of coronal hole, and the target (cyan)")
    fig.colorbar(shown, ax=axes[1], shrink=0.8)
    fig.suptitle(title)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def evaluate(names, images, masks, probabilities, output_dir, figures=None):
    """Score predicted probabilities against their targets, and write the files and the figures.

    :param names: names of the images
    :param images: their input channels, of shape (images, size, size, channels), scaled as by UNet.data
    :param masks: boolean targets, of shape (images, size, size)
    :param probabilities: predicted probabilities of coronal hole, of the same shape
    :param output_dir: where metrics.csv, scores.json, predictions.npz, memory.json and the figures go
    :param figures: plot that many images only, evenly spread. Default: all
    :return: the scores of the set (UNet.scores.summarize)
    """
    predicted = probabilities > 0.5
    ious, dices = (
        keras.ops.convert_to_numpy(metric(masks[..., None].astype("float32"), probabilities[..., None].astype("float32")))
        for metric in (losses.iou, losses.dice_coef)
    )
    metrics = pd.DataFrame(
        {
            "date": names,
            "iou": ious,
            "dice_coef": dices,
            "boundary_f1": [scores.boundary_f1(m, p) for m, p in zip(masks, predicted)],
            "intersection_px": (masks & predicted).sum(axis=(1, 2)),
            "target_px": masks.sum(axis=(1, 2)),
            "predicted_px": predicted.sum(axis=(1, 2)),
        }
    )
    summary = scores.summarize(metrics)

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "metrics.csv", index=False, float_format="%.4f")
    (output_dir / "scores.json").write_text(json.dumps(summary, indent=2, default=float))
    np.savez_compressed(output_dir / "predictions.npz", names=names, probabilities=probabilities.astype(np.float16))
    plotted = range(len(names)) if not figures else np.linspace(0, len(names) - 1, figures).round().astype(int)
    for i in plotted:
        title = f"{names[i]}   IoU {ious[i]:.2f}   boundary F1 {metrics.boundary_f1[i]:.2f}"
        plot(output_dir / f"{names[i]}.png", title, images[i], masks[i], probabilities[i])

    print(metrics.to_string(index=False, float_format="%.3f"))
    print(f"{len(metrics)} images. {scores.format_scores(summary)}")
    print(f"Peak memory used, in GB: {save_peak_memory(output_dir / 'memory.json')}")
    print(f"Figures, metrics.csv, scores.json and predictions.npz: {output_dir}")
    return summary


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
    hmi = unet.input_shape[-1] == 2  # the model was trained with the magnetogram
    samples, dataset = data.split_dataset(args, args.split, size, batch_size=4, hmi=hmi)
    images, masks = (np.concatenate(batches) for batches in zip(*dataset.as_numpy_iterator()))
    probabilities = unet.predict(images, batch_size=4, verbose=0)[..., 0]
    output_dir = args.output_dir or args.model.parent / f"{args.split}_{data.target_name(args)}"
    names = [sample[0] for sample in samples]
    evaluate(names, images, masks[..., 0] > 0.5, probabilities, output_dir, args.figures)


if __name__ == "__main__":
    main()
