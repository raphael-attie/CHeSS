"""Score the predictions of another model as UNet.predict scores those of a U-Net.

A model that is not a Keras model of this repository (Surya, for one) is
compared with the U-Nets on the same images, the same targets and with the same
code: it only has to give its predicted probabilities on the grid of the U-Net,
in a file like the ``predictions.npz`` of UNet.predict (``names`` and
``probabilities`` of shape images x size x size). ``predict_ch.py`` of the
surya_workshop repository writes one.

The targets are those of the split, read and reduced by UNet.data. The output
directory gets the same files and figures as with UNet.predict. The images of
the split that have no prediction are listed and left out.

Usage, from the repository root:
    python -m UNet.score surya/test_union/predictions.npz --target union --confidence 0.8 [--split test]
"""

import argparse
from pathlib import Path

import numpy as np

from make_stride_datasets import SPLITS
from UNet import data
from UNet.predict import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("predictions", type=Path, help="names and probabilities on the grid of the U-Net (.npz)")
    data.add_target_arguments(parser)
    parser.add_argument("--split", default="test", choices=SPLITS)
    parser.add_argument(
        "--samples",
        type=int,
        help="read only that many samples of the split, evenly spread in time: those of make_surya_dataset.py "
        "--test-samples (or --train-samples, --validation-samples). Default: all",
    )
    parser.add_argument("--figures", type=int, help="plot that many images only, evenly spread in time. Default: all")
    parser.add_argument("--output-dir", type=Path, help="default: scored_<split>_<target>_c<confidence> next to the predictions")
    args = parser.parse_args()

    with np.load(args.predictions) as file:
        names, probabilities = [str(name) for name in file["names"]], file["probabilities"].astype(np.float32)
    samples, dataset = data.split_dataset(args, args.split, probabilities.shape[-1], batch_size=4, n_samples=args.samples)
    images, masks = (np.concatenate(batches) for batches in zip(*dataset.as_numpy_iterator()))
    position = {sample[0]: i for i, sample in enumerate(samples)}
    unknown = [name for name in names if name not in position]
    if unknown:
        parser.error(f"not in the {args.split} split of {data.target_name(args)}: {', '.join(unknown)}")
    missing = sorted(set(position) - set(names))
    if missing:
        print(f"{len(missing)} images of the split have no prediction and are left out: {', '.join(missing)}")
    kept = [position[name] for name in names]

    output_dir = args.output_dir or args.predictions.parent / f"scored_{args.split}_{data.target_name(args)}"
    evaluate(names, images[kept], masks[kept, ..., 0] > 0.5, probabilities, output_dir, args.figures)


if __name__ == "__main__":
    main()
