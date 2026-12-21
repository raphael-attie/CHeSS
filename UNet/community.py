"""Run trained models on the 29 images of the community dataset.

The inputs are those of ``make_community_dataset.py`` (``inputs_512.npz``: the
HelioCloud level 2 AIA 193 image and HMI magnetogram of each date, reduced and
scaled as for training). A model trained without the magnetogram gets the AIA
channel alone. Each model gives ``<output-dir>/<name of its run>.npz``, with
the names of the images and the predicted probabilities of coronal hole.
``filament_test.py`` then counts the hand-labelled filaments each model takes
for coronal holes.

Usage, from the repository root:
    python -m UNet.community runs/comparison/*_std_*/best.keras [--output-dir runs/community/predictions]
"""

import argparse
from pathlib import Path

import keras
import numpy as np

from make_community_dataset import DEFAULT_COMMUNITY_DIR
from UNet import model  # noqa: F401 (registers the layers that the saved models use)
from UNet.gpu import add_gpu_argument, configure_gpu


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", type=Path, nargs="+", help="models saved by UNet.train (.keras)")
    parser.add_argument("--inputs", type=Path, default=DEFAULT_COMMUNITY_DIR / "inputs_512.npz")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/community/predictions"))
    add_gpu_argument(parser)
    args = parser.parse_args()

    configure_gpu(args.gpu_memory)
    with np.load(args.inputs, allow_pickle=True) as npz:
        names, inputs = npz["names"], npz["inputs"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path in args.models:
        output = args.output_dir / f"{path.parent.name}.npz"
        if output.exists():
            continue
        unet = keras.saving.load_model(path, compile=False)
        if unet.input_shape[1] != inputs.shape[1]:
            raise ValueError(f"{path} takes images of {unet.input_shape[1]} pixels, not {inputs.shape[1]}")
        probabilities = unet.predict(inputs[..., : unet.input_shape[-1]], batch_size=4, verbose=0)[..., 0]
        np.savez_compressed(output, names=names, probabilities=probabilities.astype(np.float16))
        print(output, flush=True)


if __name__ == "__main__":
    main()
