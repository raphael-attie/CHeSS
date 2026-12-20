"""Inputs of the trained models for the 29 images of the community dataset.

The community dataset (``~/data/CHESS/community_dataset``, K. Muglach and
M. A. Reiss) holds 29 AIA 193 images of 2014 to 2019 whose coronal holes and
filaments were named by hand, and the maps of 15 detection methods. Its AIA
files are level 1. The models were trained on HelioCloud "level 2" images
(``README_CH_Datasets.md``), so this script downloads, for each of the 29
times, the level 2 AIA 193 image and HMI magnetogram closest in time, into
``community_dataset/AIA_193_lev2`` and ``HMI_M_lev2``, and writes

    community_dataset/index.csv         one row per image: the files and their times
    community_dataset/inputs_512.npz    names, and the two channels reduced and scaled as
                                        for training (UNet/data.py), shape (29, 512, 512, 2)

The places of the hand-written labels are in ``community_labels.csv``.

Usage: uv run python make_community_dataset.py [--community-dir PATH]
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.time import Time

from download_sdo_fits import PRODUCTS, observation_time
from make_acwe_dataset import download
from UNet import data

DEFAULT_COMMUNITY_DIR = Path.home() / "data" / "CHESS" / "community_dataset"
LABELS = Path(__file__).parent / "community_labels.csv"
SIZE = 512


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--community-dir", type=Path, default=DEFAULT_COMMUNITY_DIR)
    args = parser.parse_args()
    community_dir = args.community_dir.expanduser()

    labels = pd.read_csv(LABELS)
    index = labels[["date", "time"]].drop_duplicates().reset_index(drop=True)
    # "2014-07-15T22_00_06.84Z" -> 2014-07-15T22:00:06.84
    times = [Time(time.rstrip("Z").replace("_", ":"), scale="utc") for time in index.time]
    for product in PRODUCTS:
        name = product["name"]
        cache_dir = community_dir / product["cache"]
        cache_dir.mkdir(exist_ok=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            files = list(pool.map(lambda t: download(t, cache_dir, product), times))
        index[f"{name}_path"] = [str(path.relative_to(community_dir)) for path, _, _ in files]
        index[f"{name}_s3_uri"] = [uri for _, uri, _ in files]
        t_obs = [observation_time(header) for _, _, header in files]
        index[f"{name}_t_obs"] = [t.strftime("%Y-%m-%d %H:%M:%S") for t in t_obs]
        index[f"{name}_minus_label_s"] = [round((a - b).sec) for a, b in zip(t_obs, times)]
        print(f"{name}: time from the labelled image, in s: {index[f'{name}_minus_label_s'].tolist()}")
    index.to_csv(community_dir / "index.csv", index=False)

    inputs = []
    for aia_path, hmi_path in zip(index.aia_path, index.hmi_path):
        image, header = data.read_aia(community_dir / aia_path)
        # The places of the labels are turned into pixels assuming the Sun at the centre.
        assert abs(header["CRPIX1"] - 2500.5) < 1 and abs(header["CRPIX2"] - 2500.5) < 1, aia_path
        channels = (image, data.read_hmi(community_dir / hmi_path))
        inputs.append(
            np.stack(
                [np.clip(data.bin_down(c, SIZE) / scale, low, 1) for c, (scale, low) in zip(channels, data.CHANNELS)],
                axis=-1,
            )
        )
    np.savez_compressed(community_dir / "inputs_512.npz", names=index.date, inputs=np.float32(inputs))
    print(f"{len(index)} images: {community_dir / 'inputs_512.npz'}")


if __name__ == "__main__":
    main()
