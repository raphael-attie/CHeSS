"""Median and robust standard deviation of the inputs, used to standardize them (UNet.data.STANDARD).

The statistics are those of one set: all the disk pixels of the 112 training images of CH_Datasets
(confidence 0.8) pooled together, at the size used for training (512 x 512, averages of 8 x 8
pixels of the 4096 x 4096 central crop). A pixel is on the disk when all its HMI pixels are
finite. The robust standard deviation is 1.4826 times the median absolute deviation. The script
also prints the spread of the same statistics from one image to another, all splits included.

    python input_statistics.py
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

DATASET = Path.home() / "data/CHESS/Jaime_Landeros/STRIDE-Data/CH_Datasets/confidence_0.8"
CROP = (slice(452, 4548), slice(452, 4548))


def binned(row):
    """Disk pixels of the magnetogram (G) and of the AIA 193 image (DN/s), at 512 x 512."""
    hmi = fits.getdata(DATASET / row.hmi_path, 1)
    disk = np.isfinite(hmi).reshape(512, 8, 512, 8).all(axis=(1, 3))
    hmi = np.nan_to_num(hmi).reshape(512, 8, 512, 8).mean(axis=(1, 3))
    with fits.open(DATASET / row.aia_path) as hdul:
        aia = (hdul[1].data[CROP] / hdul[1].header["EXPTIME"]).reshape(512, 8, 512, 8).mean(axis=(1, 3))
    return hmi[disk], aia[disk]


def mad(values):
    return np.median(np.abs(values - np.median(values)))


def main():
    index = pd.read_csv(DATASET / "index.csv")
    with ThreadPoolExecutor(8) as pool:
        values = list(pool.map(binned, index.itertuples()))
    for name, k in (("AIA 193 (DN/s)", 1), ("HMI (G)", 0)):
        per_image = pd.DataFrame({"median": [np.median(v[k]) for v in values], "1.4826 MAD": [1.4826 * mad(v[k]) for v in values]})
        train = np.concatenate([v[k] for v, split in zip(values, index.split) if split == "train"])
        print(f"{name}: {len(train)} disk pixels of {sum(index.split == 'train')} training images, "
              f"median {np.median(train):.2f}, 1.4826 MAD {1.4826 * mad(train):.2f}")
        print("  one image at a time (all splits):", per_image.describe().loc[["min", "50%", "max"]].round(2).to_dict())


if __name__ == "__main__":
    main()
