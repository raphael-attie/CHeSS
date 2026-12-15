"""Build training / validation / test sets from the STRIDE-CH ensemble maps.

The ensemble maps in ``STRIDE-Data/Out/FITS`` are 2048x2048 float64 images: NaN
off-disk, 0 on the quiet disk, and inside each detected coronal hole (CH) region
one confidence value in (0, 1] shared by all pixels of that region.

Selection. A map is kept when its high-confidence CHs (confidence >= 0.5) are
both present and dominant:
  * they cover at least MIN_DISK_FRACTION of the solar disk, and
  * they make up at least MIN_HIGHCONF_FRACTION of all detected CH pixels.
Requiring every CH pixel to be >= 0.5 would keep only about a third of the maps,
most being rejected for one small uncertain region next to large confident CHs.
The remaining low-confidence regions can be dropped by thresholding the map at
CONFIDENCE_THRESHOLD when building the training targets.

Split. Consecutive daily maps are nearly identical, so files are never split at
random. Each Carrington rotation (~27 days) goes entirely to one set; in every
cycle of 7 rotations, 5 go to training, 1 to validation and 1 to test, so each
set samples the whole 2010-2015 period.

The sets are directories of relative symlinks to the original FITS files (no
data is duplicated), indexed by ``index.csv``.

Usage: uv run python make_stride_datasets.py [--stride-dir PATH]
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.time import Time
from sunpy.coordinates.sun import carrington_rotation_number

DEFAULT_STRIDE_DIR = Path.home() / "data" / "CHESS" / "Jaime_Landeros" / "STRIDE-Data"
DATASET_DIR_NAME = "CH_Datasets"

CONFIDENCE_THRESHOLD = 0.5
MIN_DISK_FRACTION = 0.005  # high-confidence CH area / solar disk area
MIN_HIGHCONF_FRACTION = 0.8  # high-confidence CH area / all detected CH area

# Carrington rotation number modulo ROTATION_CYCLE -> set; all others train.
ROTATION_CYCLE = 7
HELD_OUT_ROTATIONS = {3: "validation", 4: "test"}
SPLITS = ("train", "validation", "test")


def map_statistics(path):
    """Confidence statistics of one ensemble map."""
    data = fits.getdata(path)
    on_disk = data[np.isfinite(data)]
    ch = on_disk[on_disk > 0]
    n_highconf = int((ch >= CONFIDENCE_THRESHOLD).sum())
    return {
        "filename": path.name,
        "ch_disk_fraction": ch.size / on_disk.size,
        "highconf_disk_fraction": n_highconf / on_disk.size,
        "highconf_ch_fraction": n_highconf / ch.size if ch.size else 0.0,
        "max_confidence": float(ch.max()) if ch.size else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stride-dir", type=Path, default=DEFAULT_STRIDE_DIR)
    stride_dir = parser.parse_args().stride_dir.expanduser()

    fits_dir = stride_dir / "Out" / "FITS"
    paths = sorted(fits_dir.glob("*_ensemble_map.fits"))
    if not paths:
        raise SystemExit(f"No ensemble maps found in {fits_dir}")

    with ProcessPoolExecutor() as pool:
        stats = pd.DataFrame(pool.map(map_statistics, paths, chunksize=8))

    # File names start with the He I observation time: YYYY_MM_DD__HH_MM.
    stats["date_obs"] = pd.to_datetime(stats["filename"].str[:17], format="%Y_%m_%d__%H_%M")
    rotation = carrington_rotation_number(Time(stats["date_obs"].to_numpy()))
    stats["carrington_rotation"] = np.floor(rotation).astype(int)
    stats["split"] = (
        (stats["carrington_rotation"] % ROTATION_CYCLE).map(HELD_OUT_ROTATIONS).fillna("train")
    )

    selected = stats[
        (stats["highconf_disk_fraction"] >= MIN_DISK_FRACTION)
        & (stats["highconf_ch_fraction"] >= MIN_HIGHCONF_FRACTION)
    ].copy()

    dataset_dir = stride_dir / DATASET_DIR_NAME
    for split in SPLITS:
        split_dir = dataset_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        for stale in split_dir.iterdir():  # links from a previous run
            if stale.is_symlink():
                stale.unlink()
    selected["path"] = selected["split"] + "/" + selected["filename"]
    for filename, link in zip(selected["filename"], selected["path"]):
        link_path = dataset_dir / link
        link_path.symlink_to(os.path.relpath(fits_dir / filename, link_path.parent))

    columns = ["filename", "split", "path", "date_obs", "carrington_rotation",
               "ch_disk_fraction", "highconf_disk_fraction", "highconf_ch_fraction",
               "max_confidence"]
    selected[columns].to_csv(dataset_dir / "index.csv", index=False, float_format="%.6f")

    print(f"{len(paths)} maps, {(stats['max_confidence'] == 0).sum()} without any CH, "
          f"{len(selected)} selected -> {dataset_dir}")
    counts = selected["split"].value_counts()
    for split in SPLITS:
        print(f"  {split:<10} {counts.get(split, 0):4d}  ({counts.get(split, 0) / len(selected):.0%})")


if __name__ == "__main__":
    main()
