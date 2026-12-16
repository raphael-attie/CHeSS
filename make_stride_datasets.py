"""Build training / validation / test sets from the STRIDE-CH ensemble maps.

The ensemble maps in ``STRIDE-Data/Out/FITS`` are 2048x2048 float64 images: NaN
off-disk, 0 on the quiet disk, and inside each detected coronal hole (CH) region
one confidence value in (0, 1] shared by all pixels of that region.

Selection. A map is kept when
  * every detected CH region has a confidence >= CONFIDENCE_THRESHOLD, and
  * the CHs cover at least MIN_DISK_FRACTION of the solar disk.
The kept maps are then thinned in chronological order so that any two of them
are more than MIN_SEPARATION apart: maps closer than that are nearly identical
and count as consecutive. CONFIDENCE_THRESHOLD is the highest value (to two
decimals) that leaves at least 100 maps after thinning.

Split. Files are split by time, not at random. Each Carrington rotation
(~27 days) goes entirely to one set; in every cycle of 7 rotations, 5 go to
training, 1 to validation and 1 to test, so each set samples the whole
2010-2015 period.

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

CONFIDENCE_THRESHOLD = 0.93  # minimum confidence of every CH region of a map
MIN_DISK_FRACTION = 0.005  # CH area / solar disk area
MIN_SEPARATION = pd.Timedelta(days=2)  # selected maps are further apart than this

# Carrington rotation number modulo ROTATION_CYCLE -> set; all others train.
ROTATION_CYCLE = 7
HELD_OUT_ROTATIONS = {3: "validation", 4: "test"}
SPLITS = ("train", "validation", "test")


def map_statistics(path):
    """Confidence statistics of one ensemble map."""
    data = fits.getdata(path)
    on_disk = data[np.isfinite(data)]
    ch = on_disk[on_disk > 0]
    return {
        "filename": path.name,
        "ch_disk_fraction": ch.size / on_disk.size,
        "min_confidence": float(ch.min()) if ch.size else 0.0,
        "max_confidence": float(ch.max()) if ch.size else 0.0,
    }


def thin(times):
    """Boolean mask keeping, in chronological order, times > MIN_SEPARATION apart."""
    keep = np.zeros(len(times), dtype=bool)
    last = None
    for i, time in enumerate(times):
        if last is None or time - last > MIN_SEPARATION:
            keep[i] = True
            last = time
    return keep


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

    confident = stats[
        (stats["min_confidence"] >= CONFIDENCE_THRESHOLD)
        & (stats["ch_disk_fraction"] >= MIN_DISK_FRACTION)
    ]
    selected = confident[thin(confident["date_obs"])].copy()  # stats is sorted by time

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
               "ch_disk_fraction", "min_confidence", "max_confidence"]
    selected[columns].to_csv(dataset_dir / "index.csv", index=False, float_format="%.6f")

    print(f"{len(paths)} maps, {(stats['max_confidence'] == 0).sum()} without any CH, "
          f"{len(confident)} confident, {len(selected)} selected -> {dataset_dir}")
    counts = selected["split"].value_counts()
    for split in SPLITS:
        print(f"  {split:<10} {counts.get(split, 0):4d}  ({counts.get(split, 0) / len(selected):.0%})")


if __name__ == "__main__":
    main()
