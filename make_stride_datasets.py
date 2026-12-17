"""Build training / validation / test sets from the STRIDE-CH ensemble maps.

The ensemble maps in ``STRIDE-Data/Out/FITS`` are 2048x2048 float64 images: NaN
off-disk, 0 on the quiet disk, and inside each detected coronal hole (CH) region
one confidence value in (0, 1] shared by all pixels of that region.

Selection. A map is kept when
  * every detected CH region has a confidence >= CONFIDENCE_THRESHOLD, and
  * the CHs cover at least MIN_DISK_FRACTION of the solar disk.
The kept maps are then thinned in chronological order so that any two of them
are more than MIN_SEPARATION apart: maps closer than that are nearly identical
and count as consecutive. At least 100 maps remain after thinning for a
CONFIDENCE_THRESHOLD up to 0.93; 0.9 is used to keep some more.

Several selections can coexist: the one made with ``--confidence C`` lives in
``CH_Datasets/confidence_<c>/`` (``confidence_0.9``, ``confidence_0.8``, ...),
with its own ``index.csv``. The other scripts take the same option to work on
it. The downloaded SDO files are shared by all the selections.

Split. The thinned maps count as independent, so they are dealt out in
chronological order following SPLIT_PATTERN: of every 7 consecutive selected
maps, 5 go to training, 1 to validation and 1 to test. Each set therefore
samples the whole 2010-2015 period evenly.

Layout. In ``CH_Datasets/confidence_<c>/``, each set has a ``target`` directory of relative symlinks to the selected
ensemble maps (no data is duplicated) and an ``input`` directory for the
matching SDO images (AIA 193, HMI magnetogram), filled afterwards by ``download_sdo_fits.py``.
``index.csv`` lists the selected maps; running this script rewrites it and
clears the input links, so run ``download_sdo_fits.py`` again after it.

Usage: uv run python make_stride_datasets.py [--stride-dir PATH] [--confidence C]
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

DEFAULT_STRIDE_DIR = Path.home() / "data" / "CHESS" / "Jaime_Landeros" / "STRIDE-Data"
DATASET_DIR_NAME = "CH_Datasets"

CONFIDENCE_THRESHOLD = 0.9  # default minimum confidence of every CH region of a map
MIN_DISK_FRACTION = 0.005  # CH area / solar disk area
MIN_SEPARATION = pd.Timedelta(days=2)  # selected maps are further apart than this

# Sets of successive selected maps, repeated over the whole period.
SPLIT_PATTERN = ("train", "train", "validation", "train", "train", "train", "test")
SPLITS = ("train", "validation", "test")


def add_dataset_arguments(parser):
    """Options naming one selection, shared by all the scripts working on it."""
    parser.add_argument("--stride-dir", type=Path, default=DEFAULT_STRIDE_DIR)
    parser.add_argument(
        "--confidence",
        type=float,
        default=CONFIDENCE_THRESHOLD,
        help="minimum confidence of every CH region of the selected maps (default: %(default)s)",
    )


def selection_dir(args):
    """Directory of the selection made with the confidence threshold of args."""
    return args.stride_dir.expanduser() / DATASET_DIR_NAME / f"confidence_{args.confidence:g}"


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
    add_dataset_arguments(parser)
    args = parser.parse_args()
    stride_dir = args.stride_dir.expanduser()

    fits_dir = stride_dir / "Out" / "FITS"
    paths = sorted(fits_dir.glob("*_ensemble_map.fits"))
    if not paths:
        raise SystemExit(f"No ensemble maps found in {fits_dir}")

    with ProcessPoolExecutor() as pool:
        stats = pd.DataFrame(pool.map(map_statistics, paths, chunksize=8))

    # File names start with the He I observation time: YYYY_MM_DD__HH_MM.
    stats["date_obs"] = pd.to_datetime(stats["filename"].str[:17], format="%Y_%m_%d__%H_%M")

    confident = stats[
        (stats["min_confidence"] >= args.confidence)
        & (stats["ch_disk_fraction"] >= MIN_DISK_FRACTION)
    ]
    selected = confident[thin(confident["date_obs"])].copy()  # stats is sorted by time
    selected["split"] = np.resize(SPLIT_PATTERN, len(selected))

    dataset_dir = selection_dir(args)
    for split in SPLITS:
        for kind in ("target", "input"):
            kind_dir = dataset_dir / split / kind
            kind_dir.mkdir(parents=True, exist_ok=True)
            for stale in kind_dir.iterdir():  # links from a previous run
                if stale.is_symlink():
                    stale.unlink()
    selected["target_path"] = selected["split"] + "/target/" + selected["filename"]
    for filename, link in zip(selected["filename"], selected["target_path"]):
        link_path = dataset_dir / link
        link_path.symlink_to(os.path.relpath(fits_dir / filename, link_path.parent))

    columns = ["filename", "split", "target_path", "date_obs",
               "ch_disk_fraction", "min_confidence", "max_confidence"]
    selected[columns].to_csv(dataset_dir / "index.csv", index=False, float_format="%.6f")

    print(f"{len(paths)} maps, {(stats['max_confidence'] == 0).sum()} without any CH, "
          f"{len(confident)} confident, {len(selected)} selected -> {dataset_dir}")
    counts = selected["split"].value_counts()
    for split in SPLITS:
        print(f"  {split:<10} {counts.get(split, 0):4d}  ({counts.get(split, 0) / len(selected):.0%})")


if __name__ == "__main__":
    main()
