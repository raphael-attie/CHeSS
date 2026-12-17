"""Prune the SPoCA coronal holes that STRIDE does not confirm, as alternative targets.

Filaments are dark in the AIA 193 A images, like coronal holes, and SPoCA,
which segments those images, can take them for coronal holes. The STRIDE-CH
maps (He I 1083 nm and magnetograms, SOLIS) are more restrictive and leave
the filaments out. This script keeps a SPoCA feature only when STRIDE finds a
coronal hole in it: a feature is a connected area of the SPoCA mask, and it is
kept when at least MIN_OVERLAP of its pixels belong to the STRIDE map
(confidence >= the threshold of the selection, --confidence). Otherwise the
whole feature is removed, unless it is polar: STRIDE often has no polar coronal
hole, so a feature with more than MIN_POLAR_FRACTION of its pixels beyond
POLAR_LATITUDE (north or south, heliographic) is always kept, whatever its
overlap with STRIDE. A feature is kept or removed whole, never cut.

The two masks are read from the union maps of ``make_union_targets.py``
(``CH_Datasets/confidence_<c>/<split>/target_union/``), where they are already on the pixel
grid and at the time of the AIA 193 input. For every map listed in
``CH_Datasets/confidence_<c>/index.csv`` this script writes
``CH_Datasets/confidence_<c>/<split>/target_spoca_pruned/<date>_SPoCA_pruned_map.fits``:

    0  no coronal hole (and everything outside the disk)
    1  SPoCA feature kept
    2  SPoCA feature removed

so that ``data == 1`` is the pruned target and ``data > 0`` the SPoCA mask.

``index.csv`` gets the path of each pruned map, the numbers of SPoCA features
and of removed ones, and the fraction of the SPoCA area that was removed.
``CH_Datasets/confidence_<c>/spoca_pruned_features.csv`` lists every feature with its area and
its overlap with STRIDE.

Usage: uv run python make_pruned_spoca_targets.py [--stride-dir PATH] [--confidence C]
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import astropy.units as u
import numpy as np
import pandas as pd
import sunpy.map
from astropy.io import fits
from scipy import ndimage

from make_stride_datasets import add_dataset_arguments, selection_dir
from make_union_targets import SPOCA, STRIDE

MIN_OVERLAP = 0.01  # smallest fraction of a SPoCA feature that must be in the STRIDE map
POLAR_LATITUDE = 60 * u.deg  # north or south
MIN_POLAR_FRACTION = 0.5  # a feature with more of its pixels beyond POLAR_LATITUDE is always kept
KEPT, REMOVED = 1, 2
INDEX_COLUMNS = ["spoca_pruned_path", "spoca_n_features", "spoca_n_removed", "spoca_removed_area_fraction"]


def prune(stride, spoca, grid_map):
    """Label the connected features of the SPoCA mask and decide which ones to keep.

    stride, spoca: boolean masks on the pixel grid of grid_map. Returns the pruned
    map (KEPT, REMOVED, 0 elsewhere) and one row per feature.
    """
    # Features touching by a corner are one feature.
    labels, n = ndimage.label(spoca, structure=np.ones((3, 3)))
    ids = np.arange(1, n + 1)
    area = ndimage.sum_labels(spoca, labels, ids)
    in_stride = ndimage.sum_labels(stride, labels, ids)
    overlap = in_stride / area
    confirmed = overlap >= MIN_OVERLAP

    # Heliographic latitude of the SPoCA pixels (NaN for the few just off the limb).
    rows, columns = np.nonzero(spoca)
    latitude = grid_map.pixel_to_world(columns * u.pix, rows * u.pix).heliographic_stonyhurst.lat
    polar_px = ndimage.sum_labels(abs(latitude) > POLAR_LATITUDE, labels[rows, columns], ids)
    polar = polar_px / area > MIN_POLAR_FRACTION
    kept = confirmed | polar
    data = np.where(spoca, np.r_[False, kept][labels] * (KEPT - REMOVED) + REMOVED, 0).astype(np.uint8)

    features = pd.DataFrame(
        dict(
            feature=ids,
            area_px=area.astype(int),
            stride_px=in_stride.astype(int),
            stride_fraction_of_feature=overlap,
            feature_fraction_of_stride=in_stride / max(stride.sum(), 1),
            polar_px=polar_px.astype(int),
            polar_only=polar & ~confirmed,
            kept=kept,
        )
    )
    return data, features


def process(dataset_dir, row):
    union_hdu = fits.open(dataset_dir / row.union_path)[1]
    stride = (union_hdu.data & STRIDE) > 0
    spoca = (union_hdu.data & SPOCA) > 0
    data, features = prune(stride, spoca, sunpy.map.Map(union_hdu.data, union_hdu.header))
    n, kept, area = len(features), features.kept, features.area_px

    header = union_hdu.header.copy()  # WCS, date, observer and sources of the union map
    for key in ("CONTENT", "COMMENT", "HISTORY"):
        header.remove(key, remove_all=True)
    header["CONTENT"] = "SPoCA coronal holes pruned with the STRIDE-CH map"
    header["COMMENT"] = "0: none, 1: SPoCA feature kept, 2: SPoCA feature removed"
    header["COMMENT"] = "Same pixel grid and time as the AIA 193 input (AIAFN)"
    header["MIN_OVLP"] = (MIN_OVERLAP, "min fraction of a feature in the STRIDE map")
    header["NFEAT"] = (n, "number of connected SPoCA features")
    header["POLARLAT"] = (POLAR_LATITUDE.value, "[deg] latitude beyond which a pixel is polar")
    header["MIN_POLR"] = (MIN_POLAR_FRACTION, "features with a larger polar fraction are kept")
    header["NPOLAR"] = (int(features.polar_only.sum()), "features kept only for being polar")
    header["NREMOVED"] = (int((~kept).sum()), "number of removed features")
    header["HISTORY"] = "SPoCA features (connected areas) with less than MIN_OVLP of their"
    header["HISTORY"] = "pixels in the STRIDE map (confidence >= CONF_THR) are removed,"
    header["HISTORY"] = "except those with more than MIN_POLR of their pixels beyond"
    header["HISTORY"] = "POLARLAT of heliographic latitude, north or south"
    name = row.filename.replace("ensemble_map", "SPoCA_pruned_map")
    path = dataset_dir / row.split / "target_spoca_pruned" / name
    path.parent.mkdir(exist_ok=True)
    fits.HDUList([fits.PrimaryHDU(), fits.CompImageHDU(data, header)]).writeto(path, overwrite=True)

    features.insert(0, "filename", row.filename)
    features.insert(1, "split", row.split)
    summary = dict(
        spoca_pruned_path=str(path.relative_to(dataset_dir)),
        spoca_n_features=n,
        spoca_n_removed=int((~kept).sum()),
        spoca_removed_area_fraction=area[~kept].sum() / max(area.sum(), 1),
    )
    return summary, features


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_dataset_arguments(parser)
    args = parser.parse_args()

    dataset_dir = selection_dir(args)
    index = pd.read_csv(dataset_dir / "index.csv").drop(columns=INDEX_COLUMNS, errors="ignore")
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(partial(process, dataset_dir), [row for _, row in index.iterrows()]))
    summaries, features = zip(*results)
    index = pd.concat([index, pd.DataFrame(summaries, index=index.index)], axis=1)
    index.to_csv(dataset_dir / "index.csv", index=False, float_format="%.6f")
    features = pd.concat(features, ignore_index=True)
    features.to_csv(dataset_dir / "spoca_pruned_features.csv", index=False, float_format="%.6f")

    print(f"{len(index)} pruned SPoCA maps written")
    per_split = features.groupby("split").apply(
        lambda f: pd.Series(
            dict(
                features=len(f),
                removed=(~f.kept).sum(),
                removed_area_fraction=f.area_px[~f.kept].sum() / f.area_px.sum(),
            )
        ),
        include_groups=False,
    )
    print(per_split.round(3))
    print("maps left without any SPoCA feature:", (index.spoca_n_removed == index.spoca_n_features).sum())


if __name__ == "__main__":
    main()
