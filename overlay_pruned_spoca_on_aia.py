"""Overlay the pruned SPoCA coronal holes and the STRIDE-CH map on the AIA 193 inputs.

One figure per map of a set, to check ``make_pruned_spoca_targets.py``: the
AIA 193 image with the contours of the SPoCA features that were kept, of those
that were removed, and of the STRIDE map (confidence >= CONFIDENCE_THRESHOLD)
that decided between them, and the two parallels of POLAR_LATITUDE beyond
which the polar pixels of a feature are counted. The masks are on the pixel grid of the
AIA image (``target_spoca_pruned`` and ``target_union`` maps), so nothing is
reprojected.

Usage: uv run python overlay_pruned_spoca_on_aia.py [--stride-dir PATH]
           [--split train|validation|test] [--figures-dir PATH]
"""

import argparse
from pathlib import Path

import astropy.units as u
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sunpy.map
import sunpy.visualization.colormaps  # noqa: F401  registers the SDO colormaps
from astropy.coordinates import SkyCoord
from astropy.io import fits
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from sunpy.coordinates import HeliographicStonyhurst

from make_pruned_spoca_targets import KEPT, MIN_OVERLAP, MIN_POLAR_FRACTION, POLAR_LATITUDE, REMOVED
from make_stride_datasets import CONFIDENCE_THRESHOLD, DATASET_DIR_NAME, DEFAULT_STRIDE_DIR
from make_union_targets import STRIDE

STRIDE_COLOR, KEPT_COLOR, REMOVED_COLOR, PARALLEL_COLOR = "cyan", "yellow", "red", "white"


def plot(dataset_dir, row, png_path):
    aia_map = sunpy.map.Map(dataset_dir / row.aia_path)
    stride = fits.getdata(dataset_dir / row.union_path, 1) & STRIDE
    pruned = fits.getdata(dataset_dir / row.spoca_pruned_path, 1)

    fig = plt.figure(figsize=(12, 12))
    ax = fig.add_subplot(projection=aia_map)
    rate_map = aia_map / aia_map.exposure_time
    rate_map.plot(axes=ax, cmap="sdoaia193", norm=LogNorm(20, 5000, clip=True))  # DN/s
    ax.contour(pruned == REMOVED, levels=[0.5], colors=REMOVED_COLOR, linewidths=1.2, linestyles="dashed")
    ax.contour(pruned == KEPT, levels=[0.5], colors=KEPT_COLOR, linewidths=1.4)
    ax.contour(stride, levels=[0.5], colors=STRIDE_COLOR, linewidths=1.2)
    # Visible part of the two parallels.
    longitude = np.linspace(-180, 180, 721) * u.deg
    frame = HeliographicStonyhurst(obstime=aia_map.date, rsun=aia_map.rsun_meters)
    observer = aia_map.observer_coordinate
    for latitude in (-POLAR_LATITUDE, POLAR_LATITUDE):
        # Front side: less than 90 deg from the point under the observer.
        visible = np.sin(latitude) * np.sin(observer.lat) + np.cos(latitude) * np.cos(observer.lat) * np.cos(
            longitude - observer.lon
        ) > 0
        parallel = SkyCoord(longitude[visible], latitude, frame=frame)
        ax.plot_coord(parallel, color=PARALLEL_COLOR, linewidth=0.8, linestyle="dotted")
    ax.set_xlim(-0.5, pruned.shape[1] - 0.5)
    ax.set_ylim(-0.5, pruned.shape[0] - 0.5)
    ax.legend(
        handles=[
            Line2D([], [], color=STRIDE_COLOR, label=f"STRIDE CH (confidence ≥ {CONFIDENCE_THRESHOLD})"),
            Line2D([], [], color=KEPT_COLOR, label=f"SPoCA kept (≥ {MIN_OVERLAP:.0%} in STRIDE, or > {MIN_POLAR_FRACTION:.0%} polar)"),
            Line2D([], [], color=REMOVED_COLOR, linestyle="dashed", label="SPoCA removed"),
            Line2D([], [], color=PARALLEL_COLOR, linestyle="dotted", label=f"latitude ±{POLAR_LATITUDE.value:.0f}°"),
        ],
        loc="lower right",
    )
    n_kept = row.spoca_n_features - row.spoca_n_removed
    ax.set_title(
        f"AIA 193 {aia_map.date.strftime('%Y-%m-%d %H:%M:%S')}: "
        f"{n_kept} SPoCA features kept, {row.spoca_n_removed} removed"
    )
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stride-dir", type=Path, default=DEFAULT_STRIDE_DIR)
    parser.add_argument("--split", default="test", choices=["train", "validation", "test"])
    parser.add_argument("--figures-dir", type=Path, help="default: CH_Datasets/figures/spoca_pruned")
    args = parser.parse_args()

    dataset_dir = args.stride_dir.expanduser() / DATASET_DIR_NAME
    figures_dir = args.figures_dir or dataset_dir / "figures" / "spoca_pruned"
    figures_dir.mkdir(parents=True, exist_ok=True)

    index = pd.read_csv(dataset_dir / "index.csv")
    for row in index[index["split"] == args.split].sort_values("date_obs").itertuples():
        stem = row.filename.replace("_ensemble_map.fits", "")
        png_path = figures_dir / f"{stem}_SPoCA_pruned_on_AIA_193.png"
        plot(dataset_dir, row, png_path)
        print(png_path.name)


if __name__ == "__main__":
    main()
