"""Overlay the pruned SPoCA coronal holes and the STRIDE-CH map on the AIA 193 inputs.

One figure per map of a set, to check ``make_pruned_spoca_targets.py``: the
AIA 193 image with the contours of the SPoCA features that were kept, of those
that were removed, and of the STRIDE map (confidence >= the threshold of the
selection, --confidence) that decided between them, and the two parallels of POLAR_LATITUDE beyond
which the polar pixels of a feature are counted. The masks are on the pixel grid of the
AIA image (``target_spoca_pruned`` and ``target_union`` maps), so nothing is
reprojected.

With ``--compare C``, a second panel on the left shows the same pruning done
with a higher STRIDE confidence threshold C: the STRIDE regions below C are
left out (drawn apart), and the SPoCA features are pruned again without them.
For a map whose regions all reach C the two panels are identical. A third
panel shows the masks of the selection on the SOLIS 630.15 nm magnetogram that
STRIDE used, reprojected to its pixel grid and rotated differentially to the
middle of its scan.

Usage: uv run python overlay_pruned_spoca_on_aia.py [--stride-dir PATH]
           [--split train|validation|test] [--compare C] [--figures-dir PATH]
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
from scipy import ndimage
from sunpy.coordinates import HeliographicStonyhurst

from make_pruned_spoca_targets import KEPT, MIN_OVERLAP, MIN_POLAR_FRACTION, POLAR_LATITUDE, REMOVED, prune
from make_stride_datasets import add_dataset_arguments, selection_dir
from make_union_targets import STRIDE
from overlay_stride_on_aia import load_ch_map, load_magnetogram, reproject_ch_map

STRIDE_COLOR, LOW_COLOR, KEPT_COLOR, REMOVED_COLOR, PARALLEL_COLOR = "cyan", "magenta", "yellow", "red", "white"
MIN_COUNTED_AREA = 100  # pixels; smaller features are specks left by thin limb polygons


def count(mask):
    """Number of connected features of at least MIN_COUNTED_AREA pixels."""
    labels, n = ndimage.label(mask, structure=np.ones((3, 3)))
    return int((ndimage.sum_labels(mask, labels, np.arange(1, n + 1)) >= MIN_COUNTED_AREA).sum())


def plot_panel(ax, image_map, stride, pruned, threshold, left_out=None, left_out_label=None):
    """Image with the STRIDE map used (>= threshold) and the SPoCA features it kept or removed.

    image_map: AIA 193 image or SOLIS magnetogram; the masks are on its pixel grid.
    """
    if "exptime" in image_map.meta:
        rate_map = image_map / image_map.exposure_time
        rate_map.plot(axes=ax, cmap="sdoaia193", norm=LogNorm(20, 5000, clip=True))  # DN/s
    else:
        image_map.plot(axes=ax, cmap="gray", norm=plt.Normalize(-50, 50))  # G, range of the STRIDE report
    ax.contour(pruned == REMOVED, levels=[0.5], colors=REMOVED_COLOR, linewidths=1.2, linestyles="dashed")
    ax.contour(pruned == KEPT, levels=[0.5], colors=KEPT_COLOR, linewidths=1.4)
    ax.contour(stride, levels=[0.5], colors=STRIDE_COLOR, linewidths=1.2)
    handles = [Line2D([], [], color=STRIDE_COLOR, label=f"STRIDE CH (confidence ≥ {threshold:g})")]
    if left_out is not None and left_out.any():
        ax.contour(left_out, levels=[0.5], colors=LOW_COLOR, linewidths=1.2, linestyles="dotted")
        label = left_out_label or f"STRIDE CH left out (< {threshold:g})"
        handles.append(Line2D([], [], color=LOW_COLOR, linestyle="dotted", label=label))
    # Visible part of the two parallels.
    longitude = np.linspace(-180, 180, 721) * u.deg
    frame = HeliographicStonyhurst(obstime=image_map.date, rsun=image_map.rsun_meters)
    observer = image_map.observer_coordinate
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
        handles=handles
        + [
            Line2D([], [], color=KEPT_COLOR, label=f"SPoCA kept (≥ {MIN_OVERLAP:.0%} in STRIDE, or > {MIN_POLAR_FRACTION:.0%} polar)"),
            Line2D([], [], color=REMOVED_COLOR, linestyle="dashed", label="SPoCA removed"),
            Line2D([], [], color=PARALLEL_COLOR, linestyle="dotted", label=f"latitude ±{POLAR_LATITUDE.value:.0f}°"),
        ],
        loc="lower right",
    )
    ax.set_title(
        f"STRIDE confidence ≥ {threshold:g}: {count(pruned == KEPT)} SPoCA features kept, "
        f"{count(pruned == REMOVED)} removed"
    )


def plot(stride_dir, dataset_dir, row, confidence, compare, png_path):
    aia_map = sunpy.map.Map(dataset_dir / row.aia_path)
    stride = (fits.getdata(dataset_dir / row.union_path, 1) & STRIDE) > 0
    pruned = fits.getdata(dataset_dir / row.spoca_pruned_path, 1)
    date = aia_map.date.strftime("%Y-%m-%d %H:%M:%S")

    if compare is None:
        fig = plt.figure(figsize=(12, 12))
        plot_panel(fig.add_subplot(projection=aia_map), aia_map, stride, pruned, confidence)
        fig.suptitle(f"AIA 193 {date}")
    else:
        # Same pruning with only the STRIDE regions of the higher confidence.
        ch_map = load_ch_map(dataset_dir / row.target_path)
        stride_high = reproject_ch_map(ch_map, aia_map) >= compare
        pruned_high, _ = prune(stride_high, pruned > 0, aia_map)
        fig = plt.figure(figsize=(36, 12.4))
        ax = fig.add_subplot(1, 3, 1, projection=aia_map)
        plot_panel(ax, aia_map, stride_high, pruned_high, compare, left_out=stride & ~stride_high)
        plot_panel(fig.add_subplot(1, 3, 2, projection=aia_map), aia_map, stride, pruned, confidence)

        # Same masks as the middle panel on the SOLIS magnetogram STRIDE used, on
        # its pixel grid and at its date: the STRIDE map is resampled from its own
        # grid (that of the He I image), the pruned SPoCA map from the AIA grid,
        # both rotated differentially to the middle of the magnetogram scan.
        mag_map = load_magnetogram(stride_dir / "In" / "Mag", row.filename[:17], ch_map)
        ch_on_mag = reproject_ch_map(ch_map, mag_map)
        pruned_on_mag = reproject_ch_map(sunpy.map.Map(pruned, aia_map.meta), mag_map)
        ax = fig.add_subplot(1, 3, 3, projection=mag_map)
        plot_panel(
            ax, mag_map, ch_on_mag >= compare, pruned_on_mag, compare,
            left_out=(ch_on_mag >= confidence) & (ch_on_mag < compare),
            left_out_label=f"STRIDE CH ({confidence:g} ≤ confidence < {compare:g})",
        )
        ax.set_title(
            f"Pruning at ≥ {confidence:g} on the SOLIS magnetogram {mag_map.date.strftime('%Y-%m-%d %H:%M:%S')} "
            f"(AIA {(mag_map.date - aia_map.date).to_value(u.min):+.0f} min, "
            f"He I {(mag_map.date - ch_map.date).to_value(u.min):+.0f} min)"
        )
        same = "identical" if (pruned_high == pruned).all() else "DIFFERENT"
        fig.suptitle(
            f"AIA 193 {date}, lowest STRIDE confidence of the map {row.min_confidence:.2f}: "
            f"pruned SPoCA maps {same}",
            fontsize=16,
        )
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_dataset_arguments(parser)
    parser.add_argument("--split", default="test", choices=["train", "validation", "test"])
    parser.add_argument("--compare", type=float, help="higher STRIDE confidence shown in a left panel")
    parser.add_argument("--figures-dir", type=Path, help="default: in CH_Datasets/confidence_<c>/figures")
    args = parser.parse_args()

    dataset_dir = selection_dir(args)
    name = "spoca_pruned" if args.compare is None else f"spoca_pruned_{args.compare:g}_vs_{args.confidence:g}"
    figures_dir = args.figures_dir or dataset_dir / "figures" / name
    figures_dir.mkdir(parents=True, exist_ok=True)

    index = pd.read_csv(dataset_dir / "index.csv")
    for row in index[index["split"] == args.split].sort_values("date_obs").itertuples():
        stem = row.filename.replace("_ensemble_map.fits", "")
        png_path = figures_dir / f"{stem}_SPoCA_pruned_on_AIA_193.png"
        plot(args.stride_dir.expanduser(), dataset_dir, row, args.confidence, args.compare, png_path)
        print(png_path.name)


if __name__ == "__main__":
    main()
