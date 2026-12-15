"""Overlay STRIDE-CH ensemble maps on SDO/AIA 193 JPEG2000 images.

The ensemble maps were derived from ground-based SOLIS/VSM He I 1083 nm scans
and live on the SOLIS pixel grid (2048x2048, ~1 arcsec/pixel, seen from Earth).
AIA observes from geosynchronous orbit with a different plate scale (4096x4096,
~0.6 arcsec/pixel), a slightly different apparent solar radius and at a
slightly different time, so the coronal hole (CH) maps cannot be overlaid pixel
for pixel.

For a sample of training maps spread over the whole period, this script:
  1. downloads from Helioviewer (hvpy) the AIA 193 jp2 image closest in time to
     the middle of the SOLIS scan,
  2. reprojects the CH confidence map into the WCS of the AIA image, using the
     observer position, date and plate scale found in both headers, and rotating
     the solar surface differentially over the time offset between the two,
  3. plots the AIA image alone and with the CH contours, the regions with
     confidence >= 0.5 being distinguished from the less certain ones.

Usage: uv run python overlay_stride_on_aia.py [--stride-dir PATH] [-n 12]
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
from astropy.io import fits
from astropy.time import Time
from hvpy import getJP2Image, save_file
from hvpy.datasource import DataSource
from matplotlib.lines import Line2D
from sunpy.coordinates import propagate_with_solar_surface

from make_stride_datasets import DATASET_DIR_NAME, DEFAULT_STRIDE_DIR

CONFIDENCE_THRESHOLD = 0.5
HIGH_COLOR, LOW_COLOR = "cyan", "magenta"


def load_ch_map(path):
    """Read an ensemble map as a sunpy Map, dated at the middle of the SOLIS scan."""
    data, header = fits.getdata(path, header=True)
    # DATE-OBS is the start of the ~11 min scan (STARTIME/STOPTIME, unix seconds).
    mid_scan = Time((header["STARTIME"] + header["STOPTIME"]) / 2, format="unix")
    header["DATE-OBS"] = mid_scan.isot
    return sunpy.map.Map(data, header)


def get_aia_map(ch_map, jp2_path):
    """Download (once) and read the AIA 193 jp2 image closest to the CH map date."""
    if not jp2_path.exists():
        jp2 = getJP2Image(date=ch_map.date.to_datetime(), sourceId=DataSource.AIA_193.value)
        save_file(jp2, str(jp2_path))
    return sunpy.map.Map(jp2_path)


def reproject_ch_map(ch_map, aia_map):
    """Confidence map resampled on the AIA pixel grid, as seen by AIA at its date."""
    # Both maps must place the surface at the same radius, or the reprojection
    # shifts features near the limb (SOLIS: 695.7 Mm, AIA: 696 Mm).
    ch_map.meta["rsun_ref"] = aia_map.meta["rsun_ref"]
    with propagate_with_solar_surface():
        # Nearest neighbour keeps the per-region confidence values intact.
        out = ch_map.reproject_to(aia_map.wcs, order="nearest-neighbor")
    return out.data


def plot_overlay(aia_map, confidence, title, png_path):
    high = confidence >= CONFIDENCE_THRESHOLD
    low = (confidence > 0) & ~high

    fig = plt.figure(figsize=(20, 10.6))
    for i, with_contours in enumerate((False, True)):
        ax = fig.add_subplot(1, 2, i + 1, projection=aia_map)
        aia_map.plot(axes=ax, cmap="sdoaia193", norm=plt.Normalize(0, 255), title="")
        if not with_contours:
            ax.set_title(f"AIA 193  {aia_map.date.strftime('%Y-%m-%d %H:%M:%S')}")
            continue
        ax.contour(low, levels=[0.5], colors=LOW_COLOR, linewidths=1.2)
        ax.contour(high, levels=[0.5], colors=HIGH_COLOR, linewidths=1.2)
        ax.legend(
            handles=[
                Line2D([], [], color=HIGH_COLOR, label=f"CH confidence ≥ {CONFIDENCE_THRESHOLD}"),
                Line2D([], [], color=LOW_COLOR, label=f"CH confidence < {CONFIDENCE_THRESHOLD}"),
            ],
            loc="lower right",
        )
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(png_path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stride-dir", type=Path, default=DEFAULT_STRIDE_DIR)
    parser.add_argument("-n", type=int, default=12, help="number of training maps to plot")
    args = parser.parse_args()

    dataset_dir = args.stride_dir / DATASET_DIR_NAME
    jp2_dir = args.stride_dir / "AIA_193_jp2"
    figures_dir = args.stride_dir / "figures"
    jp2_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(exist_ok=True)

    index = pd.read_csv(dataset_dir / "index.csv")
    train = index[index["split"] == "train"].sort_values("date_obs").reset_index(drop=True)
    # Evenly spaced in the chronological list, so every year is sampled.
    sample = train.iloc[np.linspace(0, len(train) - 1, args.n).round().astype(int)]

    for row in sample.itertuples():
        stem = Path(row.filename).stem.replace("_ensemble_map", "")
        ch_map = load_ch_map(dataset_dir / row.path)
        aia_map = get_aia_map(ch_map, jp2_dir / f"{stem}_AIA_193.jp2")
        dt = (aia_map.date - ch_map.date).to(u.s)
        confidence = reproject_ch_map(ch_map, aia_map)
        title = (
            f"STRIDE-CH (SOLIS mid-scan {ch_map.date.strftime('%Y-%m-%d %H:%M:%S')}) "
            f"reprojected to AIA, Δt = {dt.value:+.0f} s"
        )
        png_path = figures_dir / f"{stem}_CH_on_AIA_193.png"
        plot_overlay(aia_map, confidence, title, png_path)
        print(f"{png_path.name}: AIA {aia_map.date.isot}, dt = {dt.value:+.0f} s")


if __name__ == "__main__":
    main()
