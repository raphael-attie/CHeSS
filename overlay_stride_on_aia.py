"""Overlay STRIDE-CH ensemble maps on their SDO/AIA 193 inputs.

The ensemble maps (targets of ``CH_Datasets``) were derived from ground-based
SOLIS/VSM He I 1083 nm scans and live on the SOLIS pixel grid (2048x2048,
~1 arcsec/pixel, seen from Earth). The AIA level 2 images (inputs, see
``download_sdo_fits.py``) are taken from geosynchronous orbit with a different
plate scale (5000x5000, 0.5 arcsec/pixel) and solar radius convention, and at
a slightly different time, so the coronal hole (CH) maps cannot be overlaid
pixel for pixel. ``CH_Datasets/README.md`` lists these differences.

For a sample of maps of one set, spread over the whole period, this script:
  1. reprojects the CH confidence map into the WCS of its AIA image, using the
     observer position, date, plate scale and orientation found in both headers,
     and rotating the solar surface differentially over the time offset,
  2. plots the AIA image with the CH contours, the regions at or above the
     confidence threshold of the datasets (CONFIDENCE_THRESHOLD of
     make_stride_datasets.py) being distinguished from the less certain ones,
  3. plots the same contours on the two original STRIDE inputs: the SOLIS He I
     1083 nm image (same pixel grid as the CH map, no reprojection) and the
     SOLIS 630.15 nm magnetogram of the same day, usually taken a few hours
     apart, onto which the CH map is reprojected like for AIA,
  4. adds on every panel the contours of the coronal holes SPoCA found on an
     AIA 193 image within about two hours (mask of ``download_spoca_hek.py``,
     on the AIA pixel grid, reprojected like the CH map on the SOLIS images).

Usage: uv run python overlay_stride_on_aia.py [--stride-dir PATH]
           [--split train|validation|test] [-n 12] [--figures-dir PATH]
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
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from sunpy.coordinates import get_earth, propagate_with_solar_surface

from make_stride_datasets import CONFIDENCE_THRESHOLD, DATASET_DIR_NAME, DEFAULT_STRIDE_DIR

HIGH_COLOR, LOW_COLOR, SPOCA_COLOR = "cyan", "magenta", "yellow"


def load_ch_map(path):
    """Read an ensemble map as a sunpy Map, dated at the middle of the SOLIS scan."""
    data, header = fits.getdata(path, header=True)
    # DATE-OBS is the start of the ~11 min scan (STARTIME/STOPTIME, unix seconds).
    mid_scan = Time((header["STARTIME"] + header["STOPTIME"]) / 2, format="unix")
    header["DATE-OBS"] = mid_scan.isot
    return sunpy.map.Map(data, header)


def first_plane(data):
    """Some SOLIS files stack extra planes (continuum, ...) after the main image."""
    return data[0] if data.ndim == 3 else data


def load_magnetogram(mag_dir, stem, ch_map):
    """Read the SOLIS magnetogram taken on the same day as the CH map."""
    (path,) = mag_dir.glob(f"{stem[:10]}__*.fts")
    data, header = fits.getdata(path, header=True)
    data = first_plane(data)
    header["DATE-OBS"] = header["DATE-AVG"]  # middle of the scan
    # The header declares a mirrored solar-X axis (CDELT1 < 0), but the pixel
    # array has west on the right like the He I image: the magnetic regions
    # only line up with the He I plage without the mirroring.
    header["CDELT1"] = abs(header["CDELT1"])
    # No observer in the header: SOLIS observes from the ground.
    earth = get_earth(header["DATE-OBS"])
    header["HGLN_OBS"] = earth.lon.to_value(u.deg)
    header["HGLT_OBS"] = earth.lat.to_value(u.deg)
    header["DSUN_OBS"] = earth.radius.to_value(u.m)
    header["RSUN_REF"] = ch_map.meta["rsun_ref"]
    return sunpy.map.Map(data, header)


def reproject_ch_map(ch_map, target_map):
    """Confidence map (or SPoCA mask) resampled on the pixel grid of target_map, as seen at its date."""
    # Both maps must place the surface at the same radius, or the reprojection
    # shifts features near the limb (SOLIS: 695.7 Mm, AIA: 696 Mm).
    ch_map = sunpy.map.Map(ch_map.data, {**ch_map.meta, "rsun_ref": target_map.meta["rsun_ref"]})
    with propagate_with_solar_surface():
        # Nearest neighbour keeps the per-region confidence values intact.
        out = ch_map.reproject_to(target_map.wcs, order="nearest-neighbor")
    return out.data


def add_contours(ax, confidence, spoca_mask):
    high = confidence >= CONFIDENCE_THRESHOLD
    low = (confidence > 0) & ~high
    ax.contour(spoca_mask > 0, levels=[0.5], colors=SPOCA_COLOR, linewidths=1.2)
    ax.contour(low, levels=[0.5], colors=LOW_COLOR, linewidths=1.2)
    ax.contour(high, levels=[0.5], colors=HIGH_COLOR, linewidths=1.2)
    ax.legend(
        handles=[
            Line2D([], [], color=HIGH_COLOR, label=f"STRIDE CH confidence ≥ {CONFIDENCE_THRESHOLD}"),
            Line2D([], [], color=LOW_COLOR, label=f"STRIDE CH confidence < {CONFIDENCE_THRESHOLD}"),
            Line2D([], [], color=SPOCA_COLOR, label="SPoCA CH (HEK)"),
        ],
        loc="lower right",
    )


def offset(map_, ch_map):
    return f"Δt = {(map_.date - ch_map.date).to_value(u.s):+.0f} s"


def plot_overlay(ch_map, aia_map, he_map, mag_map, spoca_map, png_path):
    def date(m):
        return m.date.strftime("%Y-%m-%d %H:%M:%S")

    fig = plt.figure(figsize=(30, 10.6))

    ax = fig.add_subplot(1, 3, 1, projection=aia_map)
    rate_map = aia_map / aia_map.exposure_time
    rate_map.plot(axes=ax, cmap="sdoaia193", norm=LogNorm(20, 5000, clip=True))  # DN/s
    add_contours(ax, reproject_ch_map(ch_map, aia_map), spoca_map.data)
    ax.set_title(
        f"STRIDE-CH reprojected to AIA 193 level 2 {date(aia_map)}, {offset(aia_map, ch_map)}"
    )

    # Display ranges of the STRIDE report: +/- 100 mA (He I), +/- 50 G (magnetogram).
    ax = fig.add_subplot(1, 3, 2, projection=he_map)
    he_map.plot(axes=ax, cmap="gray", norm=plt.Normalize(-100, 100))
    add_contours(ax, ch_map.data, reproject_ch_map(spoca_map, he_map))
    ax.set_title(f"STRIDE-CH on its SOLIS He I 1083 nm input, mid-scan {date(he_map)}")

    ax = fig.add_subplot(1, 3, 3, projection=mag_map)
    mag_map.plot(axes=ax, cmap="gray", norm=plt.Normalize(-50, 50))
    add_contours(ax, reproject_ch_map(ch_map, mag_map), reproject_ch_map(spoca_map, mag_map))
    ax.set_title(
        f"STRIDE-CH reprojected to SOLIS magnetogram {date(mag_map)}, {offset(mag_map, ch_map)}"
    )

    fig.tight_layout()
    fig.savefig(png_path, dpi=200)
    plt.close(fig)
    return offset(aia_map, ch_map), offset(mag_map, ch_map)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stride-dir", type=Path, default=DEFAULT_STRIDE_DIR)
    parser.add_argument("--split", default="train", choices=["train", "validation", "test"])
    parser.add_argument("-n", type=int, default=12, help="number of maps to plot, 0 for the whole set")
    parser.add_argument("--figures-dir", type=Path, help="default: CH_Datasets/figures")
    args = parser.parse_args()

    dataset_dir = args.stride_dir / DATASET_DIR_NAME
    figures_dir = args.figures_dir or dataset_dir / "figures"
    figures_dir.mkdir(exist_ok=True)

    index = pd.read_csv(dataset_dir / "index.csv")
    maps = index[index["split"] == args.split].sort_values("date_obs").reset_index(drop=True)
    n = min(args.n, len(maps)) or len(maps)
    # Evenly spaced in the chronological list, so every year is sampled.
    sample = maps.iloc[np.linspace(0, len(maps) - 1, n).round().astype(int)]

    for row in sample.itertuples():
        stem = Path(row.filename).stem.replace("_ensemble_map", "")
        ch_map = load_ch_map(dataset_dir / row.target_path)
        aia_map = sunpy.map.Map(dataset_dir / row.aia_path)
        # The He I input shares the pixel grid (and so the WCS) of the CH map.
        he_data = first_plane(fits.getdata(args.stride_dir / "In" / "He" / f"{stem}.fts"))
        he_map = sunpy.map.Map(he_data, ch_map.meta)
        mag_map = load_magnetogram(args.stride_dir / "In" / "Mag", stem, ch_map)
        # The SPoCA mask is on the pixel grid of the AIA image, at its date.
        spoca_map = sunpy.map.Map(fits.getdata(dataset_dir / row.spoca_mask_path, 1), aia_map.meta)
        png_path = figures_dir / f"{stem}_CH_on_AIA_193.png"
        offsets = plot_overlay(ch_map, aia_map, he_map, mag_map, spoca_map, png_path)
        print(f"{png_path.name}: AIA {offsets[0]}, magnetogram {offsets[1]}")


if __name__ == "__main__":
    main()
