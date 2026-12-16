"""Overlay STRIDE-CH ensemble maps on SDO/AIA 193 JPEG2000 images.

The ensemble maps were derived from ground-based SOLIS/VSM He I 1083 nm scans
and live on the SOLIS pixel grid (2048x2048, ~1 arcsec/pixel, seen from Earth).
AIA observes from geosynchronous orbit with a different plate scale (4096x4096,
~0.6 arcsec/pixel), a slightly different apparent solar radius and at a
slightly different time, so the coronal hole (CH) maps cannot be overlaid pixel
for pixel.

For a sample of maps of one set, spread over the whole period, this script:
  1. downloads from Helioviewer (hvpy) the AIA 193 jp2 image closest in time to
     the middle of the SOLIS scan,
  2. reprojects the CH confidence map into the WCS of the AIA image, using the
     observer position, date and plate scale found in both headers, and rotating
     the solar surface differentially over the time offset between the two,
  3. plots the AIA image with the CH contours, the regions with confidence
     >= 0.5 being distinguished from the less certain ones,
  4. plots the same contours on the two original STRIDE inputs: the SOLIS He I
     1083 nm image (same pixel grid as the CH map, no reprojection) and the
     SOLIS 630.15 nm magnetogram of the same day, usually taken a few hours
     apart, onto which the CH map is reprojected like for AIA.

Usage: uv run python overlay_stride_on_aia.py [--stride-dir PATH]
           [--split train|validation|test] [-n 12] [--figures-dir PATH]
"""

import argparse
from datetime import timedelta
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
from sunpy.coordinates import get_earth, propagate_with_solar_surface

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


def get_aia_map(ch_map, jp2_path):
    """Download (once) and read the AIA 193 jp2 image closest to the CH map date."""
    date = ch_map.date.to_datetime()
    for _ in range(10):
        if not jp2_path.exists():
            save_file(getJP2Image(date=date, sourceId=DataSource.AIA_193.value), str(jp2_path))
        aia_map = sunpy.map.Map(jp2_path)
        ny, nx = aia_map.data.shape
        centre = aia_map.data[3 * ny // 8 : 5 * ny // 8, 3 * nx // 8 : 5 * nx // 8]
        if (centre == 0).mean() < 0.1:
            return aia_map
        # Helioviewer has some partial frames: try the image one minute before.
        print(f"{jp2_path.name}: partial AIA image at {aia_map.date.isot}, trying an earlier one")
        jp2_path.unlink()
        date = aia_map.date.to_datetime() - timedelta(minutes=1)
    raise RuntimeError(f"no complete AIA 193 image found near {ch_map.date.isot}")


def reproject_ch_map(ch_map, target_map):
    """Confidence map resampled on the pixel grid of target_map, as seen at its date."""
    # Both maps must place the surface at the same radius, or the reprojection
    # shifts features near the limb (SOLIS: 695.7 Mm, AIA: 696 Mm).
    ch_map = sunpy.map.Map(ch_map.data, {**ch_map.meta, "rsun_ref": target_map.meta["rsun_ref"]})
    with propagate_with_solar_surface():
        # Nearest neighbour keeps the per-region confidence values intact.
        out = ch_map.reproject_to(target_map.wcs, order="nearest-neighbor")
    return out.data


def add_contours(ax, confidence):
    high = confidence >= CONFIDENCE_THRESHOLD
    low = (confidence > 0) & ~high
    ax.contour(low, levels=[0.5], colors=LOW_COLOR, linewidths=1.2)
    ax.contour(high, levels=[0.5], colors=HIGH_COLOR, linewidths=1.2)
    ax.legend(
        handles=[
            Line2D([], [], color=HIGH_COLOR, label=f"CH confidence ≥ {CONFIDENCE_THRESHOLD}"),
            Line2D([], [], color=LOW_COLOR, label=f"CH confidence < {CONFIDENCE_THRESHOLD}"),
        ],
        loc="lower right",
    )


def offset(map_, ch_map):
    return f"Δt = {(map_.date - ch_map.date).to_value(u.s):+.0f} s"


def plot_overlay(ch_map, aia_map, he_map, mag_map, png_path):
    def date(m):
        return m.date.strftime("%Y-%m-%d %H:%M:%S")

    fig = plt.figure(figsize=(30, 10.6))

    ax = fig.add_subplot(1, 3, 1, projection=aia_map)
    aia_map.plot(axes=ax, cmap="sdoaia193", norm=plt.Normalize(0, 255))
    add_contours(ax, reproject_ch_map(ch_map, aia_map))
    ax.set_title(
        f"STRIDE-CH reprojected to AIA 193 {date(aia_map)}, {offset(aia_map, ch_map)}"
    )

    # Display ranges of the STRIDE report: +/- 100 mA (He I), +/- 50 G (magnetogram).
    ax = fig.add_subplot(1, 3, 2, projection=he_map)
    he_map.plot(axes=ax, cmap="gray", norm=plt.Normalize(-100, 100))
    add_contours(ax, ch_map.data)
    ax.set_title(f"STRIDE-CH on its SOLIS He I 1083 nm input, mid-scan {date(he_map)}")

    ax = fig.add_subplot(1, 3, 3, projection=mag_map)
    mag_map.plot(axes=ax, cmap="gray", norm=plt.Normalize(-50, 50))
    add_contours(ax, reproject_ch_map(ch_map, mag_map))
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
    parser.add_argument("--figures-dir", type=Path, help="default: <stride-dir>/figures")
    args = parser.parse_args()

    dataset_dir = args.stride_dir / DATASET_DIR_NAME
    jp2_dir = args.stride_dir / "AIA_193_jp2"
    figures_dir = args.figures_dir or args.stride_dir / "figures"
    jp2_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(exist_ok=True)

    index = pd.read_csv(dataset_dir / "index.csv")
    maps = index[index["split"] == args.split].sort_values("date_obs").reset_index(drop=True)
    n = min(args.n, len(maps)) or len(maps)
    # Evenly spaced in the chronological list, so every year is sampled.
    sample = maps.iloc[np.linspace(0, len(maps) - 1, n).round().astype(int)]

    for row in sample.itertuples():
        stem = Path(row.filename).stem.replace("_ensemble_map", "")
        ch_map = load_ch_map(dataset_dir / row.path)
        aia_map = get_aia_map(ch_map, jp2_dir / f"{stem}_AIA_193.jp2")
        # The He I input shares the pixel grid (and so the WCS) of the CH map.
        he_data = first_plane(fits.getdata(args.stride_dir / "In" / "He" / f"{stem}.fts"))
        he_map = sunpy.map.Map(he_data, ch_map.meta)
        mag_map = load_magnetogram(args.stride_dir / "In" / "Mag", stem, ch_map)
        png_path = figures_dir / f"{stem}_CH_on_AIA_193.png"
        offsets = plot_overlay(ch_map, aia_map, he_map, mag_map, png_path)
        print(f"{png_path.name}: AIA {offsets[0]}, magnetogram {offsets[1]}")


if __name__ == "__main__":
    main()
