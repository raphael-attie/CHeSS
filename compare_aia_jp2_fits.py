"""Compare Helioviewer AIA 193 jp2 images with the original JSOC level 1 FITS.

The jp2 files are 8-bit renderings of the AIA images. Their intensity scaling
is chosen by the software that made them, which changed over the mission: the
early ones look washed out. To tell what comes from the jp2 processing and what
from the data, this script downloads from JSOC (series aia.lev1_euv_12s) the
level 1 FITS image taken at the time of each jp2 image, and for each date plots
  * the jp2 image as distributed (bytes 0-255),
  * the FITS image, reprojected on the jp2 pixel grid, in DN/s with one fixed
    logarithmic scaling shared by all dates and the same colormap,
  * the transfer function of the jp2 processing: jp2 byte value against FITS
    DN/s, pixel by pixel.
A last figure overlays the transfer functions of all dates.

The jp2 files are those downloaded by overlay_stride_on_aia.py, named by the
date of the STRIDE map they go with.

Usage: uv run python compare_aia_jp2_fits.py --email JSOC_REGISTERED_EMAIL
           [--stride-dir PATH] [STEM ...]
"""

import argparse
import os
from pathlib import Path

import astropy.units as u
import drms
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sunpy.map
import sunpy.visualization.colormaps  # noqa: F401  registers the SDO colormaps
from astropy.time import Time
from sunpy.coordinates import SphericalScreen
from matplotlib.colors import LogNorm

from make_stride_datasets import DATASET_DIR_NAME, DEFAULT_STRIDE_DIR

# Early test-set dates (washed-out jp2) and a later one for reference.
DEFAULT_STEMS = ["2010_10_07__19_28", "2010_11_17__18_40", "2011_01_08__18_11", "2013_01_17__18_54"]
FITS_NORM = LogNorm(20, 5000)  # DN/s, same for all dates
RATE_BINS = np.geomspace(1, 20000, 120)


def get_fits_map(jp2_map, fits_path, client):
    """Download (once) and read the level 1 FITS image taken at the jp2 image time."""
    if not fits_path.exists():
        t = jp2_map.date
        query = f"aia.lev1_euv_12s[{(t - 12 * u.s).strftime('%Y-%m-%dT%H:%M:%SZ')}/24s][193]"
        keys = client.query(query, key="T_REC,T_OBS")
        dt = np.abs((Time(list(keys["T_OBS"].str.rstrip("Z")), scale="utc") - t).to_value(u.s))
        record = f"aia.lev1_euv_12s[{keys['T_REC'][dt.argmin()]}][193]{{image}}"
        export = client.export(record, method="url", protocol="fits")
        export.wait()
        downloaded = export.download(str(fits_path.parent))["download"][0]
        os.rename(downloaded, fits_path)
    return sunpy.map.Map(fits_path)


def transfer_function(rate, jp2_bytes):
    """Median jp2 byte value in logarithmic bins of FITS count rate."""
    which = np.digitize(rate, RATE_BINS)
    centres = np.sqrt(RATE_BINS[:-1] * RATE_BINS[1:])
    median = np.array(
        [np.median(jp2_bytes[which == i]) if (which == i).sum() > 200 else np.nan
         for i in range(1, len(RATE_BINS))]
    )
    return centres, median


def compare(stem, jp2_map, fits_map, png_path):
    # Level 1 images are not registered (roll, plate scale, pointing): put the
    # FITS image on the jp2 grid. The screen keeps the off-disk corona.
    with SphericalScreen(fits_map.observer_coordinate):
        rate = fits_map.reproject_to(jp2_map.wcs).data / fits_map.exposure_time.to_value(u.s)
    jp2_bytes = jp2_map.data
    software = jp2_map.meta.get("hv_hvs_details_filename", "?")
    version = jp2_map.meta.get("hv_hvs_details_filename_version", "?")

    fig = plt.figure(figsize=(30, 10.6))
    ax = fig.add_subplot(1, 3, 1, projection=jp2_map)
    jp2_map.plot(axes=ax, cmap="sdoaia193", norm=plt.Normalize(0, 255))
    ax.set_title(f"Helioviewer jp2 {jp2_map.date.strftime('%Y-%m-%d %H:%M:%S')}, bytes 0-255\n"
                 f"made with {software} (version {version})")

    ax = fig.add_subplot(1, 3, 2, projection=jp2_map)
    ax.imshow(rate, origin="lower", cmap="sdoaia193", norm=FITS_NORM)
    ax.set_xlabel("Helioprojective Longitude (Solar-X)")
    ax.set_ylabel("Helioprojective Latitude (Solar-Y)")
    ax.set_title(f"JSOC level 1 FITS {fits_map.date.strftime('%Y-%m-%d %H:%M:%S')}, "
                 f"exposure {fits_map.exposure_time:.2f}\n"
                 f"log scaling {FITS_NORM.vmin:g}-{FITS_NORM.vmax:g} DN/s (same for all dates)")

    ok = np.isfinite(rate) & (rate > RATE_BINS[0]) & (jp2_bytes > 0)
    centres, median = transfer_function(rate[ok], jp2_bytes[ok])
    ax = fig.add_subplot(1, 3, 3)
    ax.hist2d(rate[ok], jp2_bytes[ok], bins=[RATE_BINS, np.arange(257)], norm=LogNorm(), cmap="gray_r")
    ax.plot(centres, median, color="tab:red", label="median")
    ax.set_xscale("log")
    ax.set_xlabel("FITS level 1 count rate [DN/s]")
    ax.set_ylabel("jp2 byte value")
    ax.set_title("Transfer function of the jp2 processing")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    return centres, median, f"{jp2_map.date.strftime('%Y-%m-%d')}  {software} v{version}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stems", nargs="*", default=DEFAULT_STEMS, help="STRIDE map dates")
    parser.add_argument("--stride-dir", type=Path, default=DEFAULT_STRIDE_DIR)
    parser.add_argument("--email", default=os.environ.get("JSOC_EMAIL"),
                        help="email registered at JSOC for exports (or JSOC_EMAIL)")
    args = parser.parse_args()

    jp2_dir = args.stride_dir / "AIA_193_jp2"
    fits_dir = args.stride_dir / "AIA_193_fits"
    figures_dir = args.stride_dir / DATASET_DIR_NAME / "figures" / "jp2_vs_fits"
    fits_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    client = drms.Client(email=args.email)

    curves = []
    for stem in args.stems:
        jp2_map = sunpy.map.Map(jp2_dir / f"{stem}_AIA_193.jp2")
        fits_map = get_fits_map(jp2_map, fits_dir / f"{stem}_AIA_193_lev1.fits", client)
        curves.append(compare(stem, jp2_map, fits_map, figures_dir / f"{stem}_jp2_vs_fits.png"))
        print(f"{stem}: jp2 {jp2_map.date.isot}, FITS {fits_map.date.isot}")

    fig, ax = plt.subplots(figsize=(9, 6))
    for centres, median, label in curves:
        ax.plot(centres, median, label=label)
    ax.set_xscale("log")
    ax.set_xlabel("FITS level 1 count rate [DN/s]")
    ax.set_ylabel("median jp2 byte value")
    ax.set_title("AIA 193: transfer function of the Helioviewer jp2 processing")
    ax.legend(title="jp2 date and scaling settings")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "jp2_transfer_functions.png", dpi=150)


if __name__ == "__main__":
    main()
