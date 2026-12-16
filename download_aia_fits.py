"""Download the SDO/AIA 193 FITS inputs of the STRIDE-CH datasets from HelioCloud.

For every ensemble map listed in ``CH_Datasets/index.csv`` (see
``make_stride_datasets.py``), this script finds in the public HelioCloud bucket
(``s3://gov-nasa-hdrl-data1/sdac/sdo/aia/YYYYMMDD/0193/``, anonymous access) the
good-quality (QUALITY = 0) 193 A image closest in time to the middle of the
SOLIS scan the map was derived from, and downloads it. The bucket holds one
level 2 image every 4 minutes: 5000x5000 pixels of 0.5 arcsec, north up, Sun
centred, in DN (not divided by the exposure time).

The FITS files are stored once in ``STRIDE-Data/AIA_193_lev2`` under their
original names and linked from ``CH_Datasets/<split>/input``, next to
``CH_Datasets/<split>/target``. A map and the link to its AIA image share the
same file name prefix (the SOLIS observation time). ``index.csv`` gets the path
and time of each AIA image.

Files already downloaded are kept, so the script can be rerun after
``make_stride_datasets.py`` to restore the links and the index columns.

Usage: uv run python download_aia_fits.py [--stride-dir PATH]
"""

import argparse
import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import astropy.units as u
import pandas as pd
from astropy.io import fits
from astropy.time import Time

from make_stride_datasets import DATASET_DIR_NAME, DEFAULT_STRIDE_DIR

BUCKET = "gov-nasa-hdrl-data1"
BUCKET_URL = f"https://{BUCKET}.s3.amazonaws.com"
PREFIX = "sdac/sdo/aia/{day}/0193/"
MAX_CANDIDATES = 8  # closest files tried until one has QUALITY = 0 (4 min apart)


def scan_mid_time(target_path):
    """Middle of the ~11 min SOLIS scan (DATE-OBS is its start)."""
    header = fits.getheader(target_path)
    return Time((header["STARTIME"] + header["STOPTIME"]) / 2, format="unix")


def closest_keys(mid_time):
    """Bucket keys of the day's AIA 193 files, closest to mid_time first.

    The SOLIS scans are taken between about 14 and 23 UT, so the closest image
    is always on the same UT day.
    """
    url = f"{BUCKET_URL}/?list-type=2&prefix={PREFIX.format(day=mid_time.strftime('%Y%m%d'))}"
    with urllib.request.urlopen(url) as response:  # a day is 360 files, under the 1000 per page
        keys = re.findall(r"<Key>([^<]+\.fits)</Key>", response.read().decode())
    times = Time.strptime([re.search(r"_(\d{8}T\d{6})_", key).group(1) for key in keys], "%Y%m%dT%H%M%S")
    order = abs((times - mid_time).to_value(u.s)).argsort()
    return [keys[i] for i in order[:MAX_CANDIDATES]]


def get_aia_file(mid_time, cache_dir):
    """Download (once) the closest good AIA image; return its path and header."""
    for key in closest_keys(mid_time):
        path = cache_dir / Path(key).name
        if not path.exists():
            partial = path.with_suffix(".part")
            urllib.request.urlretrieve(f"{BUCKET_URL}/{key}", partial)
            partial.rename(path)
        header = fits.getheader(path, 1)  # the image is a compressed extension
        if header["QUALITY"] == 0:
            return path, f"s3://{BUCKET}/{key}", header
        path.unlink()
    raise RuntimeError(f"no good AIA 193 image close to {mid_time.isot}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stride-dir", type=Path, default=DEFAULT_STRIDE_DIR)
    args = parser.parse_args()

    stride_dir = args.stride_dir.expanduser()
    dataset_dir = stride_dir / DATASET_DIR_NAME
    cache_dir = stride_dir / "AIA_193_lev2"
    cache_dir.mkdir(exist_ok=True)

    index = pd.read_csv(dataset_dir / "index.csv")
    mid_times = [scan_mid_time(dataset_dir / path) for path in index["target_path"]]
    with ThreadPoolExecutor(max_workers=8) as pool:
        files = list(pool.map(lambda t: get_aia_file(t, cache_dir), mid_times))

    stems = index["filename"].str.replace("_ensemble_map.fits", "")
    index["input_path"] = index["split"] + "/input/" + stems + "_AIA_193.fits"
    for link, (path, _, _) in zip(index["input_path"], files):
        link_path = dataset_dir / link
        if link_path.is_symlink():
            link_path.unlink()
        link_path.symlink_to(os.path.relpath(path, link_path.parent))
    t_obs = [Time(header["T_OBS"].rstrip("Z"), scale="utc") for _, _, header in files]
    index["aia_s3_uri"] = [uri for _, uri, _ in files]
    index["solis_mid_scan"] = [t.strftime("%Y-%m-%d %H:%M:%S") for t in mid_times]
    index["aia_t_obs"] = [t.strftime("%Y-%m-%d %H:%M:%S") for t in t_obs]
    index["aia_minus_solis_s"] = [round((a - s).to_value(u.s)) for a, s in zip(t_obs, mid_times)]
    index["aia_exptime_s"] = [header["EXPTIME"] for _, _, header in files]
    index.to_csv(dataset_dir / "index.csv", index=False, float_format="%.6f")

    dt = index["aia_minus_solis_s"].abs()
    print(f"{len(index)} AIA images linked; |AIA - SOLIS| median {dt.median():.0f} s, max {dt.max():.0f} s")


if __name__ == "__main__":
    main()
