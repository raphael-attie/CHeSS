"""Download the SDO inputs of the STRIDE-CH datasets from HelioCloud.

For every ensemble map listed in ``CH_Datasets/confidence_<c>/index.csv`` (see
``make_stride_datasets.py``), this script finds in the public HelioCloud bucket
(``s3://gov-nasa-hdrl-data1/sdac/sdo/``, anonymous access) the good-quality
(QUALITY = 0) images closest in time to the middle of the SOLIS scan the map was
derived from, and downloads them:

  * the AIA 193 A image (one every 4 minutes), in DN,
  * the HMI line-of-sight magnetogram (hmi.M_720s, one every 12 minutes), in G.

Both are HelioCloud "level 2" products: 0.5 arcsec pixels, north up, Sun
centred. ``CH_Datasets/README.md`` describes them.

The FITS files are stored once in ``STRIDE-Data/AIA_193_lev2`` and
``STRIDE-Data/HMI_M_lev2`` under their original names, and linked from
``CH_Datasets/confidence_<c>/<split>/input``, next to ``CH_Datasets/confidence_<c>/<split>/target``. A map and
the links to its inputs share the same file name prefix (the SOLIS observation
time). ``index.csv`` gets the path and time of each image.

Files already downloaded are kept, so the script can be rerun after
``make_stride_datasets.py`` to restore the links and the index columns.

Usage: uv run python download_sdo_fits.py [--stride-dir PATH] [--confidence C]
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

from make_stride_datasets import add_dataset_arguments, selection_dir

BUCKET = "gov-nasa-hdrl-data1"
BUCKET_URL = f"https://{BUCKET}.s3.amazonaws.com"

# name: index column prefix; prefix: bucket folder of a day; cache: local directory;
# link: suffix of the link in <split>/input; candidates: closest files tried until
# one has QUALITY = 0 (about +/- 15 min for AIA, +/- 3 h for HMI); name_scale: time
# scale of the nominal time in the file names (the T_OBS of the AIA files matches
# their name in UTC, that of the HMI files in TAI).
PRODUCTS = (
    dict(name="aia", prefix="sdac/sdo/aia/{day}/0193/", cache="AIA_193_lev2",
         link="_AIA_193.fits", candidates=8, name_scale="utc"),
    dict(name="hmi", prefix="sdac/sdo/hmi/{day}/M/", cache="HMI_M_lev2",
         link="_HMI_M.fits", candidates=30, name_scale="tai"),
)


def scan_mid_time(target_path):
    """Middle of the ~11 min SOLIS scan (DATE-OBS is its start)."""
    header = fits.getheader(target_path)
    return Time((header["STARTIME"] + header["STOPTIME"]) / 2, format="unix")


def observation_time(header):
    """T_OBS as a UTC time. AIA writes it in UTC, HMI as 'YYYY.MM.DD_HH:MM:SS_TAI'."""
    t_obs = header["T_OBS"]
    if t_obs.endswith("_TAI"):
        date, clock = t_obs[:-4].split("_")
        return Time(f"{date.replace('.', '-')}T{clock}", scale="tai").utc
    return Time(t_obs.rstrip("Z"), scale="utc")


def closest_keys(product, mid_time):
    """Bucket keys of the day's files of a product, closest to mid_time first.

    The SOLIS scans are taken between about 14 and 23 UT, so the closest image
    is always on the same day.
    """
    url = f"{BUCKET_URL}/?list-type=2&prefix={product['prefix'].format(day=mid_time.strftime('%Y%m%d'))}"
    with urllib.request.urlopen(url) as response:  # under the 1000 keys of a page
        keys = re.findall(r"<Key>([^<]+\.fits)</Key>", response.read().decode())
    names = [re.search(r"_(\d{8}T\d{6})_", key).group(1) for key in keys]
    times = Time.strptime(names, "%Y%m%dT%H%M%S", scale=product["name_scale"])
    order = abs((times - mid_time).to_value(u.s)).argsort()
    return [keys[i] for i in order[: product["candidates"]]]


def get_file(product, mid_time, cache_dir):
    """Download (once) the closest good image; return its path, address and header."""
    for key in closest_keys(product, mid_time):
        path = cache_dir / Path(key).name
        if not path.exists():
            partial = path.with_suffix(".part")
            urllib.request.urlretrieve(f"{BUCKET_URL}/{key}", partial)
            partial.rename(path)
        header = fits.getheader(path, 1)  # the image is a compressed extension
        if header["QUALITY"] == 0:
            return path, f"s3://{BUCKET}/{key}", header
        path.unlink()
    raise RuntimeError(f"no good {product['name']} image close to {mid_time.isot}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_dataset_arguments(parser)
    args = parser.parse_args()

    stride_dir = args.stride_dir.expanduser()
    dataset_dir = selection_dir(args)
    index = pd.read_csv(dataset_dir / "index.csv")
    stems = index["filename"].str.replace("_ensemble_map.fits", "")
    mid_times = [scan_mid_time(dataset_dir / path) for path in index["target_path"]]
    index["solis_mid_scan"] = [t.strftime("%Y-%m-%d %H:%M:%S") for t in mid_times]

    for product in PRODUCTS:
        name = product["name"]
        cache_dir = stride_dir / product["cache"]
        cache_dir.mkdir(exist_ok=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            files = list(pool.map(lambda t: get_file(product, t, cache_dir), mid_times))

        index[f"{name}_path"] = index["split"] + "/input/" + stems + product["link"]
        for link, (path, _, _) in zip(index[f"{name}_path"], files):
            link_path = dataset_dir / link
            if link_path.is_symlink():
                link_path.unlink()
            link_path.symlink_to(os.path.relpath(path, link_path.parent))
        t_obs = [observation_time(header) for _, _, header in files]
        index[f"{name}_s3_uri"] = [uri for _, uri, _ in files]
        index[f"{name}_t_obs"] = [t.strftime("%Y-%m-%d %H:%M:%S") for t in t_obs]
        index[f"{name}_minus_solis_s"] = [round((a - s).to_value(u.s)) for a, s in zip(t_obs, mid_times)]
        if name == "aia":
            index["aia_exptime_s"] = [header["EXPTIME"] for _, _, header in files]
        dt = index[f"{name}_minus_solis_s"].abs()
        print(f"{name}: {len(index)} images linked; "
              f"|{name} - SOLIS| median {dt.median():.0f} s, max {dt.max():.0f} s")

    index.to_csv(dataset_dir / "index.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
