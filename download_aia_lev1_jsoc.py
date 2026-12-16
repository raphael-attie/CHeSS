"""Download from JSOC the AIA 193 level 1 images of the STRIDE-CH datasets.

``CH_Datasets`` pairs every STRIDE map with a HelioCloud "level 2" AIA 193 A
image (``download_sdo_fits.py``). This script fetches the JSOC level 1 image
(``aia.lev1_euv_12s``, 4096x4096, 0.6 arcsec pixels, not rotated nor centred)
each of them was made from, i.e. the record with the same ``T_OBS``, so that
both versions of the same exposure can be compared and either one used.

The quickest route of the drms tutorial is used
(https://docs.sunpy.org/projects/drms/en/latest/tutorial.html):

  1. ``Client.query`` with the record sets of many maps at once, separated by
     commas, finds the records and returns all their keywords,
  2. a ``url_quick`` / ``as-is`` export of the same records returns at once the
     address of their image files, which are stored online and need no
     processing by the export system,
  3. the files are downloaded in parallel.

An ``as-is`` file holds the pixels (Rice-compressed 16-bit integers) with the
header written when it was first made, some keywords of which are out of date
(T_REC, DATE) or not valid FITS. The image is therefore rewritten, unchanged,
with the current keywords of step 1, as a ``url`` / ``fits`` export would do.
That export gives the same pixels but takes minutes per record, and JSOC
refused it (status 4) for lists of records. The only difference is that the
query returns floating-point keywords rounded to about 6 decimals.

The files go to ``STRIDE-Data/AIA_193_lev1_jsoc`` under the JSOC export names,
are linked from ``CH_Datasets/<split>/input_lev1/<date>_AIA_193_lev1.fits``, and
``index.csv`` gets their path and record time.

Usage: uv run python download_aia_lev1_jsoc.py --email you@example.org
       (or set JSOC_EMAIL; the address must be registered at JSOC)
"""

import argparse
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import astropy.units as u
import drms
import pandas as pd
from astropy.io import fits
from astropy.time import Time

from make_stride_datasets import DATASET_DIR_NAME, DEFAULT_STRIDE_DIR

SERIES = "aia.lev1_euv_12s"
CACHE_DIR_NAME = "AIA_193_lev1_jsoc"
# Keywords of the query that describe the series, not the image.
SKIPPED_KEYS = ("T_REC_step", "T_REC_epoch", "T_REC_index")
CHUNK = 30


def find_records(client, index):
    """Keywords and image address of the level 1 record of every map, in the order of index."""
    # A record is named by the start of its 12 s slot, a few seconds before T_OBS:
    # ask for the 24 s around T_OBS and keep the record with the right T_OBS.
    t_obs = Time(list(index["aia_t_obs"]))
    windows = ",".join(
        f"{SERIES}[{t.strftime('%Y-%m-%dT%H:%M:%S')}Z/24s][193]" for t in t_obs - 12 * u.s
    )
    found = client.query(windows, key="T_REC,T_OBS")
    found.index = found["T_OBS"].str[:19].str.replace("T", " ")
    t_recs = list(found.loc[index["aia_t_obs"], "T_REC"])
    # The addresses of the requests are limited in length: 30 records at a time.
    # The "all keywords" shortcut is refused for lists of records, hence the names.
    names = client.keys(SERIES)
    keys, urls = [], []
    for i in range(0, len(t_recs), CHUNK):
        records = [f"{SERIES}[{t_rec}][193]" for t_rec in t_recs[i : i + CHUNK]]
        keys.append(client.query(",".join(records), key=names))
        images = ",".join(record + "{image}" for record in records)
        urls.append(client.export(images, method="url_quick", protocol="as-is").urls)
    keys = pd.concat(keys).set_index("T_REC", drop=False).loc[t_recs].reset_index(drop=True)
    urls = pd.concat(urls)
    assert len(urls) == len(index), "some image files are not online"
    urls.index = urls["record"].str.extract(r"\[([^\]]+)\]")[0]
    return keys, list(urls.loc[t_recs, "url"])


def write_fits(as_is_path, keys, path):
    """Copy the image of an as-is file with the current keywords of its record."""
    with fits.open(as_is_path, do_not_scale_image_data=True) as hdus:
        data = hdus[1].data
        old = hdus[1].header
        header = fits.Header()
        for name, value in keys.items():
            if name in SKIPPED_KEYS:
                continue
            # DRMS has no '-' in keyword names (DATE__OBS); a missing value is NaN.
            header[name.replace("__", "-").upper()] = None if pd.isna(value) else value
        for name in ("BZERO", "BSCALE", "BLANK"):
            if name in old:
                header[name] = old[name]
        header["HISTORY"] = f"Image of the as-is file of {SERIES}, keywords from a DRMS query"
        fits.HDUList(
            [fits.PrimaryHDU(), fits.CompImageHDU(data, header, compression_type="RICE_1")]
        ).writeto(path, overwrite=True)


def fetch(url, keys, path):
    if not path.exists():
        as_is_path = path.with_suffix(".as-is")
        urllib.request.urlretrieve(url, as_is_path)
        write_fits(as_is_path, keys, path)
        as_is_path.unlink()
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stride-dir", type=Path, default=DEFAULT_STRIDE_DIR)
    parser.add_argument("--email", default=os.environ.get("JSOC_EMAIL"), help="registered at JSOC")
    args = parser.parse_args()

    stride_dir = args.stride_dir.expanduser()
    dataset_dir = stride_dir / DATASET_DIR_NAME
    cache_dir = stride_dir / CACHE_DIR_NAME
    cache_dir.mkdir(exist_ok=True)
    index = pd.read_csv(dataset_dir / "index.csv")
    stems = index["filename"].str.replace("_ensemble_map.fits", "")

    start = time.perf_counter()
    client = drms.Client(email=args.email)
    keys, urls = find_records(client, index)
    print(f"records and addresses found in {time.perf_counter() - start:.0f} s")

    paths = [
        cache_dir / f"{SERIES}.{t_rec.replace(':', '')}.193.image_lev1.fits" for t_rec in keys["T_REC"]
    ]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch, urls, [row for _, row in keys.iterrows()], paths))
    elapsed = time.perf_counter() - start
    size = sum(path.stat().st_size for path in paths) / 1e9
    print(f"{len(paths)} files, {size:.2f} GB, in {elapsed:.0f} s in total")

    index["aia_lev1_path"] = index["split"] + "/input_lev1/" + stems + "_AIA_193_lev1.fits"
    for link, path in zip(index["aia_lev1_path"], paths):
        link_path = dataset_dir / link
        link_path.parent.mkdir(exist_ok=True)
        if link_path.is_symlink():
            link_path.unlink()
        link_path.symlink_to(os.path.relpath(path, link_path.parent))
    index["aia_lev1_t_rec"] = keys["T_REC"]
    index["aia_lev1_quality"] = keys["QUALITY"]
    index.to_csv(dataset_dir / "index.csv", index=False, float_format="%.6f")
    print("QUALITY values:", keys["QUALITY"].value_counts().to_dict())


if __name__ == "__main__":
    main()
