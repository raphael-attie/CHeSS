"""Pair the ACWE coronal hole masks with AIA 193 images and split them into sets.

``Orig_Res_ACWE/Scaled/CR<rotation>/<T_REC>/*.npz`` holds one ACWE segmentation
per hour of four Carrington rotations: the header of the AIA level 1.5 image it
was made from, the ACWE parameters and the boolean mask (4096 x 4096 pixels of
0.6 arcsec, north up, Sun centred). The AIA images are not part of it.

For every mask, this script downloads from the public HelioCloud bucket the
"level 2" AIA 193 image (one every 4 minutes, QUALITY = 0) closest to the time
of the exposure the mask was made from: the same product as the inputs of the
STRIDE CH_Datasets (``download_sdo_fits.py``, ``README_CH_Datasets.md``), so a
model sees the same kind of input whatever its targets. The images go to
``Orig_Res_ACWE/AIA_193_lev2`` under their original names. The level 2 series
keeps the exposure taken 12 s before the one of each mask: the Sun rotates by
0.03 arcsec at most in between, so a mask is used at the time of its image.

``Orig_Res_ACWE/index.csv`` gets one row per mask: its set, the paths and times
of the mask and of its image, and the time between the two.

The sets are whole stretches of time, because masks an hour apart are nearly
the same image: no test mask is within 5 days of a training mask.

    train        CR 2099, CR 2100, first 60 % of CR 2133
    validation   first half of CR 2101, next 20 % of CR 2133
    test         second half of CR 2101, last 20 % of CR 2133

Files already downloaded are kept, so the script can be rerun.

Usage: uv run python make_acwe_dataset.py [--acwe-dir PATH]
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.time import Time

from download_sdo_fits import PRODUCTS, get_file, observation_time

DEFAULT_ACWE_DIR = Path.home() / "data" / "CHESS" / "Laura_Boucheron" / "Orig_Res_ACWE"
AIA = next(product for product in PRODUCTS if product["name"] == "aia")

# Carrington rotation: (set, end of its stretch as a fraction of the masks of the rotation).
SPLIT_STRETCHES = {
    2099: (("train", 1.0),),
    2100: (("train", 1.0),),
    2101: (("validation", 0.5), ("test", 1.0)),
    2133: (("train", 0.6), ("validation", 0.8), ("test", 1.0)),
}


def mask_header(path):
    """Header of the AIA level 1.5 image an ACWE mask was made from, as a dictionary."""
    with np.load(path, allow_pickle=True) as npz:
        return npz["arr_0"].item()


def split_of(rotation, rank):
    """Set of a mask from its Carrington rotation and its rank in time within it, in [0, 1)."""
    return next(name for name, end in SPLIT_STRETCHES[rotation] if rank < end)


def download(mask_time, cache_dir, product=AIA):
    """The level 2 image closest to a time (path, address, header), or None if none is good."""
    for attempt in range(5):  # the bucket resets a connection now and then
        try:
            return get_file(product, mask_time, cache_dir)
        except RuntimeError as error:
            print(f"Left out: {error}")
            return None
        except OSError as error:
            print(f"{mask_time.isot}: {error}, attempt {attempt + 1}")
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"could not download the image of {mask_time.isot}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--acwe-dir", type=Path, default=DEFAULT_ACWE_DIR)
    args = parser.parse_args()
    acwe_dir = args.acwe_dir.expanduser()

    paths = sorted(acwe_dir.glob("Scaled/CR*/*/*.npz"))
    index = pd.DataFrame(
        {
            "carrington_rotation": [int(path.parts[-3].removeprefix("CR")) for path in paths],
            "mask_path": [str(path.relative_to(acwe_dir)) for path in paths],
            "mask_t_obs": [mask_header(path)["T_OBS"].rstrip("Z") for path in paths],
        }
    )
    # The mask at the boundary of two successive rotations is in the folders of both.
    index = index.sort_values(["mask_t_obs", "carrington_rotation"]).drop_duplicates("mask_t_obs")
    rank = index.groupby("carrington_rotation").cumcount() / index.groupby("carrington_rotation").mask_t_obs.transform("size")
    index.insert(0, "split", [split_of(rotation, r) for rotation, r in zip(index.carrington_rotation, rank)])

    mask_times = Time(list(index.mask_t_obs), scale="utc")
    cache_dir = acwe_dir / AIA["cache"]
    cache_dir.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=16) as pool:
        files = list(pool.map(lambda t: download(t, cache_dir), mask_times))

    found = [file is not None for file in files]
    index, mask_times = index[found], mask_times[found]
    files = [file for file in files if file is not None]
    aia_times = Time([observation_time(header) for _, _, header in files])
    index["mask_t_obs"] = mask_times.strftime("%Y-%m-%d %H:%M:%S")
    index["aia_path"] = [str(path.relative_to(acwe_dir)) for path, _, _ in files]
    index["aia_s3_uri"] = [uri for _, uri, _ in files]
    index["aia_t_obs"] = aia_times.strftime("%Y-%m-%d %H:%M:%S")
    index["aia_minus_mask_s"] = (aia_times - mask_times).to_value("s").round(1)
    index["aia_exptime_s"] = [header["EXPTIME"] for _, _, header in files]
    index.to_csv(acwe_dir / "index.csv", index=False, float_format="%.6f")

    dt = index.aia_minus_mask_s.abs()
    print(f"{len(index)} masks paired, {len(paths) - len(index)} left out (duplicates or no good image)")
    print(f"|AIA - mask| median {dt.median():.1f} s, max {dt.max():.1f} s, {(dt > 1).sum()} above 1 s")
    print(index.groupby(["split", "carrington_rotation"]).mask_t_obs.agg(["size", "min", "max"]).to_string())


if __name__ == "__main__":
    main()
