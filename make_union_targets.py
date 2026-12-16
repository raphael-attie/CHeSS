"""Make the union of the STRIDE and SPoCA coronal holes, as alternative targets.

The STRIDE-CH maps (He I 1083 nm, SOLIS) and the SPoCA coronal holes (AIA
193 A, from the HEK, see ``download_spoca_hek.py``) often disagree: SPoCA
follows the dark areas of the 193 A images more closely and is usually wider,
while STRIDE includes some areas SPoCA misses. For every map listed in
``CH_Datasets/index.csv`` this script writes
``CH_Datasets/<split>/target_union/<date>_union_map.fits``, which holds both:

    0  no coronal hole (and everything outside the disk)
    1  STRIDE only: confidence >= CONFIDENCE_THRESHOLD of make_stride_datasets.py
    2  SPoCA only
    3  both

so that ``data > 0`` is the union, and the two sources remain separable.

The reference is the STRIDE map: a union map is on the pixel grid and at the
time of the AIA 193 input of the dataset (``<split>/input/<date>_AIA_193.fits``,
taken within 3 minutes of the SOLIS scan), so it overlays the AIA and HMI inputs
pixel for pixel. The STRIDE map is reprojected to that grid, as in
``overlay_stride_on_aia.py``. The SPoCA part is the mask of
``download_spoca_hek.py``, whose polygons, drawn up to about two hours earlier
or later, were rotated differentially to the time of the AIA input.

``index.csv`` gets the path of each union map, the fraction of the disk it
covers and the intersection over union (IoU) of its two sources.

Usage: uv run python make_union_targets.py [--stride-dir PATH]
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import astropy.units as u
import numpy as np
import pandas as pd
import sunpy.map
from astropy.io import fits

from make_stride_datasets import CONFIDENCE_THRESHOLD, DATASET_DIR_NAME, DEFAULT_STRIDE_DIR
from overlay_stride_on_aia import load_ch_map, reproject_ch_map

STRIDE, SPOCA = 1, 2


def process(dataset_dir, row):
    ch_map = load_ch_map(dataset_dir / row.target_path)
    aia_map = sunpy.map.Map(dataset_dir / row.aia_path)
    spoca_hdu = fits.open(dataset_dir / row.spoca_mask_path)[1]

    stride = reproject_ch_map(ch_map, aia_map) >= CONFIDENCE_THRESHOLD  # NaN off disk
    spoca = spoca_hdu.data > 0
    data = (STRIDE * stride + SPOCA * spoca).astype(np.uint8)

    header = aia_map.wcs.to_header()  # includes the date and the observer
    header["RSUN_REF"] = aia_map.meta["rsun_ref"]
    header["CONTENT"] = "Union of STRIDE-CH and SPoCA coronal holes"
    header["COMMENT"] = "0: none, 1: STRIDE only, 2: SPoCA only, 3: both. Union: data > 0"
    header["COMMENT"] = "Same pixel grid and time as the AIA 193 input (AIAFN)"
    header["AIAFN"] = Path(row.aia_s3_uri).name
    header["STRIDEFN"] = row.filename
    header["STRIDE_T"] = (ch_map.date.isot, "middle of the SOLIS scan of the STRIDE map")
    header["DT_STRID"] = (round((ch_map.date - aia_map.date).to_value(u.s)), "[s] STRIDE_T - DATE-OBS")
    header["CONF_THR"] = (CONFIDENCE_THRESHOLD, "STRIDE confidence threshold")
    header["SPOCAFN"] = Path(row.spoca_events_path).name
    header["SPOCA_T"] = (spoca_hdu.header["SPOCA_T"], "time of the SPoCA run")
    header["DT_SPOCA"] = (int(row.spoca_minus_aia_s), "[s] SPOCA_T - DATE-OBS")
    header["NSPOCA"] = (int(row.spoca_n_regions), "number of SPoCA coronal holes")
    header["HISTORY"] = "STRIDE map reprojected to the AIA grid and time (nearest neighbour)"
    header["HISTORY"] = "SPoCA polygons of the HEK rotated differentially to the AIA time"
    path = dataset_dir / row.split / "target_union" / row.filename.replace("ensemble", "union")
    path.parent.mkdir(exist_ok=True)
    fits.HDUList([fits.PrimaryHDU(), fits.CompImageHDU(data, header)]).writeto(path, overwrite=True)

    y, x = np.indices(data.shape)
    centre = aia_map.reference_pixel
    radius = (aia_map.rsun_obs / aia_map.scale.axis1).to_value(u.pix)
    disk = np.hypot(x - centre.x.value, y - centre.y.value) <= radius
    return dict(
        union_path=str(path.relative_to(dataset_dir)),
        union_disk_fraction=(data > 0).sum() / disk.sum(),
        stride_spoca_iou=(stride & spoca).sum() / max((stride | spoca).sum(), 1),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stride-dir", type=Path, default=DEFAULT_STRIDE_DIR)
    args = parser.parse_args()

    dataset_dir = args.stride_dir.expanduser() / DATASET_DIR_NAME
    index = pd.read_csv(dataset_dir / "index.csv")
    index = index.drop(columns=["union_path", "union_disk_fraction", "stride_spoca_iou"], errors="ignore")
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(partial(process, dataset_dir), [row for _, row in index.iterrows()]))
    index = pd.concat([index, pd.DataFrame(results, index=index.index)], axis=1)
    index.to_csv(dataset_dir / "index.csv", index=False, float_format="%.6f")
    print(f"{len(index)} union maps written")
    print(index[["ch_disk_fraction", "union_disk_fraction", "stride_spoca_iou"]].describe().round(4))


if __name__ == "__main__":
    main()
