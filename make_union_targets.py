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

The reference time of a union map is the time of its SPoCA run (the AIA image
SPoCA segmented, ``event_endtime`` in the HEK). The SPoCA polygons are filled as
they are, without rotation, and the STRIDE map, taken up to about two hours
earlier or later, is rotated differentially to that time. The pixel grid is that
of the HelioCloud level 2 SDO images (5000x5000, 0.5 arcsec pixels, north up,
Sun centred), for an observer at Earth, like the HEK coordinates.

``index.csv`` gets the path of each union map, the fraction of the disk it
covers and the intersection over union (IoU) of its two sources.

Usage: uv run python make_union_targets.py [--stride-dir PATH]
"""

import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import astropy.units as u
import numpy as np
import pandas as pd
import sunpy.map
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from sunpy.coordinates import Helioprojective
from sunpy.map.header_helper import make_fitswcs_header

from download_spoca_hek import rasterize
from make_stride_datasets import CONFIDENCE_THRESHOLD, DATASET_DIR_NAME, DEFAULT_STRIDE_DIR
from overlay_stride_on_aia import load_ch_map, reproject_ch_map

SHAPE = (5000, 5000)
SCALE = 0.5 * u.arcsec / u.pixel
RSUN = 696e6 * u.m  # RSUN_REF of the AIA images
STRIDE, SPOCA = 1, 2


def empty_map(time):
    """Map of zeros on the HelioCloud level 2 grid, seen from Earth at time."""
    centre = SkyCoord(
        0 * u.arcsec, 0 * u.arcsec, frame=Helioprojective(obstime=time, observer="earth", rsun=RSUN)
    )
    data = np.zeros(SHAPE, dtype=np.uint8)
    header = make_fitswcs_header(data, centre, scale=u.Quantity([SCALE, SCALE]))
    return sunpy.map.Map(data, header)


def spoca_polygons(events_path):
    """(Tx, Ty) vertices of the hpc_boundcc polygon of every HEK event of a run."""
    polygons = []
    for event in json.loads(events_path.read_text()):
        vertices = re.search(r"\(\((.*)\)\)", event["hpc_boundcc"]).group(1)
        tx, ty = np.array([vertex.split() for vertex in vertices.split(",")], dtype=float).T
        polygons.append((tx * u.arcsec, ty * u.arcsec))
    return polygons


def process(dataset_dir, row):
    spoca_time = Time(row.spoca_time)
    ch_map = load_ch_map(dataset_dir / row.target_path)
    union_map = empty_map(spoca_time)

    stride = reproject_ch_map(ch_map, union_map) >= CONFIDENCE_THRESHOLD  # NaN off disk
    spoca = rasterize(spoca_polygons(dataset_dir / row.spoca_events_path), spoca_time, union_map) > 0
    data = (STRIDE * stride + SPOCA * spoca).astype(np.uint8)

    header = fits.Header(union_map.fits_header)
    header["CONTENT"] = "Union of STRIDE-CH and SPoCA coronal holes"
    header["COMMENT"] = "0: none, 1: STRIDE only, 2: SPoCA only, 3: both. Union: data > 0"
    header["SPOCA_T"] = (spoca_time.isot, "time of the SPoCA run, reference time")
    header["STRIDE_T"] = (ch_map.date.isot, "middle of the SOLIS scan of the STRIDE map")
    header["DT_STRID"] = (round((ch_map.date - spoca_time).to_value(u.s)), "[s] STRIDE_T - SPOCA_T")
    header["CONF_THR"] = (CONFIDENCE_THRESHOLD, "STRIDE confidence threshold")
    header["STRIDEFN"] = row.filename
    header["SPOCAFN"] = Path(row.spoca_events_path).name
    header["NSPOCA"] = (int(row.spoca_n_regions), "number of SPoCA coronal holes")
    header["HISTORY"] = "STRIDE map rotated differentially to SPOCA_T (nearest neighbour)"
    header["HISTORY"] = "SPoCA hpc_boundcc polygons of the HEK filled without rotation"
    path = dataset_dir / row.split / "target_union" / row.filename.replace("ensemble", "union")
    path.parent.mkdir(exist_ok=True)
    fits.HDUList([fits.PrimaryHDU(), fits.CompImageHDU(data, header)]).writeto(path, overwrite=True)

    disk = sunpy.map.coordinate_is_on_solar_disk(sunpy.map.all_coordinates_from_map(union_map))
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
