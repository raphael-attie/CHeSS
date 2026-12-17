"""Get the SPoCA coronal holes of the STRIDE-CH dataset dates from the HEK.

SPoCA (Verbeeck et al. 2014) segments coronal holes (CH) on AIA 193 A images
every 4 hours and reports them to the Heliophysics Event Knowledgebase (HEK)
as boundary polygons (``hpc_boundcc``, helioprojective arcsec seen from Earth).
For every map listed in ``CH_Datasets/confidence_<c>/index.csv`` this script:

  1. queries the HEK with sunpy for the SPoCA CH events around the time of the
     AIA 193 input and keeps the SPoCA run closest to it,
  2. saves the raw HEK records of that run in
     ``CH_Datasets/confidence_<c>/<split>/spoca/<date>_SPoCA_events.json``,
  3. rotates the polygons differentially to the time of the AIA image, fills
     them on its pixel grid and saves the binary mask, with the WCS of the AIA
     image, in ``CH_Datasets/confidence_<c>/<split>/spoca/<date>_SPoCA_mask.fits``,
  4. adds the paths, the time of the run and the number of regions to
     ``index.csv`` (run it after ``download_sdo_fits.py``).

An event covers the 4 hours between two runs (event_starttime, event_endtime),
but its polygon was drawn on the image of the END time: polygons only line up
with the AIA image taken at event_endtime, and frm_daterun follows it by about
20 minutes. sunpy dates the polygons at event_starttime, which would shift them
by 4 hours of solar rotation, so they are re-dated here.

Usage: uv run python download_spoca_hek.py [--stride-dir PATH] [--confidence C]
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import astropy.units as u
import numpy as np
import pandas as pd
import sunpy.map
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from skimage.draw import polygon
from sunpy.coordinates import Helioprojective, propagate_with_solar_surface
from sunpy.net import Fido
from sunpy.net import attrs as a

from make_stride_datasets import add_dataset_arguments, selection_dir

# A run further than this from the AIA image is not used (runs are 4 h apart).
MAX_OFFSET = 6 * u.hour


def closest_run(aia_time):
    """SPoCA CH events of the run closest to aia_time: (parsed, raw) HEK tables."""
    for _ in range(3):  # the HEK now and then returns nothing for a time range it has events for
        result = Fido.search(
            a.Time(aia_time - MAX_OFFSET, aia_time + MAX_OFFSET),
            a.hek.EventType("CH"),
            a.hek.FRM.Name == "SPoCA",
        )["hek"]
        if len(result) > 0:
            break
    else:
        return None, None
    offsets = abs((result["event_endtime"] - aia_time).to_value(u.s))
    if offsets.min() > MAX_OFFSET.to_value(u.s):
        return None, None
    in_run = offsets == offsets.min()
    return result[in_run], result.raw[in_run]


def rasterize(polygons, end_time, target_map):
    """Binary mask of SPoCA polygons on the pixel grid of target_map, at its date.

    polygons: (Tx, Ty) vertices of each coronal hole, helioprojective angles seen
    from Earth at end_time, the event_endtime of the SPoCA run.
    """
    mask = np.zeros(target_map.data.shape, dtype=np.uint8)
    # Same solar radius as the target map, so that no vertex falls off its sphere.
    frame = Helioprojective(obstime=end_time, observer="earth", rsun=target_map.rsun_meters)
    for tx, ty in polygons:
        with propagate_with_solar_surface():
            x, y = target_map.world_to_pixel(SkyCoord(tx, ty, frame=frame))
        on_disk = np.isfinite(x.value) & np.isfinite(y.value)
        rows, columns = polygon(y.value[on_disk], x.value[on_disk], mask.shape)
        mask[rows, columns] = 1
    return mask


def process(dataset_dir, row):
    stem = row.filename.replace("_ensemble_map.fits", "")
    aia_map = sunpy.map.Map(dataset_dir / row.aia_path)
    events, raw = closest_run(aia_map.date)
    if events is None:
        return dict(spoca_events_path="", spoca_mask_path="", spoca_time="", spoca_n_regions=0)

    spoca_dir = dataset_dir / row.split / "spoca"
    spoca_dir.mkdir(exist_ok=True)
    events_path = spoca_dir / f"{stem}_SPoCA_events.json"
    records = [dict(zip(raw.colnames, record)) for record in raw]
    events_path.write_text(json.dumps(records, indent=1, default=str))

    run_time = events["event_endtime"][0]
    header = aia_map.wcs.to_header()
    header["RSUN_REF"] = aia_map.meta["rsun_ref"]
    header["SPOCA_T"] = (run_time.isot, "time of the AIA image SPoCA segmented")
    header["NREGIONS"] = (len(events), "number of SPoCA coronal holes")
    header["HISTORY"] = "HEK hpc_boundcc polygons rotated differentially to DATE-OBS and filled"
    polygons = [(boundary.Tx, boundary.Ty) for boundary in events["hpc_boundcc"]]
    mask_path = spoca_dir / f"{stem}_SPoCA_mask.fits"
    fits.HDUList(
        [fits.PrimaryHDU(), fits.CompImageHDU(rasterize(polygons, run_time, aia_map), header)]
    ).writeto(mask_path, overwrite=True)

    return dict(
        spoca_events_path=str(events_path.relative_to(dataset_dir)),
        spoca_mask_path=str(mask_path.relative_to(dataset_dir)),
        spoca_time=run_time.strftime("%Y-%m-%d %H:%M:%S"),
        spoca_minus_aia_s=round((run_time - aia_map.date).to_value(u.s)),
        spoca_n_regions=len(events),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_dataset_arguments(parser)
    args = parser.parse_args()

    dataset_dir = selection_dir(args)
    index = pd.read_csv(dataset_dir / "index.csv")
    index = index.drop(columns=[c for c in index.columns if c.startswith("spoca_")])
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda row: process(dataset_dir, row), index.itertuples()))
    index = pd.concat([index, pd.DataFrame(results, index=index.index)], axis=1)
    index["spoca_minus_aia_s"] = index["spoca_minus_aia_s"].astype("Int64")
    index.to_csv(dataset_dir / "index.csv", index=False, float_format="%.6f")

    found = index["spoca_n_regions"] > 0
    print(f"SPoCA run found for {found.sum()} of {len(index)} maps")
    print("none within 6 h:", ", ".join(index.loc[~found, "date_obs"]) or "-")
    dt = index.loc[found, "spoca_minus_aia_s"].abs()
    print(f"|SPoCA - AIA| median {dt.median() / 60:.0f} min, max {dt.max() / 60:.0f} min")


if __name__ == "__main__":
    main()
