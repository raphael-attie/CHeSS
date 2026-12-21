"""Surya inputs of the 29 images of the community dataset (run on wsl, from ~/dev/CHeSS, branch kwi4p3).

Writes ~/data/CHESS/Surya_targets/community in the layout of make_surya_dataset.py, so that
predict_ch.py of surya_workshop runs on it unchanged: every image is in the "test" set, with an
empty mask (the community dataset has no masks; the scores predict_ch prints mean nothing here)
and the grid of its stack fitted on the HelioCloud level 2 AIA 193 image of the same time.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from astropy.io import fits

from make_surya_dataset import SURYA_SIZE, fit_grid, surya_path

COMMUNITY = Path.home() / "data/CHESS/community_dataset"
OUT = Path.home() / "data/CHESS/Surya_targets/community"
SURYA = Path.home() / "data/surya_bench"


def fit(job):
    from UNet.data import read_aia

    aia_path, stack_path = job
    image, header = read_aia(aia_path)
    with h5py.File(stack_path) as stack:
        return fit_grid(stack["aia193"][...], image, header["RSUN_OBS"])


def main():
    index = pd.read_csv(OUT / "paired.csv", parse_dates=["timestep"]).rename(columns={"date": "name", "path": "surya_s3_uri"})
    index["split"] = "test"
    index["surya_path"] = [str(surya_path(SURYA, address)) for address in index.surya_s3_uri]
    index["mask_union"] = "masks/empty.fits.gz"
    (OUT / "masks").mkdir(exist_ok=True)
    fits.PrimaryHDU(np.zeros((SURYA_SIZE, SURYA_SIZE), np.uint8)).writeto(OUT / "masks/empty.fits.gz", overwrite=True)
    with ProcessPoolExecutor(8) as pool:
        grids = list(pool.map(fit, zip(COMMUNITY / index.aia_path, index.surya_path)))
    index[["scale", "x0", "y0", "correlation"]] = grids
    print(index[["name", "timestep", "scale", "x0", "y0", "correlation"]].to_string())
    index.to_csv(OUT / "index.csv", index=False)
    index[["surya_path", "timestep"]].rename(columns={"surya_path": "path"}).assign(present=1).to_csv(OUT / "surya_test.csv", index=False)
    index[["timestep", "mask_union", "name", "split"]].rename(columns={"timestep": "event_time", "mask_union": "mask"}).to_csv(OUT / "labels_union.csv", index=False)


if __name__ == "__main__":
    main()
