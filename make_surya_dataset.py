"""Put coronal hole targets on the pixel grid of the Surya images.

The Surya foundation model reads the "SuryaBench" stacks of the public bucket
``s3://nasa-surya-bench``: one NetCDF file every 12 minutes, with 8 AIA and
5 HMI channels of 4096 x 4096 pixels. To fine-tune it on the targets of this
project (the STRIDE ``CH_Datasets`` and the ACWE masks), every target needs the
stack closest in time and a mask on the grid of that stack. This script does
both, for the same samples and the same sets (train, validation, test) as the
U-Net (``UNet/data.py``), so that the models can be compared.

**Grid of a Surya stack.** It is not that of the AIA level 1.5 images. Measured
on the stacks of the STRIDE dates, by fitting each AIA 193 channel to the
HelioCloud level 2 image of the same date:

- the solar disk always has the same radius in pixels, so the plate scale
  follows the distance to the Sun: ``0.6 * RSUN_OBS / 976`` arcsec per pixel,
  from 0.582 (July) to 0.600 (January);
- the image was resized about its corner and not about its centre, so the disk
  centre moves along the diagonal with the season, from pixel 1983 to 2046.

The scale and the centre are therefore fitted for every sample (``fit_grid``)
and kept in ``index.csv``. A mask is then resampled by taking, for each Surya
pixel, the nearest pixel of the target.

**Time.** A target is used with the stack closest to its AIA 193 image, 6
minutes away at most when no stack is missing. Nothing is shifted: in 6
minutes the Sun rotates by 1 arcsec at disk centre. Targets whose closest
stack is further than ``--max-gap`` are left out.

Written to ``--out-dir`` (default ``~/data/CHESS/Surya_targets/<set of targets>``):

- ``surya_files.txt``: the stacks to download, one ``s3://`` address per line
  (validation, test, then training); with ``--list-only`` nothing else is done;
- ``masks/<target>/<name>.fits.gz``: ``uint8`` masks, 1 in coronal holes;
- ``index.csv``: one row per sample: its set, the times, the stack, the fitted
  grid (``scale`` in arcsec per pixel, ``x0``, ``y0`` the 0-based pixel of the
  disk centre, ``correlation`` of the fit) and the mask of each kind of target;
- ``surya_<set>.csv`` and ``labels_<target>.csv``: the same in the two tables
  that the Surya data loader reads (index of the stacks, catalogue of labels).

Samples whose stack is not on disk yet are skipped, and those already done are
kept: run the script again as the download goes.

    python make_surya_dataset.py --confidence 0.8 --targets union spoca_pruned
    python make_surya_dataset.py --targets acwe --train-samples 112 --validation-samples 23
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # UNet.data imports TensorFlow: keep it off the GPUs

import h5py
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy import ndimage, optimize

from make_acwe_dataset import DEFAULT_ACWE_DIR
from make_stride_datasets import add_dataset_arguments, selection_dir

SURYA_BUCKET = "s3://nasa-surya-bench/"
DEFAULT_SURYA_DIR = Path.home() / "data" / "surya_bench"
DEFAULT_OUT_DIR = Path.home() / "data" / "CHESS" / "Surya_targets"
SURYA_SIZE = 4096
# Radius of the solar disk (RSUN_OBS) in a Surya image, in pixels: 976 arcsec at 0.6 arcsec per pixel.
SURYA_DISK_RADIUS = 976 / 0.6
# The 5000 x 5000 level 2 images have 0.5 arcsec pixels and their disk centre at the 0-based
# pixel 2499.5. UNet.data crops them to [452:4548], which moves the centre to pixel 2047.5.
LEVEL2_SCALE = 0.5
CROP_CENTRE = 2047.5
SPLITS = ("validation", "test", "train")  # the order of the downloads: the small sets first


def surya_path(surya_dir, address):
    return surya_dir / address.removeprefix(SURYA_BUCKET)


def crop_pixels(scale, x0, y0, step=1):
    """Pixel coordinates in the cropped level 2 image of every step-th pixel of a Surya image."""
    pixels = np.arange(0, SURYA_SIZE, step)
    return ((pixels - centre) * scale / LEVEL2_SCALE + CROP_CENTRE for centre in (y0, x0))


def fit_grid(surya_image, image, rsun_obs):
    """Plate scale and disk centre of a Surya AIA image, from the level 2 image of the same time.

    The level 2 image is resampled on trial Surya grids, and the grid kept is the one that
    maximizes the correlation of the two images (of their logarithms, so that the quiet Sun
    and the coronal holes count and not only the active regions). One pixel in 8 is used.

    :param surya_image: AIA 193 channel of the stack
    :param image: cropped level 2 AIA 193 image (UNet.data.read_aia)
    :param rsun_obs: apparent radius of the Sun in arcsec, which gives the first guess
    :return: scale in arcsec per pixel, x0 and y0 (0-based pixel of the disk centre), correlation
    """
    step = 8
    reference = np.log1p(surya_image[::step, ::step].clip(0))
    image = np.log1p(image.clip(0))

    def cost(grid):
        rows, columns = crop_pixels(*grid, step)
        inside = np.outer((rows > 0) & (rows < image.shape[0] - 1), (columns > 0) & (columns < image.shape[1] - 1))
        resampled = ndimage.map_coordinates(image, np.meshgrid(rows, columns, indexing="ij"), order=1)
        return -np.corrcoef(reference[inside], resampled[inside])[0, 1]

    scale = rsun_obs / SURYA_DISK_RADIUS
    centre = 2046 * scale / 0.6
    guess = np.array([scale, centre, centre])
    simplex = guess + np.array([[0, 0, 0], [0.01 * scale, 0, 0], [0, 4, 0], [0, 0, 4]])
    fit = optimize.minimize(cost, guess, method="Nelder-Mead", options={"initial_simplex": simplex, "xatol": 0.01, "fatol": 1e-7})
    return (*fit.x, -fit.fun)


def to_surya_grid(mask, scale, x0, y0):
    """Resample a mask of the cropped level 2 grid on a Surya grid: nearest pixel, False outside."""
    nearest, inside = [], []
    for pixels, size in zip(crop_pixels(scale, x0, y0), mask.shape):
        pixels = np.rint(pixels).astype(int)
        inside.append((pixels >= 0) & (pixels < size))
        nearest.append(pixels.clip(0, size - 1))
    return mask[np.ix_(*nearest)] & np.outer(*inside)


def process(job):
    """Fit the grid of one sample and write its masks. Returns the grid, as a dictionary."""
    from UNet.data import read_aia

    aia_path, stack_path, masks = job
    image, header = read_aia(aia_path)
    with h5py.File(stack_path) as stack:
        surya_image = stack["aia193"][...]
    scale, x0, y0, correlation = fit_grid(surya_image, image, header["RSUN_OBS"])
    for read_mask, path in masks:
        path.parent.mkdir(parents=True, exist_ok=True)
        fits.PrimaryHDU(to_surya_grid(read_mask(), scale, x0, y0).astype(np.uint8)).writeto(path, overwrite=True)
    return {"scale": scale, "x0": x0, "y0": y0, "correlation": correlation}


class ReadMask:
    """Mask of one sample on the cropped level 2 grid, read when called (in a worker process)."""

    def __init__(self, target, dataset_dir, split, position):
        self.target, self.dataset_dir, self.split, self.position = target, dataset_dir, split, position

    def __call__(self):
        samples, read = dataset(self.target, self.dataset_dir, self.split)
        return read(samples[self.position])[1]


def dataset(target, dataset_dir, split):
    from UNet.data import acwe_dataset, stride_dataset

    return acwe_dataset(dataset_dir, split) if target == "acwe" else stride_dataset(dataset_dir, split, target)


def subset(samples, n_samples):
    """The same choice as UNet.data.split_dataset: n_samples samples evenly spread in time."""
    positions = range(len(samples))
    if n_samples:
        positions = np.linspace(0, len(samples) - 1, n_samples).round().astype(int)
    return [(int(position), samples[position]) for position in positions]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_dataset_arguments(parser)
    parser.add_argument("--acwe-dir", type=Path, default=DEFAULT_ACWE_DIR, help="directory of the ACWE masks")
    parser.add_argument(
        "--targets",
        nargs="+",
        default=["union", "spoca_pruned"],
        help="kinds of targets (UNet.data.TARGETS): several of the STRIDE CH_Datasets, or acwe alone",
    )
    parser.add_argument("--train-samples", type=int, help="that many training samples only, evenly spread in time")
    parser.add_argument("--validation-samples", type=int, help="that many validation samples only, likewise")
    parser.add_argument("--test-samples", type=int, help="that many test samples only, likewise")
    parser.add_argument("--surya-dir", type=Path, default=DEFAULT_SURYA_DIR, help="local copy of the bucket")
    parser.add_argument(
        "--surya-index",
        type=Path,
        help="table of all the stacks of the bucket (surya_aws_s3_full_index.csv). Default: in --surya-dir",
    )
    parser.add_argument("--out-dir", type=Path, help=f"default: {DEFAULT_OUT_DIR}/<stride_c<confidence> or acwe>")
    parser.add_argument("--max-gap", type=float, default=20, help="longest time in minutes between a target and its stack")
    parser.add_argument("--list-only", action="store_true", help="only write the list of the stacks to download")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    acwe = args.targets == ["acwe"]
    if "acwe" in args.targets and not acwe:
        parser.error("acwe cannot be combined with other targets")
    dataset_dir = args.acwe_dir.expanduser() if acwe else selection_dir(args)
    surya_dir = args.surya_dir.expanduser()
    out_dir = args.out_dir or DEFAULT_OUT_DIR / ("acwe" if acwe else f"stride_c{args.confidence:g}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # The samples of every set, with the time of their AIA image.
    times = pd.read_csv(dataset_dir / "index.csv")
    time_of = dict(zip(times.aia_path, pd.to_datetime(times.aia_t_obs)))
    n_samples = {"train": args.train_samples, "validation": args.validation_samples, "test": args.test_samples}
    rows = []
    for split in SPLITS:
        samples, _ = dataset(args.targets[0], dataset_dir, split)
        for position, sample in subset(samples, n_samples[split]):
            name, aia_path = sample[:2]
            aia_time = time_of[str(aia_path.relative_to(dataset_dir))]
            rows.append({"name": name, "split": split, "position": position, "aia_path": aia_path, "aia_t_obs": aia_time})
    index = pd.DataFrame(rows)

    # The closest stack of each sample.
    stacks = pd.read_csv(args.surya_index or surya_dir / "surya_aws_s3_full_index.csv", parse_dates=["timestep"])
    stacks = stacks.loc[stacks.present == 1, ["path", "timestep"]].sort_values("timestep")
    order = index.aia_t_obs.argsort()
    paired = pd.merge_asof(index.iloc[order], stacks, left_on="aia_t_obs", right_on="timestep", direction="nearest")
    index.loc[index.index[order], ["surya_s3_uri", "timestep"]] = paired[["path", "timestep"]].to_numpy()
    index["timestep"] = pd.to_datetime(index.timestep)
    index["surya_minus_aia_s"] = (index.timestep - index.aia_t_obs).dt.total_seconds().round().astype(int)
    far = index.surya_minus_aia_s.abs() > args.max_gap * 60
    for row in index[far].itertuples():
        print(f"left out, closest stack {row.surya_minus_aia_s / 60:.0f} min away: {row.name} ({row.split})")
    index = index[~far]
    repeated = index.timestep.duplicated()
    if repeated.any():  # the Surya data loader pairs one label with one stack
        print(f"left out, {repeated.sum()} samples whose stack is already that of another sample")
        index = index[~repeated]
    index = index.reset_index(drop=True)
    (out_dir / "surya_files.txt").write_text("\n".join(index.surya_s3_uri) + "\n")
    print(f"{len(index)} samples, {index.surya_s3_uri.map(lambda a: surya_path(surya_dir, a).exists()).sum()} stacks on disk")
    if args.list_only:
        return

    # Fit the grids and write the masks of the samples whose stack is there and that are not done.
    index["surya_path"] = [str(surya_path(surya_dir, address)) for address in index.surya_s3_uri]
    for target in args.targets:
        index[f"mask_{target}"] = [f"masks/{target}/{name}.fits.gz" for name in index.name]
    grid_columns = ["scale", "x0", "y0", "correlation"]
    done = {}
    if (out_dir / "index.csv").exists():
        previous = pd.read_csv(out_dir / "index.csv").dropna(subset=grid_columns)
        done = {row["name"]: row[grid_columns].to_dict() for _, row in previous.iterrows()}
    jobs, positions = [], []
    for i, row in index.iterrows():
        masks = [(target, out_dir / row[f"mask_{target}"]) for target in args.targets]
        if row["name"] in done and all(path.exists() for _, path in masks):
            index.loc[i, grid_columns] = done[row["name"]]
        elif Path(row.surya_path).exists():
            readers = [(ReadMask(target, dataset_dir, row.split, row.position), path) for target, path in masks]
            jobs.append((row.aia_path, row.surya_path, readers))
            positions.append(i)
    print(f"{len(jobs)} samples to put on the Surya grid")
    with ProcessPoolExecutor(args.workers) as pool:
        for i, grid in zip(positions, pool.map(process, jobs)):
            index.loc[i, grid_columns] = grid
            print(f"{index.loc[i, 'name']}: " + json.dumps({key: round(value, 5) for key, value in grid.items()}), flush=True)

    index["aia_path"] = [str(Path(path).relative_to(dataset_dir)) for path in index.aia_path]
    index.to_csv(out_dir / "index.csv", index=False)
    ready = index.dropna(subset=grid_columns)
    for split in SPLITS:
        table = ready.loc[ready.split == split, ["surya_path", "timestep"]].sort_values("timestep")
        table.rename(columns={"surya_path": "path"}).assign(present=1).to_csv(out_dir / f"surya_{split}.csv", index=False)
    for target in args.targets:
        labels = ready[["timestep", f"mask_{target}", "name", "split"]].sort_values("timestep")
        labels.rename(columns={"timestep": "event_time", f"mask_{target}": "mask"}).to_csv(out_dir / f"labels_{target}.csv", index=False)
    print(f"{len(ready)} of {len(index)} samples ready: " + ", ".join(f"{(ready.split == split).sum()} {split}" for split in SPLITS))
    if len(ready):
        print(f"correlation of the fits: {ready.correlation.min():.4f} to {ready.correlation.max():.4f}")


if __name__ == "__main__":
    main()
