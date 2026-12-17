"""Overlay the pruned SPoCA coronal holes and the STRIDE-CH map on the AIA 193 inputs.

One figure per map of a set, to check ``make_pruned_spoca_targets.py``: the
AIA 193 image with the contours of the SPoCA features that were kept, of those
that were removed, and of the STRIDE map (confidence >= CONFIDENCE_THRESHOLD)
that decided between them. All three are on the pixel grid of the AIA image
(``target_spoca_pruned`` and ``target_union`` maps), so nothing is reprojected.

Usage: uv run python overlay_pruned_spoca_on_aia.py [--stride-dir PATH]
           [--split train|validation|test] [--figures-dir PATH]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import sunpy.map
import sunpy.visualization.colormaps  # noqa: F401  registers the SDO colormaps
from astropy.io import fits
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D

from make_pruned_spoca_targets import KEPT, MIN_OVERLAP, REMOVED
from make_stride_datasets import CONFIDENCE_THRESHOLD, DATASET_DIR_NAME, DEFAULT_STRIDE_DIR
from make_union_targets import STRIDE

STRIDE_COLOR, KEPT_COLOR, REMOVED_COLOR = "cyan", "yellow", "red"


def plot(dataset_dir, row, png_path):
    aia_map = sunpy.map.Map(dataset_dir / row.aia_path)
    stride = fits.getdata(dataset_dir / row.union_path, 1) & STRIDE
    pruned = fits.getdata(dataset_dir / row.spoca_pruned_path, 1)

    fig = plt.figure(figsize=(12, 12))
    ax = fig.add_subplot(projection=aia_map)
    rate_map = aia_map / aia_map.exposure_time
    rate_map.plot(axes=ax, cmap="sdoaia193", norm=LogNorm(20, 5000, clip=True))  # DN/s
    ax.contour(pruned == REMOVED, levels=[0.5], colors=REMOVED_COLOR, linewidths=1.2, linestyles="dashed")
    ax.contour(pruned == KEPT, levels=[0.5], colors=KEPT_COLOR, linewidths=1.4)
    ax.contour(stride, levels=[0.5], colors=STRIDE_COLOR, linewidths=1.2)
    ax.legend(
        handles=[
            Line2D([], [], color=STRIDE_COLOR, label=f"STRIDE CH (confidence ≥ {CONFIDENCE_THRESHOLD})"),
            Line2D([], [], color=KEPT_COLOR, label=f"SPoCA kept (≥ {MIN_OVERLAP:.0%} of it in STRIDE)"),
            Line2D([], [], color=REMOVED_COLOR, linestyle="dashed", label="SPoCA removed"),
        ],
        loc="lower right",
    )
    n_kept = row.spoca_n_features - row.spoca_n_removed
    ax.set_title(
        f"AIA 193 {aia_map.date.strftime('%Y-%m-%d %H:%M:%S')}: "
        f"{n_kept} SPoCA features kept, {row.spoca_n_removed} removed"
    )
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stride-dir", type=Path, default=DEFAULT_STRIDE_DIR)
    parser.add_argument("--split", default="test", choices=["train", "validation", "test"])
    parser.add_argument("--figures-dir", type=Path, help="default: CH_Datasets/figures/spoca_pruned")
    args = parser.parse_args()

    dataset_dir = args.stride_dir.expanduser() / DATASET_DIR_NAME
    figures_dir = args.figures_dir or dataset_dir / "figures" / "spoca_pruned"
    figures_dir.mkdir(parents=True, exist_ok=True)

    index = pd.read_csv(dataset_dir / "index.csv")
    for row in index[index["split"] == args.split].sort_values("date_obs").itertuples():
        stem = row.filename.replace("_ensemble_map.fits", "")
        png_path = figures_dir / f"{stem}_SPoCA_pruned_on_AIA_193.png"
        plot(dataset_dir, row, png_path)
        print(png_path.name)


if __name__ == "__main__":
    main()
