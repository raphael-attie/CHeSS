"""Figures 1 and 2 of the final report: the coronal holes of STRIDE and of SPoCA on one date.

The same content as the figures of overlay_stride_on_aia.py (whose functions it uses), drawn
for a page: large text, short titles, no axes, one legend, and white margins around the titles.

    discrepancy_<date>.png   AIA 193 image and the two SOLIS inputs of STRIDE (He I 1083 nm
                             image and magnetogram of the same day)

Usage, from the repository root: python runs/final_report/discrepancy_figure.py 2010_11_13__18_22
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import sunpy.map  # noqa: E402
from astropy.io import fits  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).parents[2]))
import overlay_stride_on_aia as overlay  # noqa: E402

STRIDE_DIR = Path.home() / "data/CHESS/Jaime_Landeros/STRIDE-Data"
DATASET_DIR = STRIDE_DIR / "CH_Datasets/confidence_0.8"
STRIDE_COLOR, SPOCA_COLOR = "cyan", "yellow"


def panel(fig, position, map_, stride, spoca, title, **plot_options):
    ax = fig.add_subplot(*position, projection=map_)
    map_.plot(axes=ax, **plot_options)
    ax.contour(spoca > 0, levels=[0.5], colors=SPOCA_COLOR, linewidths=1.6)
    ax.contour(stride > 0, levels=[0.5], colors=STRIDE_COLOR, linewidths=1.6)
    ax.set_title(title, fontsize=15, pad=10)
    ax.set_axis_off()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stem", help="date of the STRIDE map, such as 2010_11_13__18_22")
    args = parser.parse_args()

    index = pd.read_csv(DATASET_DIR / "index.csv").set_index("filename")
    row = index.loc[f"{args.stem}_ensemble_map.fits"]
    ch_map = overlay.load_ch_map(DATASET_DIR / row.target_path)
    aia_map = sunpy.map.Map(DATASET_DIR / row.aia_path)
    spoca_map = sunpy.map.Map(fits.getdata(DATASET_DIR / row.spoca_mask_path, 1), aia_map.meta)
    date = aia_map.date.strftime("%Y-%m-%d %H:%M")

    fig = plt.figure(figsize=(16.8, 6.9))
    rate_map = aia_map / aia_map.exposure_time
    panel(
        fig, (1, 3, 1), rate_map, overlay.reproject_ch_map(ch_map, aia_map), spoca_map.data,
        f"SDO/AIA 193 Å, {date} UT", cmap="sdoaia193", norm=LogNorm(20, 5000, clip=True),
    )  # fmt: skip
    # Display ranges of the STRIDE report: +/- 100 mA (He I), +/- 50 G (magnetogram).
    he_data = overlay.first_plane(fits.getdata(STRIDE_DIR / "In" / "He" / f"{args.stem}.fts"))
    he_map = sunpy.map.Map(he_data, ch_map.meta)
    panel(
        fig, (1, 3, 2), he_map, ch_map.data, overlay.reproject_ch_map(spoca_map, he_map),
        "SOLIS He I 1083 nm (input of STRIDE)", cmap="gray", norm=plt.Normalize(-100, 100),
    )  # fmt: skip
    mag_map = overlay.load_magnetogram(STRIDE_DIR / "In" / "Mag", args.stem, ch_map)
    panel(
        fig, (1, 3, 3), mag_map, overlay.reproject_ch_map(ch_map, mag_map), overlay.reproject_ch_map(spoca_map, mag_map),
        "SOLIS magnetogram (input of STRIDE)", cmap="gray", norm=plt.Normalize(-50, 50),
    )  # fmt: skip
    fig.legend(
        handles=[
            Line2D([], [], color=STRIDE_COLOR, linewidth=3, label="Coronal holes of STRIDE"),
            Line2D([], [], color=SPOCA_COLOR, linewidth=3, label="Coronal holes of SPoCA"),
        ],
        loc="lower center", ncol=2, fontsize=15, frameon=True, facecolor="#8a8a8a", edgecolor="none", labelcolor="white",
    )  # fmt: skip
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.12, wspace=0.04)
    path = Path(__file__).parent / f"discrepancy_{args.stem[:10]}.png"
    fig.savefig(path, dpi=200)
    print(path)


if __name__ == "__main__":
    main()
