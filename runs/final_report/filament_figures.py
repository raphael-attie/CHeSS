"""Figures of the filament test for the final report (run from the repo root after filament_test.py):
PYTHONPATH=. .venv/bin/python runs/final_report/filament_figures.py

filaments_overview.png        filaments taken for coronal holes against coronal holes found, one point per kind of model
filaments_<date>_two_panels.png   the same for the first and the last of these four runs only (short report)
filaments_<date>.png          U-Net, seed 0, trained on four sets of targets and inputs: its coronal holes (red line),
                              filament names in red when taken for a coronal hole, in white when not
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import sunpy.visualization.colormaps  # noqa: F401

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from filament_test import ARCSEC, PIXEL, RADIUS, TARGETS
from make_community_dataset import DEFAULT_COMMUNITY_DIR, LABELS

RUNS, OUT = Path("runs/community"), Path("runs/final_report")
plt.rcParams.update({"font.size": 15})
SAVE = dict(dpi=200, bbox_inches="tight", pad_inches=0.4)


def overview():
    summary = pd.read_csv(RUNS / "summary.csv")
    fig, ax = plt.subplots(figsize=(13, 8))
    methods = summary[summary.kind == "community method"]
    ax.scatter(methods.coronal_holes_percent, methods.filaments_percent, color="0.6", s=70)
    for row in methods.itertuples():
        ax.annotate(row.network.replace("_", "-"), (row.coronal_holes_percent, row.filaments_percent), xytext=(5, -18) if row.network == "WWWBCS" else (5, 5),
                    textcoords="offset points", fontsize=14, color="0.4")
    colours = {"union": "tab:red", "pruned SPoCA": "tab:green", "ACWE": "tab:blue"}
    markers = {"U-Net": "o", "Res-UNet": "s", "Surya": "*"}
    trained = summary[(summary.kind == "trained here") & (summary.target != TARGETS["acwe"])]
    for row in trained.itertuples():
        network, target = row.network.split(",")[0], row.target.split(",")[0]
        hmi = row.inputs == "AIA 193 and HMI"
        ax.scatter(row.coronal_holes_percent, row.filaments_percent, s=440 if network == "Surya" else 200, marker=markers[network],
                   facecolor="white" if hmi else colours[target], edgecolor=colours[target], linewidth=3, zorder=3)
    # One legend for the colours and one for the symbols. Every symbol of the plot is in the second one, filled and open.
    by_colour = ax.legend(handles=[Patch(facecolor=c, edgecolor=c, label="ACWE, 112 images" if t == "ACWE" else t) for t, c in colours.items()], title="Colour: trained on",
                          loc="upper left", fontsize=14, title_fontsize=14, alignment="left")
    ax.add_artist(by_colour)
    drawn = trained.assign(network=trained.network.str.split(",").str[0], hmi=trained.inputs == "AIA 193 and HMI")
    handles = []
    for network, marker in markers.items():
        for hmi in (False, True):
            if ((drawn.network == network) & (drawn.hmi == hmi)).any():
                inputs = "13 SDO channels" if network == "Surya" else "AIA 193 + HMI" if hmi else "AIA 193 alone"
                handles.append(Line2D([], [], marker=marker, ls="", markerfacecolor="white" if hmi else "k", markeredgecolor="k",
                                      markeredgewidth=2.5, markersize=19 if network == "Surya" else 13, label=f"{network}, {inputs}"))
    handles.append(Line2D([], [], marker="o", ls="", color="0.6", markersize=8, label="Published method (name beside it)"))
    ax.legend(handles=handles, title="Symbol: model and inputs", loc="upper left", bbox_to_anchor=(0.29, 1), fontsize=14,
              title_fontsize=14, alignment="left")
    ax.set_xlabel("Named coronal holes found (% of 86)")
    ax.set_ylabel("Named filaments taken for coronal holes (% of 71)")
    ax.set_xlim(right=100)
    ax.grid(alpha=0.3)
    fig.savefig(OUT / "filaments_overview.png", **SAVE)
    plt.close(fig)


PANELS = (("union_std_unet_s0", "union targets, AIA 193"), ("acwe112_std_unet_s0", "ACWE targets, AIA 193"),
          ("spoca_pruned_std_unet_s0", "pruned SPoCA targets, AIA 193"),
          ("spoca_pruned_std_hmi_unet_s0", "pruned SPoCA targets, AIA 193 + HMI"))


def example(date, panels=PANELS, suffix=""):
    """Four panels in a square, or two side by side when only two runs are given."""
    labels = pd.read_csv(LABELS)
    labels = labels[labels.date == date]
    features = pd.read_csv(RUNS / "features.csv")
    with np.load(DEFAULT_COMMUNITY_DIR / "inputs_512.npz", allow_pickle=True) as npz:
        image = npz["inputs"][list(npz["names"]).index(date), ..., 0]
    rows = len(panels) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(13, 6.8 * rows), constrained_layout=True)
    extent = [ARCSEC[0] - PIXEL / 2, ARCSEC[-1] + PIXEL / 2] * 2
    for ax, (run, title) in zip(axes.flat, panels):
        with np.load(RUNS / "predictions" / f"{run}.npz", allow_pickle=True) as npz:
            probability = npz["probabilities"][list(npz["names"]).index(date)].astype(float)
        ax.imshow(image, origin="lower", cmap="sdoaia193", norm=LogNorm(0.01, 1, clip=True), extent=extent)
        ax.contour(ARCSEC, ARCSEC, probability, [0.5], colors="red", linewidths=1.6)
        taken = features[(features.run == run) & (features.date == date)].set_index("label").segmented
        n = 0
        for row in labels.itertuples():
            filament = row.label.startswith("Fil")
            hit = filament and taken[row.label]
            ax.text(row.x_arcsec, row.y_arcsec, row.label, color="red" if hit else "white" if filament else "deepskyblue",
                    ha="center", va="center", fontsize=15, fontweight="bold",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.85) if hit else None)
        n = int(taken[[l for l in taken.index if l.startswith("Fil")]].sum())
        ax.set_title(f"U-Net, {title}\n{n} of {sum(l.startswith('Fil') for l in taken.index)} filaments taken for coronal holes", fontsize=15)
        ax.set_axis_off()
    fig.savefig(OUT / f"filaments_{date}{suffix}.png", **SAVE)
    plt.close(fig)


if __name__ == "__main__":
    import sys

    overview()
    example("2015-09-23", (PANELS[0], PANELS[3]), "_two_panels")  # the figure of the short report
    if "--overview-only" not in sys.argv:
        for date in ("2015-09-23", "2015-02-10"):
            example(date)
