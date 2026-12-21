"""Figures of the filament test for the final report (run from the repo root after filament_test.py):
PYTHONPATH=. .venv/bin/python runs/final_report/filament_figures.py

filaments_overview.png        filaments taken for coronal holes against coronal holes found, one point per kind of model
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

from filament_test import ARCSEC, PIXEL, RADIUS, TARGETS
from make_community_dataset import DEFAULT_COMMUNITY_DIR, LABELS

RUNS, OUT = Path("runs/community"), Path("runs/final_report")
plt.rcParams.update({"font.size": 15})
SAVE = dict(dpi=200, bbox_inches="tight", pad_inches=0.4)


def overview():
    summary = pd.read_csv(RUNS / "summary.csv")
    fig, ax = plt.subplots(figsize=(13, 9))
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
        ax.scatter(row.coronal_holes_percent, row.filaments_percent, s=520 if network == "Surya" else 260, marker=markers[network],
                   facecolor="white" if hmi else colours[target], edgecolor=colours[target], linewidth=3, zorder=3)
    handles = [Line2D([], [], marker="o", ls="", color=c, markersize=14, label=f"Trained on {t}") for t, c in colours.items()]
    handles += [Line2D([], [], marker=m, ls="", color="k", markersize=20 if n == "Surya" else 14, label=n) for n, m in markers.items()]
    handles += [Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor="k", markeredgewidth=2.5, markersize=14,
                       label="Open symbol: AIA 193 + HMI"),
                Line2D([], [], marker="o", ls="", color="0.6", markersize=9, label="Community methods")]
    ax.legend(handles=handles, loc="upper left", fontsize=14)
    ax.set_xlabel("Named coronal holes found (% of 86)")
    ax.set_ylabel("Named filaments taken for coronal holes (% of 71)")
    ax.grid(alpha=0.3)
    fig.savefig(OUT / "filaments_overview.png", **SAVE)
    plt.close(fig)


PANELS = (("union_std_unet_s0", "union targets, AIA 193"), ("acwe112_std_unet_s0", "ACWE targets, AIA 193"),
          ("spoca_pruned_std_unet_s0", "pruned SPoCA targets, AIA 193"),
          ("spoca_pruned_std_hmi_unet_s0", "pruned SPoCA targets, AIA 193 + HMI"))


def example(date):
    labels = pd.read_csv(LABELS)
    labels = labels[labels.date == date]
    features = pd.read_csv(RUNS / "features.csv")
    with np.load(DEFAULT_COMMUNITY_DIR / "inputs_512.npz", allow_pickle=True) as npz:
        image = npz["inputs"][list(npz["names"]).index(date), ..., 0]
    fig, axes = plt.subplots(2, 2, figsize=(13, 13.6), constrained_layout=True)
    extent = [ARCSEC[0] - PIXEL / 2, ARCSEC[-1] + PIXEL / 2] * 2
    for ax, (run, title) in zip(axes.flat, PANELS):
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
    fig.savefig(OUT / f"filaments_{date}.png", **SAVE)
    plt.close(fig)


overview()
for date in ("2015-09-23", "2015-02-10"):
    example(date)
