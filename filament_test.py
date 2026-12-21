"""Do the trained models take filaments for coronal holes? Test on the community dataset.

The community dataset (K. Muglach and M. A. Reiss) names by hand, on 29 AIA 193
images, 86 coronal holes (CH1, CH2...) and 71 filaments (Fil1, Fil2...). The
names are written next to the features on a picture: there is no outline.
``community_labels.csv`` holds the centre of each written name, read from the
annotated pictures. Its README also gives, for 15 detection methods, whether
each named feature was segmented, as judged by eye.

**Rule.** A named feature counts as segmented by a map when the map has a
coronal hole pixel within ``RADIUS`` arcsec of the centre of its name, among
the pixels closer to that name than to any other name of the image (so that a
coronal hole next to a filament is not counted for the filament). A filament
named at both ends counts once. The rule is checked on the maps of the
community methods against the judgments by eye of the README
(``calibration.csv``): it is stricter than the eye, and it ranks the methods
alike.

The predictions are those of ``UNet.community`` (and of Surya, put on the same
512 x 512 grid of 4 arcsec pixels centred on the Sun).

Written to ``--output-dir``:

    features.csv       for each map and named feature: segmented or not, and the distance
                       from the name to the closest coronal hole pixel
    runs.csv           for each map maker (a trained model or a community method): filaments
                       and coronal holes segmented, the filaments within LOOSE_RADIUS, and the
                       count by eye when there is one
    summary.csv        the same, averaged over the seeds of each kind of model
    calibration.csv    the rule against the eye, for the community methods
    figures/<date>.png the images that have filaments, with the outlines of the predictions
    overview.png       filaments taken for coronal holes against coronal holes found, all models

Usage: uv run python filament_test.py runs/community/predictions [more directories] [--output-dir runs/community]
"""

import argparse
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import sunpy.visualization.colormaps  # noqa: F401 (registers the sdoaia193 colour map)

from make_community_dataset import DEFAULT_COMMUNITY_DIR, LABELS

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

RADIUS = 120  # arcsec
LOOSE_RADIUS = 200  # arcsec: a second count, to show how much the radius matters
SIZE, PIXEL = 512, 4.0  # grid of the predictions: pixels of 4 arcsec, Sun at the centre
ARCSEC = (np.arange(SIZE) - (SIZE - 1) / 2) * PIXEL
# The community maps: 4096 pixels of 0.6 arcsec, Sun at the centre, south at the bottom
# (checked: they then cover the darkest pixels of the AIA images), but for CHIPS, north down.
# SYNCH is left out: its maps are not images of the disk on that grid.
MAP_PIXEL = 0.6
FLIPPED, LEFT_OUT = ("CHIPS",), ("SYNCH",)
MAP_NAMES = {"PSI": "CHMAP"}  # name of the files: name in the README

TARGETS = {"union": "union", "spoca_pruned": "pruned SPoCA", "acwe112": "ACWE, 112 images", "acwe": "ACWE, all images"}
NETWORKS = {
    "unet": "U-Net",
    "resunet": "Res-UNet, first version",
    "resunet_fixed": "Res-UNet",
    "surya": "Surya, tuned",
    "surya_first": "Surya, first settings",
}
COLOURS = {"unet": "red", "resunet_fixed": "yellow", "resunet": "orange", "surya": "cyan"}


def read_map(path):
    """A community map (text file of 4096 x 4096 numbers) on the grid of the predictions."""
    raw = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    digits = raw[(raw == ord("0")) | (raw == ord("1"))]
    if digits.size == 4096**2 and np.isin(raw, [48, 49, 32, 9, 10, 13]).all():  # only 0, 1 and blanks
        mask = digits.reshape(4096, 4096) == ord("1")
    else:
        mask = np.array(raw.tobytes().split(), dtype=float).reshape(4096, 4096) != 0
    nearest = np.rint(4095 / 2 + np.repeat(ARCSEC, 8) / MAP_PIXEL + (np.tile(np.arange(8), SIZE) - 3.5) * PIXEL / 8 / MAP_PIXEL)
    nearest = nearest.astype(int)
    return mask[np.ix_(nearest, nearest)].reshape(SIZE, 8, SIZE, 8).mean(axis=(1, 3)) >= 0.5


def community_maps(community_dir):
    """Maps of the community methods on the grid of the predictions: {method: {date: mask}}."""
    cache = community_dir / "binary_maps_512.npz"
    if not cache.exists():
        maps = {}
        for path in sorted(community_dir.glob("binary_maps/*/*.txt")):
            method, date = path.stem.rsplit("_", 1)
            try:
                maps[f"{method}|{date}"] = read_map(path)
            except ValueError as error:  # one file is cut short
                print(f"left out: {path.name} ({error})")
        np.savez_compressed(cache, **maps)
    methods = {}
    with np.load(cache) as npz:
        for key in npz.files:
            method, date = key.split("|")
            if method not in LEFT_OUT:
                mask = npz[key][::-1] if method in FLIPPED else npz[key]
                methods.setdefault(MAP_NAMES.get(method, method), {})[date] = mask
    return methods


def by_eye(community_dir):
    """Judgments of the README: rows (date, method, label, 1 if segmented)."""
    text = (community_dir / "Coronal Hole Labels" / "README.txt").read_text(encoding="latin-1")
    rows = []
    for block in text.split("summary (alphabetic")[0].split("-" * 39)[1:]:
        lines = block.strip().splitlines() or [""]
        date, names = lines[0].strip()[:10], None
        for line in lines[1:]:
            if names is None:
                if "fil/qs" in line.lower():  # the line of the column names
                    names = re.findall(r"\b(?:CH|Fil)\d\b", line)
                continue
            row = re.match(r"\s*([A-Z][A-Z0-9-]+?)(?::|\s)\s*(.*)", line)
            if row:
                method = row.group(1).replace("-", "_")
                rows += [(date, method, name, int(v)) for name, v in zip(names, row.group(2).split()) if v in "01"]
    return pd.DataFrame(rows, columns=["date", "method", "label", "by_eye"])


def segmented(mask, labels):
    """For each name of one image: distance in arcsec from its centre to the closest coronal
    hole pixel of the mask, among the pixels closer to that name than to another name."""
    x, y = np.meshgrid(ARCSEC, ARCSEC)
    distances = np.stack([np.hypot(x - row.x_arcsec, y - row.y_arcsec) for row in labels.itertuples()])
    names = labels.label.to_numpy()
    closest = names[distances.argmin(axis=0)]
    result = {}
    for name in np.unique(names):
        distance = distances[names == name].min(axis=0)[mask & (closest == name)]
        result[name] = distance.min() if distance.size else np.inf
    return result


def describe(directory, run):
    """Kind of model of a run, from the name of its predictions: (network, target, inputs, seed)."""
    surya = re.fullmatch(r"(?:stride_c0\.8_|acwe_)(union|spoca_pruned|acwe)(_t2)?_s(\d+)", run)
    if surya:
        target = "acwe112" if surya.group(1) == "acwe" else surya.group(1)
        return ("surya" if surya.group(2) else "surya_first"), target, "AIA and HMI, 13 channels", int(surya.group(3))
    target, hmi, network, seed = re.fullmatch(r"(.+?)_std(_hmi)?_(unet|resunet)_s(\d+)", run).groups()
    if network == "resunet" and "fixed" in directory.name:
        network = "resunet_fixed"
    return network, target, "AIA 193 and HMI" if hmi else "AIA 193", int(seed)


def draw(path, date, image, labels, panels, found):
    """One image: the names, and a panel per set of targets with the outlines of the models."""
    fig, axes = plt.subplots(2, 3, figsize=(21, 14.4), constrained_layout=True)
    extent = [ARCSEC[0] - PIXEL / 2, ARCSEC[-1] + PIXEL / 2] * 2
    for ax, (title, models) in zip(axes.flat, [("AIA 193 and the names written by hand", [])] + panels):
        ax.imshow(image, origin="lower", cmap="sdoaia193", norm=LogNorm(0.01, 1, clip=True), extent=extent)
        for network, run, probability in models:
            ax.contour(ARCSEC, ARCSEC, probability, [0.5], colors=COLOURS[network], linewidths=1.1)
        for row in labels.itertuples():
            filament = row.label.startswith("Fil")
            ax.text(row.x_arcsec, row.y_arcsec, row.label, color="white" if filament else "deepskyblue",
                    ha="center", va="center", fontsize=13, fontweight="bold")
            if filament:
                ax.add_patch(plt.Circle((row.x_arcsec, row.y_arcsec), RADIUS, fill=False, color="white", lw=0.6, ls=":"))
                # A dot under the name for each model that segments this filament.
                hits = [network for network, run, _ in models if found[run, date, row.label]]
                for i, network in enumerate(hits):
                    ax.plot(row.x_arcsec + 45 * (i - (len(hits) - 1) / 2), row.y_arcsec - 60, "o", color=COLOURS[network],
                            markeredgecolor="black", markersize=10)
        handles = [Line2D([], [], color=COLOURS[network], lw=2, label=NETWORKS[network].split(",")[0]) for network, _, _ in models]
        if handles:
            ax.legend(handles=handles, loc="lower left", fontsize=13, framealpha=0.7)
        ax.set_title(title, fontsize=13)
        ax.set_axis_off()
    fig.suptitle(
        f"AIA 193, {date}. Lines: coronal holes predicted by each model. A dot under a filament name (Fil): the model "
        f"of that colour takes the filament for a coronal hole",
        fontsize=15,
    )
    fig.savefig(path, dpi=70)
    plt.close(fig)


def overview(path, summary):
    """All the models and the community methods: filaments taken for coronal holes against coronal holes found."""
    fig, ax = plt.subplots(figsize=(11, 7.5), constrained_layout=True)
    methods = summary[summary.kind == "community method"]
    ax.scatter(methods.coronal_holes_percent, methods.filaments_percent, color="0.6", s=40, label="Community methods (Reiss et al. 2024)")
    for row in methods.itertuples():
        ax.annotate(row.network, (row.coronal_holes_percent, row.filaments_percent), xytext=(4, 4), textcoords="offset points",
                    fontsize=8, color="0.4")
    colours = {"union": "tab:red", "pruned SPoCA": "tab:green", "ACWE": "tab:blue"}
    markers = {"U-Net": "o", "Res-UNet": "s", "Surya": "*"}
    trained = summary[(summary.kind == "trained here") & (summary.target != TARGETS["acwe"])]
    for row in trained.itertuples():
        network, target = row.network.split(",")[0], row.target.split(",")[0]
        hmi = row.inputs == "AIA 193 and HMI"
        ax.scatter(row.coronal_holes_percent, row.filaments_percent, s=260 if network == "Surya" else 130, marker=markers[network],
                   facecolor=colours[target] if not hmi else "white", edgecolor=colours[target], linewidth=2.5, zorder=3)
    handles = [Line2D([], [], marker="o", ls="", color=c, markersize=10, label=f"Trained on {t}") for t, c in colours.items()]
    handles += [Line2D([], [], marker=m, ls="", color="k", markersize=14 if n == "Surya" else 10, label=n) for n, m in markers.items()]
    handles += [Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor="k", markeredgewidth=2, markersize=10,
                       label="Open symbol: AIA 193 + HMI magnetogram"),
                Line2D([], [], marker="o", ls="", color="0.6", label="Community methods (Reiss et al. 2024)")]
    ax.legend(handles=handles, loc="upper left", fontsize=10)
    ax.set_xlabel("Named coronal holes found (% of 86)", fontsize=12)
    ax.set_ylabel("Named filaments taken for coronal holes (% of 71)", fontsize=12)
    ax.set_title("Community dataset, 29 images: better models are towards the bottom right", fontsize=13)
    ax.grid(alpha=0.3)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("predictions", type=Path, nargs="+", help="directories of the .npz files of UNet.community")
    parser.add_argument("--community-dir", type=Path, default=DEFAULT_COMMUNITY_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/community"))
    parser.add_argument("--figure-seed", type=int, default=0, help="seed of the models drawn in the figures")
    args = parser.parse_args()
    community_dir = args.community_dir.expanduser()
    labels = pd.read_csv(LABELS)
    with np.load(community_dir / "inputs_512.npz", allow_pickle=True) as npz:
        dates, images = list(npz["names"]), npz["inputs"][..., 0]

    # Every map maker: the trained models, then the community methods.
    makers, probabilities = {}, {}
    for directory in args.predictions:
        for path in sorted(directory.glob("*.npz")):
            with np.load(path, allow_pickle=True) as npz:
                probability = dict(zip(npz["names"], npz["probabilities"].astype(np.float32)))
            network, target, inputs, seed = describe(directory, path.stem)
            run = f"{path.stem}{'_fixed' if network == 'resunet_fixed' else ''}"
            probabilities[run] = probability
            makers[run] = dict(kind="trained here", network=NETWORKS[network], target=TARGETS[target], inputs=inputs,
                               seed=seed, masks={date: p > 0.5 for date, p in probability.items()}, key=(network, target, inputs))
    for method, masks in community_maps(community_dir).items():
        makers[method] = dict(kind="community method", network=method, target="", inputs="", seed=0, masks=masks)

    rows = []
    for run, maker in makers.items():
        for date, mask in maker["masks"].items():
            for name, distance in segmented(mask, labels[labels.date == date]).items():
                rows.append((run, date, name, round(float(distance), 1), int(distance <= RADIUS)))
    features = pd.DataFrame(rows, columns=["run", "date", "label", "distance_arcsec", "segmented"])
    features["feature"] = np.where(features.label.str.startswith("Fil"), "filaments", "coronal_holes")
    eye = by_eye(community_dir).rename(columns={"method": "run"})
    features = features.merge(eye, how="left", on=["run", "date", "label"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    features.to_csv(args.output_dir / "features.csv", index=False)

    # The rule against the eye, on the community methods.
    judged = features.dropna(subset="by_eye")
    calibration = judged.groupby(["feature", "run"]).apply(
        lambda g: pd.Series({"judged": len(g), "by_eye": int(g.by_eye.sum()), "by_rule": g.segmented.sum(),
                             "agreement": (g.by_eye == g.segmented).mean()}), include_groups=False)
    calibration.to_csv(args.output_dir / "calibration.csv", float_format="%.3f")
    for feature, group in judged.groupby("feature"):
        print(f"Rule against the eye, {feature}: same answer for {(group.by_eye == group.segmented).mean():.1%} of {len(group)}; "
              f"segmented by eye {group.by_eye.mean():.1%}, by the rule {group.segmented.mean():.1%}")

    counts = features.pivot_table(index="run", columns="feature", values="segmented", aggfunc=["sum", "count"])
    counts.columns = [f"{feature}_{'segmented' if what == 'sum' else 'named'}" for what, feature in counts.columns]
    eye_counts = eye[eye.label.str.startswith("Fil")].groupby("run").by_eye.agg(filaments_by_eye="sum", filaments_judged="count")
    description = pd.DataFrame({run: {k: m[k] for k in ("kind", "network", "target", "inputs", "seed")} for run, m in makers.items()}).T
    loose = features[(features.feature == "filaments") & (features.distance_arcsec <= LOOSE_RADIUS)].groupby("run").size()
    runs = description.join(counts).join(eye_counts)
    runs[f"filaments_within_{LOOSE_RADIUS}"] = loose.reindex(runs.index, fill_value=0)
    for feature in ("filaments", "coronal_holes"):
        runs[f"{feature}_percent"] = 100 * runs[f"{feature}_segmented"] / runs[f"{feature}_named"]
    runs.index.name = "run"
    runs.to_csv(args.output_dir / "runs.csv", float_format="%.1f")
    grouped = runs.groupby(["kind", "target", "inputs", "network"], sort=False)
    summary = grouped.agg(
        seeds=("seed", "count"),
        filaments_named=("filaments_named", "max"),
        filaments_segmented=("filaments_segmented", "mean"),
        filaments_min=("filaments_segmented", "min"),
        filaments_max=("filaments_segmented", "max"),
        filaments_percent=("filaments_percent", "mean"),
        filaments_loose=(f"filaments_within_{LOOSE_RADIUS}", "mean"),
        coronal_holes_segmented=("coronal_holes_segmented", "mean"),
        coronal_holes_percent=("coronal_holes_percent", "mean"),
        filaments_by_eye=("filaments_by_eye", "mean"),
    )
    summary.to_csv(args.output_dir / "summary.csv", float_format="%.1f")
    print(summary.to_string(float_format="%.1f"))

    # Figures of the images that have filaments: one panel per set of targets and inputs.
    found = {(r.run, r.date, r.label): r.segmented for r in features.itertuples()}
    (args.output_dir / "figures").mkdir(exist_ok=True)
    panel_keys = [("union", "AIA 193"), ("union", "AIA 193 and HMI"), ("spoca_pruned", "AIA 193"),
                  ("spoca_pruned", "AIA 193 and HMI"), ("acwe", "AIA 193")]
    for date in sorted(labels.date[labels.label.str.startswith("Fil")].unique()):
        panels = []
        for target, inputs in panel_keys:
            models = {}
            for run, maker in makers.items():
                if maker["kind"] != "trained here" or maker["seed"] != args.figure_seed:
                    continue
                network, run_target, run_inputs = maker["key"]
                # Surya (13 channels, trained on the 112 ACWE images) goes with the AIA-only panels.
                surya = network == "surya" and inputs == "AIA 193" and run_target == target.replace("acwe", "acwe112")
                if surya or (run_target, run_inputs) == (target, inputs):
                    models[network] = (network, run, probabilities[run][date])
            if "resunet_fixed" in models:  # the corrected Res-UNet replaces the first version
                models.pop("resunet", None)
            title = f"Models trained on the {TARGETS[target].split(',')[0]} targets, input: {inputs.replace(' and ', ' + ')}"
            panels.append((title, list(models.values())))
        draw(args.output_dir / "figures" / f"{date}.png", date, images[dates.index(date)], labels[labels.date == date], panels, found)
    overview(args.output_dir / "overview.png", summary.reset_index())
    print(f"features.csv, runs.csv, summary.csv, calibration.csv and figures: {args.output_dir}")


if __name__ == "__main__":
    main()
