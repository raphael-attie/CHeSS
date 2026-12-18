"""Figures comparing the runs of UNet/run_comparison.sh.

Each run of the directory is one architecture (U-Net or Res-UNet) trained on
one set of targets with one seed, from the AIA 193 images alone or with the
HMI magnetograms, standardized in the model or not, and evaluated on its test
set by UNet.predict. The figures go to <runs>/figures:

    architectures_<targets>.png   U-Net against Res-UNet on one set of targets
    targets_<architecture>.png    union against pruned SPoCA targets for one architecture
    acwe_vs_stride.png            the ACWE masks against the two STRIDE sets
    inputs_<targets>.png          AIA 193 alone against AIA 193 and HMI on one set of targets
    scaling_<targets>.png         AIA 193 standardized against AIA 193 scaled from 0 to 1
    segmentations/                test images with the target and the predictions of the
                                  models side by side (first seed): stride and acwe for the
                                  two architectures, stride_hmi with and without HMI as well

All are of the runs with standardized inputs, but for scaling_<targets>.png.

and two tables: scores.csv, the test scores of every run, and summary.csv,
their mean and standard deviation over the seeds.

A figure of scores shows every seed as a dot and their mean as a bar. A point
of a scatter plot is one test image, its IoU averaged over the seeds. An image
with no coronal hole in its target scores 1 when nothing is predicted and 0
otherwise.

Usage, from the repository root:
    python -m UNet.compare [runs/comparison]
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from UNet import data, scores
from UNet.predict import draw

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Label and colour of each architecture (by its residual blocks), of each set of targets and
# of each input (by its magnetogram channel and its standardization).
# The two ACWE sets differ by their number of training images: same colour, the subset hollow.
ARCHITECTURES = {False: ("U-Net", "#257de0"), True: ("Res-UNet", "#f47230")}
INPUTS = {
    (False, True): ("AIA 193", "#008a17"),
    (True, True): ("AIA 193 + HMI", "#ee7fac"),
    (False, False): ("AIA 193, scaled from 0 to 1", "#f2a600"),
    (True, False): ("AIA 193 + HMI, scaled", "#6a4ce2"),
}
AIA, AIA_HMI, AIA_SCALED = (False, True), (True, True), (False, False)  # AIA is that of all the figures but two
TARGETS = {
    "union_c0.8": ("Union (STRIDE or SPoCA)", "#00b894"),
    "spoca_pruned_c0.8": ("Pruned SPoCA", "#6a4ce2"),
    "acwe112": ("ACWE, 112 images", "#ec4647"),
    "acwe": ("ACWE, all images", "#ec4647"),
}
HOLLOW = {"acwe112"}
SCORES = ("mean_iou", "pooled_iou", "mean_dice", "pooled_dice", "mean_boundary_f1")
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "legend.frameon": False,
    }
)


def load_runs(runs_dir):
    """The evaluated runs of a directory, one dictionary each."""
    runs = []
    for config_path in sorted(runs_dir.glob("*/config.json")):
        test_dirs = list(config_path.parent.glob("test_*"))
        if not test_dirs or not (test_dirs[0] / "scores.json").exists():
            continue
        config = json.loads(config_path.read_text())
        targets = "acwe" if config["target"] == "acwe" else f"{config['target']}_c{config['confidence']:g}"
        runs.append(
            {
                "targets": targets + (str(config["train_samples"]) if config["train_samples"] else ""),
                "res_block": config["res_block"],
                # (magnetogram channel, standardization): options absent from the first runs
                "inputs": (config.get("hmi", False), config.get("standardize", False)),
                "seed": config["seed"],
                "config": config,
                "steps_per_epoch": int(np.ceil(config["train_images"] / config["batch_size"])),
                "history": pd.read_csv(config_path.parent / "history.csv"),
                "metrics": pd.read_csv(test_dirs[0] / "metrics.csv", dtype={"date": str}),
                "scores": json.loads((test_dirs[0] / "scores.json").read_text()),
                # Peak memory of the training and of the evaluation: absent from the first runs
                "memory": {
                    f"{step}_{key}": value
                    for step, path in (("train", config_path.parent), ("test", test_dirs[0]))
                    if (path / "memory.json").exists()
                    for key, value in json.loads((path / "memory.json").read_text()).items()
                },
                "test_dir": test_dirs[0],
            }
        )
    return runs


def select(runs, targets, res_block, inputs=AIA):
    return [run for run in runs if (run["targets"], run["res_block"], run["inputs"]) == (targets, res_block, inputs)]


def group(runs, targets, res_block, by, inputs=AIA):
    """A group of runs to draw as one series, labelled and coloured by "architecture", "targets" or "inputs"."""
    label, colour = {"architecture": ARCHITECTURES[res_block], "targets": TARGETS[targets], "inputs": INPUTS[inputs]}[by]
    return {"label": label, "colour": colour, "hollow": targets in HOLLOW, "runs": select(runs, targets, res_block, inputs)}


def image_iou(group):
    """IoU of each test image, averaged over the seeds of a group."""
    return pd.concat([run["metrics"].set_index("date").iou for run in group["runs"]], axis=1).mean(axis=1)


def plot_scores(ax, groups, label_values=True):
    """Test scores: a dot per seed and a bar at their mean, the groups side by side."""
    width = 0.8 / len(groups)
    for g, grp in enumerate(groups):
        values = np.array([[run["scores"][name] for name in SCORES] for run in grp["runs"]])
        x = np.arange(len(SCORES)) + (g - (len(groups) - 1) / 2) * width
        face = "none" if grp["hollow"] else grp["colour"]
        ax.bar(x, values.mean(axis=0), width * 0.82, color=face, edgecolor=grp["colour"], alpha=0.35, linewidth=1)
        for row in values:
            ax.plot(x, row, "o", ms=4.5, mfc=face, mec=grp["colour"], mew=1.2)
        ax.plot([], [], "o", ms=6, mfc=face, mec=grp["colour"], mew=1.2, label=grp["label"])
        if label_values:
            for xi, column in zip(x, values.T):
                ax.annotate(f"{column.mean():.2f}", (xi, column.max()), (0, 5), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(np.arange(len(SCORES)), [scores.SCORE_LABELS[name].replace(", ", "\n") for name in SCORES])
    ax.set(ylim=(0, 1), ylabel="Score on the test set")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncols=2)


def plot_validation(ax, groups, steps=False):
    """Validation IoU during training.

    Thin lines: every epoch of every seed. Thick line: the best value so far, which is the
    one of the model that is kept, averaged over the seeds.
    """
    for grp in groups:
        if not grp["runs"]:
            continue
        curves = np.array([run["history"].val_iou for run in grp["runs"]])
        x = np.arange(1, curves.shape[1] + 1) * (grp["runs"][0]["steps_per_epoch"] if steps else 1)
        ax.plot(x, curves.T, color=grp["colour"], lw=0.6, alpha=0.4)
        best = np.maximum.accumulate(curves, axis=1).mean(axis=0)
        ax.plot(x, best, color=grp["colour"], lw=2, ls="--" if grp["hollow"] else "-", label=grp["label"])
    ax.set(ylim=(0, 1), xlabel="Training steps (batches of 8 images)" if steps else "Epoch")
    ax.set_ylabel("IoU on the validation set\n(thin: every epoch, thick: best so far)")
    ax.legend(loc="lower right")


def plot_pairs(ax, first, second):
    """IoU of each test image for two groups evaluated on the same images."""
    x, y = image_iou(first), image_iou(second)
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8)
    ax.plot(x, y, "o", ms=6, mfc=MUTED, mec="white", mew=1, alpha=0.9, clip_on=False, zorder=3)
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xlabel=f"IoU of a test image, {first['label']}", ylabel=f"IoU of a test image, {second['label']}")
    ax.text(0.03, 0.97, f"{second['label']} higher: {(y > x).sum()} of {len(x)} images", transform=ax.transAxes, va="top", color=MUTED)


def plot_distributions(ax, groups):
    """IoU of the test images of each group: every image, and the quartiles as a box."""
    rng = np.random.default_rng(0)
    for g, grp in enumerate(groups):
        if not grp["runs"]:
            continue
        values = image_iou(grp).to_numpy()
        ax.plot(g + rng.uniform(-0.28, 0.28, len(values)), values, "o", ms=2.5, color=grp["colour"], alpha=0.35, mew=0)
        ax.boxplot(values, positions=[g], widths=0.62, showfliers=False, medianprops={"color": INK, "lw": 1.4}, boxprops={"color": MUTED}, whiskerprops={"color": MUTED}, capprops={"color": MUTED})
        ax.annotate(f"{len(values)} images", (g, 1.0), (0, 2), textcoords="offset points", ha="center", color=MUTED, fontsize=9)
    ax.set_xticks(range(len(groups)), [grp["label"].replace(" (", "\n(").replace(", ", "\n") for grp in groups])
    ax.set(ylim=(0, 1.06), ylabel="IoU of a test image")
    ax.grid(axis="x", visible=False)


def figure_of_pairs(pairs, title, path):
    """Pairs of groups evaluated on the same test images: scores, validation curves, image by image.

    :param pairs: one row of the figure each: (first group, second group, title of the row or None)
    """
    pairs = [pair for pair in pairs if pair[0]["runs"] and pair[1]["runs"]]
    if not pairs:
        return
    fig, axes = plt.subplots(
        len(pairs), 3, figsize=(17, 5.4 * len(pairs)), constrained_layout=True, width_ratios=(1.25, 1, 0.9), squeeze=False
    )
    for row, (first, second, row_title) in zip(axes, pairs):
        plot_scores(row[0], [first, second])
        plot_validation(row[1], [first, second])
        plot_pairs(row[2], first, second)
        if row_title:
            row[0].set_title(row_title, loc="left", fontweight="bold")
    seeds = min(len(grp["runs"]) for first, second, _ in pairs for grp in (first, second))
    fig.suptitle(f"{title}   ({seeds} seed{'s' * (seeds > 1)} each)", fontsize=13, x=0.01, ha="left")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def figure_of_targets(runs, path):
    """All the sets of targets, one row per architecture: scores, validation curves, images."""
    fig, axes = plt.subplots(2, 3, figsize=(17, 10.5), constrained_layout=True, width_ratios=(1.4, 1, 0.9))
    for row, (res_block, (name, _)) in zip(axes, ARCHITECTURES.items()):
        groups = [group(runs, targets, res_block, "targets") for targets in TARGETS]
        groups = [grp for grp in groups if grp["runs"]]
        plot_scores(row[0], groups, label_values=False)
        plot_validation(row[1], groups, steps=True)
        plot_distributions(row[2], groups)
        row[0].set_title(name, loc="left", fontweight="bold")
    fig.suptitle("ACWE masks against the STRIDE sets of targets, each model on its own test set", fontsize=13, x=0.01, ha="left")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def test_images(run):
    """Names, AIA images and masks of the test set of a run, at its training size."""
    config = run["config"]
    args = argparse.Namespace(
        **{key: config[key] for key in ("target", "confidence")},
        **{key: config[key] and Path(config[key]) for key in ("stride_dir", "acwe_dir", "cache_dir")},
    )
    samples, dataset = data.split_dataset(args, "test", config["size"], batch_size=4, hmi=run["inputs"][0])
    images, masks = (np.concatenate(batches)[..., 0] for batches in zip(*dataset.as_numpy_iterator()))
    return [sample[0] for sample in samples], images, masks


def figures_of_segmentations(runs, rows, columns, output_dir, n_images=None):
    """One figure per test image: a row per set of targets, a column per kind of model.

    The sets of targets of the rows share their test images. The runs are those of the
    first seed.

    :param rows: names of the sets of targets, as in TARGETS
    :param columns: kinds of models: (residual blocks, inputs as in INPUTS) each
    :param n_images: draw that many images only, evenly spread in time. Default: all.
    """
    panels = {}  # (row, column) -> images, masks, probabilities, metrics
    for targets in rows:
        for column in columns:
            run = min(select(runs, targets, *column), key=lambda run: run["seed"], default=None)
            if run is None:
                return
            names, images, masks = test_images(run)
            predictions = np.load(run["test_dir"] / "predictions.npz")
            assert list(predictions["names"]) == names
            panels[targets, column] = images, masks, predictions["probabilities"], run["metrics"]
    output_dir.mkdir(parents=True, exist_ok=True)
    chosen = range(len(names)) if not n_images else np.linspace(0, len(names) - 1, n_images).round().astype(int)
    for i in chosen:
        fig, axes = plt.subplots(
            len(rows), len(columns), figsize=(5.5 * len(columns), 5.6 * len(rows)), constrained_layout=True, squeeze=False
        )
        for row, targets in zip(axes, rows):
            for ax, column in zip(row, columns):
                images, masks, probabilities, metrics = panels[targets, column]
                draw(ax, images[i], masks[i], probabilities[i].astype(np.float32))
                ax.set_title(
                    f"{TARGETS[targets][0]}, {ARCHITECTURES[column[0]][0]}, {INPUTS[column[1]][0]}\n"
                    f"IoU {metrics.iou[i]:.2f}   boundary F1 {metrics.boundary_f1[i]:.2f}",
                    fontsize=11,
                )
        fig.suptitle(f"{names[i]}   target in cyan, prediction in red", fontsize=13)
        fig.savefig(output_dir / f"{names[i]}.png", dpi=110)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs_dir", type=Path, nargs="?", default=Path("runs/comparison"))
    parser.add_argument("--no-segmentations", action="store_true", help="skip the figures of the test images")
    args = parser.parse_args()

    runs = load_runs(args.runs_dir)
    figures = args.runs_dir / "figures"
    figures.mkdir(exist_ok=True)

    table = pd.DataFrame(
        [
            {
                "targets": run["targets"],
                "inputs": INPUTS[run["inputs"]][0],
                "architecture": ARCHITECTURES[run["res_block"]][0],
                "seed": run["seed"],
                **run["scores"],
                **run["memory"],
            }
            for run in runs
        ]
    )
    table.to_csv(figures / "scores.csv", index=False, float_format="%.4f")
    kinds = ["targets", "inputs", "architecture", "images"]
    summary = table.drop(columns="seed").groupby(kinds).agg(["mean", "std"])
    summary.insert(0, ("seeds", ""), table.groupby(kinds).size())
    summary.to_csv(figures / "summary.csv", float_format="%.4f")
    print(summary.round(3).to_string())

    stride = ("union_c0.8", "spoca_pruned_c0.8")
    for targets, (label, _) in TARGETS.items():
        pair = (group(runs, targets, res_block, "architecture") for res_block in ARCHITECTURES)
        figure_of_pairs([(*pair, None)], f"U-Net against Res-UNet on the targets: {label}", figures / f"architectures_{targets}.png")
    for res_block, (name, _) in ARCHITECTURES.items():
        pair = (group(runs, targets, res_block, "targets") for targets in stride)
        figure_of_pairs([(*pair, None)], f"Union against pruned SPoCA targets, {name}", figures / f"targets_{name.replace('-', '')}.png")
    if any(run["targets"].startswith("acwe") and run["inputs"] == AIA for run in runs):
        figure_of_targets(runs, figures / "acwe_vs_stride.png")
    comparisons = {  # of two inputs, on the same targets with the same architecture
        "inputs": ("AIA 193 alone against AIA 193 and HMI magnetogram", (AIA, AIA_HMI)),
        "scaling": ("AIA 193 standardized against AIA 193 scaled from 0 to 1", (AIA, AIA_SCALED)),
    }
    for targets in TARGETS:
        for name, (title, both) in comparisons.items():
            pairs = [
                (*(group(runs, targets, res_block, "inputs", inputs) for inputs in both), architecture)
                for res_block, (architecture, _) in ARCHITECTURES.items()
            ]
            figure_of_pairs(pairs, f"{title}, on the targets: {TARGETS[targets][0]}", figures / f"{name}_{targets}.png")

    if not args.no_segmentations:
        architectures = [(res_block, AIA) for res_block in ARCHITECTURES]
        with_hmi = [(res_block, inputs) for res_block in ARCHITECTURES for inputs in (AIA, AIA_HMI)]
        figures_of_segmentations(runs, stride, architectures, figures / "segmentations" / "stride")
        figures_of_segmentations(runs, ("acwe", "acwe112"), architectures, figures / "segmentations" / "acwe", n_images=24)
        figures_of_segmentations(runs, stride, with_hmi, figures / "segmentations" / "stride_hmi")
    print(f"Figures and tables: {figures}")


if __name__ == "__main__":
    main()
