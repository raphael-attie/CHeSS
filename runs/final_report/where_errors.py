"""Where the networks trained on the STRIDE sets go wrong, on the test set (AIA 193 alone, all seeds).

Union: share of the missed target area that only STRIDE-CH marks, and recall on each part.
Pruned SPoCA: share of the area marked outside the target that lies in removed SPoCA features.

The U-Net runs are those of runs/comparison, the Res-UNet runs those of runs/resunet_fixed
(corrected residual blocks).

Usage, from the repository root on the spark: CUDA_VISIBLE_DEVICES= python runs/final_report/where_errors.py
"""

import copy
from pathlib import Path

import numpy as np

from UNet import compare

runs = [run for run in compare.load_runs(Path("runs/comparison")) if not run["res_block"]]
runs += compare.load_runs(Path("runs/resunet_fixed"))


def masks_of(run, target):
    run = copy.deepcopy(run)
    run["config"].update(target=target, cache_dir=None)
    return compare.test_images(run)[2] > 0.5


reference = compare.select(runs, "union_c0.8", False)[0]
stride, spoca, union, pruned = (masks_of(reference, target) for target in ("stride", "spoca", "union", "spoca_pruned"))
removed = spoca & ~pruned
print(f"test target area, pixels: union {union.sum()}, STRIDE only {(stride & ~spoca).sum()}, SPoCA {spoca.sum()}, "
      f"pruned {pruned.sum()}, removed SPoCA {removed.sum()}")
for res_block in (False, True):
    for run in compare.select(runs, "union_c0.8", res_block):
        prediction = np.load(run["test_dir"] / "predictions.npz")["probabilities"] > 0.5
        missed = union & ~prediction
        only = stride & ~spoca
        print(f"union {compare.ARCHITECTURES[res_block][0]} s{run['seed']}: missed area that is STRIDE only {(missed & only).sum() / missed.sum():.2f}, "
              f"recall on STRIDE only {(prediction & only).sum() / only.sum():.2f}, on SPoCA {(prediction & spoca).sum() / spoca.sum():.2f}")
    for run in compare.select(runs, "spoca_pruned_c0.8", res_block):
        prediction = np.load(run["test_dir"] / "predictions.npz")["probabilities"] > 0.5
        extra = prediction & ~pruned
        print(f"pruned {compare.ARCHITECTURES[res_block][0]} s{run['seed']}: extra area in removed SPoCA {(extra & removed).sum() / extra.sum():.2f}, "
              f"in STRIDE only {(extra & stride & ~spoca).sum() / extra.sum():.2f}, "
              f"share of the removed SPoCA area that is marked {(prediction & removed).sum() / removed.sum():.2f}")
