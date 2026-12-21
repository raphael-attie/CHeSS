"""Test scores of the Res-UNet with the corrected residual blocks (runs/resunet_fixed), in the
layout of runs/comparison/figures/scores.csv, into runs/resunet_fixed/scores_all.csv.

Usage, from the repository root on the spark: CUDA_VISIBLE_DEVICES= python runs/final_report/fixed_scores.py
"""

from pathlib import Path

import pandas as pd

from UNet import compare

FIXED = Path("runs/resunet_fixed")
runs = compare.load_runs(FIXED)
table = pd.DataFrame(
    [
        {
            "targets": run["targets"],
            "inputs": compare.INPUTS[run["inputs"]][0],
            "architecture": compare.ARCHITECTURES[run["res_block"]][0],
            "seed": run["seed"],
            **run["scores"],
            **run["memory"],
            "best_epoch": run["history"].val_iou.idxmax() + 1,
        }
        for run in runs
    ]
)
table.to_csv(FIXED / "scores_all.csv", index=False, float_format="%.4f")
print(table.to_string())
