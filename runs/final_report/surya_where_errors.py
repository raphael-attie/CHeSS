"""Where Surya goes wrong on the STRIDE test dates, as runs/final_report/where_errors.py does for the U-Net."""
import argparse, csv, sys
from pathlib import Path
import numpy as np
from UNet import data

S = Path(sys.argv[1])
stride_dir = Path.home() / "data/CHESS/Jaime_Landeros/STRIDE-Data"

def masks_of(target):
    args = argparse.Namespace(target=target, confidence=0.8, stride_dir=stride_dir, acwe_dir=None, cache_dir=None)
    samples, dataset = data.split_dataset(args, "test", 512, batch_size=4, hmi=False)
    masks = np.concatenate([m for _, m in dataset.as_numpy_iterator()])[..., 0] > 0.5
    return [s[0] for s in samples], masks

names, stride = masks_of("stride")
_, spoca = masks_of("spoca"); _, union = masks_of("union"); _, pruned = masks_of("spoca_pruned")
only = stride & ~spoca; removed = spoca & ~pruned
print("dates", len(names), names[:3])
print(f"test target area, pixels: union {union.sum()}, STRIDE only {only.sum()}, SPoCA {spoca.sum()}, pruned {pruned.sum()}, removed SPoCA {removed.sum()}")
for run in sorted(S.glob("wsl/stride_*")):
    z = np.load(run / "test_best-val_iou/scored/predictions.npz")
    assert [str(n) for n in z["names"]] == [str(n) for n in names], (z["names"][:3], names[:3])
    p = z["probabilities"] > 0.5
    target = union if "union" in run.name else pruned
    iou = [(p[i] & target[i]).sum() / (p[i] | target[i]).sum() for i in range(len(names))]
    ref = [float(r["iou"]) for r in csv.DictReader(open(run / "test_best-val_iou/scored/metrics.csv"))]
    line = f"{run.name}: mean IoU here {np.mean(iou):.3f}, in metrics.csv {np.mean(ref):.3f}, max diff {np.abs(np.array(iou)-ref).max():.4f}; "
    if "union" in run.name:
        missed = union & ~p
        line += (f"missed area that is STRIDE only {(missed & only).sum()/missed.sum():.2f}, recall on STRIDE only {(p & only).sum()/only.sum():.2f}, "
                 f"on SPoCA {(p & spoca).sum()/spoca.sum():.2f}, recall {(p&union).sum()/union.sum():.2f}, precision {(p&union).sum()/p.sum():.2f}")
    else:
        extra = p & ~pruned
        line += (f"extra area in removed SPoCA {(extra & removed).sum()/extra.sum():.2f}, in STRIDE only {(extra & only).sum()/extra.sum():.2f}, "
                 f"share of removed SPoCA marked {(p & removed).sum()/removed.sum():.2f}, recall {(p&pruned).sum()/pruned.sum():.2f}, precision {(p&pruned).sum()/p.sum():.2f}")
    print(line)
