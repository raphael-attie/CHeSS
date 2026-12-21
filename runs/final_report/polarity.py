"""Polarity of the line-of-sight field (HMI) in the coronal holes of the STRIDE targets, confidence 0.8."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from astropy.io import fits
from scipy import ndimage

d = Path.home() / "data/CHESS/Jaime_Landeros/STRIDE-Data/CH_Datasets/confidence_0.8"
ix = pd.read_csv(d / "index.csv", parse_dates=["date_obs"])
CROP = (slice(452, 4548), slice(452, 4548))
SIZE = 512
yy, xx = np.indices((SIZE, SIZE))
ycen = (yy - (SIZE - 1) / 2) * 4.0  # arcsec from disk centre, 4 arcsec pixels

def bin_(a):
    return a.reshape(SIZE, 8, SIZE, 8).mean(axis=(1, 3))

def regions(row):
    hmi = bin_(np.nan_to_num(fits.getdata(d / row.hmi_path, 1)))
    out = []
    targets = {"union": bin_(fits.getdata(d / row.union_path, 1)[CROP] > 0) >= 0.5,
               "stride": bin_((fits.getdata(d / row.union_path, 1)[CROP] & 1) > 0) >= 0.5,
               "spoca_pruned": bin_(fits.getdata(d / row.spoca_pruned_path, 1)[CROP] == 1) >= 0.5}
    for name, mask in targets.items():
        labels, n = ndimage.label(mask)
        for k in range(1, n + 1):
            sel = labels == k
            if sel.sum() < 20:  # under 20 pixels of 4 arcsec: too small for a mean field
                continue
            b = hmi[sel]
            out.append({"date": row.date_obs, "target": name, "pixels": sel.sum(), "mean_b": b.mean(), "unipolarity": abs(b.mean()) / np.abs(b).mean(),
                        "y_arcsec": ycen[sel].mean()})
    return out

with ThreadPoolExecutor(8) as pool:
    rows = [r for rs in pool.map(regions, ix.itertuples()) for r in rs]
t = pd.DataFrame(rows)
t["positive"] = t.mean_b > 0
t["year"] = t.date.dt.year
t["polar"] = t.y_arcsec.abs() > 750
t.to_csv(Path(__file__).parent / "polarity.csv", index=False)
for name, g in t.groupby("target"):
    area = g.groupby("positive").pixels.sum()
    print(f"{name}: {len(g)} regions, positive {g.positive.mean():.1%} by number, {area.get(True, 0) / area.sum():.1%} by area; median unipolarity {g.unipolarity.median():.2f}, median |mean B| {g.mean_b.abs().median():.1f} G")
    strong = g[g.unipolarity > 0.5]
    print(f"   regions with unipolarity > 0.5: {len(strong)}, positive {strong.positive.mean():.1%}")
    low = g[~g.polar]
    print(f"   away from the poles: {len(low)} regions, positive {low.positive.mean():.1%} by number, {low[low.positive].pixels.sum() / low.pixels.sum():.1%} by area")
    print("   by year, share positive by number:", {int(y): f"{v:.0%} of {n}" for (y, v), n in zip(g.groupby('year').positive.mean().items(), g.groupby('year').size())})
