"""
Build N paired samples of (SDO/AIA 193 JP2 image, SPoCA coronal-hole binary mask),
spaced by at least SEPARATION so that consecutive samples show largely different
solar longitudes.

Driven by the HEK: for each target date, the nearest SPoCA detection run is used,
and the pair is kept only if Helioviewer has an AIA 193 JP2 within MAX_DT of that
run. No differential-rotation correction is ever applied to the polygons.

Requires: hvpy, sunpy, glymur (for JP2 reading), matplotlib, numpy, astropy.
"""

import csv
from pathlib import Path

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
import sunpy.map
from astropy.coordinates import SkyCoord
from astropy.time import Time
from matplotlib.path import Path as MplPath
from sunpy.net import attrs as a
from sunpy.net import hek
from sunpy.time import parse_time
from astropy.io import fits
from hvpy import DataSource, getClosestImage, getJP2Image, save_file
import warnings
from astropy.io.fits.verify import VerifyWarning

warnings.filterwarnings(
    "ignore", message="Keyword name .* is greater than 8 characters",
    category=VerifyWarning)



# ----------------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------------
T_START = Time("2023-01-01T00:00:00")
N_SETS = 100
SEPARATION = 7 * u.day          # minimum gap between consecutive samples
SEARCH_WINDOW = 12 * u.hour     # how far past each target date to look for a run
MAX_DT = 2 * u.minute           # image/detection tolerance; no rotation applied
OUTDIR = Path.home() / "data" / "CHESS" / "spoca_dataset"
CH_CSV = OUTDIR / "ch_index_v2.csv"
PREV_CSV = OUTDIR / "ch_index.csv"   # index of an earlier run, appended to CH_CSV
SOURCE = DataSource.AIA_193
SURYA_CSV = Path("surya") / "surya_aws_s3_train.csv"
SURYA_BACKWARD_TOL = 4 * u.hour  # surya timestep may be at most this far before event_time


OUTDIR.mkdir(exist_ok=True)
(OUTDIR / "images").mkdir(exist_ok=True)
(OUTDIR / "masks").mkdir(exist_ok=True)
(OUTDIR / "figures").mkdir(exist_ok=True)


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def load_surya_index(csv_path):
    """Load the surya benchmark index sorted by timestep."""
    with open(csv_path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    rows.sort(key=lambda r: r["timestep"])
    return Time([r["timestep"] for r in rows]), rows

def nearest_surya_row(t_event, surya_times, surya_rows):
    """Row of surya_aws_s3_train.csv whose timestep is nearest t_event.

    The match must not be earlier than t_event - SURYA_BACKWARD_TOL
    (4-hour backward tolerance). Returns the row dict, or None.
    """
    dt = (surya_times - t_event).sec          # > 0: surya is in the future
    good = (dt >= -SURYA_BACKWARD_TOL.to_value(u.s)) & np.isfinite(dt)
    if not good.any():
        return None
    idx = int(np.argmin(np.where(good, np.abs(dt), np.inf)))
    return surya_rows[idx]

def _plain(q):
    """Quantity -> plain float ndarray, dropping any astropy/numpy mask."""
    v = q.to_value(u.arcsec)
    v = getattr(v, "unmasked", v)   # astropy Masked -> ndarray
    v = np.ma.getdata(v)            # numpy MaskedArray -> ndarray
    return np.atleast_1d(np.asarray(v, dtype=float))


def boundary_arcsec(row):
    """CH boundary as plain (Tx, Ty) arrays in arcsec, for either sunpy version.

    sunpy >= 6 parses hpc_boundcc into a SkyCoord (masked, because the HEK table
    columns are masked); earlier versions return 'POLYGON((x y,x y,...))'.
    """
    b = row["hpc_boundcc"]
    if isinstance(b, SkyCoord):
        tx, ty = _plain(b.Tx), _plain(b.Ty)
    else:
        pairs = [tuple(map(float, p.split())) for p in str(b)[9:-2].split(",")]
        tx = np.array([p[0] for p in pairs], dtype=float)
        ty = np.array([p[1] for p in pairs], dtype=float)

    good = np.isfinite(tx) & np.isfinite(ty)
    if good.sum() < 3:
        raise ValueError("fewer than 3 valid vertices")
    return tx[good], ty[good]


def rasterize(rows, smap):
    """Rasterize all CH polygons of one detection run onto the map grid.

    The boundary arcsec values are attached directly to the map's own coordinate
    frame. Image and detection are within MAX_DT of each other, so no rotation
    and no frame transformation is performed.
    """
    ny, nx = smap.data.shape
    xx, yy = np.meshgrid(np.arange(nx), np.arange(ny))
    pts = np.column_stack([xx.ravel(), yy.ravel()])

    mask = np.zeros((ny, nx), dtype=bool)
    n_used = 0
    for row in rows:
        try:
            tx, ty = boundary_arcsec(row)
            bnd = SkyCoord(tx * u.arcsec, ty * u.arcsec,
                           frame=smap.coordinate_frame)
            px, py = smap.wcs.world_to_pixel(bnd)
        except Exception as exc:
            print(f"    skipped a region: {type(exc).__name__}: {exc}")
            continue

        good = np.isfinite(px) & np.isfinite(py)
        if good.sum() < 3:
            continue
        poly = MplPath(np.column_stack([px[good], py[good]]))
        mask |= poly.contains_points(pts).reshape(ny, nx)
        n_used += 1
    return mask, n_used


def quicklook(smap, mask, n_regions, dt, path):
    fig, ax = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True)

    ax[0].imshow(
        smap.data, origin="lower", cmap="sdoaia193",
        vmin=np.percentile(smap.data, 1), vmax=np.percentile(smap.data, 99.5),
    )
    ax[0].contour(mask, levels=[0.5], colors="lime", linewidths=0.8)
    ax[0].set_title(f"AIA 193  {smap.date.iso[:19]}   (dt = {dt:.1f})")

    ax[1].imshow(mask, origin="lower", cmap="gray", interpolation="nearest")
    ax[1].set_title(
        f"SPoCA mask: {n_regions} regions, {mask.mean() * 100:.1f}% of frame"
    )

    for axis in ax:
        axis.set_xlabel("x [pix]")
    ax[0].set_ylabel("y [pix]")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def try_run(run_time, rows):
    """Attempt to build one pair from a single SPoCA detection run.

    Returns a manifest dict on success, None if no JP2 is close enough or no
    polygon is usable.
    """
    t_event = parse_time(run_time)

    # ask Helioviewer what it actually has before downloading anything
    meta = getClosestImage(date=t_event.to_datetime(), sourceId=SOURCE)
    t_image = parse_time(meta["date"])
    if abs((t_image - t_event).to(u.second)) > MAX_DT:
        dt = abs((t_image - t_event).to(u.minute))
        print(f"  {run_time}: nearest JP2 is {dt:.2f} away")
        return None

    stem = f"aia193_{t_image.strftime('%Y%m%dT%H%M%S')}"
    jp2_path = OUTDIR / "images" / f"{stem}.jp2"
    if not jp2_path.exists():
        save_file(getJP2Image(date=t_event.to_datetime(), sourceId=SOURCE),
                  jp2_path, overwrite=True)

    smap = sunpy.map.Map(jp2_path)

    # the JP2 header is authoritative; re-check against it, not against metadata
    dt_real = abs((smap.date - t_event).to(u.second))
    if dt_real > MAX_DT:
        print(f"  {run_time}: header says dt = {dt_real.to(u.minute):.2f}")
        jp2_path.unlink(missing_ok=True)
        return None

    mask, n_used = rasterize(rows, smap)
    if n_used == 0 or not mask.any():
        print(f"  {run_time}: no usable polygons")
        jp2_path.unlink(missing_ok=True)
        return None

    # Save the mask as a FITS file carrying the AIA WCS metadata,
    # so it can be reloaded as a proper sunpy Map and its coordinates
    # rotated in time (differential rotation) or transformed to other frames.
    # However, the mask's epoch is the SPoCA detection time, not the AIA image time.
    # sunpy resolves GenericMap.date with DATE-OBS, so we need to set DATE-OBS of the SPoCA
    # mask to the SPoCA event time, and not inherit the AIA metadata DATE-OBS.
    mask_path = OUTDIR / "masks" / f"{stem}_spoca.fits"
    header = _clean_fits_header(smap.meta)
    # also record the Helioviewer query metadata (id, scale, name, ...)
    # that produced this JP2, as JP2_-prefixed cards
    _add_jp2_cards(header, meta)
    for key in ("DATE-OBS", "DATE-BEG", "DATE-AVG", "DATE-END"):
        header[key] = (t_event.isot, "Set to SPoCA event time, not image time")
    header["EXTNAME"] = "SPoCA_CH_MASK"
    header["MASKSRC"] = ("SPoCA", "Source of the coronal hole mask")
    header["MASKTYPE"] = ("BINARY", "1 = coronal hole, 0 = background")
    header["EVENTTIME"] = (t_event.isot, "SPoCA detection run time")
    fits.writeto(mask_path, mask.astype(np.uint8), header=header, overwrite=True)

    quicklook(smap, mask, n_used, dt_real, OUTDIR / "figures" / f"{stem}.png")

    return {
        "stem": stem,
        "image": str(jp2_path),
        "mask": str(mask_path),
        "image_time": smap.date.isot,
        "event_time": t_event.isot,
        "dt_seconds": float(dt_real.value),
        "n_regions": n_used,
        "mask_fraction": float(mask.mean()),
    }

def _set_fits_card(header, key, value):
    """Set one header card, silently skipping values a FITS card cannot hold."""
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return
    if isinstance(value, (dict, list, tuple, set, np.ndarray)):
        return
    try:
        header[key] = value
    except ValueError:
        pass  # any other value a FITS card cannot represent

def _add_jp2_cards(header, d):
    """Flatten a dict of JP2/Helioviewer metadata into 'J'-prefixed cards.

    Each key is upper-cased and prefixed with 'JP2_' so it can never collide
    with, or overwrite, a genuine FITS keyword: 'scale' -> 'JP2_SCALE'.
    """
    for key, value in dict(d).items():
        _set_fits_card(header, f"J{str(key).upper()}", value)

def _clean_fits_header(meta):
    """FITS header from a map's metadata, dropping non-finite float values.

    Helioviewer JP2 metadata can contain NaN (e.g. RSUN_LF, X0_LF, Y0_LF),
    which FITS headers do not accept. Nested metadata (e.g. 'keycomments',
    a dict of key/value pairs) is not dropped but flattened: every nested
    key becomes its own 'JP2_'-prefixed card ('scale' -> 'JP2_SCALE').
    """
    if hasattr(meta, "to_fits_header"):
        header = fits.Header(meta.to_fits_header())
    else:
        header = fits.Header()
        for key, value in dict(meta).items():
            if isinstance(value, dict):
                # flatten nested key/value pairs instead of dropping them
                _add_jp2_cards(header, value)
            else:
                _set_fits_card(header, key, value)
    # BLANK only applies to integer data and must itself be an integer;
    # the mask is uint8, so the AIA BLANK (-32768.0) is neither valid nor useful.
    # Same thing for BZERO and BSCALE, they don't apply to the binary mask
    header.remove("BLANK", ignore_missing=True, remove_all=True)
    header.remove("BZERO", ignore_missing=True, remove_all=True)
    header.remove("BSCALE", ignore_missing=True, remove_all=True)
    for key in list(header.keys()):
        value = header[key]
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            del header[key]
    return header


# ----------------------------------------------------------------------------
# main loop: one target date every SEPARATION days
# ----------------------------------------------------------------------------
surya_times, surya_rows = load_surya_index(SURYA_CSV)
client = hek.HEKClient()
targets = T_START + np.arange(N_SETS) * SEPARATION
print(f"{N_SETS} targets from {targets[0].iso[:10]} to {targets[-1].iso[:10]} "
      f"({(targets[-1] - targets[0]).to(u.year):.2f} span)\n")

manifest = []
for i, target in enumerate(targets, 1):
    print(f"target {i}/{N_SETS}: {target.iso[:16]}")

    res = client.search(a.Time(target, target + SEARCH_WINDOW),
                        a.hek.CH, a.hek.FRM.Name == "SPoCA")
    if len(res) == 0:
        print("  no SPoCA records in window")
        continue

    runs = {}
    for row in res:
        runs.setdefault(str(row["event_starttime"]), []).append(row)

    # walk the runs in time order, take the first that yields a complete pair
    entry = None
    for run_time in sorted(runs):
        entry = try_run(run_time, runs[run_time])
        if entry is not None:
            break

    if entry is None:
        print("  no usable pair in window")
        continue

    manifest.append(entry)

    # nearest surya timestep (4-hour backward tolerance), all its columns
    surya_row = nearest_surya_row(parse_time(entry["event_time"]), surya_times, surya_rows)
    if surya_row is not None:
        entry.update({f"surya_{k}": v for k, v in surya_row.items()})
        print(f"  surya match: {surya_row['timestep']} ({surya_row['path']})")
    else:
        print("  no surya timestep within backward tolerance")

    print(f"  kept {entry['stem']}  dt={entry['dt_seconds']:.0f}s  "
          f"{entry['n_regions']} regions  {entry['mask_fraction'] * 100:.1f}% filled")


# ----------------------------------------------------------------------------
# index: new manifest + rows of the previous run's index (different T_START)
# ----------------------------------------------------------------------------
if not manifest:
    raise SystemExit("no pairs built - check the messages above")

times = Time([e["image_time"] for e in manifest])
gaps = (times[1:] - times[:-1]).to(u.day)

previous = []
if PREV_CSV.exists():
    with open(PREV_CSV, newline="") as fh:
        previous = list(csv.DictReader(fh))
    print(f"appending {len(previous)} rows from {PREV_CSV}")
else:
    print(f"no previous index at {PREV_CSV} - writing new rows only")

combined = previous + manifest
combined.sort(key=lambda r: r["image_time"])

# union of the columns of both sources: previous order first, then any
# extra columns introduced by the new manifest (e.g. new surya_* fields)
fieldnames = []
for row in combined:
    for key in row:
        if key not in fieldnames:
            fieldnames.append(key)

with open(CH_CSV, "w", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(combined)

print(f"\n{len(manifest)}/{N_SETS} new pairs written to {OUTDIR.resolve()} "
      f"({len(combined)} rows total in {CH_CSV.name})")
if len(manifest) > 1:
    print(f"separation: min {gaps.min():.2f}, median {np.median(gaps):.2f}, "
          f"max {gaps.max():.2f}")
    assert gaps.min() >= 0.9 * SEPARATION, "separation constraint violated"
