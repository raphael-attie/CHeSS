import os
import cv2
import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord
from datetime import datetime, timedelta

# hvpy imports
from hvpy import getJP2Image, save_file
from hvpy.datasource import DataSource

# sunpy imports
import sunpy.map
import sunpy.visualization.colormaps  # Registers the SDO colormaps
from sunpy.net import Fido, attrs as a

# matplotlib imports
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

target_date = datetime(2018, 4, 7, 0, 36, 5)
jp2_filename = "AIA_193_20180407.jp2"

# ==========================================
# 1. DOWNLOAD THE AIA 193 JPEG2000 IMAGE
# ==========================================
if not os.path.exists(jp2_filename):
    print(f"Downloading {jp2_filename}...")
    jp2_data = getJP2Image(date=target_date, sourceId=DataSource.AIA_193.value)
    save_file(jp2_data, jp2_filename)
else:
    print(f"File {jp2_filename} already exists. Skipping download.")

# ==========================================
# 2. FETCH SPOCA CORONAL HOLE POLYGONS
# ==========================================
res = Fido.search(
    a.Time(target_date - timedelta(hours=1), target_date + timedelta(hours=1)),
    a.hek.CH,
    a.hek.FRM.Name == 'SPoCA'
)
hek_results = res['hek']

# ==========================================
# 3. RASTERIZE POLYGONS INTO A BINARY MASK
# ==========================================
aia_map = sunpy.map.Map(jp2_filename)
mask = np.zeros(aia_map.data.shape, dtype=np.uint8)

# The HEK results are now already SkyCoord objects
for polygon_coord in hek_results['hpc_boundcc']:
    # Strip the MaskedNDArray wrapper by extracting plain numpy arrays
    clean_coord = SkyCoord(
        np.asarray(polygon_coord.Tx.value) * polygon_coord.Tx.unit,
        np.asarray(polygon_coord.Ty.value) * polygon_coord.Ty.unit,
        frame=polygon_coord.frame
    )

    # Convert the clean polygon coordinate array to image pixels
    pixel_pts = aia_map.world_to_pixel(clean_coord)

    # Extract the X and Y pixel values and stack them into a 2D array for OpenCV
    pixel_coords = np.column_stack((pixel_pts.x.value, pixel_pts.y.value)).astype(np.int32)

    # Draw and fill the polygon on the mask
    cv2.fillPoly(mask, [pixel_coords], 1)

# ==========================================
# 4. PLOT THE IMAGE AND THE MASK
# ==========================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

# Left plot: AIA 193 Image using SunPy's registered colormap and Log scaling
ax1.imshow(
    aia_map.data,
    cmap='sdoaia193',
    origin='lower',
    norm=LogNorm(vmin=10, vmax=10000)
)
ax1.set_title(f"SDO/AIA 193 ({target_date.strftime('%Y-%m-%d %H:%M')})")
ax1.axis('off')

# Right plot: Binary Mask
ax2.imshow(
    mask,
    cmap='gray',
    origin='lower'
)
ax2.set_title("SPoCA Coronal Hole Mask")
ax2.axis('off')

plt.tight_layout()
plt.savefig('spoca_193.png')