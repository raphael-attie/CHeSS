import numpy as np
from pathlib import Path

# Define the base directory
base_path = Path.home() / "data" / "CHESS" / "community_dataset" / "binary_maps"

# Find all matching files.
# Using glob("*/...") looks exactly one directory level deep.
# (If they are nested deeper, use rglob("SPOCA_HEK*.txt") instead).
file_paths = base_path.glob("*/SPOCA_HEK*.txt")

# Sort the files chronologically based on the date in the parent folder's name
chronological_files = sorted(file_paths, key=lambda p: p.parent.name)

# Display the results
for file_path in chronological_files:
    print(file_path)

    # # loadtxt auto-splits on whitespace by default; use delimiter="," for CSV-style files
    # # dtype=np.uint8 keeps memory use low (1 byte per cell instead of the default 8)
    # binary_map = np.loadtxt("binary_map.txt", dtype=np.uint8)  # add delimiter="," if comma-separated
    #
    # print(binary_map.shape)  # should print (4096, 4096)