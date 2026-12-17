# CHeSS: Coronal Hole Semantic Segmentation

## Deep Learning applied to semantic segmentation of solar coronal hole

![Coronal hole and Active Regions viewed by the HEK](images/2018_04_07_00_36_12_AIA_193.png)

### Project description

This project is an attempt at applying U-Net-based architectures for the detection and segmentation of coronal holes (CHs). 
The training set is created from the Heliophysics Knowledge Based (HEK) using the results of the [SPOCA algorithm](https://www.aanda.org/articles/aa/abs/2014/01/aa21243-13/aa21243-13.html).
Human intervention intervienes on top of the SPOCA results to refine the boundaries according to the accepted phenomenology that defines CHs. 
Therefore, our Deep Learning architecture is not learning directly from the SPOCA results, but from an augmented training set that is closer to the ground truth. 
This minimizes the risk of learning biases inherent to the SPOCA algorithm.

The graph below illustrates one of our UNet architectures: 

![UNet Graph](images/U-Net_graph_same.png)

### Training a model

The code in `UNet/` runs on TensorFlow with Keras 3 (checked with TensorFlow 2.21 and 2.22). It trains a U-Net, with or without residual blocks, on the STRIDE `CH_Datasets` described in [README_CH_Datasets.md](README_CH_Datasets.md). Run it from the repository root, with the Python of the environment described below:

```bash
python -m UNet.train --target union --confidence 0.9
python -m UNet.predict runs/union_c0.9_512/best.keras --target union --confidence 0.9 --split test
```

| Option of `UNet.train` | Default | Meaning |
|---|---|---|
| `--target` | `union` | Kind of target: `union` (STRIDE or SPoCA), `spoca_pruned` (SPoCA features confirmed by STRIDE), `stride` or `spoca` (each one alone). |
| `--confidence` | `0.9` | Selection of the maps, `CH_Datasets/confidence_<c>`: `0.9` or `0.8`. |
| `--size` | `512` | Side of the training images in pixels, a divisor of 4096. |
| `--batch-size`, `--epochs`, `--learning-rate` | `8`, `50`, `0.001` | |
| `--bce-weight`, `--dice-weight` | `1`, `1` | Weights of the binary cross-entropy and of the soft Dice loss in the loss. A weight of 0 removes a term. |
| `--monitor` | `val_iou` | Validation quantity that selects `best.keras`: `val_iou`, `val_dice_coef` or `val_loss`. |
| `--filters` | `64 128 256 512 1024` | Filters of each level of the U-Net, the last one being the bridge. |
| `--res-block`, `--no-res-block` | residual blocks | |
| `--run-dir` | `runs/<target>_c<confidence>_<size>` | Where the results go. |
| `--gpu-memory` | none | GPU memory to reserve, in GB. Needed on the spark server, see below. |

The inputs are the AIA 193 images, divided by their exposure time, cropped to their central 4096 x 4096 pixels (the grid of the HMI magnetograms, which holds the whole disk), averaged over blocks of pixels down to the training size, and scaled linearly from 0 to 2000 DN/s to the range 0 to 1. The targets are reduced in the same way. The training images are flipped at random.

The loss and the quality metrics are in `UNet/losses.py`. They are those of the Surya coronal hole fine-tuning (`CHThresholdMetrics`, branch `downstream/ch_segment` of surya_workshop), so that the two models can be compared:

- The loss is `bce_weight * BCE + dice_weight * soft Dice loss`. The soft Dice loss is 1 minus the Dice coefficient of the predicted probabilities, `2 * sum(p * t) / (sum(p) + sum(t))`. It is a ratio of areas, so it does not let the model settle on "no coronal hole anywhere", which the cross-entropy alone rewards when coronal holes cover a few percent of the image.
- The quality metrics are the intersection over union (`iou`) and the Dice coefficient (`dice_coef`) of the coronal hole class, for the prediction thresholded at 0.5.
- Every quantity is computed per image, then averaged over the images. A constant of 1e-6 in each ratio gives a score of 1 to an image with no coronal hole in the target nor in the prediction.

`UNet.train` writes the best model by the validation quantity of `--monitor` (`best.keras`), the loss, its two terms before weighting (`bce`, `dice_loss`) and the two metrics of every epoch (`history.csv`, `history.png`), and its options (`config.json`). `UNet.predict` evaluates a saved model on one split: it writes one figure per image, with the outlines of the target and of the prediction, and `metrics.csv` with the IoU and the Dice coefficient of each image.

On the GPU of the spark server, with the default options, the first epoch takes about 5 minutes (TensorFlow compiles the model and tunes its convolutions), each of the next ones about 10 s, and the run uses 18 GB of GPU memory.

`UNet/data.py` separates what is specific to a set of targets (the list of its samples and how to read one, `stride_dataset`) from what is common to all (`make_dataset`), so that other targets can be added with one function of the first kind.

### Other tools

Images from Helioviewer are downloaded with hvpy (https://hvpy.readthedocs.io/en/latest/), the Python wrapper of the Helioviewer API.
The SPoCA masks are downloaded with SunPy (https://sunpy.org/), following the example at https://docs.sunpy.org/en/stable/generated/gallery/plotting/overplot_hek_polygon.html


### Python environment

On most machines, including the Mac used for development, the environment is managed by [uv](https://docs.astral.sh/uv/) on Python 3.14: run `uv sync` and use `.venv/`. TensorFlow from PyPI is CPU-only there.

#### On the spark server (Linux aarch64, NVIDIA GB10)

Use only the conda environment `.venv-gpu/` at the repo root, for example `.venv-gpu/bin/python script.py`, and select it as the notebook kernel. It holds TensorFlow 2.21 built for CUDA 13.0 on Python 3.13 and all the project packages. PyPI has no GPU build of TensorFlow for Linux aarch64, so the uv environment cannot use the GPU on that machine. Do not create `.venv/` there.

To recreate it:

```bash
micromamba create -p .venv-gpu -c main --override-channels python=3.13 "tensorflow-gpu=2.21.0=cuda130*" pip
.venv-gpu/bin/python -m pip install "sunpy[all]" scikit-image scikit-learn astropy matplotlib pandas opencv-python fitsio hvpy requests beautifulsoup4 ipykernel "drms>=0.9.1"
```

The memory of the spark is shared between CPU and GPU, so stop other large jobs (an LLM server, for example) before training. TensorFlow takes as GPU memory only what `free -g` shows as `free`, not what it shows as `available`: the memory holding files cached by the system is left out, and it can be most of the memory. A training run then fails with an out-of-memory error. Give `UNet.train` and `UNet.predict` the option `--gpu-memory`, for example `--gpu-memory 32`: that amount is reserved at the start, and the system drops cached files to provide it.

## Authors: 
- Dr. Raphael Attie @ NASA/GSFC & George Mason University
- Dr. Michael Kirk @ NASA/GSFC


