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

The code in `UNet/` runs on TensorFlow with Keras 3 (checked with TensorFlow 2.21 and 2.22). It trains a U-Net, with or without residual blocks, on the STRIDE `CH_Datasets` described in [README_CH_Datasets.md](README_CH_Datasets.md) or on the ACWE masks described [below](#acwe-masks). Run it from the repository root, with the Python of the environment described below:

```bash
python -m UNet.train --target union --confidence 0.9
python -m UNet.predict runs/union_c0.9_512/best.keras --target union --confidence 0.9 --split test
python -m UNet.train --target acwe
python -m UNet.predict runs/acwe_512/best.keras --target acwe --figures 24
```

| Option of `UNet.train` | Default | Meaning |
|---|---|---|
| `--target` | `union` | Kind of target: `union` (STRIDE or SPoCA), `spoca_pruned` (SPoCA features confirmed by STRIDE), `stride` or `spoca` (each one alone), or `acwe` (the ACWE masks, with their own images). |
| `--confidence` | `0.9` | Selection of the maps, `CH_Datasets/confidence_<c>`: `0.9` or `0.8`. Not used with `acwe`. |
| `--hmi` | off | Add the HMI magnetogram as a second input channel. Not available with `acwe`. |
| `--standardize` | off | Standardize each input channel, as the first layer of the model (see below). |
| `--train-samples`, `--validation-samples` | all | Use only that many images, evenly spread in time. |
| `--cache-dir` | none | Keep the reduced images there, for the next runs. Empty it when the files of a dataset or their processing change. |
| `--size` | `512` | Side of the training images in pixels, a divisor of 4096. |
| `--batch-size`, `--epochs`, `--learning-rate` | `8`, `50`, `0.001` | |
| `--bce-weight`, `--dice-weight` | `1`, `1` | Weights of the binary cross-entropy and of the soft Dice loss in the loss. A weight of 0 removes a term. |
| `--monitor` | `val_iou` | Validation quantity that selects `best.keras`: `val_iou`, `val_dice_coef` or `val_loss`. |
| `--filters` | `64 128 256 512 1024` | Filters of each level of the U-Net, the last one being the bridge. |
| `--res-block`, `--no-res-block` | residual blocks | Res-UNet or U-Net. With residual blocks, the two convolutions of each level (encoder, bridge and decoder) form one residual unit with pre-activation, as in ResUNet ([Zhang et al. 2018](https://arxiv.org/abs/1711.10684)): BN, ReLU, convolution, twice, added to a 1x1 convolution of the inputs of the unit followed by a batch normalization (`residual_block` in `UNet/model.py`). |
| `--run-dir` | `runs/<target>_c<confidence>_<size>`, or `runs/acwe_<size>`, with `_hmi` and `_std` before the size for `--hmi` and `--standardize` | Where the results go. |
| `--gpu-memory` | none | GPU memory to reserve, in GB. Needed on the spark server, see below. |

The inputs are the AIA 193 images, divided by their exposure time, cropped to their central 4096 x 4096 pixels (the grid of the HMI magnetograms, which holds the whole disk), averaged over blocks of pixels down to the training size, and scaled linearly from 0 to 2000 DN/s to the range 0 to 1. The targets are reduced in the same way. The training images are flipped at random.

With `--hmi`, the input has a second channel, the HMI line-of-sight magnetogram of the same date in `CH_Datasets` (an image of 512 x 512 x 2 at the default size). It is already on the grid of the cropped AIA image, so it is only averaged down in the same way, then scaled linearly from -200 to 200 G to the range -1 to 1, with 0 outside of the disk. Fewer than 1 % of the disk pixels of any magnetogram exceed 200 G once averaged down to 512 pixels, and half of them are below 3 G. The magnetogram is not shifted to the time of the AIA image: the two are 3.6 minutes apart at the median, and 25 minutes at most but for one pair 63 minutes apart, in which the Sun rotates by 1 and 2.4 pixels of a 512 x 512 image at disk centre. Only the first convolution of the model changes. `UNet.predict` finds from the model whether it needs the magnetogram, and then draws it too.

With `--standardize`, the model starts with a layer that subtracts from each channel its median and divides it by its robust standard deviation, 1.4826 times the median absolute deviation (MAD). Both are constants, those of the disk pixels of the 112 training images of `CH_Datasets` (confidence 0.8) averaged down to 512 pixels: 156.1 and 88.1 DN/s for AIA 193, and 0 (measured: -0.04) and 4.08 G for HMI. The MAD is used because the ordinary standard deviation of a magnetogram is set by its active regions and goes from 8 to 55 G from one image to another, while its MAD stays within 10 %. The values are still clipped as above, so a standardized AIA image goes from -1.8 to 20.9 and a magnetogram from -49 to 49. The constants are saved in the model, which is therefore evaluated like any other.

The loss and the quality metrics are in `UNet/losses.py`. They are those of the Surya coronal hole fine-tuning (`CHThresholdMetrics`, branch `downstream/ch_segment` of surya_workshop), so that the two models can be compared:

- The loss is `bce_weight * BCE + dice_weight * soft Dice loss`. The soft Dice loss is 1 minus the Dice coefficient of the predicted probabilities, `2 * sum(p * t) / (sum(p) + sum(t))`. It is a ratio of areas, so it does not let the model settle on "no coronal hole anywhere", which the cross-entropy alone rewards when coronal holes cover a few percent of the image.
- The quality metrics are the intersection over union (`iou`) and the Dice coefficient (`dice_coef`) of the coronal hole class, for the prediction thresholded at 0.5.
- Every quantity is computed per image, then averaged over the images. A constant of 1e-6 in each ratio gives a score of 1 to an image with no coronal hole in the target nor in the prediction.

`UNet.train` writes the best model by the validation quantity of `--monitor` (`best.keras`), the loss, its two terms before weighting (`bce`, `dice_loss`) and the two metrics of every epoch (`history.csv`, `history.png`), and its options with the number of images (`config.json`).

Both scripts also write `memory.json`, the most memory they used, in GB: `peak_ram_gb` is the resident memory of the process and `peak_gpu_gb` what TensorFlow used on the GPU, which the first does not include (also on the spark, where the two share the same memory). The GPU figure is what was used, not what `--gpu-memory` reserved, but it may depend on that reservation (not measured): with more memory at hand, cuDNN can pick faster convolution algorithms that need more of it. `UNet.compare` puts the four numbers in its tables (`train_peak_ram_gb`, `train_peak_gpu_gb`, `test_peak_ram_gb`, `test_peak_gpu_gb`).

`UNet.predict` evaluates a saved model on one split. It writes one figure per image (or `--figures N` of them), with the outlines of the target and of the prediction, and:

- `metrics.csv`: for each image, the IoU, the Dice coefficient, the F1 score of the outline, and the areas in pixels of the target, of the prediction and of their overlap.
- `scores.json`: the scores of the split (`UNet/scores.py`). The IoU and the Dice coefficient are given twice. The mean over the images gives every image the same weight, whatever the area of its coronal holes, and an image with no coronal hole in the target nor in the prediction scores 1. The pooled score is that of all the pixels of the split taken as one image, so the large coronal holes dominate it. The pooled precision and recall tell whether a model draws too much or too little.
- `predictions.npz`: the predicted probabilities.

The F1 score of the outline (`boundary_f1`) measures what the overlap of areas does not: the fraction of the predicted outline within 3 pixels of the target outline (precision) and the reverse (recall), combined as their harmonic mean. At 512 x 512, 3 pixels are 12 arcsec.

On the GPU of the spark server, with the default options, the first epoch takes about 5 minutes (TensorFlow compiles the model and tunes its convolutions), each of the next ones about 10 s, and the run uses 18 GB of GPU memory.

`UNet/data.py` separates what is specific to a set of targets (the list of its samples and how to read one: `stride_dataset`, `acwe_dataset`) from what is common to all (`make_dataset`), so that other targets can be added with one function of the first kind.

### ACWE masks

`~/data/CHESS/Laura_Boucheron/Orig_Res_ACWE/Scaled` holds one ACWE segmentation per hour of Carrington rotations 2099, 2100, 2101 (July to October 2010) and 2133 (January and February 2013), without the AIA images. `make_acwe_dataset.py` pairs them with images and splits them:

- **Images.** Each mask gets the HelioCloud level 2 AIA 193 image closest in time, the same product as the inputs of the STRIDE sets, so that a model sees the same kind of input whatever its targets. The 2379 images (37 GB) are in `Orig_Res_ACWE/AIA_193_lev2`.
- **Time.** The level 2 series keeps the exposure taken 12 s before the one each mask was made from (12.0 s for 2369 of them, 13.5 s at most). The Sun rotates by 0.03 arcsec at most in that time, so nothing is shifted.
- **Grid.** A mask is on the grid of its AIA level 1.5 image (4096 x 4096 pixels of 0.6 arcsec), the image on 5000 x 5000 pixels of 0.5 arcsec. Both are north up and centred on the disk, so the data loader puts the mask on the grid of the image by a change of scale, taking the nearest pixel (`regrid_mask` in `UNet/data.py`). On 8 masks spread over the period, this gives the same result as a reprojection with the two WCS to within a few hundred outline pixels (IoU of 0.995 to 1).
- **Sets.** Masks an hour apart are nearly the same image, so the sets are whole stretches of time and no test mask is within 5 days of a training mask: 1551 training masks (CR 2099, CR 2100 and the first 60 % of CR 2133), 415 validation masks (first half of CR 2101, next 20 % of CR 2133) and 413 test masks (second half of CR 2101, last 20 % of CR 2133).
- **Index.** `Orig_Res_ACWE/index.csv` has one row per mask: its set, the paths and times of the mask and of its image, and the time between them. The mask found in the folders of two successive rotations is listed once.

### Comparing architectures and sets of targets

`sh UNet/run_comparison.sh` trains the U-Net and the Res-UNet with three seeds, all with standardized inputs (`--standardize`), and evaluates each run on its test set:

- on the union and pruned SPoCA targets (confidence 0.8), from the AIA 193 image alone and with the magnetogram as a second input channel (`--hmi`), everything else unchanged;
- on the ACWE masks, twice: with all their training images, and with 112 training and 23 validation images, as many as in the STRIDE sets, to separate the effect of the targets from that of their number.

`python -m UNet.compare` then writes to `runs/comparison/figures` the test scores of all the runs (`scores.csv`, `summary.csv`), figures comparing the two architectures on each set of targets (`architectures_<targets>.png`), the two STRIDE sets for each architecture (`targets_<architecture>.png`), the ACWE masks with the STRIDE sets (`acwe_vs_stride.png`) and the inputs with and without the magnetogram (`inputs_<targets>.png`), and the test images with the target and the predictions of the models side by side (`segmentations`).

The Res-UNet runs now in `runs/comparison` were trained with the residual blocks of commit `8358ab2`: no batch normalization on the shortcut, and the ReLU after the addition. In these models the shortcut has 3 to 12 times the RMS of the branch of 3x3 convolutions at every addition. The blocks were corrected after these runs (see `--res-block` above). The script skips a run that is already evaluated, so the Res-UNet with the new blocks was trained on the ACWE masks alone, with the same options, seeds and images, into `runs/resunet_fixed` on the spark (`report.md` there). Mean test IoU over the images, for the new Res-UNet, the old one and the U-Net: 0.712, 0.705 and 0.726 with 112 training images (three seeds each, standard deviations 0.005, 0.003 and 0.017), and 0.734, 0.721 and 0.738 with all the images (one seed). The STRIDE sets were not trained again.

The first runs were made on AIA 193 images scaled from 0 to 1 and not standardized: both STRIDE sets with two seeds and the ACWE masks with one. The script keeps them, last, and `scaling_<targets>.png` compares them with the standardized runs.

### Comparing with Surya

The Surya foundation model is fine-tuned on the same targets with the code of the `surya_workshop` repository (branch `downstream/ch_segment`, scripts `train_ch.py`, `predict_ch.py` and `run_chess.sh` in `downstream_apps/test`). Two scripts of this repository connect the two:

- `python make_surya_dataset.py` pairs every target with the SuryaBench stack closest in time (`s3://nasa-surya-bench`, 13 channels of 4096 x 4096 pixels, 0.6 GB each) and writes the masks on the grid of the stacks, with the tables that the Surya data loader reads, to `~/data/CHESS/Surya_targets`. The samples and the sets are those of `UNet/data.py`. `--list-only` writes only the list of the stacks to download.
- `python -m UNet.score predictions.npz --target <target> --confidence <c>` scores the probabilities that `predict_ch.py` gives on the grid of the U-Net, with the targets and the code of `UNet.predict`. On the predictions of a U-Net run it gives back the scores of that run.

The stacks are not on the grid of the AIA level 1.5 images. The solar disk always has the same radius in pixels, so the plate scale follows the distance to the Sun (`0.6 * RSUN_OBS / 976` arcsec per pixel, from 0.580 in July to 0.600 in January), and the image was resized about its corner, so the disk centre moves along the diagonal from pixel 1977 to pixel 2046. `make_surya_dataset.py` fits the scale and the centre of each stack against the HelioCloud level 2 image (correlation above 0.996). A mask sent to the Surya grid and back to the grid of the U-Net keeps an IoU of 0.99 with the target of the U-Net.

A target is used with the stack closest to its AIA image, at most 6 minutes away when no stack is missing, and nothing is shifted in time. A target further than 20 minutes from any stack is left out (one training map of the confidence 0.8 selection, 2011-10-05).

### Filaments taken for coronal holes

`filament_test.py` counts, for each trained model, how many of the 71 filaments named by hand in the
community dataset (`~/data/CHESS/community_dataset`, Reiss et al. 2024, ApJS 271, 6) are segmented as
coronal holes, and how many of its 86 named coronal holes are found. The names have no outline:
`community_labels.csv` holds where each one is written, and a feature counts as segmented when a map
has coronal hole pixels within 120 arcsec of its name. The same rule is applied to the maps of the
community methods and compared with their counts by eye (the docstring of the script has the details).

    python make_community_dataset.py                                  # level 2 inputs of the 29 dates
    python -m UNet.community runs/comparison/*_std_*/best.keras       # predictions of each model
    python filament_test.py runs/community/predictions                # tables and figures in runs/community

The Surya maps of the 29 dates come from `make_surya_community.py`, which writes their inputs in the
layout of `make_surya_dataset.py` (run on the wsl server), and from `predict_ch.py` of `surya_workshop`.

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

#### On the wsl server (Ubuntu under WSL2, x86_64, two Quadro RTX 8000)

`uv sync` gives a GPU environment there: on Linux x86_64 the project depends on `tensorflow[and-cuda]`, which brings the CUDA libraries from PyPI. Three things differ from the other machines:

- Set `TF_GPU_ALLOCATOR=cuda_malloc_async` for every TensorFlow program. With the default allocator, large GPU allocations fail with an out-of-memory error although the memory is free, with or without `--gpu-memory`. The GPU peak of `memory.json` is then wrong (it can exceed the memory of the card).
- Choose a GPU with `CUDA_VISIBLE_DEVICES=0` or `1`; otherwise TensorFlow takes both.
- `nvidia-smi` is at `/usr/lib/wsl/lib/nvidia-smi`. `glymurrc` points to the system OpenJPEG and is marked `skip-worktree`, as on the spark.

For example: `TF_GPU_ALLOCATOR=cuda_malloc_async CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m UNet.train --target union --confidence 0.8 --standardize --cache-dir runs/cache`, about 17 s per epoch.

## Authors: 
- Dr. Raphael Attie @ NASA/GSFC & George Mason University
- Dr. Michael Kirk @ NASA/GSFC


