"""Training data of the coronal hole segmentation models, as tf.data datasets.

A dataset is described by a list of samples and a function that reads one
sample at full resolution: its input channels and a boolean coronal hole mask,
all on the same 4096 x 4096 grid. The first channel is an AIA 193 image in
DN/s. The second one, optional, is the HMI line-of-sight magnetogram in gauss.
``stride_dataset`` gives both for the STRIDE ``CH_Datasets`` and
``acwe_dataset`` for the ACWE masks; another source of targets only needs its
own function of that kind. ``make_dataset`` then does what is common to all of
them: reduction to the training size, scaling, caching, shuffling,
augmentation and batching.

All the inputs are HelioCloud "level 2" images (README_CH_Datasets.md),
whatever the targets.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from astropy.io import fits

from make_acwe_dataset import DEFAULT_ACWE_DIR
from make_stride_datasets import add_dataset_arguments, selection_dir

# Central 4096 x 4096 pixels of the 5000 x 5000 AIA level 2 images of CH_Datasets. It is the
# grid of the HMI magnetograms, it holds the whole solar disk, and 4096 halves down to any
# training size.
HMI_CROP = (slice(452, 4548), slice(452, 4548))

# AIA 193 intensities are scaled linearly from [0, AIA_193_MAX] DN/s to [0, 1] and clipped: the
# same scaling for all images, without the logarithm used for display (CHESS_NMSU_report.pdf).
# Fewer than 1 % of the disk pixels of any image of CH_Datasets, in active regions, are brighter.
AIA_193_MAX = 2000.0

# HMI magnetograms are scaled linearly from [-HMI_MAX, HMI_MAX] gauss to [-1, 1] and clipped.
# By the same rule as for AIA: once averaged down to 512 pixels, fewer than 1 % of the disk
# pixels of any magnetogram of CH_Datasets (confidence 0.8), in active regions, are stronger.
# Half of the disk pixels are then below 3 G, which is 0.015, like the scaled AIA intensity
# of a coronal hole.
HMI_MAX = 200.0

# Scale and lowest scaled value of each input channel, in the order of the channels.
CHANNELS = ((AIA_193_MAX, 0), (HMI_MAX, -1))

# Median and robust standard deviation (1.4826 times the median absolute deviation, which is
# the standard deviation of a normal distribution) of each channel, scaled as above. They are
# those of one set, all the disk pixels of the 112 training images of CH_Datasets (confidence
# 0.8) averaged down to 512 pixels and pooled together (input_statistics.py computes them): 156.1 and 88.1 DN/s for AIA 193, -0.04 and 4.08 G for HMI. The median of
# HMI is below the 0.1 G precision of the files and is taken as 0. From one image to another
# the deviation of HMI changes by 10 %, and its ordinary standard deviation, set by the active
# regions, from 8 to 55 G. A model standardizes its inputs with these (UNet.train --standardize).
STANDARD = ((156.1 / AIA_193_MAX, 88.1 / AIA_193_MAX), (0.0, 4.08 / HMI_MAX))

# Kinds of targets of CH_Datasets: column of index.csv naming the file, and the rule that turns
# its values into a coronal hole mask (see README_CH_Datasets.md).
STRIDE_TARGETS = {
    "union": ("union_path", lambda data: data > 0),  # STRIDE or SPoCA
    "spoca_pruned": ("spoca_pruned_path", lambda data: data == 1),  # SPoCA confirmed by STRIDE
    "stride": ("union_path", lambda data: (data & 1) > 0),  # STRIDE alone
    "spoca": ("union_path", lambda data: (data & 2) > 0),  # SPoCA alone
}
TARGETS = (*STRIDE_TARGETS, "acwe")


def add_target_arguments(parser):
    """Options naming a set of targets, shared by the training and prediction scripts."""
    add_dataset_arguments(parser)
    parser.add_argument("--acwe-dir", type=Path, default=DEFAULT_ACWE_DIR, help="directory of the ACWE masks")
    parser.add_argument(
        "--target",
        default="union",
        choices=TARGETS,
        help="kind of target: one of the STRIDE CH_Datasets (with --confidence), or the ACWE masks",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        help="keep the reduced images there, for the next runs. Default: reduce them again at every run. "
        "Empty it when the files of a dataset or their processing change.",
    )


def target_name(args):
    """Name of the set of targets of args, for directory and file names."""
    return "acwe" if args.target == "acwe" else f"{args.target}_c{args.confidence:g}"


def read_aia(path):
    """Central 4096 x 4096 pixels of a level 2 AIA image, in DN/s, and its header."""
    with fits.open(path) as hdul:
        header = hdul[1].header
        return hdul[1].data[HMI_CROP] / header["EXPTIME"], header


def read_hmi(path):
    """Level 2 HMI magnetogram in gauss, with 0 outside of the solar disk (NaN in the file)."""
    return np.nan_to_num(fits.getdata(path, 1))


def stride_dataset(dataset_dir, split, target, hmi=False):
    """Samples of one split of a CH_Datasets selection, and the function that reads one.

    These targets are on the pixel grid and at the time of the AIA input, so no reprojection
    is needed. The AIA level 2 images are in DN and are divided by their exposure time.

    The magnetogram is on the grid of the cropped AIA image. It is not shifted to the time of
    the AIA image: 3.6 minutes away at the median, and 25 minutes at most but for one of 63
    minutes, in which the Sun rotates by 4 and 10 arcsec at disk centre, that is 1 and 2.4
    pixels of a 512 x 512 image.

    :param dataset_dir: directory of the selection, ``CH_Datasets/confidence_<c>``
    :param split: "train", "validation" or "test"
    :param target: one of STRIDE_TARGETS
    :param hmi: read the HMI magnetogram as a second input channel
    :return: list of (name, AIA path, target path, HMI path), and
             read(sample) -> ([image in DN/s, magnetogram in gauss if hmi], boolean mask)
    """
    column, is_coronal_hole = STRIDE_TARGETS[target]
    index = pd.read_csv(dataset_dir / "index.csv")
    index = index[index.split == split]
    names = index.filename.str.removesuffix("_ensemble_map.fits")
    paths = (index.aia_path, index[column], index.hmi_path)
    samples = [(name, *(dataset_dir / path for path in row)) for name, *row in zip(names, *paths)]

    def read(sample):
        _, aia_path, target_path, hmi_path = sample
        channels = [read_aia(aia_path)[0]]
        if hmi:
            channels.append(read_hmi(hmi_path))
        return channels, is_coronal_hole(fits.getdata(target_path, 1)[HMI_CROP])

    return samples, read


def regrid_mask(mask, header, to_header, to_shape):
    """Resample a mask onto the pixel grid of another image taken at the same time.

    Both images are north up, in the tangent projection around disk centre and seen from the
    same place, so the pixel coordinates of one are those of the other scaled and shifted
    along each axis. Each pixel of the new grid takes the value of the nearest pixel of the
    mask, and False outside of it.

    :param mask: boolean image
    :param header: its FITS header, with CRPIX and CDELT
    :param to_header, to_shape: header and shape of the image whose grid is wanted
    """
    nearest, inside = [], []
    for axis, size, to_size in zip((2, 1), mask.shape, to_shape):
        offset = (np.arange(to_size) + 1 - to_header[f"CRPIX{axis}"]) * to_header[f"CDELT{axis}"]
        pixel = np.rint(offset / header[f"CDELT{axis}"] + header[f"CRPIX{axis}"] - 1).astype(int)
        inside.append((pixel >= 0) & (pixel < size))
        nearest.append(pixel.clip(0, size - 1))
    return mask[np.ix_(*nearest)] & np.outer(*inside)


def acwe_dataset(acwe_dir, split):
    """Samples of one split of the ACWE masks, and the function that reads one.

    A mask is on the grid of the AIA level 1.5 image it was made from (4096 x 4096 pixels of
    0.6 arcsec), whose header it comes with. Its input is the level 2 image closest in time
    (5000 x 5000 pixels of 0.5 arcsec, make_acwe_dataset.py), and the mask is put on that grid.
    That image is the exposure taken 12 s earlier, in which the Sun rotates by 0.03 arcsec at
    most: nothing is shifted in time.

    :param acwe_dir: directory holding index.csv, written by make_acwe_dataset.py
    :param split: "train", "validation" or "test"
    :return: list of (name, AIA path, mask path), and read(sample) -> ([image in DN/s], boolean mask)
    """
    index = pd.read_csv(acwe_dir / "index.csv", parse_dates=["mask_t_obs"])
    index = index[index.split == split]
    names = index.mask_t_obs.dt.strftime("%Y_%m_%d__%H_%M")
    samples = [(name, acwe_dir / aia, acwe_dir / mask) for name, aia, mask in zip(names, index.aia_path, index.mask_path)]

    def read(sample):
        _, aia_path, mask_path = sample
        image, header = read_aia(aia_path)
        with np.load(mask_path, allow_pickle=True) as npz:  # the header is a pickled dictionary
            mask_header, mask = npz["arr_0"].item(), npz["arr_2"]
        full_shape = (header["NAXIS2"], header["NAXIS1"])
        return [image], regrid_mask(mask, mask_header, header, full_shape)[HMI_CROP]

    return samples, read


def bin_down(array, size):
    """Average a square array over square blocks of pixels, down to size x size."""
    factor, remainder = divmod(array.shape[0], size)
    if remainder:
        raise ValueError(f"the training size {size} does not divide the image size {array.shape[0]}")
    return array.reshape(size, factor, size, factor).mean(axis=(1, 3))


def random_flip(image, mask):
    """Flip an image and its mask together, at random, left-right and up-down."""
    pair = tf.concat([image, mask], axis=-1)
    pair = tf.image.random_flip_up_down(tf.image.random_flip_left_right(pair))
    return pair[..., :-1], pair[..., -1:]


def make_dataset(samples, read, size, batch_size, training=False, cache_file=None, channels=1):
    """Batches of (image, mask), float32 of shapes (size, size, channels) and (size, size, 1).

    The mask and the AIA channel are in [0, 1], the magnetogram channel in [-1, 1] (CHANNELS).

    Each sample is read and reduced once, then kept in memory or, with cache_file, in files
    that later runs read back. A training dataset is reshuffled and randomly flipped at every
    epoch; the others keep the order of the samples.

    :param samples: list of samples, as accepted by read
    :param read: function reading one sample: read(sample) -> (list of input channels, boolean mask)
    :param size: side of the square training images, a divisor of the size of the images read
    :param batch_size: number of samples per batch
    :param training: shuffle and augment
    :param cache_file: path prefix of the files keeping the reduced samples. They are not
                       updated when the samples or their processing change: give another path.
    :param channels: number of input channels that read gives
    """

    def load(i):
        inputs, mask = read(samples[i])
        inputs = [np.clip(bin_down(channel, size) / scale, low, 1) for channel, (scale, low) in zip(inputs, CHANNELS)]
        mask = bin_down(mask, size) >= 0.5
        return np.stack(inputs, axis=-1).astype(np.float32), mask[..., None].astype(np.float32)

    def tf_load(i):
        image, mask = tf.numpy_function(load, [i], [tf.float32, tf.float32])
        image.set_shape([size, size, channels])
        mask.set_shape([size, size, 1])
        return image, mask

    # cache() replays its input in the same order: shuffle and augment after it.
    dataset = tf.data.Dataset.range(len(samples)).map(tf_load, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.cache(str(cache_file)) if cache_file else dataset.cache()
    if training:
        dataset = dataset.shuffle(len(samples)).map(random_flip, num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def split_dataset(args, split, size, batch_size, training=False, n_samples=None, hmi=False):
    """One split of the set of targets named by args (add_target_arguments), ready for Keras.

    :param n_samples: use only that many samples, evenly spread in time. Default: all.
    :param hmi: add the HMI magnetogram as a second input channel. The ACWE masks have none.
    :return: list of samples, each a tuple starting with its name, and the dataset of make_dataset
    """
    if args.target == "acwe":
        if hmi:
            raise ValueError("no HMI magnetograms were paired with the ACWE masks")
        samples, read = acwe_dataset(args.acwe_dir.expanduser(), split)
    else:
        samples, read = stride_dataset(selection_dir(args), split, args.target, hmi)
    if n_samples:
        samples = [samples[i] for i in np.linspace(0, len(samples) - 1, n_samples).round().astype(int)]
    cache_file = None
    if args.cache_dir:
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        inputs = "_hmi" if hmi else ""  # the files of the AIA images alone keep their names
        cache_file = args.cache_dir / f"{target_name(args)}{inputs}_{split}_{size}px_{len(samples)}"
    return samples, make_dataset(samples, read, size, batch_size, training, cache_file, channels=1 + hmi)
