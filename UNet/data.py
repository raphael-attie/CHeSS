"""Training data of the coronal hole segmentation models, as tf.data datasets.

A dataset is described by a list of samples and a function that reads one
sample at full resolution: an AIA 193 image in DN/s and a boolean coronal hole
mask on the same 4096 x 4096 grid. ``stride_dataset`` gives both for the
STRIDE ``CH_Datasets``; another source of targets only needs its own function
of that kind. ``make_dataset`` then does what is common to all of them:
reduction to the training size, intensity scaling, caching, shuffling,
augmentation and batching.
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from astropy.io import fits

# Central 4096 x 4096 pixels of the 5000 x 5000 AIA level 2 images of CH_Datasets. It is the
# grid of the HMI magnetograms, it holds the whole solar disk, and 4096 halves down to any
# training size.
HMI_CROP = (slice(452, 4548), slice(452, 4548))

# AIA 193 intensities are scaled linearly from [0, AIA_193_MAX] DN/s to [0, 1] and clipped: the
# same scaling for all images, without the logarithm used for display (CHESS_NMSU_report.pdf).
# Fewer than 1 % of the disk pixels of any image of CH_Datasets, in active regions, are brighter.
AIA_193_MAX = 2000.0

# Kinds of targets of CH_Datasets: column of index.csv naming the file, and the rule that turns
# its values into a coronal hole mask (see README_CH_Datasets.md).
STRIDE_TARGETS = {
    "union": ("union_path", lambda data: data > 0),  # STRIDE or SPoCA
    "spoca_pruned": ("spoca_pruned_path", lambda data: data == 1),  # SPoCA confirmed by STRIDE
    "stride": ("union_path", lambda data: (data & 1) > 0),  # STRIDE alone
    "spoca": ("union_path", lambda data: (data & 2) > 0),  # SPoCA alone
}


def stride_dataset(dataset_dir, split, target):
    """Samples of one split of a CH_Datasets selection, and the function that reads one.

    These targets are on the pixel grid and at the time of the AIA input, so no reprojection
    is needed. The AIA level 2 images are in DN and are divided by their exposure time.

    :param dataset_dir: directory of the selection, ``CH_Datasets/confidence_<c>``
    :param split: "train", "validation" or "test"
    :param target: one of STRIDE_TARGETS
    :return: list of (AIA path, target path), and read(sample) -> (image in DN/s, boolean mask)
    """
    column, is_coronal_hole = STRIDE_TARGETS[target]
    index = pd.read_csv(dataset_dir / "index.csv")
    index = index[index.split == split]
    samples = [(dataset_dir / aia, dataset_dir / mask) for aia, mask in zip(index.aia_path, index[column])]

    def read(sample):
        aia_path, target_path = sample
        with fits.open(aia_path) as hdul:
            image = hdul[1].data[HMI_CROP] / hdul[1].header["EXPTIME"]
        return image, is_coronal_hole(fits.getdata(target_path, 1)[HMI_CROP])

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


def make_dataset(samples, read, size, batch_size, training=False):
    """Batches of (image, mask), both float32 of shape (size, size, 1), with values in [0, 1].

    Each sample is read and reduced once, then kept in memory. A training dataset is
    reshuffled and randomly flipped at every epoch; the others keep the order of the samples.

    :param samples: list of samples, as accepted by read
    :param read: function reading one sample: read(sample) -> (image in DN/s, boolean mask)
    :param size: side of the square training images, a divisor of the size of the images read
    :param batch_size: number of samples per batch
    :param training: shuffle and augment
    """

    def load(i):
        image, mask = read(samples[i])
        image = np.clip(bin_down(image, size) / AIA_193_MAX, 0, 1)
        mask = bin_down(mask, size) >= 0.5
        return image[..., None].astype(np.float32), mask[..., None].astype(np.float32)

    def tf_load(i):
        image, mask = tf.numpy_function(load, [i], [tf.float32, tf.float32])
        image.set_shape([size, size, 1])
        mask.set_shape([size, size, 1])
        return image, mask

    # cache() replays its input in the same order: shuffle and augment after it.
    dataset = tf.data.Dataset.range(len(samples)).map(tf_load, num_parallel_calls=tf.data.AUTOTUNE).cache()
    if training:
        dataset = dataset.shuffle(len(samples)).map(random_flip, num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
