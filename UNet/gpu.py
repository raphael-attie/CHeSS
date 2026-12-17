"""GPU memory set-up shared by the training and prediction scripts."""

import tensorflow as tf


def add_gpu_argument(parser):
    parser.add_argument(
        "--gpu-memory",
        type=float,
        metavar="GB",
        help="GPU memory to reserve. Default: grow as needed, within what is free at the start. "
        "Give it on the spark, where the files cached by the system do not count as free.",
    )


def configure_gpu(memory_gb=None):
    """Reserve memory_gb of GPU memory or, without it, let TensorFlow take memory as it needs it.

    TensorFlow never takes more than the GPU reports as free when it starts. On the spark,
    whose memory is shared between CPU and GPU, that leaves out the memory holding cached
    files, which can be nearly all of it: training then runs out of memory although the
    memory is available. An explicit limit is granted, the system dropping cached files.
    """
    for gpu in tf.config.list_physical_devices("GPU"):
        if memory_gb:
            limit = tf.config.LogicalDeviceConfiguration(memory_limit=int(memory_gb * 1024))
            tf.config.set_logical_device_configuration(gpu, [limit])
        else:
            tf.config.experimental.set_memory_growth(gpu, True)
