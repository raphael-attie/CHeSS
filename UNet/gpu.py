"""GPU memory set-up and record of the memory used, shared by the training and prediction scripts."""

import json
import resource
import sys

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


def save_peak_memory(path):
    """Write to path, and return, the most memory this program has used so far, in GB.

    peak_ram_gb is the memory of the process itself (its resident set). peak_gpu_gb is what
    TensorFlow used on the GPU, not what it reserved (--gpu-memory); it is null without a GPU.
    The first does not include the second, also on the spark where both are in the same memory.
    """
    ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    gpu = tf.config.experimental.get_memory_info("GPU:0")["peak"] if tf.config.list_physical_devices("GPU") else None
    memory = {"peak_ram_gb": round(ram / 2**30, 2), "peak_gpu_gb": gpu and round(gpu / 2**30, 2)}
    path.write_text(json.dumps(memory, indent=2))
    return memory
