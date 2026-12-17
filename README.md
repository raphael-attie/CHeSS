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

### Project updates

This project is being updated to use PyTorch, and until the Main branch is updated, it uses a deprecated version of Tensorflow the python wrapper of the Helioviewer API, hvpy at https://hvpy.readthedocs.io/en/latest/
Additionally, download helper function will be added to download SPOCA masks using SunPy (https://sunpy.org/) for testing purposes. 
Currently, the SPOCA masks are downloaded via Sunpy according the example at https://docs.sunpy.org/en/stable/generated/gallery/plotting/overplot_hek_polygon.html


### Python environment

On most machines, including the Mac used for development, the environment is managed by [uv](https://docs.astral.sh/uv/) on Python 3.14: run `uv sync` and use `.venv/`. TensorFlow from PyPI is CPU-only there.

#### On the spark server (Linux aarch64, NVIDIA GB10)

Use only the conda environment `.venv-gpu/` at the repo root, for example `.venv-gpu/bin/python script.py`, and select it as the notebook kernel. It holds TensorFlow 2.21 built for CUDA 13.0 on Python 3.13 and all the project packages. PyPI has no GPU build of TensorFlow for Linux aarch64, so the uv environment cannot use the GPU on that machine. Do not create `.venv/` there.

To recreate it:

```bash
micromamba create -p .venv-gpu -c main --override-channels python=3.13 "tensorflow-gpu=2.21.0=cuda130*" pip
.venv-gpu/bin/python -m pip install "sunpy[all]" scikit-image scikit-learn astropy matplotlib pandas opencv-python fitsio hvpy requests beautifulsoup4 ipykernel "drms>=0.9.1"
```

The memory of the spark is shared between CPU and GPU, so stop other large jobs (an LLM server, for example) before training.

## Authors: 
- Dr. Raphael Attie @ NASA/GSFC & George Mason University
- Dr. Michael Kirk @ NASA/GSFC


