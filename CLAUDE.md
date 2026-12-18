# CHeSS: notes for Claude and other agents

## Python environment

- The project uses a uv-managed virtual environment at `.venv/` (git-ignored), on Python 3.14.
- Dependencies are declared in `pyproject.toml` and pinned in `uv.lock`. Recreate or update the env with `uv sync`.
- Run code with the project env: `uv run python script.py`, or `.venv/bin/python`. For notebooks, pick the `.venv` kernel.
- Python 3.15 is not used yet because TensorFlow has no cp315 wheels. When it does, bump `requires-python` and `.python-version`, then `uv sync`.

## Installing missing packages

You may install any package the code needs into this env without asking. Use `uv add <package>`: it records the dependency in `pyproject.toml`, updates `uv.lock` and installs it in `.venv`. Do not use bare `pip install`, which would leave the project files out of date. Use `uv add --dev <package>` for tools only needed during development.

## Mandatory reading before training a model

Before any task that trains, fine-tunes or evaluates a model on the CH_Datasets, read `README_CH_Datasets.md` (the same file as `~/data/CHESS/Jaime_Landeros/STRIDE-Data/CH_Datasets/README.md`), at least the sections "Union targets", "Pruned SPoCA targets" and "Lining up a target with its inputs". The points that are most often gotten wrong:

- `target_union` and `target_spoca_pruned` are on the pixel grid and at the time of the AIA 193 input of the same date (5000 x 5000, 0.5 arcsec per pixel). Overlay them on the AIA image pixel for pixel, with no reprojection.
- Labels: in a union map the target is `data > 0`. In a pruned SPoCA map 1 is a kept feature and 2 a removed one, so the target is `data == 1`, not `data > 0`.
- HMI inputs are 4096 x 4096 and line up with the AIA grid and these targets after the central crop `[452:4548, 452:4548]` of the 5000 x 5000 arrays.
- The original STRIDE maps (`target/`) are on the SOLIS grid at another time and do need the reprojection described in the README.

`UNet/data.py` applies these rules. Train with `python -m UNet.train` and evaluate with `python -m UNet.predict`, from the repo root (options in `README.md`).

## On the spark server

This section applies only when the repo is on the spark server (Linux aarch64, NVIDIA GB10, home `/home/rattie`). It replaces the two sections above there.

- Use only the conda environment `.venv-gpu/` at the repo root (git-ignored, Python 3.13): `.venv-gpu/bin/python script.py`. For notebooks, pick the `.venv-gpu` kernel. It has TensorFlow 2.21 built for CUDA 13.0, which uses the GPU.
- Do not run `uv sync` or `uv run` there, and do not create `.venv/`. PyPI has no GPU TensorFlow for Linux aarch64, so a uv environment would be CPU-only.
- To install a missing package: `.venv-gpu/bin/python -m pip install <package>`, then record it with `uv add --no-sync <package>` so `pyproject.toml` and `uv.lock` stay up to date without building `.venv/`. Never let pip replace `tensorflow` or `numpy`. The env was made with `~/.local/bin/micromamba`; the README has the commands to recreate it.
- Memory is shared between CPU and GPU. Check `nvidia-smi` and `free -g` before training. TensorFlow counts as GPU memory only the `free` column, not `available`, so with `set_memory_growth` alone a run fails with out-of-memory when cached files fill the memory. Pass `--gpu-memory <GB>` to `UNet.train` and `UNet.predict` (`UNet/gpu.py`): an explicit limit is reserved at once and the system drops cached files for it.
- `glymurrc` on the spark points to the system OpenJPEG and is marked `skip-worktree`. Leave it as it is.
- The data are in `~/data/CHESS`, the same path relative to `~` as on the Mac.

## On the wsl server

This section applies only when the repo is on the wsl server (Ubuntu under WSL2 on a Windows PC, x86_64, two Quadro RTX 8000, home `/home/rattie`).

- Use the uv environment `.venv/` (`uv sync`, uv is in `~/.local/bin`). On Linux x86_64 it has TensorFlow with the CUDA libraries.
- Run every TensorFlow program with `TF_GPU_ALLOCATOR=cuda_malloc_async` and `CUDA_VISIBLE_DEVICES=0` or `1`. Without the first, large GPU allocations fail with an out-of-memory error although the memory is free. With it, the GPU peak of `memory.json` is not reliable.
- `nvidia-smi` is at `/usr/lib/wsl/lib/nvidia-smi`. `glymurrc` points to the system OpenJPEG and is marked `skip-worktree`. Leave it as it is.
- There is no sudo without a password and no GitHub credential: the repo pulls over https, and commits made there reach GitHub through the Mac (`git fetch wsl:dev/CHeSS <branch>`, then push).
- Run long jobs in tmux. The Windows PC must not go to sleep: if `ssh wsl` stops answering, that is the first thing to check.
- The data are in `~/data/CHESS`, the Surya stacks in `~/data/surya_bench`, and the Surya code in `~/dev/surya_workshop` with its own `.venv` (PyTorch).
